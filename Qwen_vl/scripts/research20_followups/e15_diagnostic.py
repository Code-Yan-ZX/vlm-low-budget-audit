"""Shared-token and single-layer arithmetic diagnostics, not method scores.

Execute only after the original isolated timing queue. FP32 here means the
same stored BF16 input and weights converted to FP32, not original FP32 weights.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from scripts.paired_pruning import runtime as native
from scripts.paired_pruning.artifacts import atomic_json
from scripts.idea_sweep.storage import verify_phase
from scripts.research20 import common, decoder, gpu_gates
from scripts.research20.audit_sources import model_identity
from scripts.context_substitution.run import other_compute_pids


@torch.inference_mode()
def clone_stored_layer_fp32(layer, device=None):
    """Reconstruct one native layer without traversing hooks or parent objects.

    Meta construction allocates no weight storage. Only the registered layer
    state is copied into independent CPU tensors, loaded strictly with its
    original dtype, checked byte-for-byte, then converted once to target FP32.
    The new native class forward is intentional: Accelerate hooks and patched
    instance-bound methods are not inherited by this arithmetic diagnostic.
    """
    source=layer.state_dict()
    if not source:raise ValueError('A nonempty native layer state is required')
    source_device=next(iter(source.values())).device
    device=torch.device(source_device if device is None else device)
    decoder._sync(source_device);started=time.perf_counter()
    before=torch.cuda.memory_allocated(device) if device.type=='cuda' else None
    config=layer.self_attn.config;index=int(layer.self_attn.layer_idx)
    with torch.device('meta'):
        cloned=type(layer)(config,layer_idx=index)
    template=cloned.state_dict()
    if set(template)!=set(source):
        raise ValueError('Fresh native layer keys differ from source; no partial load allowed')
    if any(template[name].shape!=value.shape for name,value in source.items()):
        raise ValueError('Fresh native layer shape differs from stored source')
    instantiated=time.perf_counter()
    # No deepcopy(module), bound forward, hook, parent, or whole-model config
    # traversal. CPU copies have independent storage even for a CPU source.
    snapshot={name:value.detach().to(device='cpu',copy=True) for name,value in source.items()}
    copied=time.perf_counter()
    loaded=cloned.load_state_dict(snapshot,strict=True,assign=True)
    if loaded.missing_keys or loaded.unexpected_keys:raise AssertionError('Strict layer load was incomplete')
    checked=cloned.state_dict()
    for name,expected in snapshot.items():
        actual=checked[name]
        if actual.dtype!=expected.dtype or actual.shape!=expected.shape or not torch.equal(
                actual.contiguous().reshape(-1).view(torch.uint8),expected.contiguous().reshape(-1).view(torch.uint8)):
            raise AssertionError(f'Stored layer tensor changed during strict load: {name}')
        if actual.device==source[name].device and actual.data_ptr()==source[name].data_ptr():
            raise AssertionError(f'Clone aliases source tensor: {name}')
    if any(t.is_meta for t in [*cloned.parameters(),*cloned.buffers()]):
        raise ValueError('Unloaded meta tensor remains; unsupported nonpersistent state')
    validated=time.perf_counter()
    cloned.requires_grad_(False).eval()
    cloned=cloned.to(device=device,dtype=torch.float32)
    # Validate actual target weights, not only a successful load return code.
    target=cloned.state_dict()
    for name,value in source.items():
        expected=value.detach().to(device=device,dtype=torch.float32 if value.is_floating_point() else value.dtype)
        if target[name].dtype!=expected.dtype or not torch.equal(target[name],expected):
            raise AssertionError(f'Target FP32 tensor differs from stored weight conversion: {name}')
        del expected
    decoder._sync(device);finished=time.perf_counter()
    for module in cloned.modules():
        if hasattr(module,'_hf_hook') or hasattr(module,'_old_forward'):
            raise AssertionError('A runtime dispatch hook leaked into the reconstructed layer')
        if module._forward_hooks or module._forward_pre_hooks or 'forward' in module.__dict__:
            raise AssertionError('An instance forward patch/hook leaked into the reconstructed layer')
        if getattr(module.forward,'__self__',None) is not module:
            raise AssertionError('Reconstructed forward is bound to another object')
    audit=dict(strategy='native class meta constructor -> CPU stored-state copies -> strict assign load -> target FP32',
        layer_class=type(layer).__qualname__,layer_index=index,source_device=str(source_device),target_device=str(device),
        constructor_device='meta',constructor_allocated_weight_storage_bytes=0,
        stored_dtypes=sorted({str(t.dtype) for t in source.values()}),strict_state_keys=sorted(source),
        state_tensor_count=len(source),stored_state_bytes=sum(t.numel()*t.element_size() for t in source.values()),
        cpu_staging_bytes=sum(t.numel()*t.element_size() for t in snapshot.values()),
        fp32_resident_state_bytes=sum(t.numel()*t.element_size() for t in target.values()),
        stored_state_exact=True,target_equals_stored_cast=True,source_storage_aliased=False,
        copied_instance_hooks_or_parent_objects=False,source_training=bool(layer.training),training=False,
        stages_ms=dict(meta_construction=(instantiated-started)*1000,cpu_stored_state_copy=(copied-instantiated)*1000,
            strict_load_and_stored_dtype_validation=(validated-copied)*1000,
            target_conversion_and_exact_validation=(finished-validated)*1000),
        elapsed_ms=(finished-started)*1000,
        cuda_allocated_before=before,cuda_allocated_after=torch.cuda.memory_allocated(device) if device.type=='cuda' else None,
        semantics='Same stored weights converted to FP32; native unhooked single-layer arithmetic, not full-model FP32')
    # Release every CPU staging reference before returning the live FP32 layer.
    del snapshot,checked,template,target,source,actual
    return cloned,audit


def difference(reference, actual):
    a, b = reference.double(), actual.double()
    d = b-a
    return dict(bitwise_equal=torch.equal(reference, actual),
                max_abs=float(d.abs().max()), rmse=float(d.square().mean().sqrt()),
                relative_rmse=float(d.square().mean().sqrt()/a.square().mean().sqrt().clamp_min(1e-30)),
                finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()))


@torch.inference_mode()
def layer_components(layer, hidden, cos, sin, start, end):
    """Each component comparison uses identical inputs; no error feedback."""
    idx=torch.cat([torch.arange(start,device=hidden.device),
                   torch.arange(end,hidden.shape[1],device=hidden.device)])
    a=layer.self_attn; n=hidden.shape[1]; hd=a.head_dim
    norm=layer.input_layernorm(hidden)
    qfull=a.q_norm(a.q_proj(norm).view(1,n,-1,hd)).transpose(1,2)
    qsmall=a.q_norm(a.q_proj(norm[:,idx]).view(1,len(idx),-1,hd)).transpose(1,2)
    kk=a.k_norm(a.k_proj(norm).view(1,n,-1,hd)).transpose(1,2)
    vv=a.v_proj(norm).view(1,n,-1,hd).transpose(1,2)
    qfull,kk=apply_rotary_pos_emb(qfull,kk,cos,sin)
    qsmall,_=apply_rotary_pos_emb(qsmall,qsmall,cos[:,idx],sin[:,idx])
    # Native full-query implementation, including its GQA dispatch.
    whole,_=sdpa_attention_forward(a,qfull,kk,vv,None,dropout=0.,scaling=a.scaling)
    allow=torch.arange(n,device=hidden.device)[None,:]<=idx[:,None]
    def compact_attn(q):
        out=F.scaled_dot_product_attention(q,repeat_kv(kk,a.num_key_value_groups),
            repeat_kv(vv,a.num_key_value_groups),attn_mask=allow[None,None],
            dropout_p=0.,is_causal=False,scale=a.scaling)
        return out.transpose(1,2).reshape(1,len(idx),-1).contiguous()
    whole=whole.reshape(1,n,-1).contiguous()
    identical_q_small=compact_attn(qfull[:,:,idx])
    out_full=a.o_proj(whole)
    post=hidden+out_full
    post_norm=layer.post_attention_layernorm(post)
    full_mlp=layer.mlp(post_norm)
    native_out=layer(hidden,position_embeddings=(cos,sin),attention_mask=None,
                     past_key_values=None,use_cache=False)
    manual_full=post+full_mlp
    compact_hidden=hidden[:,idx]+a.o_proj(compact_attn(qsmall))
    compact_out=compact_hidden+layer.mlp(layer.post_attention_layernorm(compact_hidden))
    return dict(
        q_projection_norm_rope=difference(qfull[:,:,idx],qsmall),
        attention_same_qkv_different_layout=difference(whole[:,idx],identical_q_small),
        output_projection_same_input=difference(out_full[:,idx],a.o_proj(whole[:,idx])),
        mlp_same_input=difference(full_mlp[:,idx],layer.mlp(post_norm[:,idx])),
        native_vs_manual_full_null=difference(native_out,manual_full),
        complete_text_path=difference(native_out[:,idx],compact_out),
        shape=list(hidden.shape),text_rows=len(idx),dtype=str(hidden.dtype))


@torch.inference_mode()
def diagnose(engine,item,out):
    started=time.perf_counter(); ctx=common.prepare(engine,common.public_item(item))
    before=other_compute_pids()
    control=gpu_gates._trace(engine,ctx,'compute_control',16)
    method_shared=gpu_gates._trace(engine,ctx,'freeze',16,control['tokens'])
    method_free=gpu_gates._trace(engine,ctx,'freeze',16)
    trace=gpu_gates._compare(control,method_shared,engine.eos_ids)
    trace.update(control_natural=control['natural_tokens'],method_natural=method_free['natural_tokens'],
        control_text=engine.tok.decode(control['natural_tokens'],skip_special_tokens=True),
        method_text=engine.tok.decode(method_free['natural_tokens'],skip_special_tokens=True),
        natural_equal=control['natural_tokens']==method_free['natural_tokens'],
        first_eos_index=next((i for i,t in enumerate(control['tokens']) if t in engine.eos_ids),None))
    atomic_json(out/'shared_token_trace.json',trace)
    # First frozen layer; both paths enter it with the same native 3DS input.
    captured={}; layer=engine.text.layers[3]
    def capture(module,args,kwargs):
        h=kwargs.get('hidden_states',args[0] if args else None)
        if h.shape[1]<=1:return
        captured.update(hidden=h.detach().clone(),
            cos=kwargs['position_embeddings'][0].detach().clone(),
            sin=kwargs['position_embeddings'][1].detach().clone(),
            mask_none=kwargs.get('attention_mask') is None)
    handle=layer.register_forward_pre_hook(capture,with_kwargs=True)
    try:
        with decoder.freeze_visual_layers(engine,ctx['prep']['img_start'],ctx['prep']['img_end'],compute_control=True):
            state=engine.prefill(ctx['prep'],ctx['V'],ctx['DS'],None,deepstack=True)
        del state
    finally:handle.remove()
    if not captured['mask_none']:raise ValueError('Diagnostic assumes the observed empty-cache native causal mask')
    values=(captured['hidden'],captured['cos'],captured['sin'])
    bounds=(int(ctx['prep']['img_start']),int(ctx['prep']['img_end']))
    tests={'bf16_default_sdpa':layer_components(layer,*values,*bounds)}
    with sdpa_kernel(SDPBackend.MATH):
        tests['bf16_math_sdpa']=layer_components(layer,*values,*bounds)
        float_layer,clone_audit=clone_stored_layer_fp32(layer)
        atomic_json(out/'single_layer_clone.json',clone_audit)
        try:tests['fp32_same_stored_weights_math_sdpa']=layer_components(float_layer,*[x.float() for x in values],*bounds)
        finally:del float_layer
    torch.cuda.synchronize()
    result=dict(item_id=item['item_id'],parent_id=item['parent_id'],image_sha256=item['image_sha256'],
        layer=3,component_tests=tests,single_layer_clone=clone_audit,elapsed_seconds=time.perf_counter()-started,
        other_compute_before=before,other_compute_after=other_compute_pids(),
        full_model_fp32_tested=False,answer_used_in_inference=False,diagnostic_only=True,
        limitation='Single-layer convergence cannot establish full-model or natural-output identity.')
    atomic_json(out/'components.json',result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--original-run',required=True);p.add_argument('--output',required=True)
    args=p.parse_args(); original=Path(args.original_run);out=Path(args.output)
    status=json.loads((original/'coordination/supervisor_status.json').read_text())
    if status['state']!='all_planned_queues_complete_requires_analysis':
        raise RuntimeError('Original exclusive queue must finish before this diagnostic')
    frozen=json.loads((original/'freeze_screen.json').read_text());verify_phase(frozen)
    identity=model_identity()
    if identity!=frozen['model_identity']:raise RuntimeError('Model identity differs from original experiment')
    out.mkdir(parents=True,exist_ok=False)
    if other_compute_pids():raise RuntimeError('Other GPU compute is present; defer diagnostic')
    manifest=json.loads((original/'manifest.json').read_text())
    pool=[i for d in manifest['datasets'].values() for split in ('screen','dev') for i in d.get(split,[])]
    failure=next(i for i in pool if i['item_id']=='context_TextVQA_TRAIN_3813')
    dev=manifest['datasets']['TextVQA_TRAIN']['dev'][0]
    atomic_json(out/'protocol.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
        items=[i['item_id'] for i in (failure,dev)],selection='Known failure plus pre-existing first TextVQA dev input',
        diagnostic_revision=2,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),model_identity=identity,
        original_run=str(original.resolve()),confirmation_used=False,diagnostic_only=True,
        allow_tf32=False,fp32_semantics='Convert stored BF16 inputs and one layer weights; math SDPA',
        single_layer_copy='Native class meta constructor and strict tensor-only state load; never deepcopy(module)',
        source_sha256={str(Path(m.__file__).resolve()):hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                       for m in (common,decoder,gpu_gates)}))
    shutil.copy2(__file__,out/'executed_script.py')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    began=time.perf_counter();loaded=None
    rows=[]
    try:
        engine=native.load_engine();loaded=time.perf_counter()
        for item in (failure,dev):
            folder=out/item['item_id'];folder.mkdir();rows.append(diagnose(engine,item,folder))
            atomic_json(out/'status.json',dict(state='running',completed=len(rows),rows=rows))
        atomic_json(out/'status.json',dict(state='complete',completed=len(rows),rows=rows))
    except Exception:
        atomic_json(out/'failure.json',dict(traceback=traceback.format_exc()));raise
    finally:
        atomic_json(out/'resource.json',dict(model_load_seconds=None if loaded is None else loaded-began,
            process_wall_seconds=time.perf_counter()-began,completed=len(rows),
            note='Diagnostic process wall; not deployed latency or GPU kernel time'))


if __name__=='__main__':main()
