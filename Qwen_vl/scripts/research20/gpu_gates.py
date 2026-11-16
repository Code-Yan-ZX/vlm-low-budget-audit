"""Numerical mechanism gates; diagnostic runs are never latency measurements.

Call freeze_numerical_gate(engine, prepared_context, cap=16) from the isolated
GPU pilot. This module does not launch a model or use reference answers.
"""
from __future__ import annotations

from contextlib import nullcontext
import torch

from .decoder import capture_queries, compact_cache, freeze_visual_layers


def _natural(ids,eos):
    return ids[:next((i for i,t in enumerate(ids) if t in eos),len(ids))]


@torch.inference_mode()
def _trace(engine,packet,mode,cap,forced_tokens=None):
    """Identical supplied tokens remove autoregressive error amplification."""
    prep,V,DS=packet['prep'],packet['V'],packet['DS']
    hidden=[];logits=[];tokens=[]
    def capture(module,args,output):
        hidden.append(output[:,-1].detach().float().cpu())
    handle=engine.text.norm.register_forward_hook(capture)
    try:
        if mode in ('freeze','compute_control','no_freeze'):
            patch=freeze_visual_layers(engine,int(prep['img_start']),int(prep['img_end']),
                after=len(engine.text.layers) if mode=='no_freeze' else 3,
                compute_control=mode=='compute_control')
        else:patch=nullcontext()
        with patch:
            if mode=='k_full':
                with capture_queries(engine,prep['img_start'],prep['img_end']) as probes:
                    state=engine.prefill(prep,V,DS,None,deepstack=True)
                compact_cache(engine,state,probes,prep,'attention_kv',len(V))
            else:state=engine.prefill(prep,V,DS,None,deepstack=True)
        current=state.logits
        for step in range(cap):
            logits.append(current.detach().float().cpu().reshape(-1))
            token=int(current.argmax(-1).item());tokens.append(token)
            if step+1>=cap:break
            supplied=token if forced_tokens is None else int(forced_tokens[step])
            cp=state.cache.get_seq_length();position=state.prefill_max_pos+1+step
            out=engine.text(input_ids=torch.tensor([[supplied]],device=V.device),
                position_ids=torch.full((3,1,1),position,dtype=torch.long,device=V.device),
                attention_mask=torch.ones(1,cp+1,dtype=torch.long,device=V.device),
                past_key_values=state.cache,cache_position=torch.tensor([cp],device=V.device))
            current=engine.model.lm_head(out.last_hidden_state[:,-1:])
        return dict(logits=logits,hidden=hidden,tokens=tokens,
                    natural_tokens=_natural(tokens,engine.eos_ids))
    finally:handle.remove()


def _compare(reference,actual,eos):
    steps=[]
    for i,(a,b,ha,hb) in enumerate(zip(reference['logits'],actual['logits'],reference['hidden'],actual['hidden'])):
        delta=b-a;hd=hb-ha;top=a.topk(2).values
        steps.append(dict(step=i,logit_max_abs=float(delta.abs().max()),
            logit_rmse=float(delta.square().mean().sqrt()),
            hidden_max_abs=float(hd.abs().max()),hidden_rmse=float(hd.square().mean().sqrt()),
            hidden_relative_rmse=float(hd.square().mean().sqrt()/ha.square().mean().sqrt().clamp_min(1e-30)),
            reference_margin=float(top[0]-top[1]),reference_argmax=int(a.argmax()),actual_argmax=int(b.argmax()),
            finite=bool(torch.isfinite(b).all() and torch.isfinite(hb).all())))
    return dict(steps=steps,all_finite=all(s['finite'] for s in steps),
        logits_bitwise_equal=all(torch.equal(a,b) for a,b in zip(reference['logits'],actual['logits'])),
        hidden_bitwise_equal=all(torch.equal(a,b) for a,b in zip(reference['hidden'],actual['hidden'])),
        forced_path_argmax_equal=reference['tokens']==actual['tokens'],
        reference_tokens=reference['tokens'],actual_argmax_tokens=actual['tokens'])


@torch.inference_mode()
def freeze_numerical_gate(engine,packet,cap=16):
    """Report BF16 shape sensitivity separately from state-update mistakes.

    The freeze comparison is teacher-forced from the full-compute control;
    independent natural-EOS generations are also checked. Exact no-freeze and
    full-K null interventions are required. No ad-hoc tolerance turns a large
    hidden/logit discrepancy into a pass: numerical values remain for review.
    """
    control=_trace(engine,packet,'compute_control',cap)
    actual=_trace(engine,packet,'freeze',cap,control['tokens'])
    method_free=_trace(engine,packet,'freeze',cap)
    freeze=_compare(control,actual,engine.eos_ids)
    freeze.update(natural_tokens_equal=control['natural_tokens']==method_free['natural_tokens'],
        control_natural_tokens=control['natural_tokens'],method_natural_tokens=method_free['natural_tokens'],
        control_text=engine.tok.decode(control['natural_tokens'],skip_special_tokens=True),
        method_text=engine.tok.decode(method_free['natural_tokens'],skip_special_tokens=True),
        first_eos_index=next((i for i,t in enumerate(control['tokens']) if t in engine.eos_ids),None),
        teacher_forced_tokens=control['tokens'])
    full=_trace(engine,packet,'full',cap)
    no_freeze=_compare(full,_trace(engine,packet,'no_freeze',cap,full['tokens']),engine.eos_ids)
    k_full=_compare(full,_trace(engine,packet,'k_full',cap,full['tokens']),engine.eos_ids)
    return dict(freeze=freeze,no_freeze=no_freeze,k_full=k_full,diagnostic_only=True,
        gate_pass=(freeze['all_finite'] and freeze['natural_tokens_equal'] and
                   no_freeze['logits_bitwise_equal'] and k_full['logits_bitwise_equal']),
        interpretation='Natural EOS identity plus exact null gates; inspect shared-token hidden/logit errors before attributing post-EOS divergence to BF16 shape sensitivity. No method-quality claim.')


@torch.inference_mode()
def decoder_revision_gate(engine,packet,reference_path,cap=16,next_question_packet=None,k=256):
    """Compare v3 cost-only cleanup to an immutable earlier decoder snapshot.

    Uses fixed token caps to exercise code beyond short EOS. This is a revision
    identity gate, not a multiquestion quality workload or latency comparison.
    A supplied next_question_packet must depict the same image with a different
    actual question. If absent, the second prefix-cache gate repeats the prompt
    and is explicitly labeled an identity check only.
    """
    import hashlib
    import importlib.util
    from pathlib import Path
    from . import decoder
    path=Path(reference_path)
    spec=importlib.util.spec_from_file_location('research20_decoder_frozen_gate',path)
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
    configs=[dict(key=key,variant=v,k=int(k)) for key,v in [
        ('moments','method'),('moments','count'),('phase','method'),('phase','rotated'),
        ('importance_sample','method'),('importance_sample','count'),('importance_sample','no_weight')]]
    configs += [dict(key='importance_sample',variant='method',k=int(k),seed=s) for s in (23,37)]
    configs += [dict(key='retirement',variant='fixed',k=int(k),fixed_step=s) for s in (1,4,8)]
    rows=[]
    for config in configs:
        before=previous.infer_packet(engine,packet,config,cap=cap,fixed=True)
        after=decoder.infer_packet(engine,packet,config,cap=cap,fixed=True)
        rows.append(dict(config=config,passed=before['token_ids']==after['token_ids'],
            expected=before['token_ids'],actual=after['token_ids']))
    chain=[packet,next_question_packet if next_question_packet is not None else packet]
    outputs=[]
    for implementation in (previous,decoder):
        implementation.clear_prefix_cache(engine)
        outputs.append([implementation.infer_packet(engine,p,dict(key='shared_prefix',variant='full',k=256),
                        cap=cap,fixed=True) for p in chain])
        implementation.clear_prefix_cache(engine)
    for i,(before,after) in enumerate(zip(*outputs)):
        rows.append(dict(config=dict(key='shared_prefix',variant='full',request_index=i),
            passed=before['token_ids']==after['token_ids'],expected=before['token_ids'],actual=after['token_ids'],
            prefix_hit=after['audit']['shared_prefix_hit'],
            actual_different_question=i==1 and next_question_packet is not None))
    return dict(passed=all(r['passed'] for r in rows),rows=rows,diagnostic_only=True,
                reference_path=str(path),reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
