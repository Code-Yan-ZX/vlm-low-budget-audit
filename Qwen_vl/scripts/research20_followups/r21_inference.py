"""Native R21 inference, separate from the frozen Research20 experiment.

Public images/questions only. The first output token uses dense prefill;
sampling changes subsequent decoding. No model or GPU is launched on import.
Planner-matched variants all execute the same input-side planner. ``iid_fast``
omits it as a deployment-cost reference, preserving IID draws at the same seed.
"""
from __future__ import annotations

import hashlib
import time

import torch

from scripts.research20 import common, decoder
from . import coupled_sampling as core


RANK = 8
GRID = 128
PROJECTION_SEED = 1907
DESIGN_SEED = 2909
UNIFORM_MIX = 0.1
PROPOSAL_BITS = 52
VARIANTS = ('iid', 'common', 'random_shift', 'geometry', 'iid_fast')
_PROJECTION_ATTRIBUTE = '_research21_model_projection'


def _bytes(tensors):
    return sum(t.numel()*t.element_size() for t in tensors)


def _weight_signature(engine):
    signature=[]
    for layer in engine.text.layers:
        a=layer.self_attn; w=a.o_proj.weight
        try: version=int(w._version)
        except RuntimeError: version=None
        signature.append((id(w),w.data_ptr(),tuple(w.shape),str(w.dtype),str(w.device),
                          version,int(a.head_dim)))
    return tuple(signature)


@torch.inference_mode()
def prepare_model_projection(engine):
    """Cache one common rank-8 output-space sketch per layer on the model device.

    Returns JSON metadata, not tensors. ``setup_applied`` and ``elapsed_ms``
    allow the caller to charge creation exactly once. Subsequent calls still
    report lookup wall time; resident bytes are never treated as free memory.
    Cache reuse requires the same weight objects/storage/version/device.
    """
    device=engine.text.layers[0].self_attn.o_proj.weight.device
    decoder._sync(device); begun=time.perf_counter()
    signature=_weight_signature(engine)
    cached=getattr(engine,_PROJECTION_ATTRIBUTE,None)
    if cached is not None and cached['signature']==signature:
        decoder._sync(device)
        return dict(cached['metadata'],setup_applied=False,
                    elapsed_ms=(time.perf_counter()-begun)*1000)
    # Drop stale sketches before allocating replacements; no silent reuse after
    # model/device changes. Public outputs do not expose in-process pointers.
    if cached is not None: delattr(engine,_PROJECTION_ATTRIBUTE)
    blocks=[core.projected_output_blocks(layer.self_attn.o_proj.weight,
                layer.self_attn.head_dim,rank=RANK,seed=PROJECTION_SEED).detach()
            for layer in engine.text.layers]
    decoder._sync(device); elapsed=(time.perf_counter()-begun)*1000
    metadata=dict(setup_applied=True,elapsed_ms=elapsed,original_setup_ms=elapsed,
        resident_bytes=_bytes(blocks),rank=RANK,projection_seed=PROJECTION_SEED,
        layer_count=len(blocks),per_layer_shapes=[list(x.shape) for x in blocks],
        same_output_sketch_across_groups=True,
        weight_identity_check='object/storage/shape/dtype/device/version',
        setup_scope='model output projection sketches; model loading excluded')
    setattr(engine,_PROJECTION_ATTRIBUTE,dict(signature=signature,blocks=blocks,metadata=metadata))
    return dict(metadata)


def _empty_plan(groups,device):
    # IID never reads shifts/correlations. Preserve the same pair/grid metadata
    # without computing an influence sketch or FFT for the deployment control.
    pairs=tuple((i,i+1) for i in range(0,groups-1,2))
    return core.CouplingPlan(pairs,torch.zeros(len(pairs),device=device,dtype=torch.long),
                            torch.empty(0,device=device),GRID)


def _effective_shifts(plan,variant,device,design_seed):
    if variant in ('iid','iid_fast'): return None
    if variant=='common': return torch.zeros_like(plan.shifts)
    if variant=='geometry': return plan.shifts
    design=torch.Generator(device=device).manual_seed(int(design_seed))
    return torch.randint(plan.grid,plan.shifts.shape,generator=design,device=device)


@torch.inference_mode()
def _compact(engine,state,probes,prep,variant,seed,k,blocks=None):
    """Mutate only this fresh request cache; preserve original mRoPE keys."""
    start,end=int(prep['img_start']),int(prep['img_end']);n=end-start
    if not 0<k<=n: raise ValueError('R21 draw count must be in [1, source visual count]')
    if len(state.cache.layers)!=len(engine.text.layers):
        raise ValueError('Cache and model layers disagree')
    initial_length=state.cache.get_seq_length()
    if state.lk!=initial_length: raise ValueError('Native prefill cache length disagrees with state')
    dense_bytes=decoder._cache_bytes(state.cache)
    summaries={}; layers=[]
    for i,layer in enumerate(state.cache.layers):
        tick=time.perf_counter()
        keys,values=layer.keys,layer.values
        if keys.shape[0]!=1 or keys.shape[-2]!=initial_length or values.shape!=keys.shape:
            raise ValueError('Expected single-image aligned fresh Qwen KV cache')
        groups=keys.shape[1]
        q,rows=probes[i]
        probs=decoder.probe_attention(q,rows,keys,engine.text.layers[i].self_attn.scaling)[0]
        if probs.shape[0]%groups: raise ValueError('Query heads must partition into KV groups')
        scores=probs.reshape(groups,-1,probs.shape[-2],probs.shape[-1]).mean((1,2))[:,start:end]
        proposal=core.finite_proposal(scores,uniform_mix=UNIFORM_MIX,bits=PROPOSAL_BITS)
        proposed=time.perf_counter()
        if variant=='iid_fast':
            plan=_empty_plan(groups,keys.device)
        else:
            if blocks is None or len(blocks)!=len(state.cache.layers):
                raise ValueError('Planner requires the charged model projection cache')
            influence=core.influence_sketch(probs,values[0],blocks[i],proposal,start,end)
            plan=core.plan_shifts(influence,proposal,grid=GRID)
            if not bool(torch.isfinite(plan.correlations).all()):
                raise ValueError('Nonfinite R21 planner correlation')
            del influence
        planned=time.perf_counter()
        sample_variant='iid' if variant=='iid_fast' else variant
        layer_seed=int(seed)+997*i;design_seed=DESIGN_SEED+997*i
        draws=core.sample_draws(proposal,plan,k,layer_seed,variant=sample_variant,design_seed=design_seed)
        selected_visual,bias,unique=core.compact_draws(draws,proposal)
        prefix=torch.arange(start,device=keys.device).expand(groups,-1)
        suffix=torch.arange(end,initial_length,device=keys.device).expand(groups,-1)
        selected=torch.cat((prefix,start+selected_visual,suffix),-1)
        layer.keys=decoder._gather(keys,selected).contiguous()
        layer.values=decoder._gather(values,selected).contiguous()
        summaries[i]=dict(variance=None,log_count=bias,start=start,count=k)
        actual_shifts=_effective_shifts(plan,sample_variant,keys.device,design_seed)
        predicted=(None if actual_shifts is None else
                   plan.correlations.gather(1,actual_shifts[:,None]).flatten())
        # Audit tensors are small except retained indices; CPU copies happen
        # after the generation-ready boundary, not inside selector timing.
        layers.append(dict(layer=i,probe_count=int(rows.numel()),query_heads=int(probs.shape[0]),
            kv_groups=groups,physical_k=k,unique_k=unique,proposal_min=proposal.probability.amin(-1),
            proposal_bits=proposal.bits,pairs=plan.pairs,planner_ran=variant!='iid_fast',
            planner_best_shifts=plan.shifts if variant!='iid_fast' else None,
            applied_shifts=actual_shifts,planner_correlations=plan.correlations if variant!='iid_fast' else None,
            planner_applied_correlation=predicted,selected_visual=selected_visual,
            selected_effective_probability=proposal.probability.gather(1,selected_visual),
            selected_bias_float32_padding_zero=torch.where(torch.isfinite(bias),bias,0.),
            _draws_for_post_ready_counts=draws,
            finite_bias_min=torch.where(torch.isfinite(bias),bias,torch.inf).amin(-1),
            finite_bias_max=torch.where(torch.isfinite(bias),bias,-torch.inf).amax(-1),
            padding_per_group=[k-u for u in unique],sample_seed=layer_seed,design_seed=design_seed,
            dense_bytes=_bytes((keys,values)),compact_bytes=_bytes((layer.keys,layer.values)),
            bias_bytes=_bytes((bias,)),
            cpu_enqueue_ms=dict(probe_proposal=(proposed-tick)*1000,
                                influence_planner=(planned-proposed)*1000,
                                sample_compact_audit=(time.perf_counter()-planned)*1000)))
        del keys,values,q,rows,probs,scores,proposal,draws,selected,prefix,suffix
    state.lk=initial_length-n+k
    state.rope_delta=state.prefill_max_pos+1-state.lk
    if state.cache.get_seq_length()!=state.lk:
        raise AssertionError('R21 physical cache length does not match compact state')
    return summaries,dict(dense_cache_bytes=dense_bytes,
        compact_cache_bytes=decoder._cache_bytes(state.cache),
        correction_bias_bytes=sum(row['bias_bytes'] for row in layers),
        prefill_length_before=initial_length,prefill_length_after=state.lk,
        native_prefill_max_position=state.prefill_max_pos,rope_delta=state.rope_delta,
        visual_kv_per_layer=k,source_visual_count=n,per_layer=layers)


def _json_audit(value):
    if isinstance(value,torch.Tensor): return value.detach().cpu().tolist()
    if isinstance(value,dict): return {k:_json_audit(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [_json_audit(v) for v in value]
    return value


@torch.inference_mode()
def infer(engine,public,variant,seed,k=256,context=None,*,cap=128,fixed=False):
    """Answer-free native QA; optional fixed caps are only cost workloads.

    Passing a prepared context is an exploration optimization, never fresh
    end-to-end latency. All four mechanism variants run the same planner;
    ``iid_fast`` has identical IID draws but does not require its projections.
    K=N still samples with replacement and is NOT an identity intervention.
    """
    if set(public)!=common.PUBLIC: raise ValueError('Only public inference fields are allowed')
    if variant not in VARIANTS: raise ValueError(f'Unknown R21 variant: {variant}')
    if int(cap)<=0 or int(k)<=0: raise ValueError('Positive cap and draw count required')
    if context is not None:
        if context.get('public')!=public or context.get('engine') is not engine:
            raise ValueError('Shared context must belong to this exact public request and engine')
        if context.get('source_image_sha256')!=public['image_sha256']:
            raise ValueError('Shared context image hash differs')
    device=engine.text.layers[0].self_attn.o_proj.weight.device
    decoder._sync(device);begun=time.perf_counter();fresh=context is None
    if variant=='iid_fast':
        cached=getattr(engine,_PROJECTION_ATTRIBUTE,None)
        projection=dict(setup_applied=False,elapsed_ms=0.,required_for_variant=False,
            resident_bytes=0 if cached is None else cached['metadata']['resident_bytes'],
            required_resident_bytes=0,rank=RANK,projection_seed=PROJECTION_SEED,
            original_setup_ms=None if cached is None else cached['metadata']['original_setup_ms'])
        blocks=None
    else:
        projection=prepare_model_projection(engine)
        projection['required_for_variant']=True
        projection['required_resident_bytes']=projection['resident_bytes']
        blocks=getattr(engine,_PROJECTION_ATTRIBUTE)['blocks']
    ctx=context if context is not None else common.prepare(engine,public)
    prep,V,DS=ctx['prep'],ctx['V'],ctx['DS']
    n=int(prep['img_end'])-int(prep['img_start'])
    if len(V)!=n or len(DS)!=3 or any(d.shape!=V.shape for d in DS):
        raise ValueError('R21 requires aligned native V and all three DeepStack streams')
    if int(k)>n: raise ValueError('Draw count exceeds source visual count; never silently clipped')
    decoder._sync(device);prepared=time.perf_counter()
    with decoder.capture_queries(engine,prep['img_start'],prep['img_end'],last=8) as probes:
        state=engine.prefill(prep,V,DS,None,deepstack=True)
    decoder._sync(device);prefilled=time.perf_counter()
    summaries,audit=_compact(engine,state,probes,prep,variant,int(seed),int(k),blocks)
    del probes
    decoder._sync(device);selected=time.perf_counter()
    with decoder.moment_bias(engine,summaries):
        ids,text=engine.decode(state,int(cap),ignore_eos=bool(fixed))
    decoder._sync(device);done=time.perf_counter()
    # Native bookkeeping checks after the generation-ready boundary.
    expected=[state.prefill_max_pos+1+j for j in range(len(state.decode_positions))]
    if state.decode_positions!=expected:
        raise AssertionError('R21 decode drifted from native mRoPE origin')
    if state.cache.get_seq_length()!=state.lk+len(state.decode_positions):
        raise AssertionError('R21 decode cache length drifted')
    audit=_json_audit(audit)
    # Recover integer multiplicities after the ready boundary. Padded slots
    # deliberately have multiplicity zero even when their dummy index is real.
    for row in audit['per_layer']:
        raw_draws=row.pop('_draws_for_post_ready_counts')
        multiplicities=[]
        for group,draws in enumerate(raw_draws):
            counts={}
            for index in draws: counts[index]=counts.get(index,0)+1
            multiplicities.append([counts[index] if j<row['unique_k'][group] else 0
                for j,index in enumerate(row['selected_visual'][group])])
        row['selected_multiplicity']=multiplicities
    audit.update(first_token_from_dense_prefill=True,answer_in_selection=False,native_mrope=True,
        deepstack=True,probe_capture_charged_to_prefill=True,quality_context_cache_used=not fresh,
        projection=projection,physical_padding_counted=True,ratio_estimator_is_unbiased=False,
        full_draw_count_is_identity=False,prefill_query_probes_only=True,
        sampling_seed=int(seed),projection_seed=PROJECTION_SEED,uniform_mix=UNIFORM_MIX,
        grid=GRID,rank=RANK,planner_is_first_order_approximation=True,
        planner_cost_matched=variant!='iid_fast',
        selector_substage_scope='CPU enqueue/dispatch wall with incidental validation sync; not GPU kernel time',
        persistent_projection_in_compact_cache_bytes=False,
        correction_bias_storage_dtype='torch.float32',
        correction_bias_application_dtype=str(V.dtype),
        bias_audit_padding='bias audit records zero placeholders; all slots >= unique_k have actual logit bias -inf',
        cdf_order='original visual source order, identical for every variant',
        native_attention_rounding='moment_bias casts offsets to model hidden dtype before native attention',
        compact_cache_includes_text=True,cache_length_after_decode=state.cache.get_seq_length(),
        decode_positions=list(state.decode_positions),kind='r21_followup')
    stages=dict(ctx.get('stages_ms',{})) if fresh else {}
    stages.update(projection_setup=projection['elapsed_ms'] if projection['setup_applied'] else 0.,
                  projection_lookup=projection['elapsed_ms'] if not projection['setup_applied'] else 0.,
                  prefill=(prefilled-prepared)*1000,selector=(selected-prefilled)*1000,
                  decode=(done-selected)*1000)
    return dict(text=text,token_ids=ids,truncated=len(ids)>=int(cap),
        elapsed_ms=(done-begun)*1000,stages_ms=stages,audit=audit,
        projection_setup_applied=projection['setup_applied'],
        projection_resident_bytes=projection['resident_bytes'],
        actual_visual_count=int(k),source_visual_count=n,ds_lengths=[len(d) for d in DS],
        answer_in_selection=False,fresh_kv=True,quality_context_cache_used=not fresh,
        fresh_request=fresh,fixed_generation_length=bool(fixed),execution_batch_size=1,
        cached_generation_ms=(done-prepared)*1000,generation_ready_perf_counter=done,
        training_samples=0,training_updates=0,
        arm_config=dict(name=f'r21_{variant}_seed{int(seed)}',variant=variant,seed=int(seed),k=int(k)),
        metadata=dict(method='r21_coupled_sampling',variant=variant,seed=int(seed)),
        public_prompt_sha256=hashlib.sha256(common.message_for(public)[-1]['value'].encode()).hexdigest(),
        cost_scope=('fresh processor+vision+projection setup if applied+prefill probes+selector+decode; model loading excluded'
                    if fresh else 'quality-only shared V/DS; not fresh latency; projection setup if applied included'),
        elapsed_excludes='post-generation audit CPU copies, serialization, metric scoring')
