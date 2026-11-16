"""One answer-free request; quality may reuse features, formal costs never do."""
from __future__ import annotations
import time
from pathlib import Path
import torch
from . import common,representations as rep,decoder


def models(engine):
    if not hasattr(engine,'_research20_students'):
        from scripts.paired_pruning.models import load_checkpoint
        from scripts.student_broad.runtime import adapt_student
        root=Path(__file__).resolve().parents[2]/'outputs/paired_pruning/run_20261111/checkpoints'
        device=next(engine.text.parameters()).device
        engine._research20_students={f'bag{s}':adapt_student(load_checkpoint(root/f'bag_rank__seed_{s}.pt',device=device)[0]) for s in (11,23,37)}
    return engine._research20_students


def select(engine,ctx,a):
    name=a['baseline'];k=a.get('k',256);v=ctx['V'];n=len(v)
    if name=='full':return common.packet(ctx)
    if name=='uniform':
        keep=torch.linspace(0,n-1,k,device=v.device).round().long().unique()
        return common.packet(ctx,keep)
    if name=='random':return common.packet(ctx,common.native.baseline_keep(engine,ctx,'random',k))
    if name.startswith('bag'):
        scores=common.old.scorer_output(models(engine)[name],ctx)
        from scripts.paired_pruning.models import select_keep
        return common.packet(ctx,select_keep(scores,k)[0])
    mean,seq=engine.instruction_embeds(ctx['message'],common.old.dataset_name(ctx['dataset']))
    inputs=dict(ctx,K=k,text_mean=mean,text_seq=seq,engine=engine)
    selector='b1' if name=='eadp' else name
    if name=='visionzip':
        attn,key=ctx['vz'];inputs.update(vz_attn=attn,vz_key=key)
    selected=engine.select(selector,k,inputs)
    if isinstance(selected,dict):
        return common.packet(ctx,selected['keep_idx'],V=selected.get('V_sel'),DS=selected.get('DS_sel'),metadata=dict(public_baseline=name))
    return common.packet(ctx,selected.to(v.device),metadata=dict(public_baseline=name))


def can_share(a):
    return (a['kind'] in ('representation','decoder','transport') or
            (a['kind']=='native' and a.get('side')==1024 and a.get('baseline')!='visionzip'))


@torch.inference_mode()
def run(engine,public,a,cap=128,fixed=False,context=None,transport_dir=None):
    common.sync();begun=time.perf_counter();fresh=context is None
    if a['kind']=='special':
        if a['idea']==1:
            ctx,p=rep.prepare_packed(engine,public,a.get('k',256),a['variant'])
        else:ctx,p=rep.prepare_special(engine,public,a['idea'],a['variant'],a.get('k',256))
        common.sync();selected=time.perf_counter()
        result=common.generate_packet(engine,ctx,p,cap,fixed)
        selector=max(0.,(selected-begun)*1000-sum(ctx['stages_ms'].values()))
        result['stages_ms']={**ctx['stages_ms'],'selector':selector,**result['stages_ms']}
    else:
        if a.get('visual_cache'):
            from . import feature_cache
            if not hasattr(engine,'_research20_visual_cache'):engine._research20_visual_cache={}
            ctx=feature_cache.prepare(engine,public,engine._research20_visual_cache,a.get('side',1024))
        else:ctx=context or common.prepare(engine,public,a.get('side',1024),visionzip=a.get('baseline')=='visionzip')
        common.sync();prepared=time.perf_counter()
        if a['kind']=='decoder':
            result=decoder.infer_packet(engine,ctx,a,cap,fixed)
        elif a['kind']=='transport':
            from . import state_transport
            variant=a['variant'];seed=int(variant[4:]) if variant.startswith('seed') else a.get('seed',11)
            mapping={'identity':'no_correction','shuffled':'random_pair','mean':'mean'}
            if not hasattr(engine,'_research20_transport'):engine._research20_transport={}
            if seed not in engine._research20_transport:
                engine._research20_transport[seed]=state_transport.load_transport(transport_dir,seed,ctx['V'].device)
            model=engine._research20_transport[seed]
            result=state_transport.generate_transport(engine,ctx,model,variant=mapping.get(variant,'candidate'),
                                                      k=a.get('k',256),cap=cap,fixed=fixed)
        else:
            if a['kind']=='representation':
                p=common.packet(ctx,**rep.compress_features(a['idea'],ctx['V'],ctx['DS'],a.get('k',256),variant=a['variant']))
            else:p=select(engine,ctx,a)
            common.sync();selected=time.perf_counter()
            result=common.generate_packet(engine,ctx,p,cap,fixed)
            result['stages_ms']['selector']=(selected-prepared)*1000
        result['stages_ms']={**(ctx['stages_ms'] if fresh else {}),**result['stages_ms']}
    ready=result.pop('generation_ready_perf_counter',None)
    common.sync()
    if ready is None:ready=time.perf_counter()
    result.update(elapsed_ms=(ready-begun)*1000,quality_context_cache_used=not fresh,
        fresh_request=fresh,training_samples=0 if a['kind']!='transport' else 144,
        arm_config=a,public_prompt_sha256=__import__('hashlib').sha256(common.message_for(public)[-1]['value'].encode()).hexdigest())
    result['cost_scope']='fresh processor+vision+selector+prefill+decode, model loading excluded' if fresh else 'quality-only shared V/DS; not a fresh latency'
    if a.get('visual_cache'):
        cache=engine._research20_visual_cache
        result.update(visual_feature_cache_hit=ctx['visual_feature_cache_hit'],
            visual_feature_cache_bytes=sum(x.numel()*x.element_size() for x in [cache['V'],*cache['DS'],cache['pv'],cache['grid']]),
            cost_scope='repeated-image workload; first request encodes, later validated V/DS cache hits; all actual operations charged')
    return result
