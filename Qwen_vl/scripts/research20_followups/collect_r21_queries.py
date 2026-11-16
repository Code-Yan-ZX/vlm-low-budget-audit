"""Collect answer-free, fixed dense-query diagnostics after the original run.

Attention sufficient statistics use an explicit FP32 mathematical attention
target. They are not an assertion that BF16 SDPA materializes these probabilities.
Natural generated tokens are checked against the original full-model ledger.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time
import traceback

import torch
from scripts.paired_pruning import runtime as native
from scripts.paired_pruning.artifacts import atomic_json
from scripts.context_substitution.run import other_compute_pids
from scripts.research20 import common, decoder
from scripts.research20.audit_sources import model_identity
from scripts.idea_sweep.storage import verify_phase
from . import coupled_sampling as core
from . import r21_inference

LAYERS=(7,28)
STEPS=(1,2,4)


def cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [cpu(v) for v in value]
    return value


def query_statistics(probabilities, values, start, end):
    """One fixed query; preserve the same finite total-mass normalization."""
    av=probabilities[:,start:end]
    text_a=torch.cat((probabilities[:,:start],probabilities[:,end:]),1)
    text_v=torch.cat((values[:,:start],values[:,end:]),1)
    text_num=torch.einsum('ht,htd->hd',text_a,text_v)
    vis_num=torch.einsum('hn,hnd->hd',av,values[:,start:end])
    text_mass=text_a.sum(-1);total_mass=text_mass+av.sum(-1)
    return dict(visual_probabilities=av,text_numerator=text_num,text_mass=text_mass,
        dense_y=(text_num+vis_num)/total_mass[:,None],target_total_mass=total_mass,
        probability_sum=probabilities.sum(-1),cache_length=values.shape[1],
        target='Explicit FP32 attention, normalized by same stored total mass; diagnostic only')


@torch.inference_mode()
def collect(engine,item,target,expected,reference_payload_sha256):
    ctx=common.prepare(engine,common.public_item(item));prep=ctx['prep']
    start,end=int(prep['img_start']),int(prep['img_end'])
    with decoder.capture_queries(engine,start,end,last=8) as probes:
        state=engine.prefill(prep,ctx['V'],ctx['DS'],None,deepstack=True)
    blocks=getattr(engine,r21_inference._PROJECTION_ATTRIBUTE)['blocks']
    result={};pending={};counts={li:0 for li in LAYERS};handles=[]
    for li in LAYERS:
        cache=state.cache.layers[li];q,rows=probes[li];g=cache.keys.shape[1]
        probs=decoder.probe_attention(q,rows,cache.keys,engine.text.layers[li].self_attn.scaling)[0]
        scores=probs.reshape(g,-1,probs.shape[-2],probs.shape[-1]).mean((1,2))[:,start:end]
        proposal=core.finite_proposal(scores)
        influence=core.influence_sketch(probs,cache.values[0],blocks[li],proposal,start,end)
        plan=core.plan_shifts(influence,proposal)
        result[li]=dict(layer=li,proposal=cpu(vars(proposal)),plan=cpu(vars(plan)),
            visual_values=cache.values[0,:,start:end].detach().cpu(),queries=[],
            prefill_probe_count=len(rows),visual_start=start,visual_end=end)
        values=cache.values[0].repeat_interleave(probs.shape[0]//g,0).float()
        for p,row in enumerate(rows):
            result[li]['queries'].append(cpu(dict(step=0,query_id=f'prefill_{int(row)}',
                query_phase='prefill_design',source_prompt_position=int(row),
                **query_statistics(probs[:,p],values,start,end))))
    del probes

    def pre(li):
        def hook(module,args,kwargs):
            hidden=kwargs.get('hidden_states',args[0] if args else None)
            if hidden.shape[1]!=1:return
            counts[li]+=1
            if counts[li] in STEPS:
                pending[li]=decoder._q(module,hidden,*kwargs['position_embeddings'])[0,:,0].detach()
        return hook

    def post(li):
        def hook(module,args,kwargs,output):
            if li not in pending:return
            q=pending.pop(li).float();cache=kwargs['past_key_values'].layers[li]
            groups=q.shape[0]//cache.keys.shape[1]
            keys=cache.keys[0].repeat_interleave(groups,0).float()
            values=cache.values[0].repeat_interleave(groups,0).float()
            probabilities=(torch.einsum('hd,htd->ht',q,keys)*module.scaling).softmax(-1)
            result[li]['queries'].append(cpu(dict(step=counts[li],query_id=f'decode_{counts[li]}',
                query_phase='future_dense_decode',
                **query_statistics(probabilities,values,start,end))))
        return hook

    try:
        for li in LAYERS:
            a=engine.text.layers[li].self_attn
            handles.append(a.register_forward_pre_hook(pre(li),with_kwargs=True))
            handles.append(a.register_forward_hook(post(li),with_kwargs=True))
        ids,text=engine.decode(state,16,ignore_eos=False)
    finally:
        for h in handles:h.remove()
    expected_tokens=expected['token_ids'][:16]
    identity=ids==expected_tokens
    target.mkdir(parents=True,exist_ok=False)
    for li,row in result.items():
        row.update(item_id=item['item_id'],parent_id=item['parent_id'],image_sha256=item['image_sha256'],
            actual_decode_calls=counts[li],missing_steps=[s for s in STEPS if s>counts[li]],
            natural_token_identity=identity,token_ids=ids,text=text)
        torch.save(row,target/f'layer_{li}.pt')
    report=dict(item_id=item['item_id'],parent_id=item['parent_id'],token_ids=ids,expected_token_ids=expected_tokens,
        text=text,natural_token_identity=identity,actual_decode_calls=counts,
        expected_decode_calls=max(0,len(ids)-int(len(ids)>=16)),
        query_steps={li:[q['step'] for q in row['queries'] if q['query_phase']=='future_dense_decode'] for li,row in result.items()},
        prefill_design_queries={li:sum(q['query_phase']=='prefill_design' for q in row['queries']) for li,row in result.items()},
        full_reference_payload_sha256=reference_payload_sha256,
        full_reference_canonical_json_sha256=hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest())
    atomic_json(target/'identity.json',report)
    if not identity or any(v!=report['expected_decode_calls'] for v in counts.values()):
        raise RuntimeError('Instrumented teacher path differs from original full natural tokens or EOS calls')
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--original-run',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();original=Path(args.original_run);out=Path(args.output)
    status=json.loads((original/'coordination/supervisor_status.json').read_text())
    if status['state']!='all_planned_queues_complete_requires_analysis':raise RuntimeError('Original queue incomplete')
    if other_compute_pids():raise RuntimeError('Other GPU compute present')
    original_freeze_path=original/'freeze_screen.json'
    original_freeze=json.loads(original_freeze_path.read_text())
    verify_phase(original_freeze)
    identity=model_identity()
    if identity!=original_freeze['model_identity']:
        raise ValueError('Current model/checkpoint/runtime identity differs from original full-model experiment')
    manifest=json.loads((original/'manifest.json').read_text())
    items=[manifest['datasets'][d]['screen'][0] for d in ('DocVQA_TRAIN','InfoVQA_TRAIN','TextVQA_TRAIN')]
    out.mkdir(parents=True,exist_ok=False)
    sources=[Path(__file__),Path(core.__file__),Path(r21_inference.__file__),Path(decoder.__file__),Path(common.__file__)]
    start=time.perf_counter();loaded=None;load_started=None;db=None;rows=[]
    try:
        source_sha256={str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
        atomic_json(out/'protocol.json',dict(model_identity=identity,created_utc=datetime.now(timezone.utc).isoformat(),
            items=[i['item_id'] for i in items],layers=LAYERS,steps=STEPS,cap=16,
            prefill_design_queries='All captured last-at-most-eight input probes, separate from future decode queries; never additional independent images',
            confirmation_used=False,answer_used_in_inference=False,diagnostic_only=True,
            source_sha256=source_sha256,original_source_dependency_hashes=original_freeze['files'],
            original_freeze_path=str(original_freeze_path.resolve()),
            original_freeze_sha256=hashlib.sha256(original_freeze_path.read_bytes()).hexdigest(),
            original_manifest_sha256=hashlib.sha256((original/'manifest.json').read_bytes()).hexdigest()))
        snapshot=out/'sources';snapshot.mkdir()
        for f in sources+[original_freeze_path,original/'manifest.json']:shutil.copy2(f,snapshot/f.name)
        atomic_json(out/'status.json',dict(state='loading',completed=0))
        load_started=time.perf_counter();engine=native.load_engine();loaded=time.perf_counter()
        atomic_json(out/'projection_setup.json',r21_inference.prepare_model_projection(engine))
        for li in LAYERS:torch.save(engine.text.layers[li].self_attn.o_proj.weight.detach().float().cpu(),out/f'weights_layer{li}.pt')
        db=sqlite3.connect((original/'results.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
        db.execute('PRAGMA query_only=ON')
        for item in items:
            if other_compute_pids():raise RuntimeError('Other GPU compute appeared; stop without interference')
            reference=db.execute("SELECT payload FROM calls WHERE phase='screen' AND item=? AND arm='full' AND cap=128 AND block=0",(item['item_id'],)).fetchone()
            if reference is None:raise RuntimeError('Original full prediction missing')
            begun=time.perf_counter()
            expected=json.loads(reference[0])
            if expected.get('status')!='complete':raise RuntimeError('Original full prediction is incomplete')
            raw_sha=hashlib.sha256(reference[0].encode()).hexdigest()
            result=collect(engine,item,out/item['item_id'],expected,raw_sha)
            result['other_compute_after']=other_compute_pids()
            if result['other_compute_after']:
                atomic_json(out/item['item_id']/'resource_conflict.json',result)
                raise RuntimeError('Other GPU compute appeared during collection; attempt retained')
            result['diagnostic_seconds']=time.perf_counter()-begun;rows.append(result)
            atomic_json(out/'status.json',dict(state='running',completed=len(rows),rows=rows))
        verify_phase(original_freeze)
        for name,digest in source_sha256.items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
                raise RuntimeError('Diagnostic source changed while running')
        atomic_json(out/'status.json',dict(state='complete',completed=len(rows),rows=rows))
    except Exception:
        failure=dict(traceback=traceback.format_exc(),completed=len(rows),state='failed_incomplete')
        atomic_json(out/'failure.json',failure)
        atomic_json(out/'status.json',failure);raise
    finally:
        if db is not None:db.close()
        atomic_json(out/'resource.json',dict(model_load_seconds=None if loaded is None else loaded-load_started,
            model_load_completed=loaded is not None,
            process_wall_seconds=time.perf_counter()-start,completed=len(rows),
            scope='GPU diagnostic collection, including setup and storage; never deployment latency'))


if __name__=='__main__':main()
