"""Priority-0/1 native GPU screening, with genuine encoder input variants."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import fcntl
import json
from pathlib import Path
import random
import time
import traceback

import torch

from scripts.paired_pruning.artifacts import atomic_json, sha256
from scripts.paired_pruning.models import load_checkpoint
from scripts.paired_pruning import runtime as original
from . import runtime
from .storage import Store,freeze_phase,verify_phase,now

QWEN=Path(__file__).resolve().parents[2]
SOURCE=QWEN/'outputs/paired_pruning/run_20261111'
ARMS=('full','b1','rres512','bag11','bag23','bag37','once_bicubic','once_lanczos',
      'rectangular256','uniform_bilinear256','monotone256','medium768_bag11','medium896_bag11')
TIMING_ARMS=('full','b1','rres512','bag11','once_bicubic','rectangular256',
             'monotone256','medium768_bag11','medium896_bag11')


def load_models(engine):
    return {f'bag{s}':load_checkpoint(SOURCE/f'checkpoints/bag_rank__seed_{s}.pt',engine.model.device)[0]
            .eval().requires_grad_(False) for s in (11,23,37)}


def context_for(engine,item,arm):
    public=runtime.public_item(item)
    if arm=='rres512': return runtime.prepare_context(engine,public,side=512)
    if arm in ('once_bicubic','once_lanczos'): return runtime.prepare_context(engine,public,arm,512)
    if arm=='rectangular256': return runtime.prepare_context(engine,public,'rectangular',512)
    if arm=='uniform_bilinear256': return runtime.prepare_context(engine,public,'monotone',512,strength=0.)
    if arm=='monotone256': return runtime.prepare_context(engine,public,'monotone',512,strength=1.)
    if arm.startswith('medium'):
        side=int(arm.split('_')[0][6:]);return runtime.prepare_context(engine,public,side=side)
    return runtime.prepare_context(engine,public)


def keep_for(engine,ctx,arm,models):
    if arm in ('full','rres512','once_bicubic','once_lanczos','rectangular256','uniform_bilinear256','monotone256'):
        return None
    if arm=='b1':
        return original.baseline_keep(engine,ctx,'b1',256)
    model=models[arm if arm.startswith('bag') else 'bag11']
    with torch.no_grad(): return runtime.score_keep(runtime.scorer_output(model,ctx)['scores'],256)


def infer(engine,item,arm,models,*,cap=128,fixed=False,context=None):
    ctx=context if context is not None else context_for(engine,item,arm)
    keep=keep_for(engine,ctx,arm,models)
    result=runtime.generate(engine,ctx,keep,cap,fixed)
    result.update(source_visual_count=ctx['prep']['n_vis'],sampling=ctx['sampling'])
    return result,ctx


def gates(engine,manifest,models,run):
    from scripts.detail_allocation.run import load_gate_helpers
    Gates,stock_identity=load_gate_helpers()
    g=Gates()
    try:
        for dataset,splits in manifest['datasets'].items():
            item=splits['dev'][0];public=runtime.public_item(item)
            ctx=context_for(engine,item,'full')
            stock_identity(g,engine,ctx['prep'],ctx['V'],ctx['DS'],forced_steps=2)
            image,meta=runtime.stock_image(engine,public)
            explicit=runtime.prepare_context(engine,public,'explicit',image=image)
            g.check(dataset+':explicit_pixels_identity',torch.equal(ctx['prep']['pv'],explicit['prep']['pv']))
            g.check(dataset+':explicit_four_stream_identity',torch.equal(ctx['V'],explicit['V']) and
                    all(torch.equal(a,b) for a,b in zip(ctx['DS'],explicit['DS'])))
            for arm in TIMING_ARMS:
                result,used=infer(engine,item,arm,models,cap=2,fixed=True)
                expected_source=256 if arm in ('rres512','once_bicubic','rectangular256','monotone256') else (
                    (int(arm.split('_')[0][6:])//32)**2 if arm.startswith('medium') else 1024)
                expected_keep=1024 if arm=='full' else 256
                g.check(dataset+':'+arm+':native_budget',used['prep']['n_vis']==expected_source and
                    result['actual_visual_count']==expected_keep and result['ds_lengths']==[expected_keep]*3 and
                    len(result['token_ids'])==2 and result['audit']['positions_preserved'])
            # Teacher gradients and differentiable patch order are independent
            # gates, not evidence for any teacher's downstream usefulness.
            teacher=runtime.teacher_map(engine,ctx,item['answers'][0])
            g.check(dataset+':finite_teacher',len(teacher['scores'])==1024 and bool(torch.isfinite(teacher['scores']).all()))
            del ctx,explicit,used,result,teacher
        g.check('base_frozen',all(not p.requires_grad and p.grad is None for p in engine.model.parameters()))
        payload=dict(status='PASS' if all(r['passed'] for r in g.rows) else 'FAIL',checks=g.rows,completed=now())
        atomic_json(run/'gates_p0.json',payload)
        if payload['status']!='PASS': raise RuntimeError('Priority-0 native gates failed')
    except Exception:
        atomic_json(run/'gates_p0.json',dict(status='FAIL',checks=g.rows,error=traceback.format_exc()))
        raise


def qa(engine,manifest,models,store,progress,role='screen',arms=ARMS):
    for dataset,splits in manifest['datasets'].items():
        for item in splits[role]:
            high=None
            for arm in arms:
                if store.has(role,item['item_id'],arm): continue
                if arm in ('full','b1','bag11','bag23','bag37'):
                    if high is None: high=context_for(engine,item,'full')
                    ctx=high
                else: ctx=None
                result,used=infer(engine,item,arm,models,context=ctx)
                score=runtime.score_item(item,result['text'])
                result.pop('generation_ready_perf_counter',None)
                store.put(role,item['item_id'],arm,dict(result,score=score,dataset=dataset,
                    parent_id=item['parent_id'],saved=now()))
                progress(phase=role,calls=store.count(role),item=item['item_id'],arm=arm)
                if ctx is None: del used
            print(json.dumps(dict(phase=role,dataset=dataset,item=item['item_id'],qa=store.count(role))),flush=True)
            del high


def timing(engine,manifest,models,store,progress):
    for dataset,splits in manifest['datasets'].items():
        for item in splits['dev']:
            for cap in (1,16):
                pending=[a for a in TIMING_ARMS if not all(store.has('timing',item['item_id'],a,cap,b) for b in range(3))]
                for _ in range(2):
                    for arm in pending: infer(engine,item,arm,models,cap=cap,fixed=True)
                for block in range(3):
                    order=list(pending);random.Random(f'{item["item_id"]}:{cap}:{block}').shuffle(order)
                    for arm in order:
                        if store.has('timing',item['item_id'],arm,cap,block):continue
                        runtime.sync();start=time.perf_counter()
                        result,used=infer(engine,item,arm,models,cap=cap,fixed=True)
                        elapsed=1000*(result.pop('generation_ready_perf_counter')-start)
                        if len(result['token_ids'])!=cap or elapsed<=0:raise ValueError('Invalid fixed-token timing')
                        store.put('timing',item['item_id'],arm,dict(result,elapsed_ms=elapsed,
                            dataset=dataset,parent_id=item['parent_id'],saved=now()),cap,block)
                        progress(phase='timing',calls=store.count('timing'),arm=arm)
                        del used,result


def report(run,store):
    from statistics import median
    rows=store.rows();summary={}
    for phase in ('screen','confirm'):
        summary[phase]={}
        selected=[r for r in rows if r['phase']==phase]
        for dataset in sorted({r['dataset'] for r in selected}):
            summary[phase][dataset]={}
            for arm in sorted({r['arm'] for r in selected if r['dataset']==dataset}):
                rr=[r for r in selected if r['dataset']==dataset and r['arm']==arm]
                summary[phase][dataset][arm]=dict(n=len(rr),score=100*sum(r['score'] for r in rr)/len(rr),
                    truncated=sum(r['truncated'] for r in rr))
    summary['timing']={}
    for arm in TIMING_ARMS:
        summary['timing'][arm]={str(cap):median([r['elapsed_ms'] for r in rows if r['phase']=='timing' and r['arm']==arm and r['cap']==cap])
            for cap in (1,16) if any(r['phase']=='timing' and r['arm']==arm and r['cap']==cap for r in rows)}
    summary['status']='complete' if len([r for r in rows if r['phase']=='screen'])==72*len(ARMS) else 'partial'
    summary['scope']='Exploratory TRAIN discovery panel; no automatic benchmark/generalization or equivalence claim.'
    atomic_json(run/'p0_report.json',summary)
    lines=['# Priority-0 sampling and cost screen','',summary['scope'],'',f'Status: {summary["status"]}',
           '', '| Dataset | Arm | Score (%) | n | Truncated |','|---|---|---:|---:|---:|']
    for dataset,arms in summary['screen'].items():
        for arm,value in arms.items():lines.append(f'| {dataset} | {arm} | {value["score"]:.3f} | {value["n"]} | {value["truncated"]} |')
    lines+=['','Fresh end-to-end timing on six development images only. All transforms and selectors included; no model loading.',
            '', '| Arm | cap1 median ms | cap16 median ms |','|---|---:|---:|']
    for arm,v in summary['timing'].items():
        if v:lines.append(f'| {arm} | {v.get("1",float("nan")):.3f} | {v.get("16",float("nan")):.3f} |')
    (run/'p0_report.md').write_text('\n'.join(lines)+'\n')
    return summary


def run(args):
    run=Path(args.run_dir).resolve();run.mkdir(parents=True,exist_ok=True)
    from .data import build
    manifest=build(run)
    original_protocol=json.loads((SOURCE/'protocol.json').read_text())
    paths=[Path(__file__),Path(runtime.__file__),Path(__file__).with_name('resolution.py'),
           Path(__file__).with_name('storage.py'),run/'manifest.json']+original.source_paths()
    paths += [SOURCE/f'checkpoints/bag_rank__seed_{s}.pt' for s in (11,23,37)]
    frozen=freeze_phase(run,'p0',paths,dict(arms=list(ARMS),timing_arms=list(TIMING_ARMS),
        model_path=original_protocol['model_path'],model_weight_stat=original_protocol['model_weight_stat']))
    store=Store(run/'results.sqlite');state={}
    def progress(**kw):
        state.update(kw,updated=now(),pid=__import__('os').getpid())
        atomic_json(run/'p0_status.json',state)
    from scripts.detail_allocation.run import wait_for_gpu
    wait_for_gpu(progress)
    lock=(run/'gpu.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        progress(phase='load',status='running')
        engine=runtime.load_engine(original_protocol['model_path']);models=load_models(engine)
        verify_phase(frozen)
        progress(phase='gates');gates(engine,manifest,models,run)
        timing(engine,manifest,models,store,progress)
        qa(engine,manifest,models,store,progress)
        verify_phase(frozen);summary=report(run,store)
        progress(phase='complete',status=summary['status'],qa=store.count('screen'),timings=store.count('timing'))
    except Exception:
        progress(status='failed',error=traceback.format_exc());report(run,store);raise
    finally:
        store.close();lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True)
    run(parser.parse_args())
