"""Separately frozen, resumable R21 follow-up, never a confirmation experiment."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import time
import traceback

import torch
from scripts.idea_sweep.storage import Store, freeze_phase, verify_phase
from scripts.paired_pruning import runtime as native
from scripts.paired_pruning.artifacts import atomic_json, sha256
from scripts.context_substitution.run import other_compute_pids
from scripts.research20 import common, data, execution, decoder, catalog
from scripts.research20.audit_sources import model_identity
from . import coupled_sampling, r21_inference

MAIN=('DocVQA_TRAIN','InfoVQA_TRAIN','TextVQA_TRAIN')
SIDE=('AI2D_TEST','ChartQA_TEST','POPE')
VARIANTS=('iid','common','random_shift','geometry')
SEEDS=(11,23,37)


def now():return datetime.now(timezone.utc).isoformat()


def exclusive(out):
    while True:
        others=other_compute_pids()
        if not others:return
        with (out/'resource_wait.jsonl').open('a') as f:
            f.write(json.dumps(dict(utc=now(),other_compute=others))+'\n')
        time.sleep(20)


def configuration(original):
    manifest=json.loads((original/'manifest.json').read_text())
    return dict(schema=1,original_run=str(original.resolve()),k=256,seeds=list(SEEDS),
        variants=list(VARIANTS),screen=[i for d in MAIN+SIDE for i in manifest['datasets'][d]['screen'][:4 if d in MAIN else 2]],
        bundles=manifest['bundles'][:3],timing=[manifest['datasets'][d]['dev'][0] for d in MAIN],
        cap=128,bundle_cap=256,timing_blocks=3,confirmation_used=False,training_parents=0,training_updates=0,
        roster_rule='Frozen original manifest order: first4/main domain, first2/side domain; first3 Doc bundles',
        hypothesis='Fixed whole-group sampling marginals; vary only cross-KV-group joint sampling law',
        quality_calls=252,timing_calls=252,main_timing_calls=189,bundle_timing_calls=63,pilot_calls=7,
        interpretation='New exploratory hypothesis, not established novelty; original E13 retained as prior-art reference')


def freeze(out,original):
    source=original/'coordination/supervisor_status.json'
    state=json.loads(source.read_text())
    if state['state']!='all_planned_queues_complete_requires_analysis':
        raise RuntimeError('Original queue must finish before additional GPU work')
    original_freeze=json.loads((original/'freeze_screen.json').read_text());verify_phase(original_freeze)
    identity=model_identity()
    if identity!=original_freeze['model_identity']:
        raise ValueError('Current model/checkpoint/runtime identity differs from original experiment')
    target=out/'freeze_r21.json'
    if target.exists():
        frozen=json.loads(target.read_text());verify_phase(frozen)
        if frozen['model_identity']!=identity:raise ValueError('Model identity changed')
        return json.loads((out/'manifest.json').read_text())
    config=configuration(original);atomic_json(out/'manifest.json',config,frozen=True)
    files=[Path(__file__),Path(coupled_sampling.__file__),Path(r21_inference.__file__),out/'manifest.json',
           Path(common.__file__),Path(data.__file__),Path(execution.__file__),Path(decoder.__file__),
           original/'manifest.json',original/'freeze_screen.json']
    frozen=freeze_phase(out,'r21',files,dict(model_identity=identity,created_utc=now(),
        original_source_dependency_hashes=original_freeze['files'],confirmation_used=False))
    archive=out/'source_snapshot';archive.mkdir()
    for p in files:
        dest=archive/str(p.resolve()).lstrip('/');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    return config


def arm(variant,seed=11):return f'r21_{variant}_s{seed}'


def call(engine,item,variant,seed,phase,cap,block,fixed,out,store):
    name=variant if variant in ('full','rres') else arm(variant,seed)
    if store.has(phase,item['item_id'],name,cap,block):return
    exclusive(out);before=other_compute_pids();started=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        public=common.public_item(item)
        if variant in ('full','rres'):
            result=execution.run(engine,public,catalog.ARMS[variant],cap,fixed)
        else:
            result=r21_inference.infer(engine,public,variant,seed,k=256,cap=cap,fixed=fixed)
        torch.cuda.synchronize();after=other_compute_pids()
        score,details=data.score(item,result['text']) if not fixed else (None,{})
        row=dict(**result,score=score,score_details=details,dataset=item['dataset'],
            item_id=item['item_id'],parent_id=item['parent_id'],image_sha256=item['image_sha256'],
            status='complete',newly_executed_model_calls=1,seed=seed,variant=variant,
            other_compute_before=before,other_compute_after=after,contaminated=bool(before or after),
            completed_utc=now(),wall_seconds_including_audit=time.perf_counter()-started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if row['contaminated']:
            folder=out/'contaminated_attempts';folder.mkdir(exist_ok=True)
            atomic_json(folder/f'{time.time_ns()}.json',dict(phase=phase,arm=name,cap=cap,block=block,**row))
            return call(engine,item,variant,seed,phase,cap,block,fixed,out,store)
        store.put(phase,item['item_id'],name,row,cap,block)
        atomic_json(out/'status.json',dict(pid=os.getpid(),phase=phase,state='running',utc=now(),
            phase_rows=store.db.execute('SELECT COUNT(*) FROM calls WHERE phase=?',(phase,)).fetchone()[0],
            item=item['item_id'],arm=name))
        print(json.dumps(dict(phase=phase,item=item['item_id'],arm=name,score=score,elapsed_ms=row['elapsed_ms'])),flush=True)
    except Exception:
        folder=out/'failures';folder.mkdir(exist_ok=True)
        atomic_json(folder/f'{time.time_ns()}.json',dict(phase=phase,item=item['item_id'],arm=name,
            cap=cap,block=block,traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-started))
        raise


def expected_calls(config,phase):
    if phase=='pilot':
        return [(config['timing'][0],v,11,16,0,False) for v in (*VARIANTS,'iid_fast','full','rres')]
    if phase in ('screen','bundle'):
        cap=config['cap'] if phase=='screen' else config['bundle_cap']
        return [(item,v,s,cap,0,False) for item in config['screen' if phase=='screen' else 'bundles'] for s in SEEDS for v in VARIANTS]
    if phase=='timing':
        main=[(item,v,11,cap,b,cap!=128) for b in range(config['timing_blocks']) for item in config['timing']
              for cap in (1,16,128) for v in (*VARIANTS,'iid_fast','full','rres')]
        bundles=[(item,v,11,config['bundle_cap'],b,False) for b in range(config['timing_blocks']) for item in config['bundles']
                 for v in (*VARIANTS,'iid_fast','full','rres')]
        return main+bundles
    raise ValueError(phase)


def verify_expected(store,phase,calls):
    keys={(phase,i['item_id'],v if v in ('full','rres') else arm(v,s),c,b) for i,v,s,c,b,f in calls}
    actual={tuple(r) for r in store.db.execute('SELECT phase,item,arm,cap,block FROM calls WHERE phase=?',(phase,))}
    return dict(expected=len(keys),actual=len(actual),missing=[list(k) for k in sorted(keys-actual)],
                unexpected=[list(k) for k in sorted(actual-keys)],complete=keys==actual)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--original-run',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--phase',choices=['pilot','screen','bundle','timing'],required=True)
    args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    config=freeze(out,Path(args.original_run));store=Store(out/'results.sqlite')
    if args.phase!='pilot':
        gate=json.loads((out/'pilot_gate.json').read_text())
        if not gate['passed']:raise RuntimeError('Native same-draw gate must pass first')
    exclusive(out);start=time.perf_counter();activity=out/f'activity_{args.phase}_{time.time_ns()}.json'
    atomic_json(activity,dict(state='loading',phase=args.phase,pid=os.getpid(),started_utc=now()))
    phase_completed=False
    try:
        engine=native.load_engine();loaded=time.perf_counter()
        projection=r21_inference.prepare_model_projection(engine)
        atomic_json(out/f'projection_setup_{time.time_ns()}.json',projection)
        calls=expected_calls(config,args.phase);random.Random(20261116).shuffle(calls)
        if args.phase=='timing':
            # Every process loads a new model. Old durable warmup rows cannot
            # warm this process; use a new block and retain all prior attempts.
            warmup_block=store.db.execute("SELECT COALESCE(MAX(block),-1)+1 FROM calls WHERE phase='warmup'").fetchone()[0]
            for item,v,s,cap,b,fixed in expected_calls(config,'pilot'):
                call(engine,item,v,s,'warmup',16,warmup_block,True,out,store)
        for item,v,s,cap,b,fixed in calls:
            call(engine,item,v,s,args.phase,cap,b,fixed,out,store)
        coverage=verify_expected(store,args.phase,calls)
        if not coverage['complete']:raise RuntimeError(f'Incomplete calls: {coverage}')
        if args.phase=='pilot':
            rows={r['arm']:r for r in store.rows('pilot')}
            a,b=rows[arm('iid')],rows[arm('iid_fast')]
            gate=dict(passed=a['token_ids']==b['token_ids'],iid_tokens=a['token_ids'],iid_fast_tokens=b['token_ids'],
                scope='One native DocVQA input, identical seed; not general quality validation',
                max_request_ms=max(r['elapsed_ms'] for r in rows.values()),
                estimated_252_call_seconds=max(r['elapsed_ms'] for r in rows.values())*252/1000,
                estimate_limit='Short Doc pilot, excludes long-bundle variation and startup; reestimate after first bundle')
            atomic_json(out/'pilot_gate.json',gate)
            if not gate['passed']:raise RuntimeError('iid planner/no-planner identity gate failed')
        atomic_json(out/f'coverage_{args.phase}.json',coverage)
        atomic_json(out/'status.json',dict(state='phase_complete_requires_review',phase=args.phase,utc=now(),coverage=coverage))
        phase_completed=True
    except Exception:
        atomic_json(out/'status.json',dict(state='failed_requires_review',phase=args.phase,utc=now(),traceback=traceback.format_exc()))
        raise
    finally:
        atomic_json(activity,dict(state='complete' if phase_completed else 'failed_incomplete',phase=args.phase,pid=os.getpid(),ended_utc=now(),
            model_load_seconds=None if 'loaded' not in locals() else loaded-start,
            model_load_completed='loaded' in locals(),
            process_wall_seconds=time.perf_counter()-start,scope='Includes setup, waits and audit; not GPU kernel time'))
        store.close()


if __name__=='__main__':main()
