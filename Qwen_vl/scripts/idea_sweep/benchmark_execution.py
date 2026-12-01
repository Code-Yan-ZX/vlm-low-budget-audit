"""TRAIN/VAL-only execution equivalence and throughput checks, never QA timing."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import torch

from .execution_cache import materialize_rows
from .student_training import train_cached_variant
from . import train_queue as frozen


def assert_identical(left, right, path='checkpoint'):
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or left.dtype!=right.dtype or left.shape!=right.shape or not torch.equal(left,right):
            raise AssertionError(f'Execution changed tensor {path}')
    elif isinstance(left, dict):
        if not isinstance(right,dict) or left.keys()!=right.keys():raise AssertionError(f'Changed keys {path}')
        for key in left:assert_identical(left[key],right[key],path+'.'+str(key))
    elif isinstance(left,(list,tuple)):
        if type(left)!=type(right) or len(left)!=len(right):raise AssertionError(f'Changed sequence {path}')
        for i,(a,b) in enumerate(zip(left,right)):assert_identical(a,b,path+'.'+str(i))
    elif left!=right:raise AssertionError(f'Execution changed value {path}: {left!r} != {right!r}')


def subset(entries):
    counts={};chosen=[]
    for entry in entries:
        if entry['role'] not in ('fit','val'):raise ValueError('Execution benchmark rejects held-out inputs')
        key=(entry['dataset'],entry['role']);limit=8 if key[1]=='fit' else 4
        if counts.get(key,0)>=limit:continue
        counts[key]=counts.get(key,0)+1;chosen.append(entry)
    if not all(any(r['role']==role for r in chosen) for role in ('fit','val')):
        raise ValueError('Benchmark requires disjoint FIT and VAL inputs')
    return chosen


def train_measured(entries,learner,seed,steps,placement):
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter();audit={}
    if placement=='lru':rows=entries
    else:
        rows,audit=materialize_rows(entries,device='cuda:0',gpu_features=placement=='gpu',
            max_cpu_bytes=14*2**30,max_gpu_bytes=7*2**30)
    ready=time.perf_counter()
    checkpoint=train_cached_variant(rows,learner,seed=seed,steps=steps,batch_size=4,
        device='cuda:0',validation_every=max(1,steps//2),cache_size=max(8,len(entries))) if placement!='lru' else train_cached_variant(
            entries,learner,seed=seed,steps=steps,batch_size=4,device='cuda:0',validation_every=max(1,steps//2),cache_size=8)
    torch.cuda.synchronize();done=time.perf_counter()
    measurements=dict(placement=placement,seed=seed,learner=learner,steps=steps,rows=len(entries),
        elapsed_seconds=done-started,residency_seconds=ready-started,training_seconds=done-ready,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),cache_audit=audit)
    del rows
    return checkpoint,measurements


def benchmark_worker(entries,learner,seed,steps,destination):
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.empty(1,device='cuda:0');torch.cuda.synchronize()
    checkpoint,result=train_measured(entries,learner,seed,steps,'gpu')
    frozen._atomic_torch(destination,checkpoint)
    return dict(result,checkpoint=str(destination),checkpoint_sha256=frozen._sha(destination))


def benchmark(run_dir,steps=32):
    run=Path(run_dir).resolve();out=run/'analysis/execution_benchmark';out.mkdir(parents=True,exist_ok=True)
    # Every receipt is write-once; a restart uses a separately named attempt.
    if (out/'result.json').exists():raise ValueError('Execution benchmark already completed; retain it and use another output phase')
    torch.set_num_threads(4)
    entries,cache_hash,pending=frozen._cache_index(run)
    if pending:raise ValueError(pending)
    summaries=frozen._inspect_entries(entries)
    variants=('trainfullbag','alias_consensus','equivariant','role_options','budget_conditioned','reliable_teacher')
    specs=frozen._job_specs(run,summaries,variants)
    by_name={s['name']:s for s in specs}
    result=dict(scope='TRAIN/VAL execution engineering only; never deployment QA timing or model selection',
        steps=steps,batch_size=4,threads=4,source_cache_hash=cache_hash,
        frozen_sources={p.name:frozen._sha(p) for p in (Path(frozen.__file__),Path(frozen.__file__).with_name('student_training.py'),
            Path(frozen.__file__).with_name('student.py'),Path(frozen.__file__).parents[1]/'paired_pruning/models.py')},
        benchmark_source_sha256=frozen._sha(Path(__file__)),variants={},parallel={})
    torch.empty(1,device='cuda:0');torch.cuda.synchronize()
    for variant in variants:
        spec=by_name[variant]
        if spec.get('pending'):
            result['variants'][variant]=dict(status='pending_input',reason=spec['pending']);continue
        selected=subset(spec['entries'])
        # Same native dimensions and frozen trainer, with an untimed warm-up.
        warm=train_cached_variant(selected,spec['learner'],seed=11,steps=2,batch_size=4,
            device='cuda:0',validation_every=2,cache_size=len(selected))
        del warm
        records=[];reference=None
        for placement in ('lru','cpu','gpu'):
            checkpoint,measurement=train_measured(selected,spec['learner'],11,steps,placement)
            if reference is None:reference=checkpoint
            else:assert_identical(reference,checkpoint)
            records.append(dict(measurement,checkpoint_identical=True))
            del checkpoint
        result['variants'][variant]=dict(status='PASS',entries=selected,measurements=records)
        frozen._atomic_json(out/'progress.json',result)
        del reference
    first=next(s for s in specs if s['name']=='trainfullbag');selected=subset(first['entries'])
    serial=[];references={}
    for seed in (11,23):
        checkpoint,measurement=train_measured(selected,first['learner'],seed,steps,'gpu')
        references[seed]=checkpoint;serial.append(measurement)
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(benchmark_worker,selected,first['learner'],seed,steps,out/f'parallel_seed_{seed}.pt') for seed in (11,23)]
        parallel=[f.result() for f in futures]
    parallel_wall=time.perf_counter()-started
    for value in parallel:
        checkpoint=torch.load(value['checkpoint'],map_location='cpu',weights_only=True)
        assert_identical(references[value['seed']],checkpoint)
    # Includes spawning and materialization; training-only rates are reported
    # separately, never substituted for end-to-end experiment throughput.
    result['parallel']=dict(status='PASS',workers=2,checkpoint_identical=True,
        serial_measurements=serial,parallel_measurements=parallel,
        serial_elapsed_seconds=sum(x['elapsed_seconds'] for x in serial),parallel_elapsed_seconds=parallel_wall,
        startup_included=True,throughput_ratio=sum(x['elapsed_seconds'] for x in serial)/parallel_wall)
    result['status']='PASS' if all(v['status'] in ('PASS','pending_input') for v in result['variants'].values()) else 'FAIL'
    frozen._atomic_json(out/'result.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True);parser.add_argument('--steps',type=int,default=32)
    args=parser.parse_args();result=benchmark(args.run_dir,args.steps)
    print(json.dumps(dict(status=result['status'],parallel=result['parallel']),indent=2),flush=True)
