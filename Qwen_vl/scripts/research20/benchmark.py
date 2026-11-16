"""Small measured execution benchmark; no candidate outcome is inspected."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
import traceback

import torch
from scripts.paired_pruning.artifacts import atomic_json, sha256
from scripts.paired_pruning import runtime as native
from scripts.context_substitution.run import wait_gpu, other_compute_pids
from . import common


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run-dir',required=True)
    args=parser.parse_args(); run=Path(args.run_dir); run.mkdir(parents=True,exist_ok=True)
    if (run/'benchmark.json').exists():
        raise ValueError('Benchmark exists; use a new attempt directory')
    atomic_json(run/'launch.json',dict(pid=os.getpid(),start=time.time(),
        source={str(p):sha256(p) for p in Path(__file__).parent.glob('*.py')}))
    wait_gpu(run)
    source=Path(__file__).resolve().parents[2]/'outputs/context_substitution/run_20261116'
    manifest=json.loads((source/'manifest.json').read_text())
    items=[splits['dev'][0] for _,splits in sorted(manifest['datasets'].items())]
    results=[]; gates=[]
    start=time.perf_counter(); engine=native.load_engine(); load_s=time.perf_counter()-start
    try:
        for item in items:
            ctx=common.prepare(engine,common.public_item(item))
            full=common.packet(ctx)
            expected=native.generate(engine,ctx,max_tokens=16,ignore_eos=True)
            actual=common.generate_packet(engine,ctx,full,16,True)
            gates.append(dict(dataset=item['dataset'],check='full_native_tokens',
                passed=expected['token_ids']==actual['token_ids'],expected=expected['token_ids'],actual=actual['token_ids']))
            g=torch.Generator().manual_seed(20261116)
            packets=[common.packet(ctx,torch.randperm(1024,generator=g)[:256].sort().values.to(ctx['V'].device)) for _ in range(4)]
            serial=[common.generate_packet(engine,ctx,p,16,True) for p in packets]
            batched=common.generate_many(engine,[ctx]*4,packets,16,True)
            gates.append(dict(dataset=item['dataset'],check='batch4_tokens',
                passed=all(a['token_ids']==b['token_ids'] for a,b in zip(serial,batched)),
                serial=[a['token_ids'] for a in serial],batch=[b['token_ids'] for b in batched]))
            streams=[torch.cuda.Stream(),torch.cuda.Stream()]
            def task(i):
                with torch.cuda.stream(streams[i%2]):
                    return common.generate_packet(engine,ctx,packets[i],16,True)
            # Submit two at a time, one stream per request. No global processor,
            # model parameters, packet, or KV state is mutated across threads.
            def threaded():
                rows=[]
                with ThreadPoolExecutor(max_workers=2) as pool:
                    for a in (0,2):
                        fs=[pool.submit(task,i) for i in (a,a+1)]
                        rows.extend(f.result() for f in fs)
                return rows
            concurrent=threaded()
            gates.append(dict(dataset=item['dataset'],check='concurrent2_tokens',
                passed=all(a['token_ids']==b['token_ids'] for a,b in zip(serial,concurrent)),
                serial=[a['token_ids'] for a in serial],concurrent=[b['token_ids'] for b in concurrent]))
            funcs=dict(serial=lambda:[common.generate_packet(engine,ctx,p,16,True) for p in packets],
                       batch4=lambda:common.generate_many(engine,[ctx]*4,packets,16,True),concurrent2=threaded)
            for block in range(3):
                order=list(funcs);random.Random(f'{item["item_id"]}:{block}').shuffle(order)
                for mode in order:
                    before=other_compute_pids()
                    torch.cuda.reset_peak_memory_stats(); common.sync(); start=time.perf_counter()
                    outputs=funcs[mode](); common.sync(); elapsed=time.perf_counter()-start
                    after=other_compute_pids()
                    results.append(dict(dataset=item['dataset'],item=item['item_id'],mode=mode,block=block,
                        seconds=elapsed,requests=4,generated_tokens=64,requests_per_second=4/elapsed,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        other_compute_before=before,other_compute_after=after,contaminated=bool(before or after),
                        valid_tokens=all(len(o['token_ids'])==16 for o in outputs),
                        preparation_ms=ctx['stages_ms']))
                    atomic_json(run/'progress.json',dict(gates=gates,results=results,load_s=load_s))
                    print(json.dumps(results[-1]),flush=True)
            del ctx,packets,full,serial,batched,concurrent
        medians={m:statistics.median(r['seconds'] for r in results if r['mode']==m and not r['contaminated'])
                 for m in ('serial','batch4','concurrent2')}
        eligible={'serial':True,
                  'batch4':all(g['passed'] for g in gates if g['check']=='batch4_tokens'),
                  'concurrent2':all(g['passed'] for g in gates if g['check']=='concurrent2_tokens')}
        fastest=min((m for m in medians if eligible[m]),key=medians.get)
        atomic_json(run/'benchmark.json',dict(gates=gates,results=results,load_s=load_s,
            medians_seconds=medians,eligible=eligible,preferred=fastest,
            scope='One image / four independent K256 requests, shared visual encoding equally in all modes. Decoder throughput only; preprocessing/vision separately recorded. Formal latency remains isolated single-request fresh.',
            all_native_pass=all(g['passed'] for g in gates if g['check']=='full_native_tokens')))
    except Exception:
        atomic_json(run/'failure.json',dict(error=traceback.format_exc(),gates=gates,results=results));raise


if __name__=='__main__': main()
