"""Separately frozen E03 subgroup controls; never use the confirmation panel."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import time
import traceback

import torch
from scripts.idea_sweep.storage import Store, freeze_phase, verify_phase
from scripts.paired_pruning import runtime as native
from scripts.paired_pruning.artifacts import atomic_json, sha256
from scripts.context_substitution.run import other_compute_pids
from scripts.research20 import common, data, execution, catalog, representations
from scripts.research20.audit_sources import model_identity
from . import e03_subcluster

MAIN = ('DocVQA_TRAIN', 'InfoVQA_TRAIN', 'TextVQA_TRAIN')
SIDE = ('AI2D_TEST', 'ChartQA_TEST', 'POPE')
VARIANTS = e03_subcluster.VARIANTS
TIMING_ARMS = (*VARIANTS, 'original_candidate', 'spatial', 'rres')
REFERENCES = ('i03_candidate', 'i03_mean', 'i03_medoids', 'i03_random', 'i02_spatial',
              'full', 'rres', 'eadp', 'visionzip', 'bag11', 'bag23', 'bag37')
DONE = 'all_planned_queues_complete_requires_analysis'


def now(): return datetime.now(timezone.utc).isoformat()
def digest(text): return hashlib.sha256(text.encode()).hexdigest()
def name(variant): return 'e03_' + variant


def exclusive(out):
    while True:
        other = other_compute_pids()
        if not other:
            return
        with (out / 'resource_wait.jsonl').open('a') as f:
            f.write(json.dumps(dict(utc=now(), other_compute=other)) + '\n')
        time.sleep(20)


def configuration(original):
    old = json.loads((original / 'manifest.json').read_text())
    screen = [i for d in MAIN + SIDE for i in old['datasets'][d]['screen']]
    pilot = [i for d in MAIN for i in old['datasets'][d]['dev'][:2]]
    timing = [old['datasets'][d]['dev'][0] for d in MAIN]
    if len(screen) != 96 or len({i['parent_id'] for i in screen}) != 96:
        raise ValueError('Expected exactly the original 96 independent screen parents')
    if len(pilot) != 6:
        raise ValueError('Expected first two dev parents in each main domain')
    return dict(schema=1, original_run=str(original.resolve()), screen=screen, pilot=pilot,
        timing=timing, variants=list(VARIANTS), timing_arms=list(TIMING_ARMS), k=256, cap=128,
        timing_blocks=3, quality_calls=192, timing_calls=90, pilot_calls=24,
        reference_arms=list(REFERENCES), confirmation_used=False, training_samples=0,
        hypothesis='Fixed frozen coarse clusters and PC receiving positions; compare two mean-based subgroup payloads',
        interpretation='E03 mechanism discrimination only; not a new independent method or SOTA claim')


def freeze(out, original):
    state = json.loads((original / 'coordination/supervisor_status.json').read_text())
    if state['state'] != DONE:
        raise RuntimeError('All original phases must complete before any E03 model load')
    original_freeze = json.loads((original / 'freeze_screen.json').read_text())
    verify_phase(original_freeze)
    identity = model_identity()
    if identity != original_freeze['model_identity']:
        raise ValueError('Original/current model identity differs')
    target = out / 'freeze_e03.json'
    if target.exists():
        saved = json.loads(target.read_text()); verify_phase(saved)
        if saved['model_identity'] != identity:
            raise ValueError('Resume model identity changed')
        config = json.loads((out / 'manifest.json').read_text())
        if config != configuration(original):
            raise ValueError('Resume roster/protocol differs')
        return config
    config = configuration(original)
    atomic_json(out / 'manifest.json', config, frozen=True)
    own = [Path(__file__), Path(e03_subcluster.__file__),
           Path(__file__).with_name('test_e03_subcluster.py'),
           Path(__file__).with_name('test_report_e03_cpu.py'),
           Path(__file__).with_name('report_e03.py'), Path(__file__).with_name('report_r21.py'), out / 'manifest.json',
           original / 'manifest.json', original / 'freeze_screen.json']
    paths = [*own, *map(Path, original_freeze['files'])]
    frozen = freeze_phase(out, 'e03', paths, dict(model_identity=identity, created_utc=now(),
        original_source_dependency_hashes=original_freeze['files'], confirmation_used=False))
    archive = out / 'source_snapshot'; archive.mkdir()
    for p in set(paths):
        dest = archive / str(p.resolve()).lstrip('/')
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dest)
    return config


def import_references(store, out, original, config):
    """Only matching quality; old elapsed values are never imported as costs."""
    db = sqlite3.connect(f'file:{(original / "results.sqlite").resolve()}?mode=ro', uri=True)
    original_freeze_digest = sha256(original / 'freeze_screen.json')
    try:
        rejected = []
        for item in config['screen']:
            public = common.public_item(item)
            prompt = digest(common.message_for(public)[-1]['value'])
            for arm in REFERENCES:
                row = db.execute("SELECT payload FROM calls WHERE phase='screen' AND item=? AND arm=? AND cap=128 AND block=0",
                                 (item['item_id'], arm)).fetchone()
                reasons = []
                if row is None:
                    reasons.append('missing original record'); payload = {}
                else:
                    payload = json.loads(row[0])
                    for key in ('item_id', 'parent_id', 'image_sha256', 'dataset'):
                        if payload.get(key) != item[key]: reasons.append(key + ' differs')
                    if payload.get('public_prompt_sha256') != prompt: reasons.append('prompt SHA differs')
                    if payload.get('status') != 'complete': reasons.append('original incomplete')
                    if payload.get('fixed_generation_length'): reasons.append('not natural generation')
                    if payload.get('contaminated'): reasons.append('contaminated original')
                    if payload.get('score') is None: reasons.append('score missing')
                if reasons:
                    rejected.append(dict(item=item['item_id'], arm=arm, reasons=reasons)); continue
                copied = {k: payload[k] for k in ('item_id', 'parent_id', 'dataset', 'image_sha256',
                    'public_prompt_sha256', 'text', 'token_ids', 'score', 'keep_idx', 'truncated',
                    'actual_visual_count', 'source_visual_count') if k in payload}
                score, details = data.score(item, payload['text'])
                if abs(float(score) - float(payload['score'])) > 1e-12:
                    rejected.append(dict(item=item['item_id'], arm=arm, reasons=['scoring identity differs'])); continue
                copied.update(status='complete', score=score, score_details=details,
                    fixed_generation_length=False, newly_executed_model_calls=0,
                    historical_quality_only=True, cost_imported=False, source_run=str(original.resolve()),
                    source_phase='screen', source_arm=arm, source_payload_sha256=digest(row[0]),
                    source_freeze_sha256=original_freeze_digest)
                if store.has('reference', item['item_id'], arm):
                    oldraw = store.db.execute("SELECT payload FROM calls WHERE phase='reference' AND item=? AND arm=? AND cap=128 AND block=0",
                                              (item['item_id'], arm)).fetchone()[0]
                    if json.loads(oldraw) != copied:
                        raise ValueError('An already imported reference has changed')
                else:
                    store.put('reference', item['item_id'], arm, copied)
        atomic_json(out / 'reference_identity.json', dict(complete=not rejected, expected=96 * len(REFERENCES),
            actual=store.db.execute("SELECT COUNT(*) FROM calls WHERE phase='reference'").fetchone()[0],
            rejected=rejected, model_identity_gate='freeze_e03 equality + original dependency verification',
            cost_imported=False))
        if rejected:
            raise ValueError('Historical reference identity failed; see reference_identity.json')
    finally:
        db.close()


@torch.inference_mode()
def infer(engine, public, variant, cap=128, fixed=False, context=None):
    if variant == 'frozen_execution':
        return execution.run(engine, public, catalog.ARMS['i03_candidate'], cap, fixed, context=context)
    if variant == 'rres':
        if context is not None: raise ValueError('R-res requires its own resolution/encoding')
        return execution.run(engine, public, catalog.ARMS['rres'], cap, fixed)
    common.sync(); start = time.perf_counter()
    fresh = context is None
    ctx = common.prepare(engine, public) if fresh else context
    common.sync(); prepared = time.perf_counter()
    if variant in VARIANTS:
        packet = e03_subcluster.make_packet(ctx, variant)
    elif variant == 'original_candidate':
        packet = common.packet(ctx, **representations.compress_features(3, ctx['V'], ctx['DS'], 256, variant='candidate'))
    elif variant == 'spatial':
        packet = common.packet(ctx, **representations.compress_features(2, ctx['V'], ctx['DS'], 256, variant='spatial'))
    else:
        raise ValueError(variant)
    common.sync(); selected = time.perf_counter()
    result = common.generate_packet(engine, ctx, packet, cap, fixed)
    ready = result.pop('generation_ready_perf_counter')
    result['stages_ms'] = {**(ctx['stages_ms'] if fresh else {}), 'selector':(selected-prepared)*1000,
                          **result['stages_ms']}
    result.update(elapsed_ms=(ready-start)*1000, fresh_request=fresh,
        quality_context_cache_used=not fresh, training_samples=0, training_updates=0,
        public_prompt_sha256=digest(common.message_for(public)[-1]['value']),
        cost_scope='fresh preprocess+vision+query embedding+selector+prefill+decode' if fresh else 'quality-only shared prepared V/DS; not fresh latency',
        variant=variant, selector_audit_copy_included=True)
    return result


def call(engine, item, variant, phase, cap, block, fixed, out, store, context=None):
    arm = name(variant)
    if store.has(phase, item['item_id'], arm, cap, block): return
    while True:
        exclusive(out); before = other_compute_pids(); started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        try:
            result = infer(engine, common.public_item(item), variant, cap, fixed, context)
            torch.cuda.synchronize(); after = other_compute_pids()
            score, details = (None, {}) if fixed else data.score(item, result['text'])
            payload = dict(**result, status='complete', score=score, score_details=details,
                dataset=item['dataset'], item_id=item['item_id'], parent_id=item['parent_id'],
                image_sha256=item['image_sha256'], newly_executed_model_calls=1,
                other_compute_before=before, other_compute_after=after, contaminated=bool(before or after),
                completed_utc=now(), wall_seconds_including_audit=time.perf_counter()-started,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
            if payload['contaminated']:
                folder=out/'contaminated_attempts'; folder.mkdir(exist_ok=True)
                atomic_json(folder/f'{time.time_ns()}.json', dict(phase=phase, arm=arm, cap=cap, block=block, **payload))
                continue
            if phase == 'screen':
                ref = store.db.execute("SELECT payload FROM calls WHERE phase='reference' AND item=? AND arm='i03_candidate' AND cap=128 AND block=0",
                                       (item['item_id'],)).fetchone()
                if ref is None or json.loads(ref[0])['keep_idx'] != payload['keep_idx']:
                    raise ValueError('New payload receiving positions differ from exact original candidate')
                payload['same_frozen_receiving_positions_gate'] = True
            store.put(phase, item['item_id'], arm, payload, cap, block)
            atomic_json(out/'status.json', dict(state='running', phase=phase, utc=now(), pid=os.getpid(),
                phase_rows=store.db.execute('SELECT COUNT(*) FROM calls WHERE phase=?',(phase,)).fetchone()[0],
                item=item['item_id'], arm=arm))
            print(json.dumps(dict(phase=phase,item=item['item_id'],arm=arm,score=score,elapsed_ms=payload['elapsed_ms'])),flush=True)
            return
        except Exception:
            folder=out/'failures'; folder.mkdir(exist_ok=True)
            atomic_json(folder/f'{time.time_ns()}.json', dict(phase=phase,item=item['item_id'],arm=arm,
                cap=cap,block=block,traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-started))
            raise


def expected(config, phase):
    if phase == 'pilot':
        return [(i,v,16,0,False) for i in config['pilot'] for v in (*VARIANTS,'original_candidate','frozen_execution')]
    if phase == 'screen':
        return [(i,v,128,0,False) for i in config['screen'] for v in VARIANTS]
    if phase == 'timing':
        return [(i,v,cap,b,cap==16) for b in range(3) for i in config['timing'] for cap in (16,128) for v in TIMING_ARMS]
    raise ValueError(phase)


def coverage(store, config, phase):
    wanted={(phase,i['item_id'],name(v),cap,b) for i,v,cap,b,f in expected(config,phase)}
    actual={tuple(r) for r in store.db.execute('SELECT phase,item,arm,cap,block FROM calls WHERE phase=?',(phase,))}
    return dict(expected=len(wanted),actual=len(actual),complete=wanted==actual,
                missing=[list(x) for x in sorted(wanted-actual)],unexpected=[list(x) for x in sorted(actual-wanted)])


def pilot_gate(store, config):
    rows={(r['item'],r['arm']):r for r in store.rows('pilot')}
    checks=[]
    for item in config['pilot']:
        original=rows[item['item_id'],name('frozen_execution')]
        wrapper=rows[item['item_id'],name('original_candidate')]
        checks.append(dict(item=item['item_id'],wrapper_token_identity=original['token_ids']==wrapper['token_ids'],
            wrapper_keep_identity=original['keep_idx']==wrapper['keep_idx'],
            both_new_keep_identity=all(rows[item['item_id'],name(v)]['keep_idx']==original['keep_idx'] for v in VARIANTS)))
    return dict(passed=all(all(r[k] for k in ('wrapper_token_identity','wrapper_keep_identity','both_new_keep_identity')) for r in checks),
                per_item=checks,scope='Six dev inputs, natural cap16: native wrapper and receiving positions, not method success')


def cpu_gate(out):
    target=out/'cpu_gate.json'
    if target.exists():
        if not json.loads(target.read_text())['passed']: raise RuntimeError('Saved CPU gate failed; use a new corrected version')
        return
    import io
    import unittest
    from . import test_e03_subcluster, test_report_e03_cpu
    before=torch.get_num_threads(); buffer=io.StringIO(); started=time.perf_counter()
    try:
        torch.set_num_threads(1)
        suite=unittest.defaultTestLoader.loadTestsFromModule(test_e03_subcluster)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(test_report_e03_cpu))
        result=unittest.TextTestRunner(stream=buffer,verbosity=2).run(suite)
    finally:
        torch.set_num_threads(before)
    atomic_json(target,dict(passed=result.wasSuccessful(),tests=result.testsRun,log=buffer.getvalue(),
        wall_seconds=time.perf_counter()-started,scope='Small CPU synthetic gates only; no quality evidence'))
    if not result.wasSuccessful(): raise RuntimeError('E03 CPU gates failed before loading the model')


def complete_phase(store,config,phase,out,result,*,without_model_load):
    if not result['complete']: raise RuntimeError('Cannot finalize an incomplete phase')
    if phase=='pilot':
        gate=pilot_gate(store,config); atomic_json(out/'pilot_gate.json',gate)
        if not gate['passed']: raise RuntimeError('Stored native pilot gate failed')
    atomic_json(out/f'coverage_{phase}.json',result)
    atomic_json(out/'status.json',dict(state='phase_complete_requires_review',phase=phase,
        utc=now(),coverage=result,completion_artifacts_rebuilt_without_model_load=without_model_load))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--original-run',required=True)
    parser.add_argument('--output',required=True); parser.add_argument('--phase',choices=('pilot','screen','timing'),required=True)
    args=parser.parse_args(); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    original=Path(args.original_run); config=freeze(out,original); store=Store(out/'results.sqlite')
    cpu_gate(out)
    import_references(store,out,original,config)
    if args.phase!='pilot' and not json.loads((out/'pilot_gate.json').read_text())['passed']:
        raise RuntimeError('Native pilot gate must pass first')
    existing=coverage(store,config,args.phase)
    if existing['complete']:
        try:
            # A crash after the last durable row can precede writing the gate.
            # Rebuild completion artifacts from stored rows without inference.
            complete_phase(store,config,args.phase,out,existing,without_model_load=True)
        finally:
            store.close()
        return
    exclusive(out); start=time.perf_counter(); activity=out/f'activity_{args.phase}_{time.time_ns()}.json'
    atomic_json(activity,dict(state='loading',phase=args.phase,pid=os.getpid(),started_utc=now()))
    finished=False; prepared_resources=[]
    try:
        engine=native.load_engine(); loaded=time.perf_counter()
        if args.phase=='timing':
            block=store.db.execute("SELECT COALESCE(MAX(block),-1)+1 FROM calls WHERE phase='warmup'").fetchone()[0]
            for v in TIMING_ARMS:
                call(engine,config['timing'][0],v,'warmup',16,block,True,out,store)
            calls=expected(config,'timing'); random.Random(20261116).shuffle(calls)
            for item,v,cap,b,fixed in calls: call(engine,item,v,'timing',cap,b,fixed,out,store)
        else:
            roster=config['pilot' if args.phase=='pilot' else 'screen']
            variants=(*VARIANTS,'original_candidate','frozen_execution') if args.phase=='pilot' else VARIANTS
            cap=16 if args.phase=='pilot' else 128
            for item in roster:
                pending=[v for v in variants if not store.has(args.phase,item['item_id'],name(v),cap,0)]
                if not pending: continue
                exclusive(out); begin=time.perf_counter(); public=common.public_item(item)
                ctx=common.prepare(engine,public); common.sync()
                resource=dict(item=item['item_id'],phase=args.phase,pending_variants=pending,
                    preparation_wall_seconds=time.perf_counter()-begin,stages_ms=ctx['stages_ms'],
                    utc=now(),scope='Executed once for pending quality arms; no fresh latency claim')
                with (out/'shared_preparations.jsonl').open('a') as f: f.write(json.dumps(resource)+'\n')
                prepared_resources.append(resource)
                for v in pending: call(engine,item,v,args.phase,cap,0,False,out,store,ctx)
                del ctx
        result=coverage(store,config,args.phase)
        if not result['complete']: raise RuntimeError('Expected QA/timing keys incomplete')
        complete_phase(store,config,args.phase,out,result,without_model_load=False)
        finished=True
    except Exception:
        atomic_json(out/'status.json',dict(state='failed_requires_review',phase=args.phase,utc=now(),traceback=traceback.format_exc()))
        raise
    finally:
        atomic_json(activity,dict(state='complete' if finished else 'failed_incomplete',phase=args.phase,pid=os.getpid(),ended_utc=now(),
            model_load_seconds=None if 'loaded' not in locals() else loaded-start,
            process_wall_seconds=time.perf_counter()-start,shared_preparations=len(prepared_resources),
            scope='Includes loading/waits/preparations/audit; not pure GPU kernel time'))
        store.close()


if __name__=='__main__': main()
