"""Gated two-worker quality inference for pure, read-only representation arms.

This is deliberately not a latency measurement path. Both requests share V/DS,
the model and device. Existing common.py synchronizations are left intact and
may serialize some work; the GPU gate measures whether concurrency helps.
There are no model hooks, mutable selector setup, ledger writes or GPU retries.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import threading
import time
import traceback
import uuid

import torch

from scripts.paired_pruning.artifacts import atomic_json, sha256
from . import common, execution, representations


REPRESENTATION_IDS = frozenset((2, 3, 6, 7, 9))
NATIVE_BASELINES = frozenset(('uniform', 'random', 'bag11', 'bag23', 'bag37'))
MAIN_DOMAINS = ('DocVQA_TRAIN', 'TextVQA_TRAIN', 'InfoVQA_TRAIN')
_SETUP_LOCK = threading.Lock()
SCOPE = ('quality-only shared V/DS and GPU; wall time and peak memory belong to '
         'the entire overlapping pair, must not be summed across rows or used as formal latency')


def is_supported(arm, engine=None):
    """No lazy model loading, hooks, encoders, KV interventions or cache mutation."""
    if arm.get('visual_cache') or arm.get('workload_only'):
        return False
    if arm.get('kind') == 'representation':
        return arm.get('idea') in REPRESENTATION_IDS
    if arm.get('kind') != 'native' or arm.get('side') != 1024:
        return False
    name = arm.get('baseline')
    if name not in NATIVE_BASELINES:
        return False
    if name.startswith('bag') and engine is not None:
        models = getattr(engine, '_research20_students', {})
        if name not in models or getattr(models[name], 'training', False):
            return False
    return True


def _sources():
    paths = (Path(__file__), Path(common.__file__), Path(execution.__file__),
             Path(representations.__file__))
    return {str(p.resolve()): sha256(p) for p in paths}


class _Workers:
    def __init__(self, device):
        self.device = torch.device(device)
        with torch.cuda.device(self.device):
            self.streams = [torch.cuda.Stream(device=self.device) for _ in range(2)]
        # One executor per slot guarantees each OS worker always uses one stream.
        self.executors = [ThreadPoolExecutor(max_workers=1,
            thread_name_prefix=f'research20-quality-{i}') for i in range(2)]
        self.lock = threading.Lock()

    def close(self):
        for pool in self.executors:
            pool.shutdown(wait=True, cancel_futures=False)


def _workers(engine, device):
    with _SETUP_LOCK:
        state = getattr(engine, '_research20_quality_workers', None)
        if state is None:
            state = _Workers(device)
            engine._research20_quality_workers = state
        if state.device != torch.device(device):
            raise ValueError('Existing quality workers belong to another device')
        return state


def close_workers(engine):
    """Call after all pair calls; never shut down a worker during another pair."""
    with _SETUP_LOCK:
        state = getattr(engine, '_research20_quality_workers', None)
        if state is None:
            return
        if not state.lock.acquire(blocking=False):
            raise RuntimeError('Cannot close quality workers during a running pair')
        try:
            state.close()
            del engine._research20_quality_workers
        finally:
            state.lock.release()


def _failure(arm, slot, started, error=None):
    return dict(slot=slot, arm=arm['name'], arm_config=arm, status='failed',
        error=dict(exception_type=type(error).__name__ if error else 'UnknownError',
                   message=str(error) if error else 'Unknown worker failure',
                   traceback=traceback.format_exc()),
        worker_wall_ms=(time.perf_counter()-started)*1000)


def _gather(futures, arms):
    """Consume both futures, including when either one raises unexpectedly."""
    outcomes=[]
    for slot, (future, arm) in enumerate(zip(futures, arms)):
        started=time.perf_counter()
        try:
            outcomes.append(future.result())
        except Exception as error:
            outcomes.append(_failure(arm, slot, started, error))
    return outcomes


def _validate(engine, ctx, public, arms, cap):
    if len(arms) != 2 or len({a.get('name') for a in arms}) != 2:
        raise ValueError('Exactly two differently named arms are required')
    if not isinstance(cap, int) or cap <= 0:
        raise ValueError('Positive integer generation cap required')
    if set(public) != common.PUBLIC:
        raise ValueError('Only public inference fields may enter concurrent execution')
    if ctx['V'].device.type != 'cuda':
        raise ValueError('The concurrent quality helper requires a CUDA context')
    if any(not is_supported(a, engine) for a in arms):
        raise ValueError('Unsupported arm or student not preloaded/eval; use serial execution')
    if getattr(engine.text, 'training', False):
        raise ValueError('Concurrent inference requires the text model in eval mode')
    if ctx.get('source_image_sha256') != public['image_sha256']:
        raise ValueError('Shared visual context is not for this public image')
    if ctx.get('public') is not None and ctx['public'] != public:
        raise ValueError('Shared context question or input identity differs')
    if any(a.get('k',256) > len(ctx['V']) for a in arms):
        raise ValueError('Arm budget exceeds available visual tokens')


def _execute_pair(engine, ctx, public, arms, cap, transport_dir=None, *, fixed=False):
    """Private ungated path, used only by the identity gate itself."""
    _validate(engine, ctx, public, arms, cap)
    state=_workers(engine,ctx['V'].device)
    if not state.lock.acquire(blocking=False):
        raise RuntimeError('Another quality pair already owns this engine')
    pair_id=uuid.uuid4().hex
    try:
        common.sync(state.device)
        memory_before=dict(allocated=torch.cuda.memory_allocated(state.device),
                           reserved=torch.cuda.memory_reserved(state.device))
        torch.cuda.reset_peak_memory_stats(state.device)
        started=time.perf_counter()

        def request(slot):
            worker_started=time.perf_counter();arm=dict(arms[slot])
            try:
                # inference_mode is thread-local; execution.run also declares it.
                with torch.cuda.device(state.device), torch.cuda.stream(state.streams[slot]), torch.inference_mode():
                    result=execution.run(engine,public,arm,cap,fixed,
                        context=ctx,transport_dir=transport_dir)
                    state.streams[slot].synchronize()
                result.update(execution_concurrency=2,parallel_pair_id=pair_id,
                    quality_context_cache_used=True,fresh_request=False,
                    elapsed_scope=SCOPE,cost_scope=SCOPE,formal_latency_valid=False,
                    newly_executed_model_calls=1)
                return dict(slot=slot,arm=arm['name'],arm_config=arm,status='complete',
                    result=result,worker_wall_ms=(time.perf_counter()-worker_started)*1000,
                    thread_id=threading.get_ident(),cuda_stream=int(state.streams[slot].cuda_stream))
            except Exception as error:
                # Do not empty the global allocator while the other arm runs.
                failed=_failure(arm,slot,worker_started,error)
                try:
                    state.streams[slot].synchronize()
                except Exception as sync_error:
                    failed['error']['stream_sync_error']=repr(sync_error)
                return failed

        futures=[]
        for i in range(2):
            try:
                future=state.executors[i].submit(request,i)
            except Exception as error:
                future=Future();future.set_exception(error)
            futures.append(future)
        outcomes=_gather(futures,arms)
        device_sync_error=None
        try:
            common.sync(state.device)
        except Exception as error:
            device_sync_error=repr(error)
        finished=time.perf_counter()
        # Peak counters were reset once for this pair, never by a worker.
        memory={}
        for key,fn in (('peak_allocated_bytes',torch.cuda.max_memory_allocated),
                       ('peak_reserved_bytes',torch.cuda.max_memory_reserved),
                       ('allocated_after_bytes',torch.cuda.memory_allocated),
                       ('reserved_after_bytes',torch.cuda.memory_reserved)):
            try:memory[key]=int(fn(state.device))
            except Exception:memory[key]=None
        wall_ms=(finished-started)*1000
        for outcome in outcomes:
            if outcome['status']=='complete':
                outcome['result'].update(parallel_pair_wall_ms=wall_ms,
                    parallel_pair_peak_allocated_bytes=memory['peak_allocated_bytes'],
                    parallel_pair_memory_scope='model plus both concurrent requests; not attributable to either row')
        return dict(pair_id=pair_id,outcomes=outcomes,shared_wall_ms=wall_ms,
            memory_before_bytes=memory_before,**memory,device_sync_error=device_sync_error,
            quality_only=True,formal_latency_valid=False,scope=SCOPE,
            completed=sum(o['status']=='complete' for o in outcomes),
            failed=sum(o['status']!='complete' for o in outcomes),
            completed_requests_per_second=sum(o['status']=='complete' for o in outcomes)/(wall_ms/1000),
            fixed_generation_length=fixed,cap=cap)
    finally:
        state.lock.release()


def execute_pair(engine, ctx, public, arms, cap, transport_dir=None):
    """Return two ordered result/error outcomes; the caller commits them serially.

    This never loads students. Call execution.models(engine) before the gate or
    any bag arm. GPU gate failure or a changed source file disables this path.
    """
    gate=getattr(engine,'_research20_parallel_quality_gate',None)
    if not gate or not gate.get('all_identity_pass') or not gate.get('complete'):
        raise RuntimeError('Concurrent quality inference is disabled until the complete GPU identity gate passes')
    if gate['source_sha256'] != _sources():
        raise RuntimeError('Concurrent inference source changed after its identity gate; rerun the gate')
    result=_execute_pair(engine,ctx,public,arms,cap,transport_dir,fixed=False)
    result['gate_artifact_sha256']=gate['artifact_sha256']
    return result


def enable_from_gate(engine, path):
    """Authorize a newly loaded engine from a compatible completed GPU gate."""
    engine._research20_parallel_quality_gate=dict(complete=False,all_identity_pass=False)
    path=Path(path);gate=json.loads(path.read_text())
    checks=gate.get('identities',[]);expected=gate.get('expected_request_identities',0)
    if not (gate.get('complete') and gate.get('all_identity_pass') and expected>0
            and gate.get('observed_request_identities')==expected and len(checks)==expected
            and all(c.get('passed') for c in checks)
            and {c.get('dataset') for c in checks}==set(MAIN_DOMAINS)):
        raise ValueError('Cannot enable concurrency from an incomplete or failed three-domain identity gate')
    if gate.get('source_sha256')!=_sources():
        raise ValueError('Concurrent helper/inference sources differ from the completed gate')
    device=next(engine.text.parameters()).device
    if device.type!='cuda':raise ValueError('Concurrent quality requires a CUDA engine')
    if (gate.get('gpu')!=torch.cuda.get_device_name(device)
            or gate.get('gpu_capability')!=list(torch.cuda.get_device_capability(device))
            or gate.get('torch_version')!=str(torch.__version__)
            or gate.get('cuda_version')!=torch.version.cuda):
        raise ValueError('GPU capability or torch/CUDA version differs from concurrency gate')
    model_name=getattr(getattr(engine.model,'config',None),'_name_or_path',None)
    if gate.get('model_name_or_path')!=model_name:
        raise ValueError('Loaded model identity differs from concurrency gate')
    engine._research20_parallel_quality_gate=dict(complete=True,all_identity_pass=True,
        source_sha256=gate['source_sha256'],artifact_path=str(path.resolve()),artifact_sha256=sha256(path))
    return dict(enabled=True,preferred=gate.get('preferred','serial'),
                artifact_sha256=sha256(path),source_sha256=gate['source_sha256'])


def _identity(serial, concurrent):
    if serial.get('status')!='complete' or concurrent.get('status')!='complete':
        return dict(passed=False,reason='serial_or_concurrent_request_failed')
    a,b=serial['result'],concurrent['result']
    keys=('token_ids','keep_idx','positions_sha256','actual_visual_count','ds_lengths')
    matches={key:a.get(key)==b.get(key) for key in keys}
    return dict(passed=all(matches.values()),matches=matches,
                serial_token_ids=a.get('token_ids'),concurrent_token_ids=b.get('token_ids'))


def gpu_gate(engine, manifest, output_path, cap=16, transport_dir=None,
             pairs=None, fixed=True):
    """Run three-domain serial-vs-pair gates; no Store or scientific score access.

    Default: each domain's first dev image, two distinct two-arm comparisons.
    All 12 request identities must pass before public execute_pair is enabled.
    Fixed 16-token generation exercises decoding beyond short VQA answers. The
    report separates eligibility from the measured preferred execution mode.
    output_path must be new; failures and partial progress remain reviewable.
    """
    from .catalog import ARMS

    output_path=Path(output_path)
    if output_path.exists():
        raise ValueError('Gate artifact already exists; use a new attempt path')
    output_path.parent.mkdir(parents=True,exist_ok=True)
    engine._research20_parallel_quality_gate=dict(complete=False,all_identity_pass=False)
    pairs=pairs or [('i02_candidate','i02_shared'),('i02_candidate','i07_candidate')]
    if not pairs or any(len(pair)!=2 for pair in pairs):
        raise ValueError('Gate requires two-arm comparisons')
    for pair in pairs:
        for name in pair:
            if name not in ARMS or not is_supported(ARMS[name],engine):
                raise ValueError(f'Unsupported or uninitialized gate arm: {name}')
    sources=_sources();cases=[];identities=[];started=time.perf_counter()
    expected_cases=len(MAIN_DOMAINS)*len(pairs)
    progress=output_path.with_suffix(output_path.suffix+'.progress.json')
    for domain in MAIN_DOMAINS:
        item=manifest['datasets'][domain]['dev'][0]
        public=common.public_item(item)
        try:
            ctx=common.prepare(engine,public)
        except Exception:
            cases.append(dict(dataset=domain,item_id=item['item_id'],status='prepare_failed',
                              error=traceback.format_exc()))
            atomic_json(progress,dict(complete=False,cases=cases,identities=identities,source_sha256=sources))
            continue
        for names in pairs:
            arms=[ARMS[n] for n in names];serial=[]
            common.sync(ctx['V'].device);serial_start=time.perf_counter()
            for slot,arm in enumerate(arms):
                request_start=time.perf_counter()
                try:
                    value=execution.run(engine,public,arm,cap,fixed,context=ctx,transport_dir=transport_dir)
                    serial.append(dict(slot=slot,arm=arm['name'],status='complete',result=value))
                except Exception as error:
                    serial.append(_failure(arm,slot,request_start,error))
            common.sync(ctx['V'].device);serial_wall=(time.perf_counter()-serial_start)*1000
            try:
                parallel=_execute_pair(engine,ctx,public,arms,cap,transport_dir,fixed=fixed)
            except Exception:
                parallel=dict(outcomes=[],shared_wall_ms=None,error=traceback.format_exc())
            matches=[]
            for slot,arm in enumerate(arms):
                outcome=parallel['outcomes'][slot] if slot<len(parallel['outcomes']) else dict(status='failed')
                check=dict(dataset=domain,item_id=item['item_id'],pair=list(names),arm=arm['name'],
                           **_identity(serial[slot],outcome))
                if parallel.get('device_sync_error'):
                    check.update(passed=False,device_sync_error=parallel['device_sync_error'])
                identities.append(check);matches.append(check)
            cases.append(dict(dataset=domain,item_id=item['item_id'],arms=list(names),serial=serial,
                serial_pair_wall_ms=serial_wall,concurrent=parallel,
                passed=all(c['passed'] for c in matches),shared_preparation_ms=ctx.get('stages_ms')))
            atomic_json(progress,dict(complete=False,cases=cases,identities=identities,source_sha256=sources))
            print(json.dumps(dict(stage='parallel_quality_gate',dataset=domain,arms=list(names),
                passed=all(c['passed'] for c in matches),serial_pair_wall_ms=serial_wall,
                parallel_pair_wall_ms=parallel.get('shared_wall_ms'))),flush=True)
        del ctx
    all_pass=(len(identities)==expected_cases*2 and all(c['passed'] for c in identities)
              and sources==_sources())
    good=[c for c in cases if c.get('passed')]
    serial_median=statistics.median(c['serial_pair_wall_ms'] for c in good) if good else None
    parallel_median=statistics.median(c['concurrent']['shared_wall_ms'] for c in good) if good else None
    result=dict(schema=1,complete=True,all_identity_pass=all_pass,
        expected_request_identities=expected_cases*2,observed_request_identities=len(identities),
        cases=cases,identities=identities,source_sha256=sources,
        model_name_or_path=getattr(getattr(engine.model,'config',None),'_name_or_path',None),
        gpu=torch.cuda.get_device_name(next(engine.text.parameters()).device),
        gpu_capability=list(torch.cuda.get_device_capability(next(engine.text.parameters()).device)),
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        cap=cap,fixed_generation_length=fixed,scope=SCOPE,
        elapsed_seconds=time.perf_counter()-started,
        serial_pair_median_ms=serial_median,parallel_pair_median_ms=parallel_median,
        preferred='parallel2' if all_pass and parallel_median<serial_median else 'serial',
        allowed_representation_ids=sorted(REPRESENTATION_IDS),allowed_native_baselines=sorted(NATIVE_BASELINES),
        native_bag_prerequisite='all used students preloaded and eval before concurrency; never lazy-load in a worker',
        scientific_validation=False,formal_latency_valid=False,
        source_changed_during_gate=sources!=_sources())
    atomic_json(output_path,result,frozen=True)
    engine._research20_parallel_quality_gate=dict(complete=True,all_identity_pass=all_pass,
        source_sha256=sources,artifact_path=str(output_path.resolve()),artifact_sha256=sha256(output_path))
    return result
