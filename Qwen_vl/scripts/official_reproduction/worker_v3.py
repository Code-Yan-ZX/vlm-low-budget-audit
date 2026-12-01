"""One durable, bounded GPU worker for a fixed reproduction checkpoint group."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

QWEN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(QWEN))


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


class Events:
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.n = 0

    def emit(self, phase, **values):
        row = dict(phase=phase, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **values)
        with (self.path / 'events.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            os.fsync(f.fileno())
        self.n += 1
        atomic(self.path / 'status.json', dict(event_count=self.n, **row))


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def gpu_snapshot():
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_gpu_memory',
                          '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
    rows = [line for line in out.stdout.splitlines() if line.strip()]
    others = [line for line in rows if int(line.split(',')[0]) != os.getpid()]
    return dict(compute=rows, other_compute=others)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--attempt-dir', type=Path, required=True)
    p.add_argument('--group', choices=['qzoom_base', 'qzoom_trained', 'hilo_stock', 'hilo_pruned'], required=True)
    p.add_argument('--protocol-path', type=Path)
    p.add_argument('--resume-events', type=Path, action='append', default=[])
    p.add_argument('--budget-seconds', type=float, required=True)
    p.add_argument('--gate-only', action='store_true')
    args = p.parse_args()
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    from scripts.official_reproduction.data.helpers import prompt_text, generation_kwargs

    record = Events(args.attempt_dir)
    before = gpu_snapshot()
    if before['other_compute']:
        record.emit('stopped_before_load', reason='Other GPU compute present', hardware=before)
        return 3
    manifest = json.loads((args.run_dir / 'data/manifest.json').read_text(encoding='utf-8'))
    items = manifest['items'] if isinstance(manifest, dict) else manifest
    if len(items) != 288:
        raise ValueError('Expected fixed 288-question manifest')
    if any(any(k in item for k in ('answer', 'answers', 'gold', 'stratum')) for item in items):
        raise ValueError('GPU manifest contains private selection/scoring information')
    protocol_path = args.protocol_path or args.run_dir / 'protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    group = protocol['groups'][args.group]
    for source in protocol['source_freeze']:
        if digest(source['path']) != source['sha256']:
            raise ValueError('Frozen source changed: ' + source['path'])
    for model in protocol['models']:
        for source in model['files']:
            st = Path(source['path']).stat()
            if st.st_size != source['size'] or st.st_mtime_ns != source['mtime_ns']:
                raise ValueError('Frozen model file changed: ' + source['path'])
    prior = []
    for path in args.resume_events:
        prior.extend(json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip())
    completed = {}
    for row in prior:
        if row['phase'] in ('qa', 'timing', 'warmup'):
            key = (row['phase'], row['id'], row['arm'], row.get('repeat'), row['cap'])
            if key in completed:
                raise ValueError('Duplicate existing durable request: ' + str(key))
            completed[key] = row
    gate_reused = any(row['phase'] == 'gate_complete' and row.get('group') == args.group for row in prior)
    record.emit('start', group=args.group, pid=os.getpid(), protocol_sha256=digest(protocol_path), hardware=before,
                resume_events=[dict(path=str(path), sha256=digest(path)) for path in args.resume_events],
                prior_durable_decision_requests=len(completed))
    adapter = importlib.import_module(group['adapter_module'])
    load_start = time.perf_counter()
    load_kwargs = dict(group['engine_kwargs'])
    if args.group.startswith('qzoom'):
        load_kwargs['loading_info_path'] = str(args.attempt_dir / 'loading_info.json')
    try:
        engine = adapter.Engine(**load_kwargs)
    except BaseException as exc:
        record.emit('load_failed', error=str(exc), traceback=traceback.format_exc(), load_seconds=time.perf_counter()-load_start)
        raise
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    deadline = loaded + args.budget_seconds
    record.emit('loaded', load_seconds=loaded-load_start, metadata=engine.metadata(), budget_seconds=args.budget_seconds)
    stop_file = args.run_dir / 'STOP_REQUESTED'

    def check():
        if stop_file.exists():
            raise InterruptedError('Owner STOP_REQUESTED')
        if time.perf_counter() >= deadline:
            raise TimeoutError('Cumulative method post-load budget exhausted')

    class BudgetStop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            check()
            return False

    criteria = StoppingCriteriaList([BudgetStop()])
    finished = False
    try:
        def request(item, arm, phase, cap=None, repeat=None, force=False):
            check()
            actual_cap = cap if cap is not None else generation_kwargs(item['dataset'], group['prompt_profile'])['max_new_tokens']
            key = (phase, item['id'], arm['name'], repeat, actual_cap)
            if key in completed:
                return completed[key]['result']
            if digest(item['image_path']) != item['image_sha256']:
                raise ValueError('Input source changed')
            kwargs = dict(arm['answer_kwargs'])
            kwargs['max_new_tokens'] = actual_cap
            kwargs['force_length'] = force
            kwargs['stopping_criteria'] = criteria
            first = []
            cache_trace = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()

            def first_logits_hook(module, inputs, output):
                if not first:
                    torch.cuda.synchronize()
                    first.append(time.perf_counter() - started)

            handle = engine.model.lm_head.register_forward_hook(first_logits_hook)
            cache_handle = None
            if phase == 'gate_roi_positive_control':
                def observe_cache(module, inputs, output):
                    cache = output.past_key_values
                    cache_trace.append([int(cache.get_seq_length(i)) for i in range(len(engine.model.model.language_model.layers))])
                cache_handle = engine.model.model.language_model.register_forward_hook(observe_cache)
            try:
                result = engine.answer(item['image_path'], prompt_text(item['dataset'], item['question'], group['prompt_profile']), **kwargs)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
            finally:
                handle.remove()
                if cache_handle is not None:
                    cache_handle.remove()
            if cache_trace:
                result['integration_cache_length_trace'] = cache_trace
            # Raw predictions are durable before any scoring or success assertions.
            record.emit(phase, id=item['id'], dataset=item['dataset'], parent=item['parent'], arm=arm['name'], repeat=repeat,
                        cap=kwargs['max_new_tokens'], force_length=force, result=result,
                        elapsed_seconds=elapsed, first_logits_seconds=first[0] if first else None,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        post_load_seconds=time.perf_counter()-loaded)
            if not first or not result['output_token_ids']:
                raise ValueError('No model logits or generated tokens')
            if force and len(result['output_token_ids']) != kwargs['max_new_tokens']:
                raise ValueError('Fixed length mismatch')
            return result

        # Fixed input hashes select the gate and timing examples without answers.
        gate_items = sorted(items, key=lambda x: hashlib.sha256(x['id'].encode()).hexdigest())[:2]
        gate_results = []
        reuse_trained_defaults = False
        if args.group == 'qzoom_trained' and not gate_reused:
            old_outputs = [r for r in prior if r['phase'] == 'gate_output']
            old_repeats = [r for r in prior if r['phase'] == 'gate_repeat']
            expected = {(item['id'], arm['name']) for item in gate_items for arm in group['arms']}
            if len(old_outputs) == len(expected) and {(r['id'], r['arm']) for r in old_outputs} == expected:
                reuse_trained_defaults = True
                for arm in group['arms']:
                    repeated = [r for r in old_repeats if r['arm'] == arm['name'] and r['id'] == gate_items[0]['id']]
                    if len(repeated) != 2 or repeated[0]['result']['output_token_ids'] != repeated[1]['result']['output_token_ids']:
                        reuse_trained_defaults = False
                if reuse_trained_defaults:
                    gate_results = [r['result'] for r in old_outputs + old_repeats]
                    record.emit('default_gate_reused', group=args.group, reason='Default gates passed; prior stop only lacked positive ROI branch coverage')
        if gate_reused:
            record.emit('gate_reused', group=args.group, reason='Only UTF-8 I/O and durable resume changed; model/data/adapter unchanged')
        elif not reuse_trained_defaults:
            for arm in group['arms']:
                for item in gate_items:
                    gate_results.append(request(item, arm, 'gate_output', cap=8))
            # Repeated deterministic generate checks input/state resets in the adapter.
            for arm in group['arms']:
                a = request(gate_items[0], arm, 'gate_repeat', cap=8)
                b = request(gate_items[0], arm, 'gate_repeat', cap=8)
                gate_results.extend((a, b))
                if a['output_token_ids'] != b['output_token_ids']:
                    raise ValueError('Repeated fresh generation differs')
        if not gate_reused:
            forced_branch_pass = False
            if args.group == 'qzoom_trained' and not any(r.get('roi_inserted') for r in gate_results):
                # Fixed-input integration positive control; never a QA/timing arm.
                old_thresholds = (engine.high_res_thresh, engine.roi_conf_thresh)
                forced = dict(group['arms'][0], name='qzoom_roi_forced_gate_only')
                positives = []
                try:
                    engine.high_res_thresh, engine.roi_conf_thresh = 0.0, 0.0
                    for repeat in range(2):
                        positives.append(request(gate_items[0], forced, 'gate_roi_positive_control', cap=8, repeat=repeat, force=True))
                finally:
                    engine.high_res_thresh, engine.roi_conf_thresh = old_thresholds
                for result in positives:
                    trace = result.get('integration_cache_length_trace', [])
                    if not result.get('bbox_image_grid_thw') or not result.get('roi_inserted') or len(trace) < 2:
                        raise ValueError('Fixed positive control did not exercise ROI insertion and cache decode')
                    if any(any(length <= 0 for length in step) for step in trace):
                        raise ValueError('Positive control had empty cache layers')
                restored = request(gate_items[0], group['arms'][0], 'gate_default_restoration', cap=8)
                if gate_results[0]['output_token_ids'] != restored['output_token_ids']:
                    raise ValueError('Default output changed after restoring official routing thresholds')
                forced_branch_pass = True
            record.emit('gate_complete', group=args.group, roi_branch_exercised=any(r.get('roi_inserted') for r in gate_results), post_load_seconds=time.perf_counter()-loaded)
            record.emit('branch_qualification', group=args.group, forced_positive_control=forced_branch_pass,
                        official_thresholds_restored=True, method_QA_conditions_changed=False)
        if args.gate_only:
            finished = True
            return 0
        if gate_reused:
            for arm in group['arms']:
                request(gate_items[0], arm, 'recovery_warmup', cap=16, force=True)
        # Each condition receives two warmups, separate from QA/timing counts.
        for arm in group['arms']:
            for repeat in range(2):
                request(gate_items[0], arm, 'warmup', cap=16, repeat=repeat, force=True)
        timing_items = []
        for dataset in sorted({x['dataset'] for x in items}):
            timing_items += sorted([x for x in items if x['dataset'] == dataset],
                                   key=lambda x: hashlib.sha256(('timing/'+x['id']).encode()).hexdigest())[:4]
        for repeat in range(3):
            for item in timing_items:
                # Rotate arm order by block to avoid a fixed first-condition effect.
                arms = group['arms'][repeat:] + group['arms'][:repeat]
                for arm in arms:
                    for cap in (1, 16):
                        hardware = gpu_snapshot()
                        if hardware['other_compute']:
                            record.emit('competition', hardware=hardware)
                            raise InterruptedError('Other GPU compute appeared before timing')
                        request(item, arm, 'timing', cap=cap, repeat=repeat, force=True)
        for number, item in enumerate(items):
            if number % 12 == 0:
                hardware = gpu_snapshot()
                if hardware['other_compute']:
                    record.emit('competition', hardware=hardware)
                    raise InterruptedError('Other GPU compute appeared during QA')
            for arm in group['arms']:
                request(item, arm, 'qa')
        finished = True
        return 0
    except BaseException as exc:
        record.emit('failed', type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc(),
                    post_load_seconds=time.perf_counter()-loaded)
        raise
    finally:
        for source in protocol['source_freeze']:
            if digest(source['path']) != source['sha256']:
                record.emit('source_changed', path=source['path'])
                finished = False
        record.emit('complete' if finished else 'stopped', group=args.group, post_load_seconds=time.perf_counter()-loaded)
        del engine
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    raise SystemExit(main())
