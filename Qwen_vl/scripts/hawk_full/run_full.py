"""Single-owner, resumable full benchmark study; no answers enter inference."""
from __future__ import annotations

import argparse
from collections import deque
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback

from resources import GPU, save_json, wait_clear
from storage import Journal

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'Qwen_vl/outputs/hawk_full/run_20261118'
MODEL = Path('/home/dell/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5')
ARMS = ('full', 'hawk20', 'hawk_entropy20', 'hawk_facility20',
        'hawk_entropy_facility20', 'eadp20', 'rres20')
MAX_ATTEMPTS = 62000
WALL_SECONDS = 72 * 3600


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_freeze(run):
    freeze_path = run / 'freeze_v1.json'
    frozen = json.loads(freeze_path.read_text())
    for row in frozen['files']:
        path = Path(row['path'])
        if row.get('verified_weight_stat'):
            stat = path.stat()
            if stat.st_size != row['size'] or stat.st_mtime_ns != row['mtime_ns']:
                raise ValueError('Previously byte-hashed model shard changed: ' + str(path))
        elif sha(path) != row['sha256']:
            raise ValueError('Frozen input/source changed: ' + str(path))
    return sha(freeze_path)


class Monitor:
    def __init__(self, gpu, path, owner):
        self.gpu, self.owner = gpu, owner
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.rows = deque(maxlen=20000)
        self.stream = Path(path).open('a', encoding='utf-8')
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def add(self, row):
        with self.lock:
            self.rows.append(row)
            self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            self.stream.flush()
        return row

    def sample(self):
        try:
            return self.add(self.gpu.snapshot())
        except Exception as exc:
            return self.add({'unix': time.time(), 'probe_error': str(exc)})

    def loop(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(1)

    def competition(self, begin, end):
        with self.lock:
            rows = [r for r in self.rows if begin <= r['unix'] <= end]
        errors = [r for r in rows if r.get('probe_error')]
        foreign = [r for r in rows if r.get('compute') is not None and GPU.external(r, self.owner)]
        return {'resource_competed': bool(foreign), 'resource_probe_errors': len(errors),
                'resource_sample_count': len(rows), 'sampling_only': True,
                'external_compute_observations': [{'unix': r['unix'], 'compute': GPU.external(r, self.owner)} for r in foreign]}

    def close(self):
        self.stop.set()
        self.thread.join(timeout=10)
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()


class Study:
    def __init__(self, run, journal, engine, gpu, monitor, items, timing):
        self.run, self.db, self.engine, self.gpu, self.monitor = run, journal, engine, gpu, monitor
        self.items, self.by_id, self.timing = items, {x['id']: x for x in items}, timing
        now = time.time()
        self.start_epoch = self.db.get('first_post_load_unix')
        if self.start_epoch is None:
            self.start_epoch = now
            self.db.put('first_post_load_unix', now, immutable=True)
        self.deadline_epoch = self.start_epoch + WALL_SECONDS
        self.count = self.db.counts()
        self.db.put('expected_main', 57855, immutable=True)
        self.db.put('expected_timing', 1008, immutable=True)
        self.db.put('arms', list(ARMS), immutable=True)
        self.phase = 'gates'

    def check_budget(self, for_request=False):
        if time.time() >= self.deadline_epoch:
            raise TimeoutError('Whole-run72-hour wall budget exhausted; resume never resets it')
        if for_request and self.db.attempt_count() >= MAX_ATTEMPTS:
            raise RuntimeError('Registered total request-attempt cap reached')

    def status(self, stage=None, **extra):
        if stage:
            self.phase = stage
        save_json(self.run / 'status.json', {'stage': self.phase, 'pid': os.getpid(),
            'count': self.count, 'attempt_count': self.db.attempt_count(),
            'expected_main': 57855, 'expected_timing': 1008,
            'post_load_wall_seconds': time.time() - self.start_epoch,
            'first_post_load_unix': self.start_epoch, 'deadline_unix': self.deadline_epoch,
            'updated_unix': time.time(), **extra})

    def clear_resources(self):
        sample = self.monitor.sample()
        if sample.get('probe_error'):
            raise RuntimeError('Cannot qualify GPU resource observation')
        if GPU.external(sample):
            self.status('waiting_resources', pending_phase=self.phase)
            sample = wait_clear(self.gpu, deadline=min(self.deadline_epoch, time.time() + 6 * 3600),
                                on_observation=self.monitor.add)
        self.check_budget()
        return sample

    def validate(self, item, arm, answer, cap, forced, ratio):
        if answer.get('budget_interrupted') or answer.get('deadline_exceeded_on_return'):
            raise TimeoutError('Request crossed the cumulative deadline')
        if answer.get('status') != 'complete':
            raise ValueError('Unsuccessful request return')
        expected_n = item['native_visual_tokens']
        if arm == 'rres20':
            reference = answer['resolution_reference']
            if reference['native_visual_tokens_without_encoding'] != expected_n:
                raise ValueError('Rres native geometry does not match frozen inventory')
        elif (answer['initial_visual_tokens'] != expected_n or answer['image_grid_thw'] != [item['image_grid_thw']]):
            raise ValueError('Native input/grid differs from frozen full-data inventory')
        requested_ratio = 1. if arm in ('full', 'rres20') else ratio
        if answer['actual_keep_tokens'] != math.ceil(answer['initial_visual_tokens'] * requested_ratio):
            raise ValueError('Actual K violates fixed author ceil policy')
        if forced and answer['generated_tokens'] != cap:
            raise ValueError('Forced output length is not exact')
        if not 1 <= answer['generated_tokens'] <= cap:
            raise ValueError('Generated token count outside registered cap')
        cache = answer['runtime']
        if cache['prefill_cache_length'] != answer['kept_prompt_tokens']:
            raise ValueError('Prefill cache length mismatch')
        if cache['cache_sequence_length'] != answer['kept_prompt_tokens'] + answer['generated_tokens'] - 1:
            raise ValueError('Final cache/generation mismatch')
        if cache.get('decode_cache_lengths_consecutive') is False:
            raise ValueError('Decode cache slots are not consecutive')
        if not all(answer.get('runtime_integrity', {}).values()):
            raise ValueError('Engine native/runtime integrity checks failed')

    def call(self, item, arm, kind, cap, *, repeat=0, forced=False, gate=False,
             reference=False, ratio=.2, first=False):
        key = Journal.key(kind, item, arm, repeat, cap)
        if self.db.has(key):
            row = self.db.db.execute('SELECT payload_json FROM records WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?', key).fetchone()
            answer = json.loads(row[0])
            logits = self.engine.torch.load(answer['first_logits_path'], map_location='cpu', weights_only=True) if first else None
            return answer, logits
        durable = self.db.db.execute('''SELECT attempt_id,payload_json FROM attempts
            WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=? AND status='returned_unvalidated'
            ORDER BY attempt_id DESC LIMIT 1''', key).fetchone()
        if durable:
            attempt, body = durable
            answer = json.loads(body)
            self.validate(item, arm, answer, cap, forced, ratio)
            if kind == 'timing' and not answer['timing_eligible']:
                self.db.mark_unqualified(attempt, 'resource_contaminated')
            else:
                self.db.qualify(attempt, key, item)
                self.count[kind] = self.count.get(kind, 0) + 1
                self.db.event('durable_return_recovered_without_GPU', {'attempt_id': attempt, 'key': key})
                self.status(kind)
                logits = self.engine.torch.load(answer['first_logits_path'], map_location='cpu', weights_only=True) if first else None
                return answer, logits
        prior_failures = self.db.db.execute('''SELECT status,payload_json FROM attempts
            WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?
            AND status IN ('request_failed','integrity_failed')''', key).fetchall()
        for failure_status, failure_body in prior_failures:
            failure = json.loads(failure_body)
            if failure_status == 'integrity_failed' or not failure.get('retryable_resource_oom', False):
                raise RuntimeError('Persisted non-resource failure forbids regeneration: ' + str(key))
        limit = 3 if kind == 'timing' else (2 if kind == 'qa' else 1)
        interrupted = self.db.db.execute('''SELECT COUNT(*) FROM attempts
            WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=? AND status='interrupted_previous_owner' ''', key).fetchone()[0]
        if kind in ('gate', 'warmup') and interrupted:
            limit = 2
        while self.db.attempt_count(key) < limit:
            self.check_budget(for_request=True)
            if kind == 'gate' and self.db.db.execute("SELECT COUNT(*) FROM attempts WHERE kind='gate'").fetchone()[0] >= 64:
                raise RuntimeError('Total actual gate-attempt cap reached')
            resource_start = self.clear_resources()
            attempt = self.db.begin(key)
            self.status(kind, current={'attempt_id': attempt, 'id': item['id'], 'arm': arm, 'repeat': repeat, 'cap': cap})
            began, wall = time.time(), time.perf_counter()
            deadline = time.perf_counter() + max(0., self.deadline_epoch - time.time())
            try:
                if reference:
                    answer = self.engine.answer_reference(item['image_path'], item['prompt'],
                        keep_ratio=1. if arm == 'full' else .2, max_new_tokens=cap,
                        force_length=forced, deadline=deadline, return_first_logits=first)
                else:
                    answer = self.engine.answer(item['image_path'], item['prompt'], variant=arm,
                        keep_ratio=ratio, max_new_tokens=cap, force_length=forced,
                        deadline=deadline, gate_mode=gate, return_first_logits=first)
                logits = answer.pop('first_logits_cpu', None)
                if logits is not None:
                    path = self.run / 'gate_logits' / f'{attempt:04d}.pt'
                    path.parent.mkdir(exist_ok=True)
                    self.engine.torch.save(logits, path)
                    with path.open('rb') as saved:
                        os.fsync(saved.fileno())
                    answer['first_logits_path'] = str(path)
                    answer['first_logits_finite'] = bool(self.engine.torch.isfinite(logits).all())
                resource_end = self.monitor.sample()
                finished = time.time()
                answer.update(kind=kind, id=item['id'], dataset=item['dataset'], parent=item['parent'],
                    arm=arm, repeat=repeat, cap=cap, attempt_id=attempt,
                    call_started_unix=began, call_finished_unix=finished,
                    outer_wall_seconds=time.perf_counter() - wall,
                    resource_start=resource_start, resource_end=resource_end,
                    reference_wrapper=reference,
                    **self.monitor.competition(resource_start['unix'], finished))
                answer['timing_eligible'] = not answer['resource_competed'] and not answer['resource_probe_errors']
                # Raw output and diagnostics are durable BEFORE qualification.
                self.db.finish(attempt, key, item, answer, 'returned_unvalidated', False)
            except BaseException as exc:
                resource_end = self.monitor.sample()
                failure = {'id': item['id'], 'dataset': item['dataset'], 'parent': item['parent'],
                    'arm': arm, 'kind': kind, 'repeat': repeat, 'cap': cap,
                    'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc(),
                    'call_started_unix': began, 'call_finished_unix': time.time(),
                    'outer_wall_seconds': time.perf_counter() - wall,
                    'resource_start': resource_start, 'resource_end': resource_end,
                    **self.monitor.competition(resource_start['unix'], time.time())}
                failure['retryable_resource_oom'] = (
                    kind in ('qa', 'timing')
                    and isinstance(exc, self.engine.torch.OutOfMemoryError)
                    and failure['resource_competed'])
                self.db.finish(attempt, key, item, failure, 'request_failed', False)
                self.db.event('request_exception', failure)
                # Per-key limits above bound both natural and fixed-timing retries.
                if failure['retryable_resource_oom']:
                    self.engine.torch.cuda.empty_cache()
                    continue
                raise
            try:
                self.validate(item, arm, answer, cap, forced, ratio)
            except BaseException as exc:
                self.db.mark_unqualified(attempt, 'integrity_failed')
                self.db.event('integrity_failure', {'attempt_id': attempt, 'type': type(exc).__name__, 'message': str(exc)})
                raise
            if kind == 'timing' and not answer['timing_eligible']:
                self.db.mark_unqualified(attempt, 'resource_contaminated')
                self.db.event('timing_resource_retry', {'attempt_id': attempt, 'key': key})
                continue
            self.db.qualify(attempt, key, item)
            self.count[kind] = self.count.get(kind, 0) + 1
            self.status(kind, last_id=item['id'], last_arm=arm)
            self.check_budget()
            return answer, logits
        if kind == 'timing':
            self.db.event('timing_unqualified_after_fixed_retries', {'key': key})
            return None, None
        raise RuntimeError('Fixed retry allowance exhausted: ' + str(key))

    def gates(self):
        if self.db.get('gates_pass'):
            return
        largest = max(self.items, key=lambda x: (x['native_visual_tokens'], x['id']))
        other = next(x for x in self.timing if x['dataset'] != largest['dataset'])
        ordinal, checks = 0, []

        def gate(item, arm, cap=8, **kwargs):
            nonlocal ordinal
            answer, logits = self.call(item, arm, 'gate', cap, repeat=ordinal, gate=True, **kwargs)
            ordinal += 1
            if ordinal > 64:
                raise RuntimeError('Gate call cap exceeded')
            return answer, logits

        def native_structure(reference, answer):
            torch = self.engine.torch
            keep = answer['keep_indices']
            positions = torch.tensor(reference['runtime']['prefill']['position_ids']['values'])
            kept_positions = torch.tensor(answer['runtime']['prefill']['position_ids']['values'])
            expected_positions = positions.index_select(-1, torch.tensor(keep))
            prefix = reference['raw_generated_ids'][:reference['original_prompt_tokens']]
            valid = {
                'native_mrope_preserved': bool(torch.equal(kept_positions, expected_positions)),
                'compacted_prefix_exact': answer['raw_generated_ids'][:answer['kept_prompt_tokens']] == [prefix[i] for i in keep],
                'compacted_cache_slots': answer['runtime']['prefill']['cache_position']['values'] == list(range(answer['kept_prompt_tokens'])),
                'selected_indices_ordered_unique': keep == sorted(set(keep)),
            }
            delta = answer['runtime']['rope_deltas']['values'][0][0]
            for step, decode in enumerate(answer['runtime']['decode']):
                slot = answer['kept_prompt_tokens'] + step
                valid['decode_native_rope_and_cache'] = valid.get('decode_native_rope_and_cache', True) and (
                    decode['cache_position']['values'] == [slot] and decode['cache_length_before'] == slot
                    and bool((torch.tensor(decode['position_ids']['values']) == slot + delta).all()))
            return valid

        for item in (largest, other):
            native_full = None
            for arm in ('full', 'hawk20'):
                a, la = gate(item, arm, reference=True, first=True)
                b, lb = gate(item, arm, first=True)
                check = {'id': item['id'], 'arm': arm,
                    'first_logits_exact': bool(self.engine.torch.equal(la, lb)),
                    'output_exact': a['output_token_ids'] == b['output_token_ids'],
                    'input_exact': a['input_ids_sha256'] == b['input_ids_sha256'],
                    'first_logits_finite': a['first_logits_finite'] and b['first_logits_finite']}
                self.db.event('reference_gate', check)
                if not all(v for k, v in check.items() if k not in ('id', 'arm')):
                    raise ValueError('New wrapper differs from frozen original HAWK')
                checks.append(check)
                if arm == 'full':
                    native_full = b
                else:
                    structural = native_structure(native_full, b)
                    self.db.event('native_structure_gate', {'id': item['id'], 'arm': arm, **structural})
                    if not all(structural.values()):
                        raise ValueError('HAWK native positions/cache/prefix gate failed')
            for arm in ARMS[2:]:
                a, la = gate(item, arm, first=True)
                b, lb = gate(item, arm, first=True)
                check = {'id': item['id'], 'arm': arm,
                    'first_logits_repeat_exact': bool(self.engine.torch.equal(la, lb)),
                    'output_repeat_exact': a['output_token_ids'] == b['output_token_ids'],
                    'selected_prefix_repeat_exact': a['keep_indices_sha256'] == b['keep_indices_sha256'],
                    'first_logits_finite': a['first_logits_finite'] and b['first_logits_finite']}
                self.db.event('variant_gate', check)
                if not all(v for k, v in check.items() if k not in ('id', 'arm')):
                    raise ValueError('Variant finite/repeat gate failed')
                checks.append(check)
                if arm != 'rres20':
                    structural = native_structure(native_full, a)
                    self.db.event('native_structure_gate', {'id': item['id'], 'arm': arm, **structural})
                    if not all(structural.values()):
                        raise ValueError('Variant native positions/cache/prefix gate failed')
        full, _ = gate(other, 'full')
        for arm in ARMS[2:6]:
            kept, _ = gate(other, arm, ratio=1.)
            check = {'arm': arm, 'keep_all_output_exact': kept['output_token_ids'] == full['output_token_ids'],
                     'keep_all_prefix_exact': kept['raw_generated_ids'] == full['raw_generated_ids']}
            self.db.event('keep_all_gate', check)
            if not all(v for k, v in check.items() if k != 'arm'):
                raise ValueError('Variant keep-all gate failed')
            checks.append(check)
        for cap in (1, 16):
            for arm in ARMS:
                gate(other, arm, cap, forced=True)
        passed = {'checks': checks, 'calls': ordinal, 'max_native_N': largest['native_visual_tokens'],
                  'max_native_id': largest['id'], 'unix': time.time()}
        self.db.put('gates_pass', passed, immutable=True)
        save_json(self.run / 'GATES_PASS.json', passed)

    def execute(self):
        self.gates()
        for arm in ARMS:
            self.call(self.timing[0], arm, 'warmup', 1, forced=True)
        for repeat in range(3):
            for item in self.timing:
                offset = int(hashlib.sha256((item['id'] + str(repeat)).encode()).hexdigest(), 16) % len(ARMS)
                order = ARMS[offset:] + ARMS[:offset]
                for cap in (1, 16):
                    for arm in order:
                        self.call(item, arm, 'timing', cap, repeat=repeat, forced=True)
        # Smaller full benchmark first; all original rows remain present.
        for dataset in ('RealWorldQA', 'ChartQA_TEST', 'TextVQA_VAL'):
            for item in (x for x in self.items if x['dataset'] == dataset):
                offset = int(hashlib.sha256(item['id'].encode()).hexdigest(), 16) % len(ARMS)
                for arm in ARMS[offset:] + ARMS[:offset]:
                    self.call(item, arm, 'qa', 2048)
                if self.count.get('qa', 0) % 350 == 0:
                    print(json.dumps({'stage': 'qa', 'completed': self.count['qa'], 'dataset': dataset, 'unix': time.time()}), flush=True)
            self.db.event('dataset_complete', {'dataset': dataset, 'count': self.count})
            self.analyze()
        if self.count.get('qa') != 57855:
            raise ValueError('Final full benchmark count mismatch')
        self.status('complete', finished_unix=time.time(), no_followup_queue=True)
        self.analyze(final=True)

    def analyze(self, final=False):
        self.db.db.execute('PRAGMA wal_checkpoint(PASSIVE)')
        command = [sys.executable, '-B', str(Path(__file__).with_name('analyze_full.py')), '--run', str(self.run)]
        if final:
            command.append('--final')
        result = subprocess.run(command, capture_output=True, text=True, timeout=300)
        self.db.event('CPU_analysis', {'command': command, 'exit_code': result.returncode,
            'stdout': result.stdout[-4000:], 'stderr': result.stderr[-4000:]})
        if result.returncode:
            raise RuntimeError('CPU analysis failed; raw inference preserved')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=RUN)
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / 'owner.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    frozen_sha = verify_freeze(run)
    journal = Journal(run / 'results.sqlite3')
    journal.put('freeze_sha256', frozen_sha, immutable=True)
    journal.interrupt_orphans()
    items = json.loads((run / 'data/manifest.json').read_text())['items']
    timing = json.loads((run / 'data/timing_manifest.json').read_text())['items']
    if len(items) != 8265 or len(timing) != 24:
        failure = {'stage': 'failed_preflight', 'message': 'Full manifest/timing roster count changed', 'unix': time.time()}
        journal.event('preflight_rejected', failure)
        save_json(run / 'status.json', failure)
        journal.close()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        raise ValueError('Full manifest/timing roster count changed')
    if journal.get('final_complete'):
        journal.close()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        raise FileExistsError('Full run already complete; do not regenerate')
    previous_deadline = journal.get('first_post_load_unix')
    if previous_deadline and time.time() >= previous_deadline + WALL_SECONDS:
        failure = {'stage': 'budget_exhausted_before_resume', 'unix': time.time(),
                   'first_post_load_unix': previous_deadline, 'count': journal.counts()}
        journal.event('preflight_rejected', failure)
        save_json(run / 'status.json', failure)
        journal.close()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        raise TimeoutError('Persisted whole-run deadline exhausted before resume')
    owner = {'pid': os.getpid(), 'argv': sys.argv, 'started_unix': time.time(), 'freeze_sha256': frozen_sha}
    journal.event('owner_started', owner)
    save_json(run / 'owner.json', owner)
    gpu, monitor, study = GPU(), None, None
    try:
        save_json(run / 'status.json', {'stage': 'waiting_initial_resources', **owner})
        wait_clear(gpu, owner=os.getpid(), deadline=min(time.time() + 6 * 3600,
            previous_deadline + WALL_SECONDS if previous_deadline else float('inf')),
            minimum_free_bytes=26 * 2**30, on_observation=lambda row: journal.event('initial_resource_observation', row))
        save_json(run / 'status.json', {'stage': 'loading', **owner})
        from engine import Engine
        engine = Engine(MODEL)
        journal.event('model_loaded', engine.metadata)
        save_json(run / f'environment_{os.getpid()}.json', engine.metadata)
        monitor = Monitor(gpu, run / 'telemetry.jsonl', os.getpid())
        monitor.thread.start()
        study = Study(run, journal, engine, gpu, monitor, items, timing)
        study.execute()
        journal.put('final_complete', {'unix': time.time(), 'count': study.count}, immutable=True)
    except BaseException as exc:
        failure = {'stage': 'failed', 'type': type(exc).__name__, 'message': str(exc),
            'traceback': traceback.format_exc(), 'unix': time.time(), 'count': journal.counts(),
            'attempt_count': journal.attempt_count(), 'raw_preserved': True, 'no_followup_queue': True}
        journal.event('owner_stopped_with_failure', failure)
        save_json(run / 'status.json', failure)
        raise
    finally:
        if monitor:
            monitor.close()
        journal.close()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    main()
