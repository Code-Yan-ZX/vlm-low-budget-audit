"""Single-GPU train-then-full-evaluate owner; every raw generation is durable."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import time
import traceback

from .common import ARMS, COUNTS, DEFAULT_RUN, append, read, save, sha, status, verify_freeze


def validate_answer(item, result, cap, forced):
    if result.get('status') != 'complete' or result.get('budget_interrupted') or result.get('deadline_exceeded_on_return'):
        raise RuntimeError('Generation did not complete within the registered deadline')
    if not all(result.get('runtime_integrity', {}).values()) or not result.get('runtime_integrity'):
        raise AssertionError('Native positions/cache/token integrity failed')
    if result['initial_visual_tokens'] != result['actual_keep_tokens']:
        raise AssertionError('Repair arm silently pruned low-resolution tokens')
    if result['resolution_reference']['native_visual_tokens_without_encoding'] != item['native_visual_tokens']:
        raise AssertionError('Frozen native input geometry changed')
    if not 1 <= result['generated_tokens'] <= cap or (forced and result['generated_tokens'] != cap):
        raise AssertionError('Generation length contract violated')


def main(run):
    from scripts.hawk_full.storage import Journal
    from scripts.hawk_full.resources import GPU
    from .telemetry import Monitor
    from .runtime import Runtime
    from .training import train_all
    run = Path(run).resolve()
    lock = (run / 'worker.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    frozen = verify_freeze(run)
    db = Journal(run / 'results.sqlite')
    db.interrupt_orphans()
    db.put('freeze_sha256', frozen, immutable=True)
    db.put('arms', list(ARMS), immutable=True)
    gpu = GPU()
    monitor = Monitor(gpu, run / 'telemetry.jsonl', os.getpid())
    monitor.thread.start()
    config = read(run / 'runtime_config.json')
    start = db.get('started_unix')
    if start is None:
        start = time.time()
        db.put('started_unix', start, immutable=True)
    deadline = start + config['worker_wall_seconds']

    def check():
        if time.time() >= deadline:
            raise TimeoutError('Registered worker wall budget exhausted')
        if db.attempt_count() >= 46000:
            raise RuntimeError('Registered generation-attempt cap exhausted')
        observed = monitor.sample()
        while GPU.external(observed):
            status(run, 'waiting_foreign_compute', observation=observed, deadline_unix=deadline)
            if time.time() >= deadline:
                raise TimeoutError('Resource wait crossed worker deadline')
            time.sleep(15)
            observed = monitor.sample()

    runtime = None
    try:
        check()
        status(run, 'loading', freeze_sha256=frozen, deadline_unix=deadline)
        runtime = Runtime()
        save(run / f'environment_{os.getpid()}.json', runtime.base.metadata)
        timing = read(run / 'data/timing_manifest.json')['items']
        items = read(run / 'data/manifest.json')['items']
        if len(items) != sum(COUNTS.values()):
            raise ValueError('Full official evaluation roster changed')

        def call(item, arm, kind, cap, repeat=0, forced=False, first=False):
            key = Journal.key(kind, item, arm, repeat, cap)
            if db.has(key):
                return None
            for retry in range(3):
                check()
                attempt = db.begin(key)
                begin = time.time()
                try:
                    result = runtime.answer(item, cap, forced, gate=kind == 'gate', first=first,
                               deadline=time.perf_counter() + max(0., deadline - time.time()))
                    monitor.sample()
                    end = time.time()
                    logits = result.pop('first_logits_cpu', None)
                    result.update(id=item['id'], dataset=item['dataset'], parent=item['parent'],
                                  arm=arm, resource=monitor.competition(begin, end))
                    # Raw return is committed before any assertion or scoring.
                    db.finish(attempt, key, item, result, 'returned_unvalidated', False)
                    validate_answer(item, result, cap, forced)
                    if kind == 'timing' and result['resource']['resource_competed']:
                        db.mark_unqualified(attempt, 'resource_competed')
                        continue
                    db.qualify(attempt, key, item)
                    status(run, kind, count=db.counts(), expected_main=41325,
                           expected_timing=720, current={'id': item['id'], 'arm': arm})
                    return result, logits
                except BaseException as error:
                    append(run / 'errors.jsonl', {'kind': kind, 'id': item['id'], 'arm': arm,
                                'attempt': attempt, 'error': repr(error), 'traceback': traceback.format_exc()})
                    raise
            raise RuntimeError('All registered timing retries were competed')

        # Gates are mandatory interface checks, never a small accuracy screen.
        if not db.get('initial_gates_passed'):
            from .qk_adapter import available_units
            units = available_units(runtime.model)[:8]
            baseline = {}
            gate_items = [next(x for x in timing if x['dataset'] == dataset) for dataset in COUNTS]
            maximum = max(items, key=lambda x: x['native_visual_tokens'])
            if maximum['id'] not in {x['id'] for x in gate_items}:
                gate_items.append(maximum)
            for item in gate_items:
                runtime.install_arm('rres20')
                pair = call(item, 'rres20', 'gate', 16, first=True, forced=True)
                if pair is None:
                    # Re-evaluate a separate durable repeat if interrupted mid-panel.
                    pair = call(item, 'rres20', 'gate', 16, repeat=int(time.time()), first=True, forced=True)
                baseline[item['id']] = pair
            for arm in ARMS[1:]:
                runtime.install_arm(arm, units=units if arm.startswith('qk_') else None)
                if runtime.bank is not None:
                    runtime.bank.merge()
                for item in gate_items:
                    pair = call(item, arm, 'gate', 16, forced=True, first=True)
                    if pair is None:
                        pair = call(item, arm, 'gate', 16, repeat=int(time.time()), forced=True, first=True)
                    reference, logits = baseline[item['id']]
                    result, actual = pair
                    if result['output_token_ids'] != reference['output_token_ids']:
                        raise AssertionError('Zero adapter changed native generation')
                    if not runtime.torch.equal(actual, logits):
                        raise AssertionError('Zero adapter changed first logits')
                    import hashlib
                    append(run / 'gates/zero_identity.jsonl', {
                        'id': item['id'], 'arm': arm, 'output_token_ids_equal': True,
                        'first_logits_equal': True, 'first_logits_shape': list(actual.shape),
                        'first_logits_dtype': str(actual.dtype),
                        'reference_logits_sha256': hashlib.sha256(logits.contiguous().view(runtime.torch.uint8).numpy().tobytes()).hexdigest(),
                        'actual_logits_sha256': hashlib.sha256(actual.contiguous().view(runtime.torch.uint8).numpy().tobytes()).hexdigest(),
                        'first_logits_max_abs_diff': 0.,
                        'image_grid_thw': result['image_grid_thw'],
                        'initial_visual_tokens': result['initial_visual_tokens'],
                        'frequency_input': result.get('frequency_input')})
            runtime.clear_adapter()
            db.put('initial_gates_passed', True, immutable=True)

        check()
        trained = train_all(runtime, run, check)
        verify_freeze(run)
        for arm in ARMS:
            check()
            checkpoint = None
            if arm != 'rres20':
                record = trained[arm]
                if sha(record['checkpoint']) != record['checkpoint_sha256']:
                    raise ValueError('Validation-selected checkpoint changed')
                checkpoint = runtime.torch.load(record['checkpoint'], map_location=runtime.base.device,
                                                weights_only=False)
            runtime.install_arm(arm, checkpoint, units=checkpoint.get('units') if checkpoint else None)
            if runtime.bank is not None:
                runtime.bank.merge()
            # Each arm receives the same warmup and the same 24 parent images.
            call(timing[0], arm, 'warmup', 16, forced=True)
            for repeat in range(3):
                for item in timing:
                    for cap in (1, 16):
                        call(item, arm, 'timing', cap, repeat=repeat, forced=True)
            for dataset in COUNTS:
                for item in items:
                    if item['dataset'] == dataset:
                        call(item, arm, 'qa', 2048)
            runtime.clear_adapter()
        verify_freeze(run)
        counts = db.counts()
        if counts.get('qa') != 41325 or counts.get('timing') != 720:
            raise AssertionError('Full evaluation counts incomplete')
        status(run, 'analyzing', count=counts)
        from .report import analyze
        analyze(run)
        status(run, 'complete', count=counts, exit_code=0)
    except BaseException as error:
        status(run, 'failed', error=repr(error), traceback=traceback.format_exc(), count=db.counts())
        raise
    finally:
        if runtime is not None:
            runtime.clear_adapter()
        monitor.close()
        db.close()
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    main(parser.parse_args().run)
