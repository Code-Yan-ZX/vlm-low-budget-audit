"""Run four frozen arms after the bounded GPU queue grants ownership."""

from argparse import ArgumentParser
from contextlib import closing
import fcntl
import hashlib
import os
from pathlib import Path
import time
import traceback

from .common import ARMS, MODEL, NATURAL_CAP, TIMING_CAP, UPSTREAM, read, save, status, verify_bundle, verify_runtime
from .inputs import answer


def arm_order(identity, repeat):
    return sorted(ARMS, key=lambda arm: hashlib.sha256(f'{identity}:{repeat}:{arm}'.encode()).digest())


def validate(result, cap, forced):
    valid = result.get('runtime_integrity') or {}
    if (result['status'] != 'complete' or result['deadline_exceeded_on_return'] or not valid or
            not all(valid.values()) or not result['geometry_matches'] or
            result['expected_visual_tokens'] != result['actual_keep_tokens'] or
            not 1 <= result['generated_tokens'] <= cap or (forced and result['generated_tokens'] != cap)):
        raise RuntimeError('Native generation status, grid, cache or fixed-length contract failed')


def pair_key(result):
    return tuple(result[k] for k in ('input_ids_sha256', 'image_grid_thw', 'rendered_prompt',
                                     'expected_visual_tokens'))


def paired_native_gates(rres, lr, hr):
    if pair_key(lr) != pair_key(hr):
        raise RuntimeError('Crop pair prompt, visual grid or token count changed')
    if not (rres['context_rgb_sha256'] == lr['context_rgb_sha256'] == hr['context_rgb_sha256']):
        raise RuntimeError('Crop pair changed the native R-res context')
    if lr['context_patch_sha256'] != hr['context_patch_sha256']:
        raise RuntimeError('Crop pair changed the normalized context patches')
    if lr['crop_rgb_sha256'] == hr['crop_rgb_sha256']:
        raise RuntimeError('Crop gate has no difference in source pixels')
    a, b = lr['runtime'], hr['runtime']
    names = ('position_ids', 'cache_position', 'attention_mask_shape')
    if any(a['prefill'][name] != b['prefill'][name] for name in names) or a['rope_deltas'] != b['rope_deltas']:
        raise RuntimeError('Crop pixel choice changed native positions or masks')


def evaluate(run, engine, monitor, gpu, journal, data, deadline):
    by_id = {x['id']: x for x in data['items']}
    historical = read(run / 'identity_reference.json')

    def check():
        while time.perf_counter() < deadline:
            if not gpu.external(monitor.sample()):
                return
            status(run, 'waiting_foreign_compute', count=journal.counts())
            time.sleep(2)
        raise TimeoutError('Registered post-load deadline expired')

    def call(item, arm, kind, cap, repeat=0, gate=False):
        forced = kind in ('timing', 'warmup') or (gate and cap == TIMING_CAP)
        key = journal.key(kind, item, arm, repeat, cap)
        for _ in range(3 if kind == 'timing' else 1):
            check()
            attempt = journal.begin(key)
            start = time.time()
            try:
                result = answer(engine, item, arm, cap, forced, deadline, gate)
                monitor.sample()
                result['resource'] = monitor.competition(start, time.time())
                result.update({k: item[k] for k in ('id', 'parent', 'dataset', 'role')})
                result.update(arm=arm, geometry=item['geometry'])
                logits = result.pop('first_logits_cpu', None)
                if logits is not None:
                    result['first_logits_sha256'] = hashlib.sha256(
                        logits.contiguous().view(engine.torch.uint8).numpy().tobytes()).hexdigest()
                journal.finish(attempt, key, item, result, 'returned_unvalidated', False)
            except Exception as error:
                journal.event('exception', {'attempt': attempt, 'key': key, 'error': repr(error),
                                            'traceback': traceback.format_exc()})
                journal.interrupt_orphans()
                raise
            try:
                validate(result, cap, forced)
            except RuntimeError:
                journal.mark_unqualified(attempt, 'failed_integrity')
                raise
            if kind == 'timing' and result['resource']['resource_competed']:
                journal.mark_unqualified(attempt, 'resource_competed')
                continue
            journal.qualify(attempt, key, item)
            status(run, kind, count=journal.counts(), current={'id': item['id'], 'arm': arm},
                   expected_qa=len(by_id)*len(ARMS), expected_timing=len(data['timing_ids'])*len(ARMS)*3)
            return result
        raise RuntimeError(f'All registered attempts for {key} had GPU competition')

    for gate_index, identity in enumerate(data['gate_ids']):
        item = by_id[identity]
        rres = call(item, 'rres', 'gate', NATURAL_CAP, gate=True)
        if rres['output_token_ids'] != historical[identity]['output_token_ids'] or (
                rres['input_ids_sha256'] != historical[identity]['input_ids_sha256']):
            raise RuntimeError(f'R-res differs from frozen full-run reference: {identity}')
        lr = call(item, 'crop_lr', 'gate', TIMING_CAP, gate=True)
        hr = call(item, 'crop_hr', 'gate', TIMING_CAP, gate=True)
        paired_native_gates(rres, lr, hr)
        if gate_index == 0:
            duplicate = call(item, 'crop_lr', 'gate', TIMING_CAP, repeat=1, gate=True)
            for key in ('first_logits_sha256', 'output_token_ids', 'crop_rgb_sha256'):
                if lr[key] != duplicate[key]:
                    raise RuntimeError('Repeated low-resolution crop failed identity: ' + key)
        journal.event('native_gates_passed', {'id': identity, 'duplicate_checked': gate_index == 0})

    for arm in ARMS:
        call(by_id[data['timing_ids'][0]], arm, 'warmup', TIMING_CAP)
    for repeat in range(data['timing_repeats']):
        for identity in data['timing_ids']:
            pairs = {}
            for arm in arm_order(identity, repeat):
                pairs[arm] = call(by_id[identity], arm, 'timing', TIMING_CAP, repeat)
            if pair_key(pairs['crop_hr']) != pair_key(pairs['crop_lr']):
                raise RuntimeError('Timed crop pair lost matched inputs')
    for item in data['items']:
        pairs = {}
        for arm in arm_order(item['id'], NATURAL_CAP):
            pairs[arm] = call(item, arm, 'qa', NATURAL_CAP)
        if pair_key(pairs['crop_hr']) != pair_key(pairs['crop_lr']):
            raise RuntimeError('Natural crop pair lost matched inputs')


def main(run):
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.hawk_full.storage import Journal
    from scripts.rres_repair.telemetry import Monitor

    run = Path(run).resolve()
    with (run / 'worker.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / 'results.sqlite').exists():
            raise FileExistsError('Previous worker records are preserved')
        with closing(Journal(run / 'results.sqlite')) as journal:
            monitor = None
            try:
                status(run, 'verifying')
                frozen = verify_bundle(run)
                verify_runtime()
                data = read(run / 'panel.json')
                config = read(run / 'runtime_config.json')
                journal.put('freeze_sha256', frozen, immutable=True)
                gpu = GPU()
                if gpu.external(gpu.snapshot()):
                    raise RuntimeError('Another GPU compute process appeared before model load')
                status(run, 'loading')
                engine = Engine(MODEL, upstream_path=UPSTREAM)
                save(run / 'runtime.json', engine.metadata)
                started = time.perf_counter()
                monitor = Monitor(gpu, run / 'telemetry.jsonl', os.getpid())
                monitor.thread.start()
                evaluate(run, engine, monitor, gpu, journal, data, started + config['post_load_seconds'])
                elapsed = time.perf_counter() - started
                verify_bundle(run)
                status(run, 'analyzing', count=journal.counts(), post_load_seconds=elapsed)
                from .analysis import analyze
                analyze(run)
                status(run, 'complete', count=journal.counts(), post_load_seconds=elapsed, exit_code=0)
            except BaseException as error:
                status(run, 'failed', count=journal.counts(), error=repr(error), traceback=traceback.format_exc())
                raise
            finally:
                if monitor is not None:
                    monitor.close()


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--run', required=True, type=Path)
    main(parser.parse_args().run)
