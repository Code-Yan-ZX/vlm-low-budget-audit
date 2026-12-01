"""Run the frozen fit, held-out evaluation and fresh fixed-length timing."""

from argparse import ArgumentParser
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from scripts.rres_crop_probe.worker import pair_key, validate
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, status
from .inputs import answer, open_views
from .study import ARMS, NATURAL_CAP, NO_SELECT, TIMING_CAP, TIMING_REPEATS
from .study import fit, fit_candidates, order, route, score


def verify(run):
    freeze = read(run / 'freeze.json')
    for file in freeze['files']:
        if sha(file['path']) != file['sha256']:
            raise RuntimeError('Frozen dependency changed: ' + file['path'])
    return sha(run / 'freeze.json')


def gate_pair(lr, hr):
    if pair_key(lr) != pair_key(hr):
        raise ValueError('Source swap changed the two-image input template or geometry')
    if not lr['context_rgb_sha256'] == hr['context_rgb_sha256']:
        raise ValueError('Source swap changed global context pixels')
    if not lr['context_patch_sha256'] == hr['context_patch_sha256']:
        raise ValueError('Source swap changed global context patches')
    for key in ('position_ids', 'cache_position', 'attention_mask_shape'):
        if lr['runtime']['prefill'][key] != hr['runtime']['prefill'][key]:
            raise ValueError('Source swap changed native positions/masks: ' + key)
    if lr['runtime']['rope_deltas'] != hr['runtime']['rope_deltas']:
        raise ValueError('Source swap changed mRoPE deltas')


class Study:
    def __init__(self, run, engine, selector, journal, monitor, gpu, panel, deadline):
        self.run, self.engine, self.selector = run, engine, selector
        self.journal, self.monitor, self.gpu = journal, monitor, gpu
        self.panel, self.deadline = panel, deadline
        self.by_id = {x['id']: x for x in panel['items']}
        self.expected = panel['expected']
        self.learner = None

    def check(self):
        while time.perf_counter() < self.deadline:
            if not self.gpu.external(self.monitor.sample()):
                return
            status(self.run, 'waiting_foreign_compute', count=self.journal.counts(), expected=self.expected)
            time.sleep(2)
        raise TimeoutError('Post-load deadline reached before next complete call')

    def call(self, item, kind, arm, *, fixed_route=None, repeat=0):
        gate = kind == 'gate'
        forced = kind in ('gate', 'timing', 'warmup')
        cap = TIMING_CAP if forced else NATURAL_CAP
        key = self.journal.key(kind, item, arm, repeat, cap)
        if self.journal.has(key):
            row = self.journal.db.execute(
                'SELECT payload_json FROM records WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?',
                key).fetchone()
            return json.loads(row[0])
        geometry = item['geometry']
        for _ in range(3 if kind == 'timing' else 1):
            self.check()
            attempt = self.journal.begin(key)
            started_unix = time.time()
            torch, device = self.engine.torch, self.engine.device
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            try:
                views = None
                if fixed_route is not None:
                    decision = fixed_route
                elif arm in NO_SELECT:
                    decision = route(item, geometry, arm)
                else:
                    views = open_views(item, geometry)
                    semantic_only = arm in ('semantic_hr', 'semantic_lr')
                    extracted = self.selector.features(*views, item['question'], geometry['boxes'],
                                                       semantic_only=semantic_only)
                    decision = route(item, geometry, arm, extracted, self.learner)
                route_peak = (torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))
                inference_start = time.perf_counter()
                result = answer(self.engine, item, geometry, decision['mode'],
                                decision['candidate'], cap, forced, self.deadline, gate, views)
                elapsed = time.perf_counter() - start
                overhead = inference_start - start
                self.monitor.sample()
                result['resource'] = self.monitor.competition(started_unix, time.time())
                first_token = result['first_token_seconds']
                result.update({k: item[k] for k in ('id', 'parent', 'dataset', 'role')})
                result.update(arm=arm, decision=decision, outer_wall_ms=1000 * elapsed,
                              route_ms=1000 * overhead,
                              outer_first_token_ms=None if first_token is None else 1000 * (overhead + first_token),
                              pipeline_peak_allocated_bytes=max(route_peak[0], result['peak_allocated_bytes']),
                              pipeline_peak_reserved_bytes=max(route_peak[1], result['peak_reserved_bytes']))
                logits = result.pop('first_logits_cpu', None)
                if logits is not None:
                    result['first_logits_sha256'] = hashlib.sha256(
                        logits.contiguous().view(self.engine.torch.uint8).numpy().tobytes()).hexdigest()
                self.journal.finish(attempt, key, item, result, 'returned_unvalidated', False)
            except BaseException as error:
                self.journal.event('exception', {'attempt': attempt, 'key': key, 'error': repr(error),
                                                 'traceback': traceback.format_exc()})
                self.journal.interrupt_orphans()
                raise
            try:
                validate(result, cap, forced)
                expected_variant = 'rres20' if decision['mode'] == 'rres' else 'full'
                if result['prompt'] != item['prompt'] or result['variant'] != expected_variant:
                    raise ValueError('Native prompt or baseline route changed')
            except (RuntimeError, ValueError):
                self.journal.mark_unqualified(attempt, 'failed_integrity')
                raise
            if kind == 'timing' and result['resource']['resource_competed']:
                self.journal.mark_unqualified(attempt, 'resource_competed')
                continue
            self.journal.qualify(attempt, key, item)
            status(self.run, kind, count=self.journal.counts(), expected=self.expected,
                   current={'id': item['id'], 'arm': arm})
            return result
        raise RuntimeError(f'All registered timing attempts competed: {key}')

    def gates(self):
        changed_pixels = False
        for index, identity in enumerate(self.panel['gate_ids']):
            item = self.by_id[identity]
            rres = self.call(item, 'gate', 'rres')
            uniform = self.call(item, 'gate', 'uniform')
            if item['geometry']['baseline_wh'] == item['geometry']['uniform_wh'] and (
                    rres['input_ids_sha256'], rres['output_token_ids']) != (
                        uniform['input_ids_sha256'], uniform['output_token_ids']):
                raise RuntimeError('Equal-grid one-image inputs must reproduce R-res output')
            lr = self.call(item, 'gate', 'semantic_lr')
            hr = self.call(item, 'gate', 'semantic_hr')
            if lr['decision'] | {'mode': 'hr'} != hr['decision']:
                raise ValueError('Semantic original/thumbnail pair must select the same region')
            gate_pair(lr, hr)
            changed_pixels |= lr['crop_rgb_sha256'] != hr['crop_rgb_sha256']
            if index == 0:
                again = self.call(item, 'gate', 'semantic_lr', repeat=1)
                for field in ('first_logits_sha256', 'output_token_ids', 'crop_rgb_sha256'):
                    if lr[field] != again[field]:
                        raise RuntimeError('Repeated matched crop failed identity of ' + field)
            self.journal.event('native_gate_passed', {'id': identity})
        if not changed_pixels:
            raise RuntimeError('Source intervention never changed pixels on the gate panel')

    def train(self):
        fit_targets = read(self.run / 'data/fit_targets_private.json')
        examples = [item for item in self.panel['items'] if item['role'] == 'fit']
        if set(fit_targets) != {item['id'] for item in examples}:
            raise ValueError('Fit annotation file contains unregistered inputs')
        rows = []
        for item in examples:
            self.check()
            original, context = open_views(item, item['geometry'])
            extracted = self.selector.features(original, context, item['question'], item['geometry']['boxes'])
            target = fit_targets[item['id']]
            reference = self.call(item, 'fit', 'fit_rres', fixed_route={'mode': 'rres', 'candidate': None})
            reference_score = score(item, target, reference)
            for candidate in fit_candidates(item, item['geometry']):
                result = {}
                for mode in order(f"{item['id']}:{candidate}", ('hr', 'lr'), 'fit-order'):
                    result[mode] = self.call(item, 'fit', f'fit_{mode}_{candidate}',
                                             fixed_route={'mode': mode, 'candidate': candidate})
                if pair_key(result['lr']) != pair_key(result['hr']):
                    raise RuntimeError('Fit source intervention changed native input geometry')
                rows.append({'id': item['id'], 'candidate': candidate, 'rres': reference_score,
                             'hr': score(item, target, result['hr']), 'lr': score(item, target, result['lr']),
                             'features': extracted['features'][candidate]})
        self.learner = fit(rows)
        save(self.run / 'training/observations.json', rows)
        save(self.run / 'training/ridge.json', self.learner)
        self.journal.put('fitted_model_sha256', sha(self.run / 'training/ridge.json'), immutable=True)
        status(self.run, 'fit_complete', count=self.journal.counts(), expected=self.expected,
               fit_labels={k: self.learner[k] for k in ('n', 'positive_targets', 'negative_targets')})

    def calls(self):
        warmup = self.by_id[self.panel['timing_ids'][0]]
        for arm in ARMS:
            self.call(warmup, 'warmup', arm)
        for item in self.panel['items']:
            if item['role'] == 'fit':
                continue
            values = {arm: self.call(item, 'qa', arm) for arm in order(item['id'], ARMS, 'qa-order')}
            self.match_source_routes(values)
        for repeat in range(TIMING_REPEATS):
            for identity in order(str(repeat), self.panel['timing_ids'], 'timing-item-order'):
                values = {arm: self.call(self.by_id[identity], 'timing', arm, repeat=repeat)
                          for arm in order(f'{identity}:{repeat}', ARMS, 'timing-arm-order')}
                self.match_source_routes(values)

    @staticmethod
    def match_source_routes(values):
        for prefix in ('semantic', 'pixel'):
            lr, hr = values[f'{prefix}_lr'], values[f'{prefix}_hr']
            if lr['decision']['candidate'] != hr['decision']['candidate'] or pair_key(lr) != pair_key(hr):
                raise RuntimeError(f'{prefix} source-pixel pair lost matched candidate or geometry')


def main(run):
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.hawk_full.storage import Journal
    from scripts.rres_crop_probe.common import verify_runtime
    from scripts.rres_repair.telemetry import Monitor

    run = run.resolve()
    with (run / 'worker.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(Journal(run / 'results.sqlite')) as journal:
            monitor = None
            try:
                status(run, 'verifying', count=journal.counts())
                verify_runtime()
                frozen = verify(run)
                panel = read(run / 'panel.json')
                config = read(run / 'runtime_config.json')
                journal.put('freeze_sha256', frozen, immutable=True)
                journal.interrupt_orphans()
                gpu = GPU()
                if gpu.external(gpu.snapshot()):
                    raise RuntimeError('GPU compute process appeared before model load')
                status(run, 'loading', count=journal.counts(), expected=panel['expected'])
                engine = Engine(MODEL, upstream_path=UPSTREAM)
                # Engine installs the frozen author Transformers runtime before CLIP imports it.
                from .selector import Selector
                selector = Selector(engine.device)
                save(run / 'runtime.json', engine.metadata)
                started = time.perf_counter()
                monitor = Monitor(gpu, run / 'telemetry.jsonl', os.getpid())
                monitor.thread.start()
                study = Study(run, engine, selector, journal, monitor, gpu, panel,
                              started + config['post_load_seconds'])
                study.gates()
                study.train()
                study.calls()
                elapsed = time.perf_counter() - started
                if journal.counts() != panel['expected']:
                    raise RuntimeError('Completed request counts differ from the pre-registered panel')
                if verify(run) != frozen:
                    raise RuntimeError('Run package changed during execution')
                status(run, 'analyzing', count=journal.counts(), post_load_seconds=elapsed)
                from .report import report
                report(run)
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
