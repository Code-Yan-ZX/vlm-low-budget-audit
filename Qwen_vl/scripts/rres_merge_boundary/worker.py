"""Run one frozen boundary intervention panel, then release the GPU."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import hashlib
import os
import time
import traceback

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze

from .common import (DEFAULT_RUN, MODEL, NATURAL_CAP, POST_LOAD_SECONDS, TIMING_ARMS, TIMING_CAP,
                     TIMING_N, TIMING_REPEATS, UPSTREAM)
from .phase import ARMS
from .report import report
from .runtime import CachedVision, request, tensor_sha


def order(values, salt, key=str):
    return sorted(values, key=lambda x: hashlib.sha256(f'merge-20261120:{salt}:{key(x)}'.encode()).digest())


class Experiment:
    def __init__(self, run, engine, gpu):
        self.run = run
        self.engine = engine
        self.gpu = gpu
        self.started = time.perf_counter()
        self.deadline = self.started + POST_LOAD_SECONDS
        self.panel = read(run / 'data/manifest.json')
        self.cpu = read(run / 'cpu_gates.json')['items']
        self.counts = Counter()

    def call(self, item, kind, arm, *, cache=None, fixed=False, cap=NATURAL_CAP, repeat=0, gate=False):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError('Post-load allocation expired before the next request')
        if arm == 'full':
            result = self.engine.answer(item['image_path'], item['prompt'], variant='full',
                                        max_new_tokens=cap, force_length=fixed, deadline=self.deadline)
        else:
            result = request(self.engine, item, arm, self.deadline, cap=cap, fixed=fixed, cache=cache, gate=gate)
        logits = result.pop('first_logits_cpu', None)
        if logits is not None:
            result['logits_sha256'] = tensor_sha(logits)
        record = {'id': item['id'], 'kind': kind, 'arm': arm, 'repeat': repeat, 'result': result}
        if kind == 'timing':
            telemetry = self.gpu.snapshot()
            record['resource_end'] = telemetry
            if self.gpu.external(telemetry, os.getpid()):
                append(self.run / 'records.jsonl', {**record, 'kind': 'timing_contaminated'})
                return None
        append(self.run / 'records.jsonl', record)
        if (result['status'] != 'complete' or result['deadline_exceeded_on_return']
                or not all(result.get('runtime_integrity', {}).values()) or not result['generated_tokens']):
            raise ValueError(f'Incomplete native request: {kind}/{item["id"]}/{arm}')
        qualification = self.cpu[item['id']]
        if arm != 'full' and (result['input_ids_sha256'] != qualification['input_ids_sha256']
                              or result['image_grid_thw'] != [qualification['grid']]
                              or result['actual_keep_tokens'] != qualification['tokens']):
            raise ValueError(f'Native geometry or prompt changed: {kind}/{item["id"]}/{arm}')
        if arm == 'cheap' and result['boundary']['selected'] != qualification['phase']:
            raise ValueError('Runtime pixel-only choice differs from frozen CPU replay')
        if cache is not None and cache.vision_calls != 1:
            raise ValueError('Expected one visual encoding for the shared phase sweep')
        self.counts[kind] += 1
        return result

    def gates(self):
        status(self.run, 'gate_running', counts=dict(self.counts))
        items = []
        for panel in ('train', 'numeric'):
            chosen = next(item for item in self.panel if item['panel'] == panel
                          and self.cpu[item['id']]['grid'][1] != 2)
            items.append(chosen)
        assertions = []
        for item in items:
            options = dict(cap=TIMING_CAP, fixed=True, gate=True)
            stock = self.call(item, 'gate', 'untouched', **options)
            cache = CachedVision()
            fresh_zero = self.call(item, 'gate', 'native', cache=cache, repeat=0, **options)
            reused_zero = self.call(item, 'gate', 'native', cache=cache, repeat=1, **options)
            reused_left = self.call(item, 'gate', 'left', cache=cache, repeat=0, **options)
            fresh_left = self.call(item, 'gate', 'left', repeat=1, **options)
            for field in ('logits_sha256', 'output_token_ids', 'input_ids_sha256', 'image_grid_thw', 'runtime'):
                assert stock[field] == fresh_zero[field] == reused_zero[field], field
                assert fresh_left[field] == reused_left[field], field
            assert stock['boundary']['vision_output_sha256'] == fresh_zero['boundary']['vision_output_sha256']
            assert fresh_zero['boundary']['vision_output_sha256'] == reused_zero['boundary']['vision_output_sha256']
            assert stock['boundary']['vision_output_sha256'] != reused_left['boundary']['vision_output_sha256']
            assert fresh_left['boundary']['vision_output_sha256'] == reused_left['boundary']['vision_output_sha256']
            assert [obj['boundary']['blocks'] for obj in
                    (stock, fresh_zero, reused_zero, reused_left, fresh_left)] == [1, 1, 0, 0, 1]
            assert reused_zero['boundary']['source_patch_feature_sha256'] == reused_left['boundary']['source_patch_feature_sha256']
            assert fresh_zero['boundary']['source_patch_feature_sha256'] == reused_left['boundary']['source_patch_feature_sha256']
            assert fresh_left['runtime']['prefill'] == stock['runtime']['prefill']
            assert cache.vision_calls == 1
            assert cache.processor_sha == self.cpu[item['id']]['vision_input_bf16_sha256']
            assertions.append({'id': item['id'], 'passed': True, 'visual_encodings_in_sweep': cache.vision_calls,
                               'shared_features_sha256': cache.source_sha})
        save(self.run / 'gpu_gates.json', {'passed': True, 'items': assertions})

    def timing(self):
        status(self.run, 'timing', counts=dict(self.counts))
        selected = order([x for x in self.panel if x['panel'] == 'train'], 'timing', lambda x: x['id'])[:TIMING_N]
        for arm in TIMING_ARMS:
            self.call(selected[0], 'warmup', arm, fixed=True, cap=TIMING_CAP)
        for repeat in range(TIMING_REPEATS):
            for item in selected:
                for arm in order(TIMING_ARMS, f'{repeat}:{item["id"]}'):
                    for attempt in range(3):
                        started = self.gpu.snapshot()
                        if self.gpu.external(started, os.getpid()):
                            remaining = self.deadline - time.perf_counter()
                            wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + remaining,
                                       allow_ollama_unload=False)
                            started = self.gpu.snapshot()
                        append(self.run / 'telemetry.jsonl',
                               {'id': item['id'], 'arm': arm, 'repeat': repeat, 'attempt': attempt, 'before': started})
                        if self.call(item, 'timing', arm, cap=TIMING_CAP, fixed=True, repeat=repeat) is not None:
                            break
                    else:
                        raise ValueError('Unable to obtain a clean timing after three attempts')
                status(self.run, 'timing', counts=dict(self.counts))

    def qa(self):
        status(self.run, 'qa', counts=dict(self.counts))
        for item in order(self.panel, 'qa', lambda x: x['id']):
            cache = CachedVision()
            self.call(item, 'qa', 'native', cache=cache)
            for arm in order(ARMS[1:], item['id']):
                self.call(item, 'qa', arm, cache=cache)
            if item['panel'] == 'numeric':
                self.call(item, 'qa', 'full')
            if sum(self.counts.values()) % 11 < 5:
                status(self.run, 'qa', counts=dict(self.counts))


def execute(run):
    if (run / 'records.jsonl').exists():
        raise FileExistsError('Preserving existing requests. Use a new run directory for another attempt.')
    try:
        frozen = verify_freeze(run)
        status(run, 'model_loading', freeze_sha256=frozen)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        save(run / 'runtime.json', engine.metadata)
        experiment = Experiment(run, engine, GPU())
        experiment.gates()
        experiment.timing()
        experiment.qa()
        status(run, 'analysis', counts=dict(experiment.counts))
        report(run)
        status(run, 'complete', counts=dict(experiment.counts),
               post_load_seconds=time.perf_counter() - experiment.started, exit_code=0)
    except BaseException as error:
        status(run, 'failed', error=repr(error), traceback=traceback.format_exc(), exit_code=1)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    execute(parser.parse_args().run)
