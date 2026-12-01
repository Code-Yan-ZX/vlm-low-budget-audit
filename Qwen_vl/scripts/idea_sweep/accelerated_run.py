"""Explicit execution-only backend for the unchanged thirty-idea queue.

Algorithm configurations and the legacy trainer remain frozen. Separate
provenance records cache placement and worker scheduling. Native QA and timing
begin only after the executor has joined every training worker.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from . import parallel_training, run as original, train_queue
from .storage import freeze_phase, verify_phase


def validated_benchmarks(run_dir):
    run = Path(run_dir).resolve()
    small_path = run / 'analysis/execution_benchmark/result.json'
    full_path = run / 'analysis/full_execution_benchmark/result.json'
    small = json.loads(small_path.read_text())
    full = json.loads(full_path.read_text())
    sources, source_hash, _ = parallel_training._sources()
    for value in (small, full):
        if value.get('status') != 'PASS' or value.get('frozen_sources') != sources:
            raise ValueError('Execution benchmark is incomplete or used different training sources')
    if any(small.get(k) != v for k, v in dict(steps=32, batch_size=4, threads=4).items()):
        raise ValueError('Representative execution benchmark configuration differs')
    expected = dict(steps=900, batch_size=4, budget=256, validation_every=100,
        seeds=[11, 23, 37], rows=180, fit_rows=144, val_rows=36,
        learner='trainfullbag', gpu_features=True, workers=2)
    if any(full.get(k) != v for k, v in expected.items()):
        raise ValueError('Full execution benchmark must cover the registered 180-row, three-seed jobs')
    required = ('trainfullbag', 'alias_consensus', 'equivariant', 'role_options',
                'budget_conditioned', 'reliable_teacher')
    for name in required:
        record = small.get('variants', {}).get(name, {})
        measurements = record.get('measurements', [])
        if (record.get('status') != 'PASS' or
                {m.get('placement') for m in measurements} != {'lru', 'cpu', 'gpu'} or
                not all(m.get('checkpoint_identical') is True for m in measurements)):
            raise ValueError('Every representative learner needs exact cache-placement equivalence')
    if small.get('parallel', {}).get('checkpoint_identical') is not True:
        raise ValueError('Spawned GPU workers have not passed numerical equivalence')
    if full.get('checkpoint_identical') is not True:
        raise ValueError('Full 900-update execution equivalence is not PASS')
    if full.get('execution_cache_sha256') != train_queue._sha(Path(__file__).with_name('execution_cache.py')):
        raise ValueError('Resident-cache implementation changed after the full benchmark')
    if small.get('source_cache_hash') != full.get('source_cache_hash'):
        raise ValueError('Execution benchmarks used different caches')
    entries, current_cache_hash, pending = train_queue._cache_index(run)
    ledger = json.loads((run / 'training/ledger.json').read_text())
    if (pending or len(entries) != 180 or current_cache_hash != full.get('source_cache_hash') or
            ledger.get('source_cache_hash') != current_cache_hash or
            ledger.get('source_code_hash') != source_hash):
        raise ValueError('Execution benchmarks do not match the current complete training cache/ledger')
    reference_keys = {f'trainfullbag__seed_{seed}' for seed in (11, 23, 37)}
    references = full.get('reference_checkpoints', {})
    if set(references) != reference_keys:
        raise ValueError('Full benchmark lacks the three original checkpoints')
    for key, reference in references.items():
        job = ledger['jobs'].get(key, {})
        if (job.get('status') != 'trained' or reference.get('sha256') != job.get('checkpoint_sha256') or
                reference.get('path') != job.get('checkpoint') or
                train_queue._sha(reference['path']) != reference['sha256']):
            raise ValueError('Full benchmark reference differs from an original completed checkpoint')
    for mode in ('serial', 'parallel'):
        records = full.get(mode, [])
        if len(records) != 3 or {r.get('seed') for r in records} != {11, 23, 37}:
            raise ValueError('Every seed must complete both full execution modes')
        for record in records:
            reference = references[f"trainfullbag__seed_{record['seed']}"]
            if (record.get('checkpoint_identical') is not True or
                    record.get('reference_sha') != reference['sha256'] or
                    record.get('rows') != 180 or record.get('role_counts') != {'fit': 144, 'val': 36}):
                raise ValueError('A full execution mode lacks exact original-checkpoint equivalence')
    for phase in ('execution_benchmark', 'full_execution_benchmark'):
        verify_phase(json.loads((run / f'freeze_{phase}.json').read_text()))
    return dict(small=small, full=full, paths=[small_path, full_path], source_code_hash=source_hash)


@contextmanager
def training_backend(policy):
    """Scope dependency injection; keep the original orchestration source intact."""
    previous = train_queue.train_all

    def execute(*args, **kwargs):
        overlap = set(kwargs) & set(policy)
        if overlap:
            raise ValueError(f'Execution policy cannot override a caller argument: {sorted(overlap)}')
        return parallel_training.train_all_parallel(*args, **kwargs, **policy)

    train_queue.train_all = execute
    try:
        yield
    finally:
        train_queue.train_all = previous


def run_accelerated(run_dir, *, workers=2, worker_threads=4,
                    student_steps=900, input_steps=300):
    if workers not in (1, 2) or worker_threads != 4:
        raise ValueError('Only the measured one/two-worker, four-thread execution is registered')
    if student_steps != 900 or input_steps != 300:
        raise ValueError('Execution optimization must retain the registered update counts')
    run = Path(run_dir).resolve()
    evidence = validated_benchmarks(run)
    if workers == 2 and evidence['full']['throughput_ratio'] <= 1:
        raise ValueError('Two workers did not improve measured full-job throughput')
    policy = dict(workers=workers, worker_threads=worker_threads,
        worker_interop_threads=1, gpu_features=True,
        max_cpu_bytes=14 * 2**30, max_gpu_bytes=7 * 2**30)
    protocol = dict(schema='idea_queue_accelerated_execution_v1', policy=policy,
        source_code_hash=evidence['source_code_hash'],
        source_cache_hash=evidence['full']['source_cache_hash'],
        benchmarks={str(path): train_queue._sha(path) for path in evidence['paths']},
        scope='execution only; original data, loss, batch, steps, seed and promotion rules',
        native_inference='all training workers joined before exclusive QA and latency stages')
    protocol_path = run / 'accelerated_execution_protocol.json'
    from scripts.paired_pruning.artifacts import atomic_json
    atomic_json(protocol_path, protocol, frozen=True)
    paths = [Path(__file__), Path(parallel_training.__file__),
        Path(__file__).with_name('execution_cache.py'),
        Path(__file__).with_name('benchmark_execution.py'),
        Path(__file__).with_name('benchmark_full_execution.py'),
        run / 'cpu_checks.json', protocol_path, *evidence['paths']]
    frozen = freeze_phase(run, 'accelerated_execution', paths, dict(protocol=protocol))
    verify_phase(frozen)
    try:
        with training_backend(policy):
            return original.run_queue(run, student_steps, input_steps)
    finally:
        verify_phase(frozen)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--worker-threads', type=int, default=4)
    args = parser.parse_args()
    run_accelerated(args.run_dir, workers=args.workers, worker_threads=args.worker_threads)
