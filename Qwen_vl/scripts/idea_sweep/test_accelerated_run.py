from copy import deepcopy
import json
from pathlib import Path

import pytest

from scripts.idea_sweep import accelerated_run, train_queue


def test_backend_passes_registered_algorithm_arguments_and_restores_after_failure(monkeypatch):
    previous = train_queue.train_all
    seen = []

    def execute(*args, **kwargs):
        seen.append((args, kwargs))
        return {'jobs': {}}

    monkeypatch.setattr(accelerated_run.parallel_training, 'train_all_parallel', execute)
    with pytest.raises(RuntimeError):
        with accelerated_run.training_backend(dict(workers=2, gpu_features=True)):
            result = train_queue.train_all('run', steps=900, variants=('alias_consensus',))
            assert result == {'jobs': {}}
            raise RuntimeError('queue error')
    assert train_queue.train_all is previous
    assert seen == [(('run',), dict(steps=900, variants=('alias_consensus',), workers=2, gpu_features=True))]


def test_execution_backend_cannot_override_explicit_algorithm_or_policy_arguments(monkeypatch):
    previous = train_queue.train_all
    with accelerated_run.training_backend(dict(workers=2)):
        with pytest.raises(ValueError, match='override'):
            train_queue.train_all('run', workers=3)
    assert train_queue.train_all is previous


@pytest.mark.parametrize('kwargs', [dict(workers=3), dict(worker_threads=8),
    dict(student_steps=1800), dict(input_steps=600)])
def test_only_registered_execution_and_update_counts_are_allowed(tmp_path, kwargs):
    with pytest.raises(ValueError):
        accelerated_run.run_accelerated(tmp_path, **kwargs)


@pytest.fixture
def benchmark_evidence(tmp_path, monkeypatch):
    """Artificial receipts exercise the gate only; they are not experiment evidence."""
    sources = {name: 'frozen_' + name for name in (
        'train_queue.py', 'student.py', 'student_training.py', 'models.py')}
    source_hash = train_queue._digest(sources)
    cache_hash = 'verified_complete_cache'
    entries = [dict(item_id=str(i), role='fit' if i < 144 else 'val') for i in range(180)]
    ledger = dict(source_code_hash=source_hash, source_cache_hash=cache_hash, jobs={})
    references = {}
    records = []
    for seed in (11, 23, 37):
        checkpoint = tmp_path / 'checkpoints' / f'trainfullbag__seed_{seed}.pt'
        checkpoint.parent.mkdir(exist_ok=True)
        checkpoint.write_bytes(f'CPU gate fixture for historical seed {seed}'.encode())
        checksum = train_queue._sha(checkpoint)
        key = f'trainfullbag__seed_{seed}'
        references[key] = dict(path=str(checkpoint), sha256=checksum, seed=seed)
        ledger['jobs'][key] = dict(status='trained', checkpoint=str(checkpoint), checkpoint_sha256=checksum)
        records.append(dict(seed=seed, checkpoint_identical=True, reference_sha=checksum,
                            rows=180, role_counts={'fit': 144, 'val': 36}))
    measurements = [dict(placement=name, checkpoint_identical=True) for name in ('lru', 'cpu', 'gpu')]
    small = dict(status='PASS', frozen_sources=sources, source_cache_hash=cache_hash,
        steps=32, batch_size=4, threads=4, parallel={'checkpoint_identical': True},
        variants={name: dict(status='PASS', measurements=deepcopy(measurements)) for name in (
            'trainfullbag', 'alias_consensus', 'equivariant', 'role_options',
            'budget_conditioned', 'reliable_teacher')})
    full = dict(status='PASS', frozen_sources=sources, source_cache_hash=cache_hash,
        steps=900, batch_size=4, budget=256, validation_every=100, seeds=[11, 23, 37],
        rows=180, fit_rows=144, val_rows=36, learner='trainfullbag', gpu_features=True,
        workers=2, checkpoint_identical=True, reference_checkpoints=references,
        serial=deepcopy(records), parallel=deepcopy(records), throughput_ratio=1.5,
        execution_cache_sha256=train_queue._sha(Path(accelerated_run.__file__).with_name('execution_cache.py')))
    paths = dict(small=tmp_path / 'analysis/execution_benchmark/result.json',
                 full=tmp_path / 'analysis/full_execution_benchmark/result.json',
                 ledger=tmp_path / 'training/ledger.json')
    data = dict(run=tmp_path, small=small, full=full, ledger=ledger,
                entries=entries, cache_hash=cache_hash, source_hash=source_hash, paths=paths,
                verified_phases=[])
    def save():
        for name, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data[name]))
    data['save'] = save
    save()
    for phase in ('execution_benchmark', 'full_execution_benchmark'):
        (tmp_path / f'freeze_{phase}.json').write_text(json.dumps(dict(marker=phase, files={})))
    monkeypatch.setattr(accelerated_run.parallel_training, '_sources', lambda: (sources, source_hash, []))
    monkeypatch.setattr(train_queue, '_cache_index', lambda run: (entries, cache_hash, None))
    monkeypatch.setattr(accelerated_run, 'verify_phase', lambda value: data['verified_phases'].append(value['marker']))
    return data


def test_complete_three_seed_benchmarks_match_current_cache_and_actual_reference_files(benchmark_evidence):
    data = benchmark_evidence
    evidence = accelerated_run.validated_benchmarks(data['run'])
    assert evidence['source_code_hash'] == data['source_hash']
    assert evidence['full']['seeds'] == [11, 23, 37]
    assert evidence['paths'] == [data['paths']['small'], data['paths']['full']]
    assert data['verified_phases'] == ['execution_benchmark', 'full_execution_benchmark']


@pytest.mark.parametrize('defect,error', [
    ('missing_seed', 'Every seed must complete both'),
    ('shortened_training', 'registered 180-row, three-seed jobs'),
    ('false_reference', 'reference differs from an original completed checkpoint'),
    ('false_mode_comparison', 'lacks exact original-checkpoint equivalence'),
    ('changed_current_cache', 'current complete training cache/ledger'),
])
def test_pass_flags_cannot_hide_incomplete_or_unmatched_benchmark_evidence(benchmark_evidence, monkeypatch, defect, error):
    data = benchmark_evidence
    if defect == 'missing_seed':
        data['full']['parallel'].pop()
    elif defect == 'shortened_training':
        data['full']['steps'] = 32
    elif defect == 'false_reference':
        data['full']['reference_checkpoints']['trainfullbag__seed_23']['sha256'] = 'invented_reference'
    elif defect == 'false_mode_comparison':
        data['full']['serial'][0]['reference_sha'] = 'different_checkpoint'
    elif defect == 'changed_current_cache':
        monkeypatch.setattr(train_queue, '_cache_index', lambda run: (data['entries'], 'different_live_cache', None))
    data['save']()
    with pytest.raises(ValueError, match=error):
        accelerated_run.validated_benchmarks(data['run'])
    assert data['verified_phases'] == []


def test_reference_bytes_must_still_match_both_ledger_and_benchmark(benchmark_evidence):
    data = benchmark_evidence
    reference = data['full']['reference_checkpoints']['trainfullbag__seed_37']
    Path(reference['path']).write_bytes(b'changed after successful benchmark')
    with pytest.raises(ValueError, match='reference differs from an original completed checkpoint'):
        accelerated_run.validated_benchmarks(data['run'])
