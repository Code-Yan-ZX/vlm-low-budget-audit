"""Actual spawned CPU workers; these are execution tests, not QA experiments."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from scripts.idea_sweep import parallel_training as parallel
from scripts.idea_sweep import train_queue as serial
from scripts.idea_sweep.student_training import train_cached_variant
from scripts.idea_sweep.test_train_queue import CONFIG, cache_fixture


def _kwargs(**changes):
    result = dict(device='cpu', steps=8, seeds=(11, 23), variants=('trainfullbag',),
                  budget=4, batch_size=2, validation_every=4, model_config=CONFIG,
                  workers=2, worker_threads=1, worker_interop_threads=1)
    result.update(changes)
    return result


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ledger(run):
    return json.loads((run / 'training/ledger.json').read_text())


@pytest.fixture
def owner_thread_count(request):
    previous = torch.get_num_threads()
    torch.set_num_threads(request.param)
    try:
        yield request.param
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize('owner_thread_count', [1, 4], indirect=True)
def test_actual_spawned_workers_publish_only_through_coordinator_and_legacy_can_resume(tmp_path, owner_thread_count):
    cache_fixture(tmp_path)
    writes = []
    copy = parallel._copy_atomic
    def owner_copy(source, destination):
        writes.append((os.getpid(), destination))
        return copy(source, destination)
    with patch.object(parallel, '_copy_atomic', owner_copy):
        result = parallel.train_all_parallel(tmp_path, **_kwargs(steps=40, validation_every=20))
    assert result['counts'] == {'trained': 2}
    assert len(writes) == 2 and all(pid == os.getpid() for pid, _ in writes)
    assert all(path.parent == tmp_path / 'checkpoints' for _, path in writes)
    worker_pids = set()
    for job in result['jobs'].values():
        assert job['publisher_pid'] == os.getpid() and job['worker_pid'] != os.getpid()
        worker_pids.add(job['worker_pid'])
        receipt = json.loads(Path(job['staging_receipt']).read_text())
        assert receipt['actual_worker_threads'] == receipt['actual_worker_interop_threads'] == 1
        assert receipt['cache_audit']['loaded_from_disk'] == 5
        assert not receipt['cache_audit']['gpu_features']
        assert receipt['identity']['config_hash'] == job['config_hash']
        assert receipt['identity']['source_cache_hash'] == result['source_cache_hash']
        assert receipt['identity']['source_code_hash'] == result['source_code_hash']
        assert _sha(job['checkpoint']) == receipt['checkpoint_sha256']
    assert len(worker_pids) == 2
    entries = serial._cache_index(tmp_path)[0]
    previous = torch.get_num_threads()
    try:
        # CPU reductions can differ bitwise across thread counts. Match the
        # actual worker environment instead of the full suite's ambient state.
        torch.set_num_threads(_kwargs()['worker_threads'])
        expected = train_cached_variant(entries, 'trainfullbag', seed=23, steps=40,
            batch_size=2, budget=4, device='cpu', validation_every=20, model_config=CONFIG)
    finally:
        torch.set_num_threads(previous)
    assert torch.get_num_threads() == owner_thread_count
    selected = torch.load(result['jobs']['trainfullbag__seed_23']['checkpoint'], weights_only=True)
    assert selected['train_history'] == expected['train_history']
    assert selected['validation_history'] == expected['validation_history']
    assert all(torch.equal(value, expected['state_dict'][key]) for key, value in selected['state_dict'].items())
    hashes = {key: job['checkpoint_sha256'] for key, job in result['jobs'].items()}
    with patch.object(parallel, 'ProcessPoolExecutor', side_effect=AssertionError('retrained')):
        resumed = parallel.train_all_parallel(tmp_path, **_kwargs(steps=40, validation_every=20))
    assert hashes == {key: job['checkpoint_sha256'] for key, job in resumed['jobs'].items()}
    with patch.object(serial, 'train_cached_variant', side_effect=AssertionError('legacy retrained')):
        legacy = serial.train_all(tmp_path, 'cpu', 40, (11, 23), variants=('trainfullbag',),
            budget=4, batch_size=2, validation_every=20, model_config=CONFIG)
    assert hashes == {key: job['checkpoint_sha256'] for key, job in legacy['jobs'].items()}


def test_old_serial_checkpoint_is_preserved_and_config_or_cache_changes_are_rejected(tmp_path):
    entries = cache_fixture(tmp_path)
    old = serial.train_all(tmp_path, 'cpu', 8, (11,), variants=('trainfullbag',),
        budget=4, batch_size=2, validation_every=4, model_config=CONFIG)
    original = old['jobs']['trainfullbag__seed_11']
    result = parallel.train_all_parallel(tmp_path, **_kwargs())
    assert result['counts'] == {'trained': 2}
    assert result['jobs']['trainfullbag__seed_11'] == original
    assert _sha(original['checkpoint']) == original['checkpoint_sha256']
    with pytest.raises(ValueError, match='completed checkpoint/config changed'):
        parallel.train_all_parallel(tmp_path, **_kwargs(steps=9))
    path = tmp_path / entries[0]['path']
    with path.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='cache SHA mismatch'):
        parallel.train_all_parallel(tmp_path, **_kwargs())


def test_interruption_after_one_publication_recovers_other_finished_staging_without_retraining(tmp_path):
    cache_fixture(tmp_path)
    def interrupt(**event):
        if event['status'] == 'trained':
            raise RuntimeError('simulated coordinator interruption')
    with pytest.raises(RuntimeError, match='simulated coordinator interruption'):
        parallel.train_all_parallel(tmp_path, progress=interrupt, **_kwargs())
    before = _ledger(tmp_path)
    assert sum(v['status'] == 'trained' for v in before['jobs'].values()) == 1
    receipts = list((tmp_path / 'parallel_training/staging').glob('*/*/*/*/receipt.json'))
    assert len(receipts) == 2 and all(json.loads(p.read_text())['status'] == 'complete' for p in receipts)
    with patch.object(parallel, 'ProcessPoolExecutor', side_effect=AssertionError('staging was retrained')):
        after = parallel.train_all_parallel(tmp_path, **_kwargs())
    assert after['counts'] == {'trained': 2}
    state = json.loads(next((tmp_path / 'parallel_training/executions').glob('*/state.json')).read_text())
    assert len(state['recovered_staging']) == 1


def test_one_worker_failure_does_not_hide_successful_control_or_missing_input(tmp_path):
    entries = cache_fixture(tmp_path)
    for entry in entries:
        path = tmp_path / entry['path']
        row = torch.load(path, weights_only=True)
        row['variant_inputs']['role_options'] = dict(eligible=True,
            question=row['question'], question_content=row['question'][:2],
            option_embeddings=torch.ones(2, 2, 8), option_mask=torch.ones(1, 2, dtype=torch.bool))
        torch.save(row, path); entry['sha256'] = _sha(path)
    (tmp_path / 'cache/index.json').write_text(json.dumps(dict(rows=entries, complete=True)))
    result = parallel.train_all_parallel(tmp_path, **_kwargs(seeds=(11,),
        variants=('role_options', 'trainfullbag', 'contrastive_teacher')))
    assert result['status'] == 'partial'
    assert result['jobs']['role_options__seed_11']['status'] == 'failed'
    assert 'option embedding/mask schema mismatch' in result['jobs']['role_options__seed_11']['error']
    assert result['jobs']['role_options_subset_control__seed_11']['status'] == 'trained'
    assert result['jobs']['trainfullbag__seed_11']['status'] == 'trained'
    assert result['jobs']['contrastive_teacher__seed_11']['status'] == 'pending_input'
    assert not (tmp_path / 'checkpoints/role_options__seed_11.pt').exists()


def test_staging_tamper_is_rejected_and_existing_completed_checkpoint_is_kept(tmp_path):
    cache_fixture(tmp_path)
    result = parallel.train_all_parallel(tmp_path, **_kwargs())
    job = result['jobs']['trainfullbag__seed_23']
    receipt = Path(job['staging_receipt'])
    with (receipt.parent / 'checkpoint.pt').open('ab') as stream:
        stream.write(b'tampered staging')
    Path(job['checkpoint']).unlink()
    job['status'] = 'running'
    (tmp_path / 'training/ledger.json').write_text(json.dumps(result))
    with pytest.raises(ValueError, match='Worker checkpoint SHA mismatch'):
        parallel.train_all_parallel(tmp_path, **_kwargs())
    assert not Path(job['checkpoint']).exists()
    intact = result['jobs']['trainfullbag__seed_11']
    assert _sha(intact['checkpoint']) == intact['checkpoint_sha256']


def test_second_coordinator_cannot_write_ledger_and_missing_cache_stays_pending(tmp_path):
    with parallel._coordinator_lock(tmp_path):
        with pytest.raises(RuntimeError, match='Another parallel coordinator'):
            parallel.train_all_parallel(tmp_path, **_kwargs())
    assert not (tmp_path / 'training/ledger.json').exists()
    with patch.object(parallel, 'ProcessPoolExecutor', side_effect=AssertionError('no cache')):
        pending = parallel.train_all_parallel(tmp_path, **_kwargs())
    assert pending['counts'] == {'pending_input': 2}


def test_cpu_capacity_failure_is_explicit_without_silent_cache_fallback(tmp_path):
    cache_fixture(tmp_path)
    result = parallel.train_all_parallel(tmp_path, **_kwargs(seeds=(11,), max_cpu_bytes=1))
    job = result['jobs']['trainfullbag__seed_11']
    assert job['status'] == 'failed' and 'CacheCapacityError' in job['error']
    assert not (tmp_path / 'checkpoints/trainfullbag__seed_11.pt').exists()
    receipt = json.loads(Path(job['staging_receipt']).read_text())
    task = json.loads((Path(job['staging_receipt']).parent / 'task.json').read_text())
    assert receipt['status'] == 'failed' and task['max_cpu_bytes'] == 1
