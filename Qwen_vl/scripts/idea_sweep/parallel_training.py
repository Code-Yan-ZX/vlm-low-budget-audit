"""Parallel execution of the frozen cached trainer, with one publishing owner.

The legacy trainer, data, arithmetic, job configs and source hashes are retained.
Only CPU cache residency and scheduling change. Each spawned worker writes its
own staging directory; the coordinator alone publishes checkpoints and ledger.
The host must stop the legacy serial coordinator before entering this API.
This function joins all workers before returning, including on job failures.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import ctypes
import fcntl
import gc
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time
import traceback
import uuid

import torch

from . import train_queue as legacy
from .execution_cache import materialize_rows
from .student_training import VARIANT_ALIASES, train_cached_variant


_VERIFIED_CACHE_FILES = {}


def _backend_state():
    return dict(float32_matmul_precision=torch.get_float32_matmul_precision(),
        cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled())


def _sources():
    queue = Path(legacy.__file__).resolve()
    paths = [queue, queue.with_name('student.py'), queue.with_name('student_training.py'),
             queue.parents[1] / 'paired_pruning/models.py']
    values = {p.name: legacy._sha(p) for p in paths}
    return values, legacy._digest(values), [{'path': str(p), 'sha256': values[p.name]} for p in paths]


@contextmanager
def _coordinator_lock(run):
    path = run / 'training/parallel_coordinator.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another parallel coordinator owns this training ledger') from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class _LedgerWriter:
    def __init__(self, path):
        self.path = path
        self.expected = legacy._sha(path) if path.exists() else None

    def save(self, ledger):
        actual = legacy._sha(self.path) if self.path.exists() else None
        if actual != self.expected:
            raise RuntimeError('Training ledger changed by another writer; stop the legacy coordinator first')
        legacy._atomic_json(self.path, ledger)
        self.expected = legacy._sha(self.path)


def _worker_init(threads, interop_threads, owner_pid, backend):
    # No decoder/model loading occurs in this process. Separate processes also
    # keep each trainer's global torch seed isolated from the other jobs.
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(interop_threads)
    torch.backends.cuda.matmul.allow_tf32 = backend['cuda_matmul_allow_tf32']
    torch.set_float32_matmul_precision(backend['float32_matmul_precision'])
    torch.backends.cudnn.allow_tf32 = backend['cudnn_allow_tf32']
    torch.backends.cudnn.benchmark = backend['cudnn_benchmark']
    torch.backends.cudnn.deterministic = backend['cudnn_deterministic']
    torch.use_deterministic_algorithms(backend['deterministic_algorithms'], warn_only=backend['deterministic_warn_only'])
    if _backend_state() != backend:
        raise RuntimeError('Spawned worker numerical backend settings differ from the coordinator')
    if sys.platform.startswith('linux'):
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            raise OSError(ctypes.get_errno(), 'Could not bind worker lifetime to its coordinator')
        if os.getppid() != owner_pid:
            raise RuntimeError('Coordinator exited before worker initialization')


def _check_files_once(files):
    for item in files:
        path = Path(item['path'])
        stat = path.stat()
        identity = (item['sha256'], stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if _VERIFIED_CACHE_FILES.get(str(path)) == identity:
            continue
        if legacy._sha(path) != item['sha256']:
            raise ValueError(f'Worker cache SHA mismatch: {path}')
        _VERIFIED_CACHE_FILES[str(path)] = identity


def _worker_train(task_path, task_sha256):
    """A worker may only write inside the unique task staging directory."""
    task_path = Path(task_path)
    if legacy._sha(task_path) != task_sha256:
        raise ValueError('Worker task envelope changed')
    task = json.loads(task_path.read_text())
    stage = task_path.parent
    receipt_path = stage / 'receipt.json'
    receipt = dict(schema='parallel_student_receipt_v1', identity=task['identity'],
        task_sha256=task_sha256, worker_pid=os.getpid(), coordinator_pid=task['coordinator_pid'],
        actual_worker_threads=torch.get_num_threads(), actual_worker_interop_threads=torch.get_num_interop_threads(),
        actual_numerical_backend=_backend_state(),
        started=legacy._now(), source_files=task['source_files'],
        cache_files_sha256=legacy._digest(task['cache_files']))
    try:
        if legacy._sha(Path(__file__)) != task['executor_sha256']:
            raise ValueError('Worker executor source changed')
        if legacy._sha(Path(__file__).with_name('execution_cache.py')) != task['execution_cache_sha256']:
            raise ValueError('Worker execution cache source changed')
        for item in task['source_files']:
            if legacy._sha(Path(item['path'])) != item['sha256']:
                raise ValueError('Worker frozen training source changed')
        _check_files_once(task['cache_files'])
        started = time.perf_counter()
        rows, cache_audit = materialize_rows(task['entries'], device=task['device'],
            gpu_features=task['gpu_features'], max_cpu_bytes=task['max_cpu_bytes'],
            max_gpu_bytes=task['max_gpu_bytes'])
        receipt['resident_load_seconds'] = time.perf_counter() - started
        receipt['resident_rows'] = len(rows)
        receipt['cache_audit'] = cache_audit
        config = task['identity']['config']
        started = time.perf_counter()
        checkpoint = train_cached_variant(rows, task['learner'], seed=config['seed'],
            steps=config['steps'], batch_size=config['batch_size'], budget=config['budget'],
            device=task['device'], lr=config['lr'], validation_every=config['validation_every'],
            model_config=config['model_config'], cache_size=max(1, len(rows)))
        if str(task['device']).startswith('cuda'):
            torch.cuda.synchronize(torch.device(task['device']))
        receipt['training_seconds'] = time.perf_counter() - started
        _check_files_once(task['cache_files'])
        checkpoint['metadata'].update(source_cache_hash=config['source_cache_hash'],
            source_code_hash=config['source_code_hash'], roster_sha256=config['roster_sha256'],
            queue_variant=task['variant'], matched_control=task.get('matched_control'),
            acquisition=task.get('acquisition', {}), subset_audit=task.get('subset_audit'))
        destination = stage / 'checkpoint.pt'
        legacy._atomic_torch(destination, checkpoint)
        receipt.update(status='complete', checkpoint='checkpoint.pt', checkpoint_sha256=legacy._sha(destination),
            selected_step=checkpoint['selected_step'], validation_loss=checkpoint['validation_loss'])
        del checkpoint, rows
        gc.collect()
    except Exception:
        receipt.update(status='failed', error=traceback.format_exc())
    receipt['completed'] = legacy._now()
    legacy._atomic_json(receipt_path, receipt)
    return str(receipt_path)


def _copy_atomic(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with source.open('rb') as incoming, tempfile.NamedTemporaryFile('wb', dir=destination.parent,
                prefix=destination.name + '.', delete=False) as outgoing:
            temporary = Path(outgoing.name)
            shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
            outgoing.flush(); os.fsync(outgoing.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _identity(key, config, execution_hash):
    return dict(job=key, config_hash=legacy._digest(config), config=config,
                source_cache_hash=config['source_cache_hash'], source_code_hash=config['source_code_hash'],
                roster_sha256=config['roster_sha256'], execution_hash=execution_hash)


def _load_receipt(path, identity, run):
    stage_root = (run / 'parallel_training/staging').resolve()
    path = path.resolve()
    if not path.is_relative_to(stage_root):
        raise ValueError('Staging receipt is outside the execution staging root')
    receipt = json.loads(path.read_text())
    if receipt.get('schema') != 'parallel_student_receipt_v1' or receipt.get('identity') != identity:
        raise ValueError('Staging job/config/cache/source/roster/execution identity mismatch')
    task_path = path.parent / 'task.json'
    if legacy._sha(task_path) != receipt.get('task_sha256'):
        raise ValueError('Staging task SHA mismatch')
    task = json.loads(task_path.read_text())
    if task['identity'] != identity or legacy._digest(task['cache_files']) != receipt['cache_files_sha256']:
        raise ValueError('Staging cache provenance mismatch')
    if task['source_files'] != receipt['source_files']:
        raise ValueError('Staging source provenance mismatch')
    if receipt.get('status') not in ('failed', 'complete'):
        raise ValueError('Staging receipt lacks a terminal worker status')
    return receipt, task


def _publish_receipt(path, identity, job, run, sources, index_sha256):
    receipt, task = _load_receipt(path, identity, run)
    if receipt['status'] == 'failed':
        job.update(status='failed', error=receipt['error'], completed=receipt['completed'],
                   staging_receipt=str(path), execution_hash=identity['execution_hash'])
        return
    current, source_hash, source_files = _sources()
    if current != sources or source_hash != identity['source_code_hash'] or task['source_files'] != source_files:
        raise ValueError('Frozen training source changed before checkpoint publication')
    if legacy._sha(Path(__file__)) != task['executor_sha256'] or legacy._sha(
            Path(__file__).with_name('execution_cache.py')) != task['execution_cache_sha256']:
        raise ValueError('Execution source changed before checkpoint publication')
    if legacy._sha(run / 'cache/index.json') != index_sha256:
        raise ValueError('Cache index changed before checkpoint publication')
    source = path.parent / receipt.get('checkpoint', '')
    if source.resolve() != (path.parent / 'checkpoint.pt').resolve() or not source.is_file():
        raise ValueError('Worker checkpoint path is invalid')
    if legacy._sha(source) != receipt.get('checkpoint_sha256'):
        raise ValueError('Worker checkpoint SHA mismatch')
    checkpoint = torch.load(source, map_location='cpu', weights_only=True)
    config = identity['config']
    metadata = checkpoint.get('metadata', {})
    expected = dict(source_cache_hash=config['source_cache_hash'], source_code_hash=config['source_code_hash'],
                    roster_sha256=config['roster_sha256'], queue_variant=job['variant'],
                    steps=config['steps'], batch_size=config['batch_size'], target_budget=config['budget'])
    if checkpoint.get('kind') != 'selected_idea_student' or checkpoint.get('seed') != config['seed']:
        raise ValueError('Worker checkpoint kind or seed mismatch')
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError('Worker checkpoint metadata disagrees with the frozen job')
    if len(checkpoint.get('train_history', [])) != config['steps'] or not 1 <= checkpoint.get('selected_step', 0) <= config['steps']:
        raise ValueError('Worker checkpoint did not complete the frozen update count')
    destination = run / 'checkpoints' / (identity['job'] + '.pt')
    if destination.exists() and legacy._sha(destination) != receipt['checkpoint_sha256']:
        orphan = run / 'parallel_training/uncommitted_checkpoints' / (identity['job'] + '__' + uuid.uuid4().hex + '.pt')
        orphan.parent.mkdir(parents=True, exist_ok=True)
        destination.replace(orphan)
        job['replaced_uncommitted_checkpoint'] = str(orphan)
    if not destination.exists():
        _copy_atomic(source, destination)
    if legacy._sha(destination) != receipt['checkpoint_sha256']:
        raise ValueError('Published checkpoint SHA mismatch')
    job.update(status='trained', checkpoint=str(destination), checkpoint_sha256=receipt['checkpoint_sha256'],
        selected_step=checkpoint['selected_step'], validation_loss=checkpoint['validation_loss'],
        train_history=checkpoint['train_history'], validation_history=checkpoint['validation_history'],
        metadata=metadata, completed=receipt['completed'], staging_receipt=str(path),
        execution_hash=identity['execution_hash'], worker_pid=receipt['worker_pid'],
        publisher_pid=os.getpid(), cache_audit=receipt.get('cache_audit'),
        resident_load_seconds=receipt.get('resident_load_seconds'), training_seconds=receipt.get('training_seconds'))


def train_all_parallel(run_dir, device='cuda:0', steps=900, seeds=(11, 23, 37), *,
        variants=None, budget=256, batch_size=4, validation_every=100,
        model_config=None, lr=3e-4, continue_on_error=True, progress=None,
        workers=2, worker_threads=4, worker_interop_threads=1,
        gpu_features=False, max_cpu_bytes=None, max_gpu_bytes=None):
    """Use the legacy ledger/config protocol; change only execution scheduling.

    Existing completed checkpoints retain their exact path, bytes, config hash,
    source hash and ledger entry. The new executor has separate provenance.
    All input rows remain ordinary CPU tensors until the frozen batch builder
    moves them. No decoder is loaded. The caller must own GPU scheduling and
    must not run the legacy serial writer concurrently with this coordinator.
    """
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 1
           for v in (workers, worker_threads, worker_interop_threads)):
        raise ValueError('Positive integer workers and per-worker thread counts are required')
    run = Path(run_dir).resolve(); run.mkdir(parents=True, exist_ok=True)
    with _coordinator_lock(run):
        return _coordinate(run, device, steps, seeds, variants=variants, budget=budget,
            batch_size=batch_size, validation_every=validation_every, model_config=model_config, lr=lr,
            continue_on_error=continue_on_error, progress=progress, workers=workers,
            worker_threads=worker_threads, worker_interop_threads=worker_interop_threads,
            gpu_features=gpu_features, max_cpu_bytes=max_cpu_bytes, max_gpu_bytes=max_gpu_bytes)


def _coordinate(run, device, steps, seeds, *, variants, budget, batch_size, validation_every,
                model_config, lr, continue_on_error, progress, workers, worker_threads, worker_interop_threads,
                gpu_features, max_cpu_bytes, max_gpu_bytes):
    ledger_path = run / 'training/ledger.json'
    writer = _LedgerWriter(ledger_path)
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else dict(format_version=1, jobs={})
    variants = tuple(legacy.DEFAULT_VARIANTS if variants is None else variants)
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('seeds must be a nonempty unique sequence')
    entries, cache_hash, cache_pending = legacy._cache_index(run)
    sources, source_hash, source_files = _sources()
    completed = any(job.get('status') == 'trained' for job in ledger['jobs'].values())
    if completed and (ledger.get('source_cache_hash') != cache_hash or ledger.get('source_code_hash') != source_hash):
        raise ValueError('cache or student source changed after completed training; use a new run')
    for key, job in ledger['jobs'].items():
        if job.get('status') != 'trained':
            continue
        checkpoint = Path(job['checkpoint'])
        if legacy._digest(job['config']) != job['config_hash'] or not checkpoint.is_file() or legacy._sha(checkpoint) != job['checkpoint_sha256']:
            raise ValueError(f'completed checkpoint/config changed: {key}')
        if job['config']['source_cache_hash'] != cache_hash or job['config']['source_code_hash'] != source_hash:
            raise ValueError(f'completed checkpoint provenance changed: {key}')
    index_path = run / 'cache/index.json'
    index_sha = legacy._sha(index_path) if index_path.exists() else None
    cache_files = {entry['path']: dict(path=entry['path'], sha256=entry.get('sha256') or legacy._sha(Path(entry['path'])))
                   for entry in entries}
    # cache_index has already fully hashed every payload; use the verified
    # checksums as worker attestations without editing or rehashing inputs.
    ledger.update(source_cache_hash=cache_hash, source_code_hash=source_hash, sources=sources,
        updated=legacy._now(), device=str(device), requested_seeds=list(seeds), scope='training_only_QA_unmeasured')
    protocol = dict(schema='parallel_student_execution_v1', executor_source_sha256=legacy._sha(Path(__file__)),
        execution_cache_sha256=legacy._sha(Path(__file__).with_name('execution_cache.py')),
        legacy_source_code_hash=source_hash, source_cache_hash=cache_hash, start_method='spawn',
        workers=workers, worker_threads=worker_threads, worker_interop_threads=worker_interop_threads,
        cache_policy='materialize_rows per job; frozen batch builder; teacher/alias pooling stays CPU',
        gpu_features=bool(gpu_features), max_cpu_bytes=max_cpu_bytes, max_gpu_bytes=max_gpu_bytes,
        numerical_backend=_backend_state(),
        device=str(device), torch_version=str(torch.__version__), python_version=sys.version,
        native_inference='none; all workers joined before returning')
    execution_hash = legacy._digest(protocol)
    execution_dir = run / 'parallel_training/executions' / execution_hash
    protocol_path = execution_dir / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError('Execution protocol changed')
    if not protocol_path.exists():
        legacy._atomic_json(protocol_path, protocol)
    summary = dict(schema='parallel_student_coordinator_v1', execution_hash=execution_hash,
        coordinator_pid=os.getpid(), started=legacy._now(), status='running',
        reused_checkpoints=[], recovered_staging=[], submitted=[], worker_receipts=[])
    summaries = legacy._inspect_entries(entries) if entries else []
    specs = legacy._job_specs(run, summaries, variants) if summaries else [
        dict(name=variant, learner=VARIANT_ALIASES.get(variant, variant), entries=[], pending=cache_pending)
        for variant in variants]
    ready = []
    for spec in specs:
        pending = legacy._preflight(spec)
        roster = [{key: entry[key] for key in ('path', 'role', 'parent_id', 'item_id', 'variant_view', 'field_overrides') if key in entry}
                  for entry in spec['entries']]
        for seed in seeds:
            key = f'{spec["name"]}__seed_{seed}'
            config = dict(seed=seed, steps=steps, batch_size=batch_size, budget=budget, lr=lr,
                validation_every=validation_every, model_config=dict(model_config or {}),
                source_cache_hash=cache_hash, source_code_hash=source_hash,
                roster_sha256=legacy._digest(roster), acquisition_sha256=spec.get('roster_sha256'))
            config_hash = legacy._digest(config)
            previous = ledger['jobs'].get(key, {})
            if previous.get('status') == 'trained':
                if previous['config_hash'] != config_hash:
                    raise ValueError(f'completed checkpoint/config changed: {key}')
                summary['reused_checkpoints'].append(key)
                continue
            job = dict(variant=spec['name'], learner=spec['learner'], seed=seed,
                config_hash=config_hash, config=config, budget=budget, source_cache_hash=cache_hash,
                roster=roster, matched_control=spec.get('matched_control'), subset_audit=spec.get('subset_audit'),
                updated=legacy._now())
            ledger['jobs'][key] = job
            if pending:
                job.update(status='pending_input', reason=pending)
                if progress: progress(job=key, status='pending_input', reason=pending)
                continue
            identity = _identity(key, config, execution_hash)
            stage_parent = run / 'parallel_training/staging' / key / config_hash / execution_hash
            recovered = False
            for receipt_path in sorted(stage_parent.glob('*/receipt.json')):
                receipt, _ = _load_receipt(receipt_path, identity, run)
                if receipt['status'] != 'complete':
                    continue
                _publish_receipt(receipt_path, identity, job, run, sources, index_sha)
                summary['recovered_staging'].append(key)
                recovered = True
                if progress: progress(job=key, status=job['status'])
                break
            if recovered:
                continue
            job.update(status='queued', execution_hash=execution_hash)
            stage = stage_parent / uuid.uuid4().hex
            task = dict(schema='parallel_student_task_v1', identity=identity, coordinator_pid=os.getpid(),
                executor_sha256=protocol['executor_source_sha256'], entries=spec['entries'],
                execution_cache_sha256=protocol['execution_cache_sha256'],
                variant=spec['name'], learner=spec['learner'], matched_control=spec.get('matched_control'),
                acquisition=spec.get('acquisition', {}), subset_audit=spec.get('subset_audit'),
                device=str(device), source_files=source_files, gpu_features=bool(gpu_features),
                max_cpu_bytes=max_cpu_bytes, max_gpu_bytes=max_gpu_bytes,
                cache_files=[cache_files[path] for path in sorted({entry['path'] for entry in spec['entries']})])
            task_path = stage / 'task.json'
            legacy._atomic_json(task_path, task)
            ready.append((key, task_path, legacy._sha(task_path), identity))
    writer.save(ledger)
    state_path = execution_dir / 'state.json'
    legacy._atomic_json(state_path, summary)
    first_failure = None
    try:
        if ready:
            context = multiprocessing.get_context('spawn')
            with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                    initializer=_worker_init, initargs=(worker_threads, worker_interop_threads, os.getpid(), protocol['numerical_backend'])) as pool:
                remaining = iter(ready)
                active = {}
                def submit_next():
                    item = next(remaining, None)
                    if item is None:
                        return False
                    key, task_path, task_sha, identity = item
                    job = ledger['jobs'][key]
                    job.update(status='running', started=legacy._now())
                    writer.save(ledger)
                    if progress: progress(job=key, status='running')
                    try:
                        future = pool.submit(_worker_train, str(task_path), task_sha)
                    except Exception:
                        job.update(status='failed', error=traceback.format_exc(), completed=legacy._now())
                        writer.save(ledger)
                        raise
                    active[future] = item
                    summary['submitted'].append(key)
                    legacy._atomic_json(state_path, summary)
                    return True
                for _ in range(min(workers, len(ready))):
                    submit_next()
                while active:
                    done, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in done:
                        key, task_path, _, identity = active.pop(future)
                        job = ledger['jobs'][key]
                        try:
                            returned = Path(future.result()).resolve()
                            expected = (task_path.parent / 'receipt.json').resolve()
                            if returned != expected:
                                raise ValueError('Worker returned an unexpected receipt path')
                            _publish_receipt(returned, identity, job, run, sources, index_sha)
                            summary['worker_receipts'].append(str(returned))
                        except Exception:
                            job.update(status='failed', error=traceback.format_exc(), completed=legacy._now())
                        if job['status'] == 'failed' and first_failure is None:
                            first_failure = job.get('error', 'worker failed')
                        writer.save(ledger)
                        if progress: progress(job=key, status=job['status'])
                        legacy._atomic_json(state_path, summary)
                        if first_failure is None or continue_on_error:
                            try:
                                submit_next()
                            except Exception:
                                # A broken process pool cannot accept more
                                # jobs. Their queued status remains resumable.
                                if not continue_on_error:
                                    raise
                                first_failure = first_failure or traceback.format_exc()
        statuses = [job['status'] for job in ledger['jobs'].values()]
        ledger.update(updated=legacy._now(), status='trained' if statuses and all(s == 'trained' for s in statuses) else 'partial',
                      counts={s: statuses.count(s) for s in sorted(set(statuses))})
        writer.save(ledger)
        summary.update(status=ledger['status'], completed=legacy._now(), counts=ledger['counts'])
        legacy._atomic_json(state_path, summary)
    except BaseException:
        summary.update(status='interrupted', error=traceback.format_exc(), completed=legacy._now())
        legacy._atomic_json(state_path, summary)
        raise
    if first_failure is not None and not continue_on_error:
        raise RuntimeError(first_failure)
    return ledger
