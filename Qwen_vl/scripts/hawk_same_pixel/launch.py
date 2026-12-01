"""Freeze this run and supervise a single A40 worker from the snapshot."""

from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_repair.common import ROOT, append, read, save, sha, status, verify_freeze

from .protocol import HARD_SECONDS, PROTOCOL, PYTHON, QUEUE_SECONDS, RUN, expected, inspect_manifest


PREVIOUS = ROOT / 'Qwen_vl/outputs/rres_resolution_abc/run_20261122'
PREVIOUS_FREEZE_SHA = '8211f13824c91d16a9fc219f094ff8d8df390f50a38959f72fe0cef7b9d5362d'
RUNTIME_FILES = (
    'model/pruner.py',
    *(f'scripts/hawk_full/{name}.py' for name in ('analyze_full', 'engine', 'resources', 'storage', 'variants')),
    'scripts/rres_repair/common.py', 'scripts/rres_repair/telemetry.py',
    'scripts/rres_resolution_abc/worker.py',
)


def fingerprint(path, known_sha=None):
    return {'path': str(path), 'size': path.stat().st_size, 'sha256': known_sha or sha(path)}


def prepare(run):
    if any((run / name).exists() for name in ('freeze.json', 'snapshot', 'requests.sqlite', 'launch.json')):
        raise FileExistsError('Existing attempt preserved')
    items, _, _ = inspect_manifest(run)
    manifest = read(run / 'data/manifest.json')
    prep = read(run / 'data/preparation_audit.json')
    if not read(run / 'cpu_gates.json')['passed']:
        raise ValueError('CPU input gate is required')
    prior = PREVIOUS / 'freeze.json'
    if sha(prior) != PREVIOUS_FREEZE_SHA or read(PREVIOUS / 'status.json')['stage'] != 'complete':
        raise ValueError('Pinned predecessor evidence changed')
    inherited = {record['path']: record for record in read(prior)['files']}
    entries = {name: record for name, record in inherited.items()
               if record.get('roles') and record['roles'] != ['full_data']}
    entries[str(prior)] = fingerprint(prior, PREVIOUS_FREEZE_SHA)

    snapshot = run / 'snapshot'
    copies = {}
    for relative in RUNTIME_FILES:
        source = PREVIOUS / 'snapshot/Qwen_vl' / relative
        if sha(source) != inherited[str(source)]['sha256']:
            raise ValueError(f'Frozen runtime file changed: {source}')
        copies[source] = snapshot / 'Qwen_vl' / relative
    for source in Path(__file__).parent.glob('*.py'):
        copies[source] = snapshot / source.relative_to(ROOT)
    for source in (PROTOCOL, ROOT / 'AGENTS.md', ROOT / 'docs/RESEARCH_CURRENT.md'):
        copies[source] = snapshot / 'navigation' / source.relative_to(ROOT)
    for source, target in copies.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        entries[str(target)] = fingerprint(target)

    for row in items.values():
        path = Path(row['image_path'])
        prior_row = entries.get(str(path))
        if prior_row and prior_row['sha256'] != row['image_sha256']:
            raise ValueError(f'Conflicting source image hashes: {path}')
        entries[str(path)] = fingerprint(path, row['image_sha256'])
    # Some original tables are large. File hashes produced during preparation
    # are reused here and independently verified before starting the worker.
    for dependency in manifest['dependency_paths']:
        if isinstance(dependency, str):
            path, digest = Path(dependency), None
        else:
            path, digest = Path(dependency['path']), dependency.get('sha256')
        entries[str(path)] = fingerprint(path, digest or prep['sources'].get(str(path)))
    for path in sorted((run / 'data').glob('*.json')) + [run / 'cpu_gates.json']:
        entries[str(path)] = fingerprint(path)
    save(run / 'freeze.json', {
        'schema': 1, 'files': [entries[name] for name in sorted(entries)],
        'predecessor_runtime_sha256': PREVIOUS_FREEZE_SHA,
        'expected_default': expected(), 'expected_with_latency_match': expected(latency_confirmed=True),
        'model_weight_verification': 'inherited previous byte hashes, current file size and modification time',
    })
    digest = verify_freeze(run)
    status(run, 'prepared', freeze_sha256=digest, dependencies=len(entries), expected=expected())
    print(f'Frozen {len(entries)} files: {digest}', flush=True)


def interrupt(signum, _frame):
    raise InterruptedError(f'Supervisor received signal {signum}')


def supervise(run):
    launch_file = run / 'launch.json'
    snapshot = run / 'snapshot/Qwen_vl'
    child = None
    with (run / 'queue.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if launch_file.exists() or (run / 'requests.sqlite').exists():
            raise FileExistsError('Existing attempt preserved')
        row = {'supervisor_pid': os.getpid(), 'queued_unix': time.time()}

        def publish(stage, **fields):
            row.update(stage=stage, **fields)
            save(launch_file, row)

        try:
            signal.signal(signal.SIGTERM, interrupt)
            signal.signal(signal.SIGINT, interrupt)
            publish('verifying')
            digest = verify_freeze(run)
            publish('waiting_gpu', freeze_sha256=digest)
            status(run, 'waiting_gpu', freeze_sha256=digest, expected=expected())
            wait_clear(GPU(), owner=-1, deadline=time.time() + QUEUE_SECONDS,
                       minimum_free_bytes=25 * 2**30, allow_ollama_unload=False,
                       on_observation=lambda sample: append(run / 'gpu_wait.jsonl', sample))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONUTF8='1', TOKENIZERS_PARALLELISM='false',
                       OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONPATH=str(snapshot))
            command = [str(PYTHON), '-B', '-u', '-m', 'scripts.hawk_same_pixel.worker', '--run', str(run)]
            with (run / 'worker.log').open('xb', buffering=0) as log:
                child = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            publish('running', worker_pid=child.pid, command=command, started_unix=time.time())
            result = child.wait(timeout=HARD_SECONDS)
            state = read(run / 'status.json')
            publish('worker_exited', worker_exit_code=result, worker_status=state, worker_finished_unix=time.time())
            if result or state['stage'] != 'complete' or state['count'] != expected(latency_confirmed=state['latency_confirmed']):
                raise RuntimeError(f'GPU worker failed to complete the frozen plan: {result}')
            publish('analyzing')
            analysis = [str(PYTHON), '-B', '-m', 'scripts.hawk_same_pixel.analyze', '--run-dir', str(run)]
            with (run / 'report.log').open('xb', buffering=0) as log:
                subprocess.run(analysis, cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=180)
            publish('complete', exit_code=0, finished_unix=time.time())
        except BaseException as error:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=10)
            publish('failed', error=repr(error), traceback=traceback.format_exc(), finished_unix=time.time())
            raise


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'supervise'))
    parser.add_argument('--run', type=Path, default=RUN)
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else supervise)(args.run.resolve())
