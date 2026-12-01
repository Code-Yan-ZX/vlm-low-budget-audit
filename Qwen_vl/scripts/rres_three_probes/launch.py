"""Freeze the isolated experiment and supervise a single exclusive A40 worker."""

from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_repair.common import ROOT, append, read, save, sha, status, verify_freeze

from .protocol import CONFIG, DOC, OUTPUTS, RUN, expected, read_roster


NIGHT = OUTPUTS / 'rres_night_uniform/run_20261120'
FIELD = OUTPUTS / 'rres_field_distill/run_20261122'
SOURCES = ((NIGHT, '0ff7d2d22e9807a2f738ddabd2828ae997059112d871e7607aa5ac9d6b62a51b'),
           (FIELD, '70cf6348f37f07fb19f72e25bfd8603b96f4a11992eddb7a47f64732f1bbcd17'))


def prepare(run):
    snapshot = run / 'snapshot'
    if snapshot.exists() or (run / 'freeze.json').exists():
        raise FileExistsError('Preserving an existing attempt')
    manifest, items = read_roster(run)
    if not read(run / 'cpu_gates.json')['passed']:
        raise ValueError('CPU processor checks did not pass')
    indexes = {}
    for source, digest in SOURCES:
        if sha(source / 'freeze.json') != digest or read(source / 'status.json')['stage'] != 'complete':
            raise ValueError(f'Pinned predecessor changed: {source}')
        indexes[source] = {row['path']: row for row in read(source / 'freeze.json')['files']}
    entries = {path: row for path, row in indexes[NIGHT].items()
               if row.get('roles') and row['roles'] != ['full_data']}

    def add(path):
        path = Path(path)
        entries[str(path)] = {'path': str(path), 'sha256': sha(path), 'size': path.stat().st_size}

    def copy(source, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        add(target)

    old = [
        (NIGHT, 'model/pruner.py'),
        *((NIGHT, f'scripts/hawk_full/{p}.py') for p in ('engine', 'resources', 'storage', 'variants', 'analyze_full')),
        *((NIGHT, f'scripts/rres_repair/{p}.py') for p in ('common', 'telemetry')),
        (FIELD, 'scripts/rres_repair/prepare.py'),
        *((FIELD, f'scripts/rres_field_distill/{p}.py') for p in ('data', 'report', 'protocol')),
    ]
    for run_source, relative in old:
        source = run_source / 'snapshot/Qwen_vl' / relative
        if sha(source) != indexes[run_source][str(source)]['sha256']:
            raise ValueError(f'Old source changed: {source}')
        copy(source, snapshot / 'Qwen_vl' / relative)
    for source in sorted(Path(__file__).parent.glob('*.py')):
        copy(source, snapshot / source.relative_to(ROOT))
    for source in (DOC, ROOT / 'AGENTS.md', ROOT / 'docs/RESEARCH_CURRENT.md'):
        copy(source, snapshot / 'navigation' / source.relative_to(ROOT))
    for source, _ in SOURCES:
        add(source / 'freeze.json')
    for item in items.values():
        source = item['image_path']
        if source not in entries:
            add(source)
        if entries[source]['sha256'] != item['image_sha256']:
            raise ValueError(f'Prepared input bytes changed: {source}')
    for path, digest in read(run / 'data/preparation_audit.json')['previous'].items():
        add(path)
        if entries[path]['sha256'] != digest:
            raise ValueError(f'Prepared sampling source changed: {path}')
    for path in (run / 'data').glob('*.json'):
        add(path)
    for path in run.glob('cpu_*.json'):
        add(path)
    save(run / 'protocol.json', CONFIG)
    add(run / 'protocol.json')
    save(run / 'freeze.json', {'files': [entries[key] for key in sorted(entries)],
                              'expected': expected(manifest) | {'gate': 24}})
    digest = verify_freeze(run)
    status(run, 'prepared', freeze_sha256=digest)
    print(f'Frozen {len(entries)} files, {digest}', flush=True)


def interrupted(signum, _frame):
    raise InterruptedError(f'Supervisor received signal {signum}')


def supervise(run, resume):
    snapshot = run / 'snapshot/Qwen_vl'
    with (run / 'queue.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = sorted(run.glob('launch*.json'))
        if bool(previous) != resume or (resume and read(previous[-1])['stage'] != 'failed'):
            raise ValueError('Run mode does not match preserved prior launch')
        suffix = '' if not previous else f'_{len(previous)+1:03d}'
        launch = run / f'launch{suffix}.json'
        child = None
        row = {'supervisor_pid': os.getpid(), 'queued_unix': time.time()}

        def publish(stage, **fields):
            row.update(stage=stage, **fields)
            save(launch, row)

        try:
            signal.signal(signal.SIGINT, interrupted)
            signal.signal(signal.SIGTERM, interrupted)
            digest = verify_freeze(run)
            publish('waiting_gpu', freeze_sha256=digest)
            status(run, 'waiting_gpu', freeze_sha256=digest)
            wait_clear(GPU(), owner=-1, deadline=time.time()+CONFIG['queue_seconds'],
                       minimum_free_bytes=35 * 2**30, allow_ollama_unload=False,
                       on_observation=lambda item: append(run/'gpu_wait.jsonl', item))
            env = dict(os.environ, PYTHONPATH=str(snapshot), CUDA_VISIBLE_DEVICES='0', PYTHONUTF8='1',
                       TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
            command = [sys.executable, '-B', '-u', '-m', 'scripts.rres_three_probes.worker', '--run', str(run)]
            with (run / f'worker{suffix}.log').open('xb', buffering=0) as log:
                child = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            publish('running', worker_pid=child.pid, command=command, started_unix=time.time(),
                    expected=read(run/'freeze.json')['expected'])
            code = child.wait(timeout=CONFIG['post_load_seconds']+600)
            result = read(run/'status.json')
            publish('gpu_exited', worker_exit_code=code, worker_status=result)
            if code or result['stage'] != 'gpu_complete':
                raise RuntimeError(f'GPU worker failed: {result.get("error", code)}')
            publish('analyzing')
            with (run/f'report{suffix}.log').open('xb', buffering=0) as log:
                subprocess.run([sys.executable, '-B', '-m', 'scripts.rres_three_probes.report', '--run', str(run)],
                               cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
            status(run, 'complete', worker_pid=result['pid'], count=result['count'],
                   post_load_seconds=result['post_load_seconds'], exit_code=0)
            publish('complete', finished_unix=time.time(), exit_code=0)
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
    parser.add_argument('action', choices=('prepare', 'supervise', 'resume'))
    parser.add_argument('--run', default=RUN, type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.run.resolve())
    else:
        supervise(args.run.resolve(), args.action == 'resume')
