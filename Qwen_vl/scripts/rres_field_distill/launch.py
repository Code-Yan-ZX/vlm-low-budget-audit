"""Freeze the new run and supervise the exclusively scheduled GPU worker."""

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

from .protocol import CONFIG, DOCUMENT, ROLES, RUN, load_manifest


PRIOR = ROOT / 'Qwen_vl/outputs/rres_night_uniform/run_20261120'
PRIOR_SHA = '0ff7d2d22e9807a2f738ddabd2828ae997059112d871e7607aa5ac9d6b62a51b'
REPAIR = ROOT / 'Qwen_vl/outputs/rres_repair/run_20261119'
REPAIR_SHA = '0ae82c49d54f49712866930b2287cffd2e94098c45a86013ca94d5d23925f2e7'


def prepare(run):
    snapshot = run / 'snapshot'
    if snapshot.exists() or (run / 'freeze.json').exists():
        raise FileExistsError('Preserving the current frozen attempt')
    manifest, _ = load_manifest(run)
    cpu_gates = read(run / 'cpu_gates.json')
    counts = {role: len(manifest[role]) for role in (*ROLES, 'timing')}
    counts['train_edited'] = sum(bool(row.get('variants')) for row in manifest['train'])
    if not cpu_gates['passed'] or cpu_gates['family_count'] != counts['gate'] + counts['train_edited']:
        raise ValueError('Missing complete CPU field and processor audit')
    for path, digest in ((PRIOR / 'freeze.json', PRIOR_SHA), (REPAIR / 'freeze.json', REPAIR_SHA)):
        if sha(path) != digest:
            raise ValueError(f'Pinned experiment freeze changed: {path}')
    if read(PRIOR / 'status.json')['stage'] != 'complete':
        raise ValueError('Fixed low-resolution runtime reference is incomplete')
    prior = {row['path']: row for row in read(PRIOR / 'freeze.json')['files']}
    repair = {row['path']: row for row in read(REPAIR / 'freeze.json')['files']}
    entries = {path: row for path, row in prior.items()
               if row.get('roles') and row['roles'] != ['full_data']}

    def add(path):
        path = Path(path)
        entries[str(path)] = {'path': str(path), 'sha256': sha(path), 'size': path.stat().st_size}

    def copy(source, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        add(target)

    runtime = ['Qwen_vl/model/pruner.py']
    runtime.extend(f'Qwen_vl/scripts/hawk_full/{name}.py'
                   for name in ('analyze_full', 'engine', 'resources', 'storage', 'variants'))
    runtime.extend(f'Qwen_vl/scripts/rres_repair/{name}.py' for name in ('common', 'telemetry'))
    for prefix, index, paths in (
        (PRIOR, prior, runtime),
        (REPAIR, repair, [f'Qwen_vl/scripts/rres_repair/{name}.py' for name in ('prepare', 'runtime', 'training')]),
    ):
        for relative in paths:
            path = prefix / 'snapshot' / relative
            if sha(path) != index[str(path)]['sha256']:
                raise ValueError(f'Pinned executable source changed: {path}')
            copy(path, snapshot / relative)
    for path in Path(__file__).parent.glob('*.py'):
        copy(path, snapshot / path.relative_to(ROOT))
    for path in (DOCUMENT, ROOT / 'docs/RESEARCH_CURRENT.md', ROOT / 'AGENTS.md'):
        copy(path, snapshot / 'navigation' / path.relative_to(ROOT))
    for parent in (PRIOR, REPAIR):
        add(parent / 'freeze.json')
    for path in (run / 'data').glob('*.json'):
        add(path)
    for path in run.glob('cpu_gate*.json'):
        add(path)
    for role in ROLES:
        for item in manifest[role]:
            for row in (item, *item.get('variants', {}).values()):
                path = Path(row['image_path'])
                if str(path) not in entries:
                    add(path)
                if 'image_sha256' in row and row['image_sha256'] != entries[str(path)]['sha256']:
                    raise ValueError(f'Materialized image differs from data audit: {path}')
    save(run / 'protocol.json', CONFIG)
    add(run / 'protocol.json')
    save(run / 'freeze.json', {'schema': 1, 'counts': counts,
                              'files': [entries[path] for path in sorted(entries)]})
    digest = verify_freeze(run)
    status(run, 'prepared', freeze_sha256=digest, roster=counts)
    print(f'Frozen {len(entries)} dependencies [{digest}]', flush=True)


def interrupt(signum, _frame):
    raise InterruptedError(f'Supervisor received signal {signum}')


def supervise(run, resume=False):
    snapshot = run / 'snapshot/Qwen_vl'
    with (run / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = sorted(run.glob('launch*.json'))
        if bool(records) != resume:
            raise FileExistsError('Use the fresh or explicit resume action for the current attempt')
        if records and read(records[-1])['stage'] != 'failed':
            raise ValueError('Resume is limited to a preserved failed attempt')
        attempt = len(records) + 1
        suffix = '' if attempt == 1 else f'_{attempt:03d}'
        launch = run / f'launch{suffix}.json'
        row = {'supervisor_pid': os.getpid(), 'queued_unix': time.time(), 'attempt': attempt}
        child = None

        def publish(stage, **kwargs):
            row.update(stage=stage, **kwargs)
            save(launch, row)

        try:
            signal.signal(signal.SIGINT, interrupt)
            signal.signal(signal.SIGTERM, interrupt)
            publish('verifying')
            digest = verify_freeze(run)
            publish('waiting_gpu', freeze_sha256=digest)
            status(run, 'waiting_gpu', freeze_sha256=digest)
            wait_clear(GPU(), owner=-1, deadline=time.time() + CONFIG['queue_wait_seconds'],
                       minimum_free_bytes=38 * 2**30, allow_ollama_unload=False,
                       on_observation=lambda item: append(run / 'gpu_wait.jsonl', item))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONUTF8='1', TOKENIZERS_PARALLELISM='false',
                       OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONPATH=str(snapshot))
            command = [sys.executable, '-B', '-u', '-m', 'scripts.rres_field_distill.worker', '--run', str(run)]
            with (run / f'worker{suffix}.log').open('xb', buffering=0) as log:
                child = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            publish('running', worker_pid=child.pid, command=command, started_unix=time.time())
            code = child.wait(timeout=CONFIG['post_load_seconds'] + 600)
            result = read(run / 'status.json')
            publish('gpu_exited', worker_exit_code=code, worker_status=result)
            if code or result['stage'] != 'gpu_complete':
                raise RuntimeError(f'GPU worker exited with code {code}: {result.get("error")}')
            publish('analyzing')
            analysis = [sys.executable, '-B', '-c',
                        'from pathlib import Path; import sys; from scripts.rres_field_distill.report import analyze; analyze(Path(sys.argv[1]))',
                        str(run)]
            with (run / f'report{suffix}.log').open('xb', buffering=0) as log:
                subprocess.run(analysis, cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=240)
            status(run, 'complete', worker_pid=result['pid'], decision=result['decision'],
                   count=result['count'], post_load_seconds=result['post_load_seconds'], exit_code=0)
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
    parser.add_argument('--run', type=Path, default=RUN)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.run.resolve())
    else:
        supervise(args.run.resolve(), resume=args.action == 'resume')
