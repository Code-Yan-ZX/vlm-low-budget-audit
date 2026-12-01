"""Own one bounded qualification process; observe other GPU users without intervention."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


def query(kind, fields):
    result = subprocess.run(['nvidia-smi', f'--query-{kind}={fields}',
                             '--format=csv,noheader,nounits'],
                            text=True, capture_output=True, timeout=15)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or 'nvidia-smi failed')
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def sample():
    return {'utc': now(), 'gpu': query('gpu', 'index,name,memory.total,memory.used,utilization.gpu'),
            'compute': query('compute-apps', 'pid,process_name,used_memory'),
            'timing_context': 'shared desktop, exploratory qualification timing'}


def foreign_processes(observation, own_pid=None):
    return [line for line in observation['compute']
            if int(line.split(',', 1)[0]) != own_pid]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True, type=Path)
    ap.add_argument('--manifest', required=True, type=Path)
    ap.add_argument('--model', required=True)
    ap.add_argument('--old-targets', required=True, type=Path)
    ap.add_argument('--backend-target', required=True, type=Path)
    ap.add_argument('--repo-root', required=True, type=Path)
    ap.add_argument('--postload-seconds', required=True, type=int)
    ap.add_argument('--cuda-home', required=True, type=Path)
    ap.add_argument('--extensions-dir', required=True, type=Path)
    args = ap.parse_args()
    model_dir = Path(args.model)
    if not model_dir.is_dir() or not (model_dir/'config.json').is_file():
        raise ValueError('Verified local model directory required before launch')
    if not 1 <= args.postload_seconds <= 900:
        raise ValueError('probe post-load budget must be 1..900 seconds')
    if not (args.cuda_home/'bin/nvcc').is_file():
        raise ValueError('selected CUDA compiler is missing')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    coordination = args.run_dir / 'coordination'
    coordination.mkdir(exist_ok=True)
    if (coordination / 'launch.json').exists():
        raise RuntimeError('An existing launch is immutable; select a new attempt directory')
    before = sample()
    atomic(coordination / 'hardware_before.json', before)
    free_mib = int(before['gpu'][0].split(',')[2]) - int(before['gpu'][0].split(',')[3])
    if free_mib < 32768:
        atomic(coordination / 'monitor_status.json', {
            'utc': now(), 'phase': 'not_started_insufficient_free_memory', 'free_mib': free_mib})
        return 2
    if foreign_processes(before):
        atomic(coordination / 'monitor_status.json', {
            'utc': now(), 'phase': 'not_started_foreign_compute', 'observation': before})
        return 2
    command = [sys.executable, '-B', '-u', '-m', 'scripts.pixel_readout_probe.run',
               '--manifest', str(args.manifest.resolve()), '--run-dir', str(args.run_dir.resolve()),
               '--model', args.model, '--old-targets', str(args.old_targets.resolve()), '--postload-seconds', str(args.postload_seconds), '--execute']
    env = os.environ.copy()
    env.update(PYTHONPATH=str(args.backend_target.resolve()) + os.pathsep + str(args.repo_root/'Qwen_vl'),
               CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', HF_HUB_OFFLINE='1',
               CUDA_HOME=str(args.cuda_home.resolve()),
               PATH=str(args.cuda_home.resolve()/'bin')+os.pathsep+env['PATH'],
               MAX_JOBS='2', TORCH_EXTENSIONS_DIR=str(args.extensions_dir.resolve()))
    with (coordination/'console.log').open('x') as log:
        child = subprocess.Popen(command, cwd=args.repo_root/'Qwen_vl', env=env,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        launch = dict(utc=now(), pid=child.pid, monitor_pid=os.getpid(), command=command,
                      environment={k: env[k] for k in ('PYTHONPATH', 'CUDA_VISIBLE_DEVICES',
                          'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'HF_HUB_OFFLINE',
                          'CUDA_HOME', 'PATH', 'MAX_JOBS', 'TORCH_EXTENSIONS_DIR')},
                      manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                      monitor_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      scope='32 diagnostic parents; 96 new natural QA, 120 fixed16, <=12 controls; no training')
        atomic(coordination/'launch.json', launch)
        print(json.dumps(launch, ensure_ascii=False), flush=True)
        with (coordination/'hardware_samples.jsonl').open('x') as samples:
            while child.poll() is None:
                try:
                    observation = sample()
                    samples.write(json.dumps(observation, ensure_ascii=False)+'\n')
                    samples.flush()
                    other = foreign_processes(observation, child.pid)
                    if other and not (args.run_dir/'STOP_REQUESTED').exists():
                        atomic(args.run_dir/'STOP_REQUESTED', {
                            'utc': now(), 'reason': 'foreign compute appeared', 'processes': other,
                            'action': 'stop only own runner at safe boundary; do not touch other users'})
                except Exception as exc:
                    atomic(args.run_dir/'STOP_REQUESTED', {
                        'utc': now(), 'reason': 'hardware observation failed', 'error': repr(exc)})
                atomic(coordination/'monitor_status.json', {
                    'utc': now(), 'phase': 'running', 'pid': child.pid,
                    'stop_requested': (args.run_dir/'STOP_REQUESTED').exists()})
                time.sleep(5)
        result = dict(utc=now(), phase='exited', pid=child.pid, exit_code=child.returncode,
                      foreign_processes_terminated=False, old_queues_started=False, training=False)
        atomic(coordination/'monitor_status.json', result)
        print(json.dumps(result), flush=True)
        return child.returncode


if __name__ == '__main__':
    raise SystemExit(main())
