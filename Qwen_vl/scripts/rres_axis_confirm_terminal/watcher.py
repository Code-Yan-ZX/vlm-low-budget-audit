"""Observe a frozen confirmation run and generate its report after clean exit.

This program never reads answer rows, starts inference, or restarts a worker.
All monitoring artifacts are written outside the frozen run directory.  The
existing frozen report alone writes its own analysis/ outputs on clean success.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path('/media/disk2/YZX/research/EADP/Qwen_vl')
RUN = ROOT / 'outputs/rres_axis_confirm/run_20261127'
OUT = ROOT / 'outputs/rres_axis_confirm/terminal_watcher_20261127'
PYTHON = '/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python'


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def process_is_worker(pid: int, run: Path) -> bool:
    """Match identity, not just PID; a PID reused by another process is not ours."""
    try:
        fields = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        args = [part.decode('utf-8', errors='replace') for part in fields if part]
        return ('scripts.rres_axis_confirm.worker' in args and
                '--run-dir' in args and str(run) in args)
    except FileNotFoundError:
        return False


def classify(status: dict, expected: dict, live: bool) -> str:
    stage = status.get('stage')
    if stage == 'failed':
        return 'failed'
    if stage == 'inference_complete':
        if status.get('counts') != expected:
            return 'invalid_complete_counts'
        return 'waiting_worker_exit' if live else 'ready'
    return 'running' if live else 'orphaned'


def record(out: Path, state: str, **details):
    write_json(out / 'status.json', {'state': state, 'observed_unix': time.time(), **details})


def run_report(run: Path, out: Path, python: str) -> int:
    env = os.environ.copy()
    env.update({'CUDA_VISIBLE_DEVICES': '', 'OPENBLAS_NUM_THREADS': '1',
                'OMP_NUM_THREADS': '1', 'PYTHONNOUSERSITE': '1'})
    command = [python, '-B', '-m', 'scripts.rres_axis_confirm.report', '--run-dir', str(run)]
    record(out, 'report_running', command=command)
    with (out / 'report.log').open('wb') as log:
        result = subprocess.run(command, cwd=run / 'snapshot/Qwen_vl', env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                timeout=1800, check=False)
    if result.returncode != 0:
        record(out, 'report_failed', returncode=result.returncode)
        return 1
    if not (run / 'analysis/report.json').is_file():
        record(out, 'report_missing_after_success', returncode=result.returncode)
        return 1
    record(out, 'report_complete', returncode=result.returncode)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--out-dir', type=Path, default=OUT)
    parser.add_argument('--python', default=PYTHON)
    parser.add_argument('--poll-seconds', type=float, default=10.0)
    parser.add_argument('--timeout-seconds', type=float, default=14400.0)
    args = parser.parse_args(argv)
    if args.poll_seconds <= 0 or args.timeout_seconds <= 0:
        parser.error('poll and timeout must be positive')
    run, out = args.run_dir.resolve(), args.out_dir.resolve()
    if run == out or run in out.parents:
        parser.error('monitor output must be outside the frozen run')
    out.mkdir(parents=True, exist_ok=True)
    launch = read_json(run / 'launch.json')
    stage = read_json(run / 'stage.json')
    frozen_sha = hashlib.sha256((run / 'freeze.json').read_bytes()).hexdigest()
    if frozen_sha != launch['freeze_sha256']:
        record(out, 'freeze_mismatch', expected=launch['freeze_sha256'], observed=frozen_sha)
        return 1
    pid, expected = int(launch['pid']), stage['expected_counts']
    end = time.monotonic() + args.timeout_seconds
    last = None
    while time.monotonic() < end:
        status = read_json(run / 'status.json')
        state = classify(status, expected, process_is_worker(pid, run))
        if state != last:
            record(out, state, worker_pid=pid, worker_stage=status.get('stage'),
                   worker_counts=status.get('counts'))
            last = state
        if state in ('failed', 'orphaned', 'invalid_complete_counts'):
            record(out, state, worker_pid=pid, worker_status=status)
            return 1
        if state == 'ready':
            if (run / 'analysis/report.json').is_file():
                record(out, 'report_already_present', worker_pid=pid)
                return 0
            try:
                return run_report(run, out, args.python)
            except subprocess.TimeoutExpired:
                record(out, 'report_timeout', worker_pid=pid)
                return 1
        time.sleep(args.poll_seconds)
    record(out, 'monitor_timeout', worker_pid=pid, last_observed_state=last)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
