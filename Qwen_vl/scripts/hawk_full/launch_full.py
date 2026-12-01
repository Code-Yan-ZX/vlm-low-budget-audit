"""Durable one-worker supervisor; bounded wait, wall deadline and CPU closeout."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
import traceback

from resources import save_json
from run_full import ROOT, RUN, WALL_SECONDS, verify_freeze


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def stop_owned_worker(child):
    """Only signal the process group created by this supervisor."""
    if child is None or child.poll() is not None:
        return
    os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=10)


def metadata(run):
    path = run / 'results.sqlite3'
    if not path.exists():
        return {}, {}
    with sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=10) as db:
        meta = {k: json.loads(v) for k, v in db.execute('SELECT key,value FROM metadata')}
        counts = dict(db.execute('SELECT kind,COUNT(*) FROM records GROUP BY kind'))
    return meta, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--launch-index', type=int, default=1,
                        help='Explicit new supervisor attempt; does not reset persisted budgets')
    args = parser.parse_args()
    run = args.run.resolve()
    lock = (run / 'supervisor.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = run / f'launch_v{args.launch_index}.json'
    if state_path.exists():
        raise FileExistsError('Preserve the previous launch; no implicit retry')
    frozen = verify_freeze(run)
    meta, _ = metadata(run)
    if meta.get('final_complete'):
        raise FileExistsError('Study already complete')
    start = time.time()
    deadline = meta.get('first_post_load_unix')
    deadline = deadline + WALL_SECONDS if deadline is not None else None
    state = {'supervisor_pid': os.getpid(), 'started_unix': start,
             'freeze_sha256': frozen, 'launch_index': args.launch_index,
             'deadline_poll_seconds': 5, 'termination_grace_seconds': 10,
             'preload_deadline_unix': start + 7 * 3600,
             'no_automatic_restart': True}
    # Reserve the launch name before creating a child.
    with state_path.open('x') as handle:
        json.dump(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='0', PYTHONUNBUFFERED='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    command = [sys.executable, '-B', str(Path(__file__).with_name('run_full.py')), '--run', str(run)]
    child, failure, code = None, None, None

    def interrupted(signum, frame):
        raise InterruptedError(f'Supervisor received signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        with (run / f'worker_v{args.launch_index}.log').open('x', encoding='utf-8') as log:
            child = subprocess.Popen(command, env=env, cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state.update(stage='running', worker_pid=child.pid, command=command)
            save_json(state_path, state)
            while child.poll() is None:
                current = read_json(run / 'status.json')
                observed_deadline = current.get('deadline_unix')
                if observed_deadline is not None:
                    deadline = observed_deadline if deadline is None else min(deadline, observed_deadline)
                effective = deadline if deadline is not None else state['preload_deadline_unix']
                if time.time() >= effective:
                    failure = 'Persisted post-load deadline' if deadline else 'Seven-hour pre-load bound'
                    stop_owned_worker(child)
                    break
                time.sleep(5)
            code = child.wait()
    except BaseException as exc:
        failure = {'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()}
        stop_owned_worker(child)
        code = child.poll() if child is not None else None
    finally:
        stop_owned_worker(child)
        analysis_command = [sys.executable, '-B', str(Path(__file__).with_name('analyze_full.py')),
                            '--run', str(run), '--final']
        try:
            analysis = subprocess.run(analysis_command, capture_output=True, text=True, timeout=300, env=env)
            analysis_outcome = {'exit_code': analysis.returncode, 'stdout': analysis.stdout[-5000:],
                                'stderr': analysis.stderr[-5000:]}
        except BaseException as exc:
            analysis_outcome = {'error': str(exc)}
        try:
            meta, counts = metadata(run)
            metadata_error = None
        except Exception as exc:
            meta, counts = {}, {}
            metadata_error = {'type': type(exc).__name__, 'message': str(exc)}
        complete = bool(meta.get('final_complete')) and counts.get('qa') == 57855 and code == 0
        state.update(stage='complete' if complete else 'stopped_incomplete', worker_exit_code=code,
                     finished_unix=time.time(), failure=failure, counts=counts,
                     post_load_deadline_unix=deadline, CPU_closeout=analysis_outcome,
                     metadata_error=metadata_error, no_followup_queue=True)
        save_json(state_path, state)
        save_json(run / 'launch_latest.json', state)
        text = ('# HAWK full benchmark execution\n\n'
                f"State: {state['stage']}; worker exit: {code}; qualified counts: {counts}.\n\n"
                'Quality and cost: see `analysis_latest.json` and its versioned report. '
                'Partial runs are not full-benchmark results. All attempts remain in `results.sqlite3`.\n\n'
                f'Failure: {failure}. No follow-up GPU work or training is queued.\n')
        (run / f'closeout_v{args.launch_index}.md').write_text(text)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    return 0 if complete else 1


if __name__ == '__main__':
    raise SystemExit(main())
