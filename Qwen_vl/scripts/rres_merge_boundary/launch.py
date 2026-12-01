"""Launch the frozen worker after the preceding experiment and a clear A40."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_repair.common import read, save, status, verify_freeze

from .common import DEFAULT_RUN, HARD_SECONDS, QUEUE_SECONDS


def launch(run, after_run):
    run = run.resolve()
    with (run / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / 'launch.json').exists() or (run / 'records.jsonl').exists():
            raise FileExistsError('Preserving the existing execution attempt in this run')
        data = {'supervisor_pid': os.getpid(), 'queued_unix': time.time(), 'after_run': str(after_run) if after_run else None}
        child = None

        def record(stage, **values):
            data.update(stage=stage, **values)
            save(run / 'launch.json', data)

        def interrupted(signum, frame):
            del frame
            raise InterruptedError(f'Supervisor received signal {signum}')

        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, interrupted)
            deadline = data['queued_unix'] + QUEUE_SECONDS
            frozen = verify_freeze(run)
            record('waiting_prior_run' if after_run else 'waiting_gpu', freeze_sha256=frozen, queue_deadline_unix=deadline)
            if after_run:
                status(run, 'waiting_prior_run', prior=str(after_run), freeze_sha256=frozen)
                while time.time() < deadline:
                    previous = after_run / 'status.json'
                    stage = read(previous)['stage'] if previous.exists() else None
                    if stage == 'complete':
                        break
                    if stage in ('failed', 'stopped'):
                        raise RuntimeError(f'Preceding run status is {stage}: {after_run}')
                    time.sleep(5)
                else:
                    raise TimeoutError('Preceding experiment did not complete within the queue budget')
            record('waiting_gpu')
            status(run, 'waiting_gpu', freeze_sha256=frozen)
            wait_clear(GPU(), owner=-1, deadline=deadline, minimum_free_bytes=38 * 2**30,
                       allow_ollama_unload=False)
            snapshot = run / 'snapshot/Qwen_vl'
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONUTF8='1', PYTHONIOENCODING='utf-8',
                       PYTHONPATH=str(snapshot), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false')
            cmd = [sys.executable, '-B', '-u', '-m', 'scripts.rres_merge_boundary.worker', '--run', str(run)]
            with (run / 'worker.log').open('ab', buffering=0) as log:
                child = subprocess.Popen(cmd, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            record('running', worker_pid=child.pid, command=cmd, started_unix=time.time(), hard_seconds=HARD_SECONDS)
            code = child.wait(timeout=HARD_SECONDS)
            final_status = read(run / 'status.json')
            success = code == 0 and final_status['stage'] == 'complete'
            record('complete' if success else 'failed', exit_code=code, worker_status=final_status,
                   finished_unix=time.time())
            return 0 if success else 1
        except BaseException as error:
            if child is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=10)
                except ProcessLookupError:
                    pass
            record('failed', error=repr(error), traceback=traceback.format_exc(), finished_unix=time.time())
            status(run, 'failed', error=repr(error), exit_code=1)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--after-run', type=Path)
    args = parser.parse_args()
    raise SystemExit(launch(args.run, args.after_run))
