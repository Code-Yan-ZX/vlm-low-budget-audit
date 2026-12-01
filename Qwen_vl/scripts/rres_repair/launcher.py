"""Durable resource queue and bounded supervisor; no GPU model in this process."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .common import DEFAULT_RUN, read, save, status, verify_freeze


def main(run):
    from scripts.hawk_full.resources import GPU
    run = Path(run).resolve()
    lock = (run / 'queue.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read(run / 'runtime_config.json')
    freeze_sha = verify_freeze(run)
    gpu = GPU()
    launch_path = run / 'launch.json'
    if launch_path.exists():
        raise FileExistsError('An existing launch is preserved; explicit versioned resume is required')
    started = time.time()
    record = {'supervisor_pid': os.getpid(), 'queued_unix': started,
              'queue_deadline_unix': started + config['queue_wait_seconds'],
              'freeze_sha256': freeze_sha, 'stage': 'waiting_gpu',
              'resource_policy': 'wait for all compute processes to exit and >=38GiB free; never stop others',
              'automatic_retry': False}
    save(launch_path, record)
    stable = 0
    while stable < 2:
        if time.time() >= record['queue_deadline_unix']:
            record.update(stage='queue_timeout', exit_code=2)
            save(launch_path, record)
            status(run, 'queue_timeout', launch=record)
            return 2
        observation = gpu.snapshot()
        stable = stable + 1 if not observation['compute'] and observation['memory_free_bytes'] >= 38 * 1024**3 else 0
        status(run, 'waiting_gpu', observation=observation, stable_clear_observations=stable,
               queue_deadline_unix=record['queue_deadline_unix'], expected_main=41325,
               training_updates=6144, expected_timing=720)
        if stable < 2:
            time.sleep(30)
    verify_freeze(run)
    env = os.environ.copy()
    snapshot = run / 'snapshot/Qwen_vl'
    env.update(PYTHONPATH=str(snapshot), PYTHONUTF8='1', PYTHONIOENCODING='utf-8',
               CUDA_VISIBLE_DEVICES='0', TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    command = [sys.executable, '-B', '-u', '-m', 'scripts.rres_repair.worker', '--run', str(run)]
    with (run / 'worker.log').open('ab', buffering=0) as log:
        worker = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        record.update(stage='running', worker_pid=worker.pid, command=command,
                      started_unix=time.time(), worker_hard_deadline_unix=time.time() + config['worker_wall_seconds'] + 3600)
        save(launch_path, record)
        while worker.poll() is None:
            if time.time() >= record['worker_hard_deadline_unix']:
                os.killpg(worker.pid, signal.SIGTERM)
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(worker.pid, signal.SIGKILL)
                    worker.wait()
                record.update(stage='hard_deadline', exit_code=worker.returncode)
                break
            time.sleep(5)
        else:
            record.update(stage='complete' if worker.returncode == 0 else 'failed', exit_code=worker.returncode)
    record['finished_unix'] = time.time()
    save(launch_path, record)
    return 0 if record['stage'] == 'complete' else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    raise SystemExit(main(parser.parse_args().run))
