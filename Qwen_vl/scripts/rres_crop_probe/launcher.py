"""Bounded CPU supervisor; observe resources and launch only our own worker."""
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

from .common import DEFAULT_RUN, PRIOR_RUN, read, save, sha, status, verify_bundle


MIN_FREE_BYTES = 38 * 1024 ** 3
MAX_QUEUE_SECONDS = 12 * 3600
MAX_WORKER_SECONDS = 1200


def _duration(config, name, maximum):
    value = config[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= maximum:
        raise ValueError(f'{name} must be positive and no greater than {maximum}')
    return float(value)


def _stop_own_worker(worker):
    """The Popen PID is its isolated process-group ID; never signal prior jobs."""
    if worker is None or worker.poll() is not None:
        return
    try:
        os.killpg(worker.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        worker.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(worker.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        worker.wait(timeout=10)


def main(run=DEFAULT_RUN):
    from scripts.hawk_full.resources import GPU

    run = Path(run).resolve()
    launch_path = run / 'launch.json'
    worker = None
    handlers = {}
    with (run / 'queue.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Check before claiming ownership or writing any status/failure file.
        if launch_path.exists():
            raise FileExistsError('Existing launch preserved; explicit versioned resume is required')
        record = dict(supervisor_pid=os.getpid(), stage='initializing', automatic_retry=False,
                      prior_run=str(PRIOR_RUN), launcher_source_sha256=sha(Path(__file__)),
                      resource_policy='Wait for prior completion, zero compute processes and >=38GiB free twice; never stop other jobs')

        def publish(stage, **details):
            record.update(stage=stage, **details)
            save(launch_path, record)
            status(run, stage, launch=dict(record))

        def interrupted(signum, frame):
            del frame
            raise InterruptedError(f'Supervisor received signal {signum}')

        try:
            config = read(run / 'runtime_config.json')
            queue_seconds = _duration(config, 'queue_wait_seconds', MAX_QUEUE_SECONDS)
            worker_seconds = _duration(config, 'worker_hard_seconds', MAX_WORKER_SECONDS)
            frozen = verify_bundle(run)
            started = time.time()
            record.update(queued_unix=started, queue_deadline_unix=started + queue_seconds,
                          freeze_sha256=frozen, worker_hard_seconds=worker_seconds)
            for signum in (signal.SIGTERM, signal.SIGINT):
                handlers[signum] = signal.signal(signum, interrupted)
            gpu = GPU()  # NVML observation only; no model/CUDA allocation.
            prior_launch = Path(PRIOR_RUN) / 'launch.json'
            stable = 0
            while stable < 2:
                if time.time() >= record['queue_deadline_unix']:
                    failure = dict(reason='Registered queue wait exhausted', exit_code=2, finished_unix=time.time())
                    save(run / 'launcher_failure.json', failure)
                    publish('queue_timeout', **failure)
                    return 2
                prior = read(prior_launch) if prior_launch.exists() else {'stage': 'not_created'}
                prior_complete = prior.get('stage') == 'complete'
                observation = gpu.snapshot()
                clear = (prior_complete and not observation['compute']
                         and observation['memory_free_bytes'] >= MIN_FREE_BYTES)
                stable = stable + 1 if clear else 0
                publish('waiting_gpu' if prior_complete else 'waiting_prior_run',
                        prior_stage=prior.get('stage'), prior_launch_sha256=sha(prior_launch) if prior_launch.exists() else None,
                        observation=observation, stable_clear_observations=stable)
                if stable < 2:
                    time.sleep(min(30., max(0., record['queue_deadline_unix'] - time.time())))
            # Recheck both dependency and prior lifecycle immediately before spawn.
            if verify_bundle(run) != frozen:
                raise ValueError('Bundle freeze changed while queued')
            if read(prior_launch).get('stage') != 'complete':
                raise RuntimeError('Prior run no longer reports complete')
            if time.time() >= record['queue_deadline_unix']:
                failure = dict(reason='Registered queue wait exhausted', exit_code=2, finished_unix=time.time())
                save(run / 'launcher_failure.json', failure)
                publish('queue_timeout', **failure)
                return 2
            snapshot = run / 'snapshot/Qwen_vl'
            prior_snapshot = Path(PRIOR_RUN) / 'snapshot/Qwen_vl'
            if not snapshot.is_dir() or not prior_snapshot.is_dir():
                raise FileNotFoundError('Both executable snapshot directories are required')
            env = os.environ.copy()
            env.update(PYTHONPATH=os.pathsep.join((str(snapshot), str(prior_snapshot))),
                       PYTHONUTF8='1', PYTHONIOENCODING='utf-8', CUDA_VISIBLE_DEVICES='0',
                       TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
                       OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
            command = [sys.executable, '-B', '-u', '-m', 'scripts.rres_crop_probe.worker', '--run', str(run)]
            worker_started = time.time()
            with (run / 'worker.log').open('ab', buffering=0) as log:
                worker = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                publish('running', worker_pid=worker.pid, worker_process_group=worker.pid, command=command,
                        started_unix=worker_started, worker_hard_deadline_unix=worker_started + worker_seconds)
                while worker.poll() is None:
                    remaining = record['worker_hard_deadline_unix'] - time.time()
                    if remaining <= 0:
                        _stop_own_worker(worker)
                        failure = dict(reason='Registered worker hard deadline exhausted',
                                       worker_pid=worker.pid, exit_code=worker.returncode,
                                       finished_unix=time.time())
                        save(run / 'launcher_failure.json', failure)
                        publish('hard_deadline', **failure)
                        return 1
                    time.sleep(min(5., remaining))
            previous_status = read(run / 'status.json') if (run / 'status.json').exists() else None
            finished = dict(exit_code=worker.returncode, finished_unix=time.time(), worker_status=previous_status)
            if worker.returncode:
                save(run / 'launcher_failure.json', dict(reason='Worker exited nonzero', **finished))
            publish('complete' if worker.returncode == 0 else 'failed', **finished)
            return 0 if worker.returncode == 0 else 1
        except BaseException as error:
            cleanup_error = None
            try:
                _stop_own_worker(worker)
            except BaseException as cleanup:
                cleanup_error = repr(cleanup)
            failure = dict(error=repr(error), traceback=traceback.format_exc(),
                           cleanup_error=cleanup_error, finished_unix=time.time(),
                           worker_pid=worker.pid if worker is not None else None,
                           exit_code=worker.returncode if worker is not None else None)
            save(run / 'launcher_failure.json', failure)
            publish('interrupted' if isinstance(error, (KeyboardInterrupt, InterruptedError)) else 'failed', **failure)
            return 1
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    raise SystemExit(main(parser.parse_args().run))
