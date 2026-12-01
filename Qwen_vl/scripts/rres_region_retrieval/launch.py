"""Own one bounded worker on the shared A40 and preserve its exit record."""

from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_crop_probe.common import DEFAULT_RUN as CROP_RUN, PRIOR_RUN
from scripts.rres_repair.common import read, save, status
from .worker import verify


def launch(run):
    run = run.resolve()
    path = run / 'launch.json'
    child = None
    with (run / 'queue.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            raise FileExistsError('An existing launch record is preserved')
        record = {'stage': 'verifying', 'supervisor_pid': os.getpid(), 'queued_unix': time.time()}

        def publish(stage, **values):
            record.update(stage=stage, **values)
            save(path, record)

        def interrupted(signum, _frame):
            raise InterruptedError(f'Supervisor received signal {signum}')

        try:
            for signum in (signal.SIGTERM, signal.SIGINT):
                signal.signal(signum, interrupted)
            config = read(run / 'runtime_config.json')
            assert config == {'queue_seconds': 43200, 'post_load_seconds': 7200, 'hard_seconds': 8400}
            if any(read(previous / 'status.json')['stage'] != 'complete' for previous in (PRIOR_RUN, CROP_RUN)):
                raise RuntimeError('Expected both bounded preceding runs to report completed')
            frozen = verify(run)
            gpu = GPU()
            publish('waiting_gpu', freeze_sha256=frozen,
                    queue_deadline_unix=record['queued_unix'] + config['queue_seconds'])
            status(run, 'waiting_gpu', freeze_sha256=frozen)
            wait_clear(gpu, owner=-1, deadline=record['queue_deadline_unix'],
                       minimum_free_bytes=38 * 1024**3, allow_ollama_unload=False)
            snapshot = run / 'snapshot/Qwen_vl'
            env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', CUDA_VISIBLE_DEVICES='0',
                       TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       OPENBLAS_NUM_THREADS='4')
            env['PYTHONPATH'] = os.pathsep.join(str(p / 'snapshot/Qwen_vl')
                                                for p in (run, CROP_RUN, PRIOR_RUN))
            command = [sys.executable, '-B', '-u', '-m', 'scripts.rres_region_retrieval.worker', '--run', str(run)]
            with (run / 'worker.log').open('ab', buffering=0) as log:
                child = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            publish('running', worker_pid=child.pid, command=command, started_unix=time.time(),
                    hard_seconds=config['hard_seconds'])
            code = child.wait(timeout=config['hard_seconds'])
            last = read(run / 'status.json')
            success = code == 0 and last['stage'] == 'complete'
            publish('complete' if success else 'failed', exit_code=code, worker_status=last, finished_unix=time.time())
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
            failure = dict(error=repr(error), traceback=traceback.format_exc(), finished_unix=time.time())
            publish('failed', **failure)
            save(run / 'launcher_failure.json', failure)
            raise


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--run', required=True, type=Path)
    raise SystemExit(launch(parser.parse_args().run))
