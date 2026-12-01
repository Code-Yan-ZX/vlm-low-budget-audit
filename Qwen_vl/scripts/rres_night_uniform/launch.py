"""Wait for the field-binding run to exit and the A40 to clear."""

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
from scripts.rres_repair.common import read, save, status, verify_freeze

from .common import QUEUE_SECONDS, RUN


def wait_prior(prior, deadline):
    while time.time() < deadline:
        path = prior/"status.json"
        if path.exists():
            last = read(path)
            if last["stage"] == "complete":
                return last
            if last["stage"] == "failed" and (prior/"release_uniform.json").exists():
                return last
        time.sleep(5)
    raise TimeoutError(f"Preceding field-binding run did not complete or publish release within queue budget: {prior}")


def launch(run):
    path = run/"launch.json"
    snapshot = run/"snapshot/Qwen_vl"
    child = None
    with (run/"queue.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists() or (run/"requests.sqlite").exists():
            raise FileExistsError("Preserving the existing execution attempt")
        record = {"supervisor_pid":os.getpid(), "queued_unix":time.time()}

        def publish(stage, **values):
            record.update(stage=stage, **values)
            save(path, record)

        def interrupted(signum, frame):
            raise InterruptedError(f"Supervisor received signal {signum}")

        try:
            signal.signal(signal.SIGTERM, interrupted)
            signal.signal(signal.SIGINT, interrupted)
            freeze = verify_freeze(run)
            panel = read(run/"panel.json")
            prior = Path(panel["prior"])
            deadline = record["queued_unix"] + QUEUE_SECONDS
            publish("waiting_prior_run", prior=str(prior), freeze_sha256=freeze, deadline_unix=deadline)
            status(run, "waiting_prior_run", prior=str(prior), freeze_sha256=freeze)
            prior_status = wait_prior(prior, deadline)
            publish("waiting_gpu", prior_status=prior_status)
            status(run, "waiting_gpu", freeze_sha256=freeze)
            wait_clear(GPU(), owner=-1, deadline=deadline, minimum_free_bytes=38*2**30, allow_ollama_unload=False)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                       TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                       OPENBLAS_NUM_THREADS="4", PYTHONPATH=str(snapshot))
            command = [sys.executable, "-B", "-u", "-m", "scripts.rres_night_uniform.worker", "--run", str(run)]
            with (run/"worker.log").open("xb", buffering=0) as log:
                child = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            publish("running", worker_pid=child.pid, command=command, started_unix=time.time())
            code = child.wait(timeout=panel["hard_seconds"])
            last = read(run/"status.json")
            success = code == 0 and last["stage"] == "complete"
            if not success and last["stage"] != "failed":
                status(run, "failed", worker_exit_code=code, last_worker_status=last)
            publish("complete" if success else "failed", exit_code=code, worker_status=last, finished_unix=time.time())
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
            publish("failed", error=repr(error), traceback=traceback.format_exc(), finished_unix=time.time())
            status(run, "failed", supervisor_error=repr(error))
            raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    raise SystemExit(launch(parser.parse_args().run.resolve()))
