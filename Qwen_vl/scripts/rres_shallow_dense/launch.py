"""Run the frozen GPU worker followed by CPU analysis on its durable ledger."""

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
import traceback

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_repair.common import read, save, status, verify_freeze

from .protocol import LAUNCH_SECONDS, QUEUE_SECONDS, RUN


def run(run_dir):
    path = run_dir / "launch.json"
    snapshot = run_dir / "snapshot/Qwen_vl"
    worker = None
    analysis = None
    with (run_dir / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists() or (run_dir / "requests.sqlite").exists():
            raise FileExistsError("Experiment already has a preserved execution")
        record = {"supervisor_pid": os.getpid(), "queued_unix": time.time()}

        def publish(stage, **details):
            record.update(stage=stage, **details)
            save(path, record)

        def interrupted(signum, _):
            raise InterruptedError(f"Supervisor received signal {signum}")

        try:
            signal.signal(signal.SIGTERM, interrupted)
            signal.signal(signal.SIGINT, interrupted)
            freeze = verify_freeze(run_dir)
            publish("waiting_gpu", freeze_sha256=freeze)
            status(run_dir, "waiting_gpu", freeze_sha256=freeze)
            wait_clear(GPU(), owner=-1, deadline=time.time() + QUEUE_SECONDS,
                       minimum_free_bytes=38 * 2**30, allow_ollama_unload=False)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                       TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                       OPENBLAS_NUM_THREADS="4", PYTHONPATH=str(snapshot))
            command = [sys.executable, "-B", "-u", "-m", "scripts.rres_shallow_dense.worker",
                       "--run", str(run_dir)]
            with (run_dir / "worker.log").open("xb", buffering=0) as log:
                worker = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            publish("running", worker_pid=worker.pid, command=command, started_unix=time.time())
            code = worker.wait(timeout=LAUNCH_SECONDS)
            worker_status = read(run_dir / "status.json")
            publish("gpu_finished", worker_exit_code=code, worker_status=worker_status)
            if code or worker_status["stage"] != "inference_complete":
                raise RuntimeError(f"GPU execution exited {code}, stage {worker_status['stage']}")
            status(run_dir, "analysis", count=worker_status["count"])
            command = [sys.executable, "-B", "-u", "-m", "scripts.rres_shallow_dense.report",
                       "--run", str(run_dir)]
            with (run_dir / "analysis.log").open("xb", buffering=0) as log:
                analysis = subprocess.Popen(command, cwd=snapshot, env=env | {"CUDA_VISIBLE_DEVICES": ""},
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True)
            publish("analysis", analysis_pid=analysis.pid, analysis_command=command)
            if analysis.wait(timeout=900):
                raise RuntimeError(f"CPU analysis exited {analysis.returncode}")
            publish("complete", finished_unix=time.time(), exit_code=0)
            status(run_dir, "complete", count=worker_status["count"], exit_code=0,
                   post_load_seconds=worker_status["post_load_seconds"])
        except BaseException as error:
            for child in (worker, analysis):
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
            current = read(run_dir / "status.json") if (run_dir / "status.json").exists() else {}
            if current.get("stage") != "failed":
                status(run_dir, "failed", supervisor_error=repr(error), last_status=current)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=type(RUN), default=RUN)
    run(parser.parse_args().run.resolve())
