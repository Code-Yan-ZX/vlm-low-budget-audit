"""Run and score the frozen comparisons with a single ledger owner."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.rres_repair.common import read, save, status

from .protocol import RUN


def launch(run):
    snapshot = run / "snapshot/Qwen_vl"
    with (run / "queue.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / "launch.json").exists() or (run / "requests.sqlite").exists():
            raise FileExistsError(f"Run already preserves an execution attempt: {run}")
        env = dict(os.environ, PYTHONPATH=str(snapshot), CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1",
                   PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false",
                   OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
        record = {"supervisor_pid": os.getpid(), "started_unix": time.time()}

        def publish(stage, **values):
            record.update(stage=stage, **values)
            save(run / "launch.json", record)

        def command(stage):
            return [sys.executable, "-B", "-u", "-m", f"scripts.rres_uniform18_same_pixel.{stage}",
                    "--run", str(run)]

        try:
            with (run / "worker.log").open("xb", buffering=0) as log:
                worker = subprocess.Popen(command("worker"), cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT)
                publish("running", worker_pid=worker.pid, command=command("worker"))
                code = worker.wait()
            if code:
                raise RuntimeError(f"GPU worker exited {code}")
            worker_status = read(run / "status.json")
            if worker_status["stage"] != "inference_complete":
                raise RuntimeError(f"Unexpected worker status {worker_status}")
            status(run, "analysis", count=worker_status["count"])
            publish("analysis", worker_status=worker_status)
            with (run / "analysis.log").open("xb", buffering=0) as log:
                subprocess.run(command("report"), cwd=snapshot, env=env | {"CUDA_VISIBLE_DEVICES": ""},
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
            status(run, "complete", count=worker_status["count"], exit_code=0,
                   post_load_seconds=worker_status["post_load_seconds"])
            publish("complete", finished_unix=time.time(), exit_code=0)
        except BaseException as error:
            if (run / "status.json").exists():
                last = read(run / "status.json")
                if last["stage"] != "failed":
                    status(run, "failed", error=repr(error), last_status=last, exit_code=1)
            publish("failed", error=repr(error), finished_unix=time.time(), exit_code=1)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    launch(parser.parse_args().run.resolve())
