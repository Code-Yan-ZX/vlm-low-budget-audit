"""Wait for the shared A40, run one frozen worker, and record its exit."""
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
from scripts.rres_repair.common import ROOT, read, save, status, verify_freeze


PRIOR = ROOT / "Qwen_vl/outputs/rres_repair/run_20261119"
REGION = ROOT / "Qwen_vl/outputs/rres_region_retrieval/run_20261120_v2"
FIELD = ROOT / "Qwen_vl/outputs/rres_field_readout/run_20261120_v3"


def launch(run):
    run = run.resolve()
    snapshot = run / "snapshot/Qwen_vl"
    child = None
    path = run / "launch.json"
    with (run / "queue.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            raise FileExistsError("An existing launch record is preserved")
        record = {"supervisor_pid": os.getpid(), "queued_unix": time.time()}

        def publish(stage, **details):
            record.update(stage=stage, **details)
            save(path, record)

        def interrupted(signum, frame):
            raise InterruptedError(f"Supervisor received signal {signum}")

        try:
            signal.signal(signal.SIGTERM, interrupted)
            signal.signal(signal.SIGINT, interrupted)
            if read(FIELD / "status.json")["stage"] != "complete":
                raise RuntimeError("Previous same-device field-readout run is not complete")
            contract = verify_freeze(run)
            panel = read(run / "panel.json")
            publish("waiting_gpu", freeze_sha256=contract)
            status(run, "waiting_gpu", freeze_sha256=contract)
            wait_clear(GPU(), owner=-1, deadline=record["queued_unix"] + 7200, minimum_free_bytes=38 * 1024**3,
                       allow_ollama_unload=False)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                       TOKENIZERS_PARALLELISM="false", OMP_THREAD_LIMIT="1", OMP_NUM_THREADS="4",
                       MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
            env["PYTHONPATH"] = os.pathsep.join(str(p) for p in (snapshot, PRIOR / "snapshot/Qwen_vl", REGION / "snapshot/Qwen_vl"))
            command = [sys.executable, "-B", "-u", "-m", "scripts.rres_resolution_routing.worker", "--run", str(run)]
            with (run / "worker.log").open("xb", buffering=0) as log:
                child = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            publish("running", worker_pid=child.pid, command=command, started_unix=time.time())
            code = child.wait(timeout=panel["hard_seconds"])
            last = read(run / "status.json")
            success = code == 0 and last["stage"] == "complete"
            if not success and last["stage"] != "failed":
                status(run, "failed", worker_exit_code=code, last_worker_status=last)
            publish("complete" if success else "failed", exit_code=code, worker_status=last,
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
            publish("failed", error=repr(error), traceback=traceback.format_exc(), finished_unix=time.time())
            status(run, "failed", supervisor_error=repr(error))
            raise


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    raise SystemExit(launch(parser.parse_args().run))
