"""Keep the shared comparison current while the detached GPU stages finish."""

from argparse import ArgumentParser
import fcntl
from importlib import reload
from pathlib import Path
import subprocess
import sys
import time
import traceback

from scripts.rres_repair.common import read, status

from .panel import RUN
from . import report


def process_alive(stage, payload):
    pid = payload.get("pid")
    if not pid:
        return False
    proc = Path(f"/proc/{pid}")
    try:
        if proc.joinpath("stat").read_text().rsplit(") ", 1)[1][0] == "Z":
            return False
        cmdline = proc.joinpath("cmdline").read_bytes().split(b"\0")
        if str(stage).encode() in cmdline:
            return True
        launch = stage / "launch.json"
        if launch.is_file():
            details = read(launch)
            actual = [arg for arg in cmdline if arg not in (b"", b"-u")]
            expected = [arg.encode() for arg in details["command"] if arg != "-u"]
            return pid == details.get("pid") and actual == expected
        return False
    except (FileNotFoundError, IndexError, ProcessLookupError):
        return False


def watch(run, stages):
    root = run / "monitor"
    root.mkdir(exist_ok=True)
    last = None
    analysis_error = None
    with (root / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            observed, records = {}, []
            for name in stages:
                directory = run / name
                path = directory / "status.json"
                if path.is_file():
                    value = read(path)
                    terminal = value["stage"] in {"inference_complete", "complete", "failed"}
                    verified = process_alive(directory, value)
                    observed[name] = {"stage": value["stage"], "live": verified, "terminal": terminal,
                                      "status": value}
                    records.append((name, value["stage"], value.get("dataset")))
                else:
                    records.append((name, "pending"))
                    observed[name] = {"stage": "pending", "live": False, "terminal": False}
            if records != last:
                try:
                    reload(report).analyze(run)
                    last = records
                    analysis_error = None
                except Exception as exc:
                    reason = repr(exc)
                    if reason != analysis_error:
                        traceback.print_exc()
                    analysis_error = reason
            finished = all(item["terminal"] for item in observed.values())
            failed = any(item["stage"] == "failed" for item in observed.values())
            stage = "failed" if finished and failed else "complete" if finished and not analysis_error else "watching"
            status(root, stage, stages=observed, analysis_error=analysis_error)
            if finished and (failed or analysis_error is None):
                return
            time.sleep(45)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("stage", nargs="+")
    args = parser.parse_args()
    run = args.run.resolve()
    if args.worker:
        watch(run, args.stage)
    else:
        root = run / "monitor"
        root.mkdir(exist_ok=True)
        command = [sys.executable, "-B", "-u", "-m", "scripts.rres_evidence_full.monitor",
                   "--worker", "--run", str(run), *args.stage]
        with (root / "worker.log").open("ab") as log:
            worker = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
        print(worker.pid)
