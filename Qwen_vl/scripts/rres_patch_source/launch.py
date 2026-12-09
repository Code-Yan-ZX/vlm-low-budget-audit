"""Freeze and run the fixed-budget source-residual pilot on the shared A40."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import LOCK, PYTHON, SOURCE, local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze


PACKAGE = "rres_patch_source"
OUTPUT = SOURCE / "outputs" / PACKAGE
REFERENCE = SOURCE / "outputs/rres_natural_readout/run_20261202"
REFERENCE_DIGEST = "006236c2a850fcd6bfbb39c3c45212765422fc988afd095b095e1baac4621ce2"
MANIFEST = REFERENCE / "data/manifest.json"
PROTOCOL = "rres_patch_source_prereg_20261202.md"
LOAD_SECONDS = 420
POST_LOAD_SECONDS = 1800
GPU_WAIT_SECONDS = 1800
BASE = [str(PYTHON), "-B", "-u", "-m"]


def worker_arguments(run):
    return [*BASE, f"scripts.{PACKAGE}.worker", "--manifest", str(MANIFEST),
            "--run-dir", str(run), "--seconds", str(POST_LOAD_SECONDS)]


def freeze(run):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "launch.json")):
        raise FileExistsError(f"Preserving the existing run at {run}")
    if verify_freeze(REFERENCE) != REFERENCE_DIGEST:
        raise ValueError("The inherited pilot has a different freeze")
    reference_status = read(REFERENCE / "status.json")
    if (reference_status["stage"] != "complete" or reference_status["counts"] != {"qa": 384, "gate": 8}
            or reference_status["manifest_sha256"] != sha(MANIFEST)):
        raise ValueError("Expected a complete natural pilot on the frozen roster")

    preflight_env = dict(environment(SOURCE), CUDA_VISIBLE_DEVICES="")
    subprocess.run([*worker_arguments(run), "--preflight"], cwd=SOURCE, env=preflight_env, check=True)
    preflight = run / "worker_preflight.json"
    if read(preflight)["manifest_sha256"] != sha(MANIFEST):
        raise ValueError("Patch-source preflight used a different roster")

    stage = run / "stage.json"
    save(stage, {"inherited_exposure": True, "parents": 128, "strata": {"small": 96, "guard": 32},
                 "planned_qa": 512, "maximum_gate_calls": 8, "load_seconds": LOAD_SECONDS,
                 "post_load_seconds": POST_LOAD_SECONDS, "gpu_wait_seconds": GPU_WAIT_SECONDS})
    paths = {preflight, stage, REFERENCE / "freeze.json", REFERENCE / "status.json",
             REFERENCE / "requests.jsonl", REFERENCE / "analysis/report.json",
             REFERENCE / "analysis/source_residual_probe.json"}
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for name in (PROTOCOL, "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(SOURCE.parent / "docs" / name, navigation / name)))
    package = SOURCE / "scripts" / PACKAGE
    entries = [package / name for name in ("worker.py", "operator.py", "report.py", "launch.py")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))

    rows = read(REFERENCE / "freeze.json")["files"]
    rows.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in sorted(paths))
    save(run / "freeze.json", {"files": rows, "reference_freeze": str(REFERENCE / "freeze.json"),
                               "reference_freeze_sha256": REFERENCE_DIGEST})
    return verify_freeze(run)


def execute(run, digest):
    if any((run / name).exists() for name in ("worker.log", "launch.json", "status.json")):
        raise FileExistsError(f"Preserving the existing execution attempt at {run}")
    snapshot = run / "snapshot/Qwen_vl"
    command = worker_arguments(run)
    with LOCK.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.time()
        admission = {"stage": "waiting", "pid": os.getpid(), "started_unix": started,
                     "deadline_unix": started + GPU_WAIT_SECONDS, "freeze_sha256": digest}
        save(run / "admission.json", admission)
        print("Waiting for a free A40", flush=True)
        try:
            ready = wait_clear(GPU(), owner=-1, deadline=admission["deadline_unix"],
                               minimum_free_bytes=25 * 1024**3, allow_ollama_unload=False)
        except TimeoutError:
            save(run / "admission.json", dict(admission, stage="gpu_wait_expired", ended_unix=time.time()))
            raise
        save(run / "admission.json", dict(admission, stage="admitted", ended_unix=time.time(), gpu_before=ready))
        with (run / "worker.log").open("xb") as log:
            with subprocess.Popen(command, cwd=snapshot, env=environment(snapshot), stdout=log,
                                  stderr=subprocess.STDOUT) as process:
                save(run / "launch.json", {"pid": process.pid, "command": command, "cwd": str(snapshot),
                                           "started_unix": time.time(), "freeze_sha256": digest})
                print(f"Patch-source GPU worker PID {process.pid}", flush=True)
                try:
                    code = process.wait(timeout=LOAD_SECONDS + POST_LOAD_SECONDS)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    raise
                if code:
                    raise subprocess.CalledProcessError(code, command)

    if verify_freeze(run) != digest:
        raise ValueError("Frozen manifest changed during the experiment")
    subprocess.run([*BASE, f"scripts.{PACKAGE}.report", "--run-dir", str(run), "--manifest", str(MANIFEST),
                    "--reference", str(REFERENCE)], cwd=snapshot, env=environment(snapshot), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT / "run_20261202")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not run.is_relative_to(OUTPUT) or run == OUTPUT:
        parser.error(f"Use an independent run directory inside {OUTPUT}")
    digest = verify_freeze(run) if args.start_frozen else freeze(run)
    print(f"Frozen patch-source pilot {digest}", flush=True)
    if not args.freeze_only:
        execute(run, digest)
