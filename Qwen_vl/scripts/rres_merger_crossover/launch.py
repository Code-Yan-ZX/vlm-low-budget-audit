"""Freeze and run the full-image merger crossover on the shared A40."""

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


PACKAGE = "rres_merger_crossover"
OUTPUT = SOURCE / "outputs" / PACKAGE
REFERENCE = SOURCE / "outputs/rres_natural_boundary/run_20261202_policy"
REFERENCE_DIGEST = "52bc42e1d7fd6e823593219d55b820a0cd5aa34601690907d676ed718a075130"
MANIFEST = REFERENCE / "data/manifest.json"
GEOMETRY = OUTPUT / "cpu_transport_20261202/geometry.json"
WORD_COVERAGE = GEOMETRY.with_name("word_coverage.json")
PROTOCOL = "rres_merger_crossover_design_20261202.md"
COUNTS = {"gate": 12, "qa": 1220}
LOAD_SECONDS, POST_LOAD_SECONDS, ADMISSION_SECONDS = 420, 2700, 1800
BASE = [str(PYTHON), "-B", "-u", "-m"]


def arguments(run):
    return ["--run-dir", str(run), "--manifest", str(MANIFEST), "--geometry", str(GEOMETRY),
            "--reference", str(REFERENCE)]


def worker(run):
    return [*BASE, f"scripts.{PACKAGE}.worker", *arguments(run), "--seconds", str(POST_LOAD_SECONDS)]


def freeze(run):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "launch.json")):
        raise FileExistsError(f"Preserving the existing run at {run}")
    if verify_freeze(REFERENCE) != REFERENCE_DIGEST:
        raise ValueError("The previous natural run has a different freeze")
    previous = read(REFERENCE / "status.json")
    if (previous["stage"] != "complete" or previous["counts"] != {"gate": 14, "qa": 1525}
            or previous["candidate_manifest_sha256"] != sha(MANIFEST)):
        raise ValueError("The natural reference did not complete on the expected roster")
    package = SOURCE / "scripts" / PACKAGE
    geom = read(GEOMETRY)
    overlap = read(WORD_COVERAGE)
    if (geom["parents"] != 305 or geom["manifest_sha256"] != sha(MANIFEST)
            or not geom["identity_and_native_roundtrip_exact"]
            or geom["implementation_sha256"] != sha(package / "transport.py")
            or overlap["geometry_sha256"] != sha(GEOMETRY) or overlap["manifest_sha256"] != sha(MANIFEST)):
        raise ValueError("The previous geometry audit is not bound to the executed index implementation")

    subprocess.run([*worker(run), "--preflight"], cwd=SOURCE,
                   env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    cpu = read(preflight)
    if cpu["manifest_sha256"] != sha(MANIFEST) or cpu["expected_counts"] != COUNTS:
        raise ValueError("CPU preflight does not bind the expected roster and number of requests")

    paths = {preflight, GEOMETRY, WORD_COVERAGE, REFERENCE / "freeze.json", REFERENCE / "status.json",
             REFERENCE / "requests.jsonl", REFERENCE / "analysis/policy_report.json"}
    stage = run / "stage.json"
    save(stage, {"scope": "crossover on 305 outcome-exposed natural photos", "counts": COUNTS,
                 "limits_seconds": {"load": LOAD_SECONDS, "post_load": POST_LOAD_SECONDS,
                                    "wait_for_admission": ADMISSION_SECONDS}, "training": False})
    paths.add(stage)
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for name in (PROTOCOL, "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(SOURCE.parent / "docs" / name, navigation / name)))
    entries = [package / name for name in ("worker.py", "report.py", "transport.py", "launch.py")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))

    rows = read(REFERENCE / "freeze.json")["files"]
    rows.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in sorted(paths))
    save(run / "freeze.json", {"files": rows, "reference_freeze": str(REFERENCE / "freeze.json"),
                               "reference_freeze_sha256": REFERENCE_DIGEST})
    return verify_freeze(run)


def execute_bound(run, digest, cmd, report, label, post_load_seconds=POST_LOAD_SECONDS):
    if any((run / name).exists() for name in ("worker.log", "launch.json", "status.json")):
        raise FileExistsError(f"Preserving the previous execution attempt at {run}")
    snapshot = run / "snapshot/Qwen_vl"
    with LOCK.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.time()
        admission = {"stage": "waiting", "pid": os.getpid(), "freeze_sha256": digest,
                     "started_unix": started, "deadline_unix": started + ADMISSION_SECONDS}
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
            with subprocess.Popen(cmd, cwd=snapshot, env=environment(snapshot), stdout=log,
                                  stderr=subprocess.STDOUT) as process:
                save(run / "launch.json", {"pid": process.pid, "command": cmd, "cwd": str(snapshot),
                                           "started_unix": time.time(), "freeze_sha256": digest})
                print(f"{label} GPU PID {process.pid}", flush=True)
                try:
                    code = process.wait(timeout=LOAD_SECONDS + post_load_seconds)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    raise
                if code:
                    raise subprocess.CalledProcessError(code, cmd)
    if verify_freeze(run) != digest:
        raise ValueError("Frozen inputs changed during the experiment")
    subprocess.run(report, cwd=snapshot, env=environment(snapshot), check=True)


def execute(run, digest):
    execute_bound(run, digest, worker(run), [*BASE, f"scripts.{PACKAGE}.report", *arguments(run)], "Merger crossover")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT / "run_20261202")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not run.is_relative_to(OUTPUT) or run == OUTPUT:
        parser.error(f"Use an independent run directory under {OUTPUT}")
    digest = verify_freeze(run) if args.start_frozen else freeze(run)
    print(f"Frozen merger crossover {digest}", flush=True)
    if not args.freeze_only:
        execute(run, digest)
