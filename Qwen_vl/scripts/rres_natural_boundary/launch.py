"""Freeze an eligible natural evidence panel and run its seven conditions."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_boundary.panel import PILOT_MINIMUM
from scripts.rres_natural_readout.launch import LOCK, PYTHON, SOURCE, local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze


PACKAGE = "rres_natural_boundary"
OUTPUT = SOURCE / "outputs" / PACKAGE
REFERENCE = SOURCE / "outputs/rres_natural_readout/run_20261202"
PROTOCOL = "rres_natural_evidence_boundary_prereg_20261202.md"
POLICY_PROTOCOL = "rres_natural_boundary_policy_prereg_20261202.md"
LOAD_SECONDS, POST_LOAD_SECONDS, GPU_WAIT_SECONDS = 420, 2700, 1800
BASE = [str(PYTHON), "-B", "-u", "-m"]


def arguments(run):
    return ["--run-dir", str(run), "--candidate-manifest", str(run / "data/manifest.json"),
            "--panel", str(run / "panel.json")]


def worker(run):
    return [*BASE, f"scripts.{PACKAGE}.worker", *arguments(run), "--seconds", str(POST_LOAD_SECONDS)]


def study(run):
    return read(run / "panel.json").get("study_kind") == "prediction_policy"


def freeze(run):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "launch.json")):
        raise FileExistsError(f"Preserving the existing run at {run}")
    manifest = run / "data/manifest.json"
    readers_path, panel_path = run / "readers.json", run / "panel.json"
    candidates = read(manifest)
    panel = read(panel_path)
    if panel["candidate_manifest_sha256"] != sha(manifest) or panel["reader_sha256"] != sha(readers_path):
        raise ValueError("The reader receipts or candidate manifests differ from the panel")
    parents = len(panel["items"])
    policy = study(run)
    if policy:
        if (parents != 305 or {item["id"] for item in panel["items"]} != {item["id"] for item in candidates["items"]}
                or candidates.get("expanded_grid") is not None
                or panel["policy_sha256"] != sha(SOURCE / "scripts" / PACKAGE / "policy_panel.py")):
            raise ValueError("The policy study requires precisely the full original +18% roster")
        gates, arms, protocol = 14, 5, POLICY_PROTOCOL
    else:
        if len(panel["pairs"]) < PILOT_MINIMUM or not 2 <= parents <= 208:
            raise ValueError("Matched overlap is below the fixed strict-panel budget")
        gates, arms, protocol = 18, 7, PROTOCOL
    subprocess.run([*worker(run), "--preflight"], cwd=SOURCE,
                   env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    cpu = read(preflight)
    if (cpu["panel_sha256"] != sha(panel_path) or cpu["candidate_manifest_sha256"] != sha(manifest)
            or cpu["expected_counts"] != {"gate": gates, "qa": arms * parents}):
        raise ValueError("The worker preflight did not bind the expected panel and conditions")
    paths = {path for path in (run / "data").rglob("*") if path.is_file()}
    paths.update((readers_path, panel_path, preflight, REFERENCE / "freeze.json"))
    if policy:
        paths.update(OUTPUT / name / "panel.json" for name in ("run_20261202", "run_20261202_2x_area"))
    reader_inputs = read(readers_path)["readers"]
    for name, expected in reader_inputs.get("secondary", {}).get("asset_sha256", {}).items():
        asset = OUTPUT / "cpu_reader_assets" / name
        if sha(asset) != expected:
            raise ValueError(f"The frozen CPU reader uses a different artifact: {asset}")
        paths.add(asset)
    if variant := candidates.get("expanded_grid"):
        initial = Path(variant["candidate_manifest"])
        initial_panel = initial.parent.parent / "panel.json"
        if sha(initial) != variant["candidate_manifest_sha256"] or sha(initial_panel) != variant["initial_panel_sha256"]:
            raise ValueError("The original grid receipts changed after the fallback")
        paths.update((initial, initial_panel, initial.parent.parent / "readers.json"))

    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for name in (protocol, "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(SOURCE.parent / "docs" / name, navigation / name)))
    package = SOURCE / "scripts" / PACKAGE
    sources = local_sources(sorted(package.glob("*.py"))) | {SOURCE / "model/pruner.py"}
    for source in sorted(sources):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    inherited = [row for row in read(REFERENCE / "freeze.json")["files"]
                 if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
                 or "/site-packages/" in row["path"]]
    if not any(row.get("verified_weight_stat") for row in inherited):
        raise ValueError("The prior natural-model freeze has no pinned model weights")
    rows = inherited + [{"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
                        for path in sorted(paths)]
    save(run / "freeze.json", {"files": rows, "resource_limits_seconds": {"admission": GPU_WAIT_SECONDS,
                                                                         "model_load": LOAD_SECONDS,
                                                                         "inference_after_load": POST_LOAD_SECONDS}})
    return verify_freeze(run)


def execute(run, digest):
    if any((run / name).exists() for name in ("worker.log", "launch.json", "status.json")):
        raise FileExistsError(f"Preserving prior execution attempt at {run}")
    snap = run / "snapshot/Qwen_vl"
    cmd = worker(run)
    with LOCK.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.time()
        admission = {"stage": "waiting", "pid": os.getpid(), "freeze_sha256": digest,
                     "started_unix": start, "deadline_unix": start + GPU_WAIT_SECONDS}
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
            with subprocess.Popen(cmd, cwd=snap, env=environment(snap), stdout=log, stderr=subprocess.STDOUT) as proc:
                save(run / "launch.json", {"pid": proc.pid, "command": cmd, "cwd": str(snap),
                                           "started_unix": time.time(), "freeze_sha256": digest})
                print(f"Natural evidence GPU PID {proc.pid}", flush=True)
                try:
                    code = proc.wait(timeout=LOAD_SECONDS + POST_LOAD_SECONDS)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise
                if code:
                    raise subprocess.CalledProcessError(code, cmd)
    if verify_freeze(run) != digest:
        raise ValueError("Frozen manifest changed during the experiment")
    reporter = "policy_report" if study(run) else "report"
    subprocess.run([*BASE, f"scripts.{PACKAGE}.{reporter}", *arguments(run)], cwd=snap, env=environment(snap), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not run.is_relative_to(OUTPUT) or run == OUTPUT:
        parser.error(f"Use an independent run directory under {OUTPUT}")
    digest = verify_freeze(run) if args.start_frozen else freeze(run)
    print(f"Frozen natural evidence panel {digest}", flush=True)
    if not args.freeze_only:
        execute(run, digest)
