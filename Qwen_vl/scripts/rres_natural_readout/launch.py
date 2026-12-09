"""Freeze the natural-image readout pilot and run it on the shared A40."""

import argparse
import ast
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze


SOURCE = Path(__file__).resolve().parents[2]
PACKAGE = "rres_natural_readout"
DEFAULT_RUN = SOURCE / f"outputs/{PACKAGE}/run_20261202"
REFERENCE = ROOT / "Qwen_vl/outputs/rres_patch_alignment/run_20261127/freeze.json"
PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")
LOCK = ROOT / "Qwen_vl/outputs/rres_evidence_full/execution.lock"
PROTOCOL = "rres_natural_readout_prereg_20261202.md"
POST_LOAD_SECONDS = 1800
GPU_WAIT_SECONDS = 1800


def local_sources(entry_points):
    pending = list(entry_points)
    visited = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        syntax = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        names = set()
        for node in ast.walk(syntax):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names if alias.name.startswith("scripts."))
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("scripts."):
                names.add(node.module)
                names.update(f"{node.module}.{alias.name}" for alias in node.names)
        for name in sorted(names):
            relative = Path(*name.split("."))
            for candidate in ((SOURCE / relative).with_suffix(".py"), SOURCE / relative / "__init__.py"):
                if candidate.is_file() and candidate not in visited:
                    pending.append(candidate)
        if path == SOURCE / "scripts/hawk_full/engine.py":
            pending.append(SOURCE / "scripts/hawk_full/variants.py")
    return visited


def freeze(run):
    if not run.is_relative_to(SOURCE / "outputs" / PACKAGE):
        raise ValueError("Expected an independent natural pilot run directory in this checkout")
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "launch.json")):
        raise FileExistsError(f"Preserving the existing run at {run}")
    data = run / "data"
    manifest = data / "manifest.json"
    items = read(manifest)["items"]
    groups = {group: sum(item["stratum"] == group for item in items) for group in ("small", "guard")}
    if len(items) != 128 or len({item["parent"] for item in items}) != 128 or groups != {"small": 96, "guard": 32}:
        raise ValueError("Expected 128 distinct parents with 96 small and 32 guard items")
    paths = {path for path in data.rglob("*") if path.is_file()}
    preflight = run / "worker_preflight.json"
    if read(preflight)["manifest_sha256"] != sha(manifest):
        raise ValueError("Worker preflight used another pilot roster")
    paths.add(preflight)
    for item in items:
        if len(item["answers"]) != 10 or set(item["views"]) != {"native", "same_pixels", "source"}:
            raise ValueError(f"The natural pilot item contract changed: {item['id']}")
        if item["views"]["same_pixels"]["grid"] != item["views"]["source"]["grid"]:
            raise ValueError(f"The high-grid arms differ: {item['id']}")
        for view in item["views"].values():
            path = (data / view["path"]).resolve()
            if path not in paths or sha(path) != view["sha256"]:
                raise ValueError(f"Missing or changed prepared raster: {path}")

    stage = run / "stage.json"
    save(stage, {"families": len(items), "strata": groups, "planned_qa": 384, "maximum_gate_calls": 8,
                 "post_load_seconds": POST_LOAD_SECONDS, "gpu_wait_seconds": GPU_WAIT_SECONDS})
    paths.add(stage)
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for name in (PROTOCOL, "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(SOURCE.parent / "docs" / name, navigation / name)))
    package = SOURCE / "scripts" / PACKAGE
    execution = [package / name for name in ("worker.py", "report.py", "launch.py", "pixel_probe.py")]
    provenance = [package / "data.py", package / "digit_transfer.py", SOURCE / "model/pruner.py"]
    for source in sorted(local_sources(execution) | set(provenance)):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))

    rows = [entry for entry in read(REFERENCE)["files"]
            if Path(entry["path"]).is_relative_to(MODEL) or Path(entry["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in entry["path"]]
    if not any(entry.get("verified_weight_stat") for entry in rows):
        raise ValueError("The pinned model identities are absent from the reference freeze")
    rows.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in sorted(paths))
    save(run / "freeze.json", {"files": rows, "reference_freeze": str(REFERENCE),
                               "reference_freeze_sha256": sha(REFERENCE)})
    return verify_freeze(run)


def execute(run, digest):
    if any((run / name).exists() for name in ("worker.log", "launch.json", "status.json")):
        raise FileExistsError(f"Preserving the existing execution attempt at {run}")
    snapshot = run / "snapshot/Qwen_vl"
    base = [str(PYTHON), "-B", "-u", "-m"]
    command = [*base, f"scripts.{PACKAGE}.worker", "--manifest", str(run / "data/manifest.json"),
               "--run-dir", str(run), "--seconds", str(POST_LOAD_SECONDS)]
    started = time.time()
    with LOCK.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(run / "admission.json", {"stage": "waiting", "pid": os.getpid(), "started_unix": started,
                                      "deadline_unix": started + GPU_WAIT_SECONDS, "freeze_sha256": digest})
        print("Waiting for a free A40", flush=True)
        try:
            ready = wait_clear(GPU(), owner=-1, deadline=started + GPU_WAIT_SECONDS,
                               minimum_free_bytes=25 * 1024**3, allow_ollama_unload=False)
        except TimeoutError:
            save(run / "admission.json", {"stage": "gpu_wait_expired", "started_unix": started,
                                          "ended_unix": time.time(), "freeze_sha256": digest})
            raise
        save(run / "admission.json", {"stage": "admitted", "started_unix": started, "ended_unix": time.time(),
                                      "freeze_sha256": digest, "gpu_before": ready})
        with (run / "worker.log").open("xb") as log:
            with subprocess.Popen(command, cwd=snapshot, env=environment(snapshot), stdout=log,
                                  stderr=subprocess.STDOUT) as process:
                save(run / "launch.json", {"pid": process.pid, "command": command, "cwd": str(snapshot),
                                           "started_unix": time.time(), "freeze_sha256": digest})
                print(f"Natural readout GPU worker PID {process.pid}", flush=True)
                try:
                    code = process.wait(timeout=POST_LOAD_SECONDS + 420)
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
    subprocess.run([*base, f"scripts.{PACKAGE}.report", "--run-dir", str(run)], cwd=snapshot,
                   env=environment(snapshot), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    digest = verify_freeze(run) if args.start_frozen else freeze(run)
    print(f"Frozen natural readout trial {digest}", flush=True)
    if not args.freeze_only:
        execute(run, digest)
