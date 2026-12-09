"""Freeze and run the bounded, forward-only merger diagnostic."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze


SOURCE = Path(__file__).resolve().parents[2]
DEFAULT_RUN = SOURCE / "outputs/rres_merger_readout/run_20261202"
REFERENCE = ROOT / "Qwen_vl/outputs/rres_patch_alignment/run_20261127/freeze.json"
PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")
LOCK = ROOT / "Qwen_vl/outputs/rres_evidence_full/execution.lock"
PROTOCOL = "rres_merger_readout_prereg_20261202.md"
HARD_ADDENDUM = "rres_merger_readout_hard_addendum_20261202.md"
PANEL_COUNTS = {"standard": 24, "hard": 12}
DEPENDENCIES = (
    "model/pruner.py",
    "scripts/hawk_full/analyze_full.py",
    "scripts/hawk_full/engine.py",
    "scripts/hawk_full/resources.py",
    "scripts/hawk_full/storage.py",
    "scripts/hawk_full/variants.py",
    "scripts/rres_foveated_canvas/data.py",
    "scripts/rres_patch_alignment/report.py",
    "scripts/rres_patch_alignment/worker.py",
    "scripts/rres_repair/__init__.py",
    "scripts/rres_repair/common.py",
    "scripts/rres_repair/telemetry.py",
)
SECONDS = 2400


def freeze(run):
    if not run.is_relative_to(SOURCE / "outputs/rres_merger_readout"):
        raise ValueError("Run directory must be inside this checkout's merger experiment outputs")
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "launch.json", "status.json")):
        raise FileExistsError(f"Run already contains a frozen attempt: {run}")
    data = run / "data"
    manifest = read(data / "manifest.json")
    families = manifest["families"]
    panel = manifest.get("panel", "standard")
    count = PANEL_COUNTS[panel]
    if len(families) != count or len({family["id"] for family in families}) != count:
        raise ValueError(f"Expected the fixed {count}-family {panel} roster")
    sources = [SOURCE / name for name in DEPENDENCIES]
    package = SOURCE / "scripts/rres_merger_readout"
    sources.extend(package / name for name in ("data.py", "worker.py", "report.py", "launch.py"))
    preflight = run / "worker_preflight.json"
    if read(preflight)["manifest_sha256"] != sha(data / "manifest.json"):
        raise ValueError("Worker preflight used another synthetic manifest")
    paths = [preflight, *(path for path in sorted(data.rglob("*")) if path.is_file())]
    if sha(package / "data.py") != manifest["generator_source_sha256"]:
        raise ValueError("Synthetic manifest was prepared with another data generator version")
    for name, digest in manifest["font_sha256"].items():
        font = Path(name)
        if sha(font) != digest:
            raise ValueError(f"Synthetic data font changed: {font}")
        paths.append(font)
    stage = {"panel": panel, "families": count, "clean": 24 * count, "intervention": 16 * count,
             "seconds_post_load": SECONDS}
    save(run / "stage.json", stage)
    paths.append(run / "stage.json")
    snapshot = run / "snapshot/Qwen_vl"
    for source in sources:
        destination = snapshot / source.relative_to(SOURCE)
        destination.parent.mkdir(parents=True, exist_ok=True)
        paths.append(Path(shutil.copy2(source, destination)))
    navigation = snapshot.parent / "navigation"
    navigation.mkdir()
    documents = [PROTOCOL, "RESEARCH_CURRENT.md"]
    if panel == "hard":
        documents.append(HARD_ADDENDUM)
    for name in documents:
        paths.append(Path(shutil.copy2(SOURCE.parent / "docs" / name, navigation / name)))

    inherited = []
    for entry in read(REFERENCE)["files"]:
        path = Path(entry["path"])
        if path.is_relative_to(MODEL) or path.is_relative_to(UPSTREAM) or path.name == "vision_process.py":
            inherited.append(entry)
    if not any(entry.get("verified_weight_stat") for entry in inherited):
        raise ValueError("Missing pinned checkpoint weights in inherited model freeze")
    freeze_rows = [{"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in paths]
    save(run / "freeze.json", {"files": inherited + freeze_rows,
                               "reference_freeze": str(REFERENCE), "reference_freeze_sha256": sha(REFERENCE)})
    return verify_freeze(run)


def environment(snapshot):
    return dict(os.environ, PYTHONPATH=str(snapshot), CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1",
                HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def execute(run, digest):
    if any((run / name).exists() for name in ("worker.log", "launch.json", "status.json")):
        raise FileExistsError(f"Run already has an execution attempt: {run}")
    snapshot = run / "snapshot/Qwen_vl"
    manifest = run / "data/manifest.json"
    base = [str(PYTHON), "-B", "-u", "-m"]
    command = [*base, "scripts.rres_merger_readout.worker", "--manifest", str(manifest),
               "--run-dir", str(run), "--seconds", str(SECONDS)]
    with LOCK.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ready = wait_clear(GPU(), owner=-1, deadline=time.time() + 180, minimum_free_bytes=25 * 1024**3,
                           allow_ollama_unload=False)
        with (run / "worker.log").open("xb") as log:
            with subprocess.Popen(command, cwd=snapshot, env=environment(snapshot), stdout=log,
                                  stderr=subprocess.STDOUT) as process:
                save(run / "launch.json", {"pid": process.pid, "command": command, "cwd": str(snapshot),
                                           "started_unix": time.time(), "freeze_sha256": digest, "gpu_before": ready})
                print(f"Merger diagnostic GPU worker PID {process.pid}", flush=True)
                try:
                    code = process.wait(timeout=SECONDS + 420)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    raise
                if code != 0:
                    raise subprocess.CalledProcessError(code, command)

    if verify_freeze(run) != digest:
        raise ValueError("Frozen run manifest changed during inference")
    report = [*base, "scripts.rres_merger_readout.report", "--run-dir", str(run)]
    subprocess.run(report, cwd=snapshot, env=environment(snapshot), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    digest = verify_freeze(run) if args.start_frozen else freeze(run)
    print(f"Frozen run {digest}", flush=True)
    if not args.freeze_only:
        execute(run, digest)
