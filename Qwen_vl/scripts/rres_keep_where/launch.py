"""Freeze and launch the one-encode TextVQA experiment."""

from argparse import ArgumentParser, SUPPRESS
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze


RUN = ROOT / "Qwen_vl/outputs/rres_keep_where/run_20261127"
PREVIOUS = ROOT / "Qwen_vl/outputs/rres_evidence_full/run_20261126/baselines/freeze.json"
PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")
DOC = ROOT / "docs/rres_keep_where_prereg_20261127.md"
NAVIGATION = ROOT / "docs/RESEARCH_CURRENT.md"
PACKAGES = ("hawk_full", "rres_repair", "rres_night_uniform", "rres_auto_roi",
            "rres_foveated_canvas", "rres_keep_where", "student_transfer")
INPUTS = ("manifest.json", "fit_dev_targets_private.json", "test_targets_private.json",
          "preparation_audit.json", "historical_replays.json")


def freeze(run, assets):
    from .selector import detector_dependencies

    assets = [*detector_dependencies(), *assets]
    source = ROOT / "Qwen_vl"
    previous = read(PREVIOUS)["files"]
    inputs = [run / "data" / name for name in INPUTS]
    paths = set(inputs)
    manifest = read(inputs[0])
    if manifest["counts"] != {"fit": 640, "dev": 160, "test": 768}:
        raise ValueError("Prepared roles differ from the protocol")
    if not (source / "scripts/rres_keep_where/runner.py").is_file():
        raise FileNotFoundError("Runner is not ready")
    for path in (*inputs, *assets):
        if not path.is_file():
            raise FileNotFoundError(path)
    if (run / "freeze.json").exists() or (run / "snapshot").exists():
        raise FileExistsError("This execution already has a snapshot")

    paths.update(assets)
    for item in manifest["items"]:
        path = Path(item["image_path"])
        if sha(path) != item["image_sha256"]:
            raise ValueError(f"The prepared image bytes changed: {item['id']}")
        paths.add(path)
    replays = read(run / "data/historical_replays.json")
    if len(replays["items"]) != 4:
        raise ValueError("Four historical replay rows are required")
    for item in replays["items"]:
        paths.add(Path(item["image_path"]))
    if (run / "cpu_selector_timing_final.json").is_file():
        paths.add(run / "cpu_selector_timing_final.json")

    snapshot = run / "snapshot" / "Qwen_vl"
    snapshot.mkdir(parents=True, exist_ok=False)

    def copy(rel):
        target = snapshot / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / rel, target)
        paths.add(target)

    for package in PACKAGES:
        for path in sorted((source / "scripts" / package).glob("*.py")):
            copy(path.relative_to(source))
    copy(Path("model/pruner.py"))
    navigation = run / "snapshot" / "navigation"
    navigation.mkdir()
    for document in (DOC, NAVIGATION):
        paths.add(Path(shutil.copy2(document, navigation)))

    save(run / "stage.json", {"seconds": 16000, "oracle_count": 256})
    paths.add(run / "stage.json")
    # Reuse previously hashed weight witnesses and verify the same patched runtime.
    entries = {
        row["path"]: row for row in previous
        if Path(row["path"]).is_relative_to(MODEL)
        or Path(row["path"]).is_relative_to(UPSTREAM)
        or "/site-packages/" in row["path"]
    }
    for path in sorted(paths):
        entries[str(path)] = {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
    save(run / "freeze.json", {"files": list(entries.values()),
                               "reference_freeze": str(PREVIOUS),
                               "reference_freeze_sha256": sha(PREVIOUS)})
    return verify_freeze(run)


def launch(run):
    digest = verify_freeze(run)
    status_file = run / "status.json"
    launch_file = run / "launch.json"
    if status_file.exists() or launch_file.exists():
        raise FileExistsError("An execution already owns this run")
    snapshot = run / "snapshot" / "Qwen_vl"
    command = [str(PYTHON), "-B", "-u", "-m", "scripts.rres_keep_where.launch", "--supervise", "--run-dir", str(run)]
    env = dict(os.environ, PYTHONPATH=str(snapshot), CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    started = time.time()
    with (run / "worker.log").open("xb") as log:
        worker = subprocess.Popen(command, cwd=snapshot, stdin=subprocess.DEVNULL, stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True, env=env)
    save(launch_file, {"supervisor_pid": worker.pid, "started_unix": started, "command": command,
                       "cwd": str(snapshot), "freeze_sha256": digest})
    return worker.pid


def supervise(run):
    code = subprocess.run([str(PYTHON), "-B", "-u", "-m", "scripts.rres_keep_where.runner",
                           "--run-dir", str(run)], check=False).returncode
    save(run / "inference_exit.json", {"exit_code": code, "unix": time.time()})
    if code:
        return code
    code = subprocess.run([str(PYTHON), "-B", "-u", "-m", "scripts.rres_keep_where.analyze",
                           "--run-dir", str(run)], check=False).returncode
    save(run / "analysis_exit.json", {"exit_code": code, "unix": time.time()})
    return code


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--asset", action="append", type=Path, default=[])
    parser.add_argument("--start", action="store_true")
    parser.add_argument("--supervise", action="store_true", help=SUPPRESS)
    options = parser.parse_args()
    run_dir = options.run_dir.resolve()
    if options.supervise:
        raise SystemExit(supervise(run_dir))
    if not (run_dir / "freeze.json").exists():
        print(freeze(run_dir, [asset.absolute() for asset in options.asset]), flush=True)
    if options.start:
        print(launch(run_dir), flush=True)
