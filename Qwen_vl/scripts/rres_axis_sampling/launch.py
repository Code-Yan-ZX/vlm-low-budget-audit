"""Freeze the axis sampling study and start its single-card worker."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.rres_auto_roi.locator import dependency_paths
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze


SOURCE = ROOT / "Qwen_vl"
RUN = SOURCE / "outputs/rres_axis_sampling/run_20261127"
REFERENCE = SOURCE / "outputs/rres_context_strip/run_20261127/freeze.json"
PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")
PACKAGES = ("rres_axis_sampling", "rres_context_strip", "rres_row_transport", "rres_effect_distill", "rres_counterfactual_train", "rres_edit_transplant",
            "rres_field_distill", "rres_repair", "rres_patch_alignment", "hawk_full", "rres_auto_roi",
            "rres_foveated_canvas", "rres_keep_where", "student_transfer")


def freeze(run):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json")):
        raise FileExistsError("Run already has a freeze or process")
    manifest = read(run / "data/manifest.json")
    if manifest["counts"] != {"dev":256, "test":512} or len(manifest["items"]) != 768:
        raise ValueError("Incorrect development or test roster")
    stage = {"seconds": 5400, "timing_repeats": 2, "diagnostic_cap": 256,
             "active_gate": "TextVQA_TRAIN_23341",
             "expected_counts": {"gate":20,"historical_replay":4,"dev_qa":256,
                                 "qa":1024,"timing":128,"warmup":2}}
    save(run / "stage.json", stage)
    paths = {run / "stage.json", *dependency_paths()}
    paths.update(path for path in (run / "data").glob("*") if path.is_file() and path.suffix in {".json", ".png"})
    for item in manifest["items"]:
        for field, checksum in (("image_path", "image_sha256"), ("source_image_path", "source_image_sha256")):
            path = Path(item[field])
            if path not in paths and sha(path) != item[checksum]:
                raise ValueError(f"Input changed: {item['id']}/{field}")
            paths.add(path)
    snapshot = run / "snapshot/Qwen_vl"
    snapshot.mkdir(parents=True, exist_ok=False)
    sources = [p for package in PACKAGES for p in sorted((SOURCE / "scripts" / package).glob("*.py"))]
    sources.append(SOURCE / "model/pruner.py")
    for source in sources:
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    nav = snapshot.parent / "navigation"
    nav.mkdir()
    for name in ("rres_axis_sampling_prereg_20261127.md", "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(ROOT / "docs" / name, nav)))
    entries = {entry["path"]: entry for entry in read(REFERENCE)["files"]
               if Path(entry["path"]).is_relative_to(MODEL) or Path(entry["path"]).is_relative_to(UPSTREAM)
               or "/site-packages/" in entry["path"]}
    for path in sorted(paths):
        entries[str(path)] = {"path":str(path), "sha256":sha(path), "size":path.stat().st_size}
    save(run / "freeze.json", {"files":list(entries.values()), "reference_freeze":str(REFERENCE),
                               "reference_freeze_sha256":sha(REFERENCE)})
    return verify_freeze(run)


def launch(run):
    if (run / "launch.json").exists() or (run / "status.json").exists():
        raise FileExistsError("Worker already recorded")
    digest = verify_freeze(run)
    snapshot = run / "snapshot/Qwen_vl"
    command = [str(PYTHON), "-B", "-u", "-m", "scripts.rres_axis_sampling.worker", "--run-dir", str(run)]
    env = dict(os.environ, PYTHONPATH=str(snapshot), CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (run / "worker.log").open("xb") as log:
        process = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    save(run / "launch.json", {"pid": process.pid, "started_unix":time.time(), "command":command,
                               "cwd":str(snapshot), "freeze_sha256":digest})
    return process.pid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    path = args.run_dir.resolve()
    print(launch(path) if args.start else freeze(path), flush=True)
