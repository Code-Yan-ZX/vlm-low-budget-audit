"""Freeze the matched counterfactual effect distillation and launch it."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze


SOURCE = ROOT / "Qwen_vl"
RUN = SOURCE / "outputs/rres_effect_distill/run_20261127"
REFERENCE = SOURCE / "outputs/rres_counterfactual_train/run_20261127/freeze.json"
PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")
PACKAGES = ("rres_effect_distill", "rres_counterfactual_train", "rres_edit_transplant", "rres_field_distill",
            "rres_repair", "rres_patch_alignment", "hawk_full", "rres_auto_roi", "rres_foveated_canvas",
            "rres_keep_where", "student_transfer")


def freeze(run):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json")):
        raise FileExistsError("This execution already owns a freeze")
    manifest = read(run / "data/manifest.json")
    items = manifest["items"]
    counts = {role: sum(item["role"] == role for item in items) for role in
              ("fit_edit", "fit_natural", "dev_natural", "test_natural")}
    if (counts != {"fit_edit":236,"fit_natural":256,"dev_natural":64,"test_natural":512}
            or len(manifest["gates"]) != 4 or len(manifest["timing"]) != 32):
        raise ValueError(f"Unexpected roster: {counts}")
    stage = {"seconds": 14400, "timing_repeats": 2,
             "train": {"seed": 20261127, "epochs": 2, "learning_rate": 1e-5, "margin": 1.0,
                       "margin_weight": .15, "checkpoint_interval": 32,
                       "teacher_temperature": 2.0, "effect_weight": .15},
             "expected_counts": {"gate": 24, "qa": 2560, "timing": 320, "warmup": 5}}
    save(run / "stage.json", stage)
    paths = {run / "stage.json"}
    paths.update(path for path in (run / "data").glob("*") if path.is_file() and path.suffix in {".json", ".png"})
    for item in items:
        for field, checksum in (("image_path", "image_sha256"), ("source_image_path", "source_image_sha256")):
            path = Path(item[field])
            if path not in paths and sha(path) != item[checksum]:
                raise ValueError(f"Input changed: {item['id']}/{field}")
            paths.add(path)
    snap = run / "snapshot/Qwen_vl"
    snap.mkdir(parents=True, exist_ok=False)
    sources = [path for package in PACKAGES for path in sorted((SOURCE / "scripts" / package).glob("*.py"))]
    sources.append(SOURCE / "model/pruner.py")
    for source in sources:
        target = snap / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    navigation = snap.parent / "navigation"
    navigation.mkdir()
    for name in ("rres_effect_distill_prereg_20261127.md", "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(ROOT / "docs" / name, navigation)))
    refs = read(REFERENCE)["files"]
    entries = {row["path"]: row for row in refs
               if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
               or "/site-packages/" in row["path"]}
    for path in sorted(paths):
        entries[str(path)] = {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
    save(run / "freeze.json", {"files": list(entries.values()), "reference_freeze": str(REFERENCE),
                               "reference_freeze_sha256": sha(REFERENCE)})
    return verify_freeze(run)


def launch(run):
    if (run / "launch.json").exists() or (run / "status.json").exists():
        raise FileExistsError("This run already has a worker")
    digest = verify_freeze(run)
    snap = run / "snapshot/Qwen_vl"
    command = [str(PYTHON), "-B", "-u", "-m", "scripts.rres_effect_distill.worker", "--run-dir", str(run)]
    env = dict(os.environ, PYTHONPATH=str(snap), CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (run / "worker.log").open("xb") as stream:
        process = subprocess.Popen(command, cwd=snap, env=env, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    save(run / "launch.json", {"pid": process.pid, "started_unix": time.time(), "command": command,
                               "cwd": str(snap), "freeze_sha256": digest})
    return process.pid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=RUN, type=Path)
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    path = args.run_dir.resolve()
    print(launch(path) if args.start else freeze(path), flush=True)
