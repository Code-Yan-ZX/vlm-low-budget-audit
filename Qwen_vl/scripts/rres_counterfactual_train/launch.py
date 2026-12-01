"""Freeze all inference dependencies and launch the matched training study."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze


SOURCE = ROOT / "Qwen_vl"
RUN = SOURCE / "outputs/rres_counterfactual_train/run_20261127"
REFERENCE = SOURCE / "outputs/rres_patch_alignment/run_20261127/freeze.json"
PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")
PACKAGES = ("rres_counterfactual_train", "rres_field_distill", "rres_repair", "rres_patch_alignment",
            "hawk_full", "rres_auto_roi", "rres_foveated_canvas", "rres_keep_where", "student_transfer")
DOCUMENTS = ("rres_counterfactual_train_prereg_20261127.md", "RESEARCH_CURRENT.md")


def freeze(run):
    if any((run / key).exists() for key in ("snapshot", "freeze.json", "status.json")):
        raise FileExistsError("This run already has a freeze or process")
    manifest = read(run / "data/manifest.json")
    items = manifest["items"]
    roles = {name: [item for item in items if item["role"] == name]
             for name in ("fit_edit", "fit_natural", "dev_natural", "test_natural")}
    if (len(roles["fit_edit"]) < 192 or len(roles["fit_edit"]) % 2
            or [len(roles[name]) for name in ("fit_natural", "dev_natural", "test_natural")] != [256, 64, 512]
            or len(manifest["timing"]) != 32 or len(manifest["gates"]) != 4):
        raise ValueError("Data panel does not meet the frozen contract")
    stage = {"seconds": 14400, "timing_repeats": 2,
             "train": {"seed": 20261127, "epochs": 2, "learning_rate": 1e-5, "margin": 1.0,
                       "margin_weight": .15, "checkpoint_interval": 32},
             "expected_counts": {"gate": 20, "qa": 2048, "timing": 256, "warmup": 4}}
    save(run / "stage.json", stage)
    paths = {run / "stage.json"}
    paths.update(path for path in (run / "data").glob("*") if path.is_file() and path.suffix in {".json", ".png"})
    for item in items:
        for key, digest_key in (("image_path", "image_sha256"), ("source_image_path", "source_image_sha256")):
            path = Path(item[key])
            if path not in paths and sha(path) != item[digest_key]:
                raise ValueError(f"Input changed: {item['id']}/{key}")
            paths.add(path)
    snapshot = run / "snapshot" / "Qwen_vl"
    snapshot.mkdir(parents=True, exist_ok=False)
    sources = [p for pkg in PACKAGES for p in sorted((SOURCE / "scripts" / pkg).glob("*.py"))]
    sources.append(SOURCE / "model/pruner.py")
    for source in sources:
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    navigation = snapshot.parent / "navigation"
    navigation.mkdir()
    for name in DOCUMENTS:
        paths.add(Path(shutil.copy2(ROOT / "docs" / name, navigation)))
    entries = {entry["path"]: entry for entry in read(REFERENCE)["files"]
               if Path(entry["path"]).is_relative_to(MODEL) or Path(entry["path"]).is_relative_to(UPSTREAM)
               or "/site-packages/" in entry["path"]}
    for path in sorted(paths):
        entries[str(path)] = {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
    save(run / "freeze.json", {"files": list(entries.values()), "reference_freeze": str(REFERENCE),
                               "reference_freeze_sha256": sha(REFERENCE)})
    return verify_freeze(run)


def launch(run):
    if (run / "launch.json").exists() or (run / "status.json").exists():
        raise FileExistsError("This run already has an owner")
    digest = verify_freeze(run)
    snapshot = run / "snapshot/Qwen_vl"
    command = [str(PYTHON), "-B", "-u", "-m", "scripts.rres_counterfactual_train.worker", "--run-dir", str(run)]
    env = dict(os.environ, PYTHONPATH=str(snapshot), CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (run / "worker.log").open("xb") as log:
        process = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    save(run / "launch.json", {"pid": process.pid, "freeze_sha256": digest,
                               "started_unix": time.time(), "command": command, "cwd": str(snapshot)})
    return process.pid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    print(launch(run) if args.start else freeze(run), flush=True)
