"""Preflight and launch the frozen one-card character intervention."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze

from .report import ARMS


SOURCE = ROOT / "Qwen_vl"
RUN = SOURCE / "outputs/rres_edit_transplant/run_20261127"
REFERENCE = SOURCE / "outputs/rres_patch_alignment/run_20261127/freeze.json"
PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")
PACKAGES = ("hawk_full", "rres_repair", "rres_patch_alignment", "rres_edit_transplant")
HELPERS = ("rres_auto_roi/data.py", "rres_field_distill/data.py", "rres_keep_where/data.py",
           "rres_foveated_canvas/data.py", "student_transfer/data.py")
DOCUMENTS = ("rres_edit_transplant_prereg_20261127.md", "RESEARCH_CURRENT.md")


def freeze(run):
    if any((run / name).exists() for name in ("snapshot", "freeze.json", "launch.json", "status.json")):
        raise FileExistsError(f"Experiment is already frozen or owns a live run: {run}")
    manifest = read(run / "data/manifest.json")
    targets = read(run / "data/targets_private.json")["targets"]
    items = manifest["items"]
    cohorts = Counter(item["cohort"] for item in items)
    families = {(item["cohort"], item["parent"]) for item in items}
    if (cohorts != {"prior": 96, "fresh": 96} or len(families) != 96
            or len({parent for _, parent in families}) != 96
            or {item["id"] for item in items} != targets.keys()):
        raise ValueError("Incorrect independent family roster")
    by_id = {item["id"]: item for item in items}
    gates = [by_id[uid]["parent"] for uid in manifest["gates"]]
    gate_members = {by_id[uid]["cohort"] for uid in manifest["gates"]}
    if len(gates) != 2 or gate_members != {"prior", "fresh"}:
        raise ValueError("Expected a gate parent from both cohorts")
    save(run / "stage.json", {"seconds": 2400, "natural_cap": 2048, "gate_parents": gates,
                              "expected_counts": {"qa": len(items)*len(ARMS), "gate": 32}})

    paths = {run / "stage.json"}
    paths.update(path for path in (run / "data").glob("*") if path.is_file() and path.suffix in {".json", ".png"})
    for item in items:
        for view in item["views"].values():
            path = Path(view["image_path"])
            if path not in paths and sha(path) != view["image_sha256"]:
                raise ValueError(f"Registered RGB raster bytes changed: {item['id']}")
            paths.add(path)
        path = Path(item["source_image_path"])
        if path not in paths and sha(path) != item["source_image_sha256"]:
            raise ValueError(f"Source photo changed: {item['id']}")
        paths.add(path)
    snapshot = run / "snapshot" / "Qwen_vl"
    snapshot.mkdir(parents=True, exist_ok=False)
    originals = [path for name in PACKAGES for path in sorted((SOURCE / "scripts" / name).glob("*.py"))]
    originals.extend(SOURCE / "scripts" / relative for relative in HELPERS)
    originals.append(SOURCE / "model/pruner.py")
    for path in originals:
        target = snapshot / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(path, target)))
    navigation = snapshot.parent / "navigation"
    navigation.mkdir()
    for name in DOCUMENTS:
        paths.add(Path(shutil.copy2(ROOT / "docs" / name, navigation)))

    upstream = read(REFERENCE)["files"]
    entries = {entry["path"]: entry for entry in upstream
               if Path(entry["path"]).is_relative_to(MODEL) or Path(entry["path"]).is_relative_to(UPSTREAM)
               or "/site-packages/" in entry["path"]}
    for path in sorted(paths):
        entries[str(path)] = {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
    save(run / "freeze.json", {"files": list(entries.values()), "reference_freeze": str(REFERENCE),
                               "reference_freeze_sha256": sha(REFERENCE)})
    return verify_freeze(run)


def launch(run):
    if (run / "launch.json").exists() or (run / "status.json").exists():
        raise FileExistsError("Already running or complete")
    digest = verify_freeze(run)
    snapshot = run / "snapshot" / "Qwen_vl"
    command = [str(PYTHON), "-B", "-u", "-m", "scripts.rres_edit_transplant.worker", "--run-dir", str(run)]
    environment = dict(os.environ, PYTHONPATH=str(snapshot), CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (run / "worker.log").open("xb") as log:
        process = subprocess.Popen(command, cwd=snapshot, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True, env=environment)
    save(run / "launch.json", {"pid": process.pid, "freeze_sha256": digest,
                               "started_unix": time.time(), "command": command, "cwd": str(snapshot)})
    return process.pid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    print(json.dumps({"pid": launch(run)} if args.start else {"freeze_sha256": freeze(run)}), flush=True)
