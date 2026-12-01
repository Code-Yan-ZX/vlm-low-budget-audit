"""Freeze a larger independent panel while preserving the exact previous method."""

from argparse import ArgumentParser
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze

from .worker import EXPECTED, PREDECESSOR_STATUS, REFERENCE, REFERENCE_SHA256, REPEATS, RUN, TEST_COUNT, Panel


SOURCE = ROOT / "Qwen_vl"
PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")
PREREG = ROOT / "docs/rres_axis_confirm_prereg_20261127.md"


def freeze(run):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json")):
        raise FileExistsError("Confirmation already has a freeze or worker state")
    if sha(REFERENCE) != REFERENCE_SHA256:
        raise ValueError("The original axis-study freeze changed")
    manifest = read(run / "data/manifest.json")
    targets = read(run / "data/test_targets_private.json")["targets"]
    if (manifest["counts"] != {"test": TEST_COUNT} or len(manifest["items"]) != TEST_COUNT
            or targets.keys() != {item["id"] for item in manifest["items"]}
            or any(len(target["answers"]) != 10 for target in targets.values())):
        raise ValueError("Fresh confirmation roster or ten-vote targets differ from protocol")
    if not PREREG.exists():
        raise FileNotFoundError(PREREG)
    stage = {"seconds": 10800, "wait_seconds": 7200, "timing_repeats": REPEATS,
             "predecessor_status": str(PREDECESSOR_STATUS), "expected_counts": EXPECTED}
    save(run / "stage.json", stage)
    Panel(run)

    paths = {run / "stage.json", REFERENCE}
    paths.update(path for path in (run / "data").glob("*.json") if path.is_file())
    for item in manifest["items"]:
        for field, checksum in (("image_path", "image_sha256"), ("source_image_path", "source_image_sha256")):
            image = Path(item[field])
            if image not in paths and sha(image) != item[checksum]:
                raise ValueError(f"Frozen source image changed: {item['id']}/{field}")
            paths.add(image)

    snapshot = run / "snapshot/Qwen_vl"
    snapshot.mkdir(parents=True, exist_ok=False)
    prior_snapshot = REFERENCE.parent / "snapshot/Qwen_vl"
    entries = {}
    for old_entry in read(REFERENCE)["files"]:
        old_path = Path(old_entry["path"])
        if old_path.is_relative_to(prior_snapshot):
            new_path = snapshot / old_path.relative_to(prior_snapshot)
            if sha(old_path) != old_entry["sha256"]:
                raise ValueError(f"Original method dependency changed: {old_path}")
            new_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old_path, new_path)
            entries[str(new_path)] = old_entry | {"path": str(new_path)}
        elif (old_path.is_relative_to(MODEL) or old_path.is_relative_to(UPSTREAM)
              or "/site-packages/" in old_entry["path"]):
            entries[old_entry["path"]] = old_entry
    for source in sorted((SOURCE / "scripts/rres_axis_confirm").glob("*.py")):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    navigation = snapshot.parent / "navigation"
    navigation.mkdir()
    for source in (PREREG, ROOT / "docs/RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(source, navigation / source.name)))
    for path in sorted(paths):
        entries[str(path)] = {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
    save(run / "freeze.json", {"files": list(entries.values()), "reference_freeze": str(REFERENCE),
                               "reference_freeze_sha256": REFERENCE_SHA256})
    return verify_freeze(run)


def launch(run):
    if (run / "launch.json").exists() or (run / "status.json").exists():
        raise FileExistsError("Confirmation worker already recorded")
    digest = verify_freeze(run)
    snapshot = run / "snapshot/Qwen_vl"
    command = [str(PYTHON), "-B", "-u", "-m", "scripts.rres_axis_confirm.worker", "--run-dir", str(run)]
    environment = dict(os.environ, PYTHONPATH=str(snapshot), CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (run / "worker.log").open("xb") as log:
        process = subprocess.Popen(command, cwd=snapshot, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    save(run / "launch.json", {"pid": process.pid, "started_unix": time.time(), "command": command,
                               "cwd": str(snapshot), "freeze_sha256": digest})
    return process.pid


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--start", action="store_true")
    arguments = parser.parse_args()
    run_path = arguments.run_dir.resolve()
    print(launch(run_path) if arguments.start else freeze(run_path), flush=True)
