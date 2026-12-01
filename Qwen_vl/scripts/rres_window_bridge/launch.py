"""Freeze the prepared CPU mechanism run or start it with a free shared GPU."""
from argparse import ArgumentParser
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze

from .worker import EXPECTED, PREDECESSOR, RUN, Panel, predecessor_complete


SOURCE = ROOT / "Qwen_vl"
PLAN = SOURCE / "outputs/rres_window_bridge/mechanism_plan_20261127/data"
OLDER = SOURCE / "outputs/rres_auto_roi/run_20261126"
HISTORY = SOURCE / "outputs/rres_window_bridge/cpu_20261127/historical_development_v2.json"
REFERENCE = SOURCE / "outputs/rres_axis_sampling/run_20261127/freeze.json"
REFERENCE_SHA = "af1c1922a954b0d8041d7058f54ce5bc121debe5ec271c1512ccaee166acbef0"
PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")
PROTOCOL = "rres_window_bridge_prereg_20261127.md"


def historical_witnesses(plan):
    audit = read(plan / "exposure_and_selection.json")
    axis_confirm = audit["future_natural_exclusions"]["axis_confirmation"]
    witnesses = {
        OLDER / "freeze.json": audit["source_freeze_sha256"],
        OLDER / "manifest.json": audit["source_manifest_sha256"],
        OLDER / "targets_private.json": audit["source_boxes_and_votes_sha256"],
        HISTORY: audit["historical_geometry_audit_sha256"],
        Path(axis_confirm["manifest"]): axis_confirm["manifest_sha256"],
        Path(axis_confirm["freeze"]): axis_confirm["freeze_sha256"],
        REFERENCE: REFERENCE_SHA,
    }
    for path, digest in witnesses.items():
        if sha(path) != digest:
            raise ValueError(f"Earlier model or boxed source changed: {path}")
    return witnesses


def prepare(run, plan):
    if any((run / name).exists() for name in ("data", "stage.json", "freeze.json", "snapshot", "status.json")):
        raise FileExistsError("Preserving an earlier mechanism preparation or execution")
    necessary = {"manifest.json", "schedule.json", "exposure_and_selection.json", "mechanism_targets_private.json",
                 "mechanism_literal_private.json"}
    required = {p.name for p in plan.glob("*.json")}
    if not necessary <= required:
        raise ValueError(f"Incomplete source plan: missing {sorted(necessary-required)}")
    witnesses = historical_witnesses(plan)
    data = run / "data"
    data.mkdir(parents=True)
    for path in sorted(plan.glob("*.json")):
        shutil.copy2(path, data / path.name)
        if sha(path) != sha(data / path.name):
            raise ValueError(f"The plan changed during snapshot copying: {path}")
    save(run / "stage.json", {"seconds": 900, "expected_counts": EXPECTED, "predecessor_status": str(PREDECESSOR),
                              "plan_files_sha256": {str(plan / name): sha(data / name) for name in sorted(required)}})
    panel = Panel(run)
    save(run / "cpu_preflight.json", panel.preflight())
    return panel, witnesses


def freeze(run, plan):
    panel, witnesses = prepare(run, plan)
    inputs = {run / "stage.json", run / "cpu_preflight.json", *witnesses}
    inputs.update((run / "data").glob("*.json"))
    inputs.update(Path(item["image_path"]) for item in panel.items.values())
    prior_snapshot = REFERENCE.parent / "snapshot/Qwen_vl"
    snapshot = run / "snapshot/Qwen_vl"
    snapshot.mkdir(parents=True, exist_ok=False)
    entries = {}
    for entry in read(REFERENCE)["files"]:
        path = Path(entry["path"])
        if path.is_relative_to(prior_snapshot):
            if sha(path) != entry["sha256"]:
                raise ValueError(f"Originally frozen baseline source changed: {path}")
            target = snapshot / path.relative_to(prior_snapshot)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            entries[str(target)] = entry | {"path": str(target)}
        elif path.is_relative_to(MODEL) or path.is_relative_to(UPSTREAM) or "/site-packages/" in str(path):
            entries[str(path)] = entry
    confirmation = SOURCE / "outputs/rres_axis_confirm/run_20261127"
    confirm_data = confirmation / "snapshot/Qwen_vl/scripts/rres_axis_confirm/data.py"
    confirmation_entries = {entry["path"]: entry.get("sha256") for entry in read(confirmation / "freeze.json")["files"]}
    if sha(confirm_data) != confirmation_entries[str(confirm_data)]:
        raise ValueError("The axis confirmation source enrollment helper changed")
    sources = [*sorted((SOURCE / "scripts/rres_window_bridge").glob("*.py")), confirm_data]
    if not any(path.name == "report.py" for path in sources):
        raise ValueError("The planned offline scoring source must be present before freeze")
    for source in sources:
        relative = source.relative_to(confirmation / "snapshot/Qwen_vl" if source == confirm_data else SOURCE)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        inputs.add(Path(shutil.copy2(source, target)))
    navigation = snapshot.parent / "navigation"
    navigation.mkdir()
    for name in (PROTOCOL, "rres_window_bridge_data_plan_20261127.md", "RESEARCH_CURRENT.md"):
        inputs.add(Path(shutil.copy2(ROOT / "docs" / name, navigation)))
    for path in sorted(inputs):
        entries[str(path)] = {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
    save(run / "freeze.json", {"files": list(entries.values()), "reference_freeze": str(REFERENCE),
                               "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def start(run):
    if not predecessor_complete():
        raise RuntimeError("The current axis confirmation has not finished. No mechanism process was started")
    if any((run / name).exists() for name in ("status.json", "launch.json", "worker.log")):
        raise FileExistsError("An earlier mechanism worker attempt already exists")
    digest = verify_freeze(run)
    snapshot = run / "snapshot/Qwen_vl"
    command = [str(PYTHON), "-B", "-u", "-m", "scripts.rres_window_bridge.worker", "--run-dir", str(run)]
    env = dict(os.environ, PYTHONPATH=str(snapshot), CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (run / "worker.log").open("xb") as log:
        proc = subprocess.Popen(command, cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    save(run / "launch.json", {"pid": proc.pid, "started_unix": time.time(), "command": command,
                               "cwd": str(snapshot), "freeze_sha256": digest})
    return proc.pid


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    print(start(run) if args.start else freeze(run, args.plan.resolve()), flush=True)
