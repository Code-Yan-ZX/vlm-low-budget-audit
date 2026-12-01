"""Freeze the shared-grid CPU receipt or explicitly start after earlier GPU work."""
from argparse import ArgumentParser
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze

from .pair_data import EXPECTED, PLAN, RUN
from .pair_worker import AXIS, WINDOW, Panel, predecessors_complete


SOURCE = ROOT / "Qwen_vl"
PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")
PROTOCOL = "rres_shared_grid_gpu_prereg_20261127.md"
WINDOW_FREEZE_SHA = "68bf91ab76b5f42ebba6ed670a8b62f4ffee035ffe14468cd40360e5f0beef5b"


def prepare(run, plan):
    if any((run / name).exists() for name in ("data", "stage.json", "freeze.json", "snapshot", "status.json")):
        raise FileExistsError("Preserving a former shared-grid data or worker attempt")
    names = ("manifest.json", "schedule.json", "targets_private.json", "selection_audit.json")
    witnesses = {Path(path): digest for path, digest in read(plan / "selection_audit.json")["source_sha256"].items()}
    witnesses[WINDOW / "freeze.json"] = WINDOW_FREEZE_SHA
    witnesses[AXIS / "freeze.json"] = sha(AXIS / "freeze.json")
    for path, checksum in witnesses.items():
        if sha(path) != checksum:
            raise ValueError(f"A registered source or earlier experiment changed: {path}")
    data = run / "data"
    data.mkdir(parents=True)
    for name in names:
        shutil.copy2(plan / name, data / name)
        if sha(data / name) != sha(plan / name):
            raise ValueError(f"A private target or manifest changed during copying: {name}")
    stage = {"seconds": 720, "expected_counts": EXPECTED,
             "axis_status": str(AXIS / "status.json"), "window_status": str(WINDOW / "status.json"),
             "plan_sha256": {name: sha(data / name) for name in names}}
    save(run / "stage.json", stage)
    panel = Panel(run)
    targets = read(data / "targets_private.json")["targets"]
    if targets.keys() != {q["id"] for uid in panel.qa for q in panel.items[uid]["questions"]}:
        raise ValueError("Official labels do not match the frozen 128 mechanism questions")
    save(run / "cpu_preflight.json", panel.preflight())
    return panel, witnesses


def freeze(run, plan):
    panel, witnesses = prepare(run, plan)
    previous = WINDOW / "snapshot/Qwen_vl"
    snapshot = run / "snapshot/Qwen_vl"
    snapshot.mkdir(parents=True, exist_ok=False)
    entries = {}
    for entry in read(WINDOW / "freeze.json")["files"]:
        path = Path(entry["path"])
        if path.is_relative_to(previous):
            if sha(path) != entry["sha256"]:
                raise ValueError(f"Previously frozen Qwen runtime source changed: {path}")
            target = snapshot / path.relative_to(previous)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            entries[str(target)] = entry | {"path": str(target)}
        elif path.is_relative_to(MODEL) or path.is_relative_to(UPSTREAM) or "/site-packages/" in str(path):
            entries[str(path)] = entry
    inputs = {run / "cpu_preflight.json", run / "stage.json", *witnesses}
    inputs.update((run / "data").glob("*.json"))
    inputs.update(Path(item["image_path"]) for item in panel.items.values())
    for source in sorted((SOURCE / "scripts/rres_budget_replay").glob("*.py")):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        inputs.add(Path(shutil.copy2(source, target)))
    notes = snapshot.parent / "navigation"
    notes.mkdir()
    for name in (PROTOCOL, "rres_shared_grid_probe_20261127.md", "RESEARCH_CURRENT.md"):
        inputs.add(Path(shutil.copy2(ROOT / "docs" / name, notes)))
    for path in sorted(inputs):
        entries[str(path)] = {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
    save(run / "freeze.json", {"files": list(entries.values()), "window_reference_sha256": WINDOW_FREEZE_SHA})
    return verify_freeze(run)


def start(run):
    if not predecessors_complete():
        raise RuntimeError("The earlier axis and window GPU experiments have not both reached the registered states")
    if any((run / name).exists() for name in ("launch.json", "status.json", "worker.log")):
        raise FileExistsError("Preserving an existing paired worker")
    digest = verify_freeze(run)
    snapshot = run / "snapshot/Qwen_vl"
    argv = [str(PYTHON), "-B", "-u", "-m", "scripts.rres_budget_replay.pair_worker", "--run-dir", str(run)]
    env = dict(os.environ, PYTHONPATH=str(snapshot), CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (run / "worker.log").open("xb") as stream:
        process = subprocess.Popen(argv, cwd=snapshot, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    save(run / "launch.json", {"pid": process.pid, "started_unix": time.time(), "command": argv,
                               "cwd": str(snapshot), "freeze_sha256": digest})
    return process.pid


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--plan", type=Path, default=PLAN / "data")
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    print(start(run) if args.start else freeze(run, args.plan.resolve()), flush=True)
