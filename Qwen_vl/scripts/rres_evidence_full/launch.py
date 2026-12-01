"""Freeze a stage and launch it from a private source snapshot."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess
import sys
import time

from scripts.rres_repair.common import ROOT, read, save, sha

from .panel import RUN, SHALLOW


STOCK_ARMS = ("rres20", "uniform118", "question_uniform118")
PACKAGE = Path("scripts/rres_evidence_full")
COPIED_PACKAGES = ("hawk_full", "rres_repair", "rres_night_uniform", "rres_auto_roi",
                   "rres_foveated_canvas", "rres_shallow_dense")


def freeze(run, stage, config):
    if stage.exists():
        raise FileExistsError(stage)
    snapshot = stage / "snapshot" / "Qwen_vl"
    source = ROOT / "Qwen_vl"
    snapshot.mkdir(parents=True)
    paths = set()

    def copy(rel):
        destination = snapshot / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / rel, destination)
        paths.add(destination)

    for package in COPIED_PACKAGES:
        for path in (source / "scripts" / package).glob("*.py"):
            copy(path.relative_to(source))
    copy(Path("model/pruner.py"))
    modules = {item["module"] for item in config.get("methods", {}).values()}
    modules.update(config.get("method_dependencies", []))
    for member in ("panel", "worker", "launch", *sorted(modules)):
        copy(PACKAGE / (member + ".py"))
    paths.add(run / "panel.json")
    for name in ("items", "geometry", "references", "targets"):
        paths.add(run / f"{name}.json")
    for asset in config.get("assets", []):
        asset = Path(asset)
        if asset.is_dir():
            paths.update(p for p in asset.rglob("*") if p.is_file() and ".cache" not in p.parts and ".git" not in p.parts)
        elif asset.is_file():
            paths.add(asset)
        else:
            raise FileNotFoundError(asset)
    navigation = stage / "navigation"
    navigation.mkdir()
    for path in (ROOT / "docs/RESEARCH_CURRENT.md", *run.glob("rres_evidence_full_prereg*.md")):
        copied = Path(shutil.copy2(path, navigation))
        paths.add(copied)
    save(stage / "stage.json", config)
    paths.add(stage / "stage.json")
    inherited = read(SHALLOW / "freeze.json")
    entries = {row["path"]: row for row in inherited["files"]
               if not Path(row["path"]).is_relative_to(SHALLOW)}
    for path in sorted(paths):
        entries[str(path)] = {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
    save(stage / "freeze.json", {"files": list(entries.values()),
                                 "ancestor_sha256": sha(SHALLOW / "freeze.json")})


def launch(run, stage):
    if not (stage / "freeze.json").is_file():
        raise FileNotFoundError(stage / "freeze.json")
    if (stage / "launch.json").is_file() and (stage / "status.json").is_file():
        previous = read(stage / "status.json")
        if previous["stage"] == "inference_complete":
            raise RuntimeError("Stage has already completed")
        pid = previous.get("pid")
        if pid and Path(f"/proc/{pid}/cmdline").is_file():
            command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            if str(stage).encode() in command:
                raise RuntimeError(f"The stage already has live PID {pid}")
    snapshot = stage / "snapshot" / "Qwen_vl"
    command = [sys.executable, "-B", "-u", "-m", "scripts.rres_evidence_full.worker",
               "--run", str(run), "--stage", str(stage)]
    with (stage / "worker.log").open("ab") as log:
        worker = subprocess.Popen(command, cwd=snapshot, stdin=subprocess.DEVNULL, stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
    save(stage / "launch.json", {"worker_pid": worker.pid, "started_unix": time.time(),
                                "command": command, "cwd": str(snapshot)})
    return worker.pid


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--stage", default="baselines")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    stage = run / args.stage
    if not args.resume:
        domains = read(run / "panel.json")["datasets"]
        if args.config:
            config = read(args.config)
        else:
            config = {"arms": STOCK_ARMS, "datasets": list(domains),
                      "expected_qa": sum(domains.values()) + domains["ChartQA_TEST"] + domains["RealWorldQA"],
                      "seconds": 14400}
        freeze(run, stage, config)
    print(launch(run, stage), flush=True)
