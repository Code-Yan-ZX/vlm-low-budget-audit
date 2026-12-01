"""Freeze audited inputs, supervise one GPU worker, and score its outputs on CPU."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from scripts.rres_repair.common import ROOT, read, save, sha, status, verify_freeze


RUN = ROOT / "Qwen_vl/outputs/rres_head_transplant/run_20261125"
PRIOR = ROOT / "Qwen_vl/outputs/rres_uniform18_same_pixel/run_20261124"
PRIOR_FREEZE_SHA256 = "90f139223415c6ae4b75661f497b49e9a79a438708573ea984d5b12782f618d7"
PREREG = Path("docs/rres_head_transplant_prereg_20261125.md")
PACKAGE = Path("Qwen_vl/scripts/rres_head_transplant")


def environment(snapshot, device):
    return dict(os.environ, PYTHONPATH=str(snapshot), CUDA_VISIBLE_DEVICES=device,
                PYTHONUTF8="1", PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false",
                OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")


def command(module, *args):
    return [sys.executable, "-B", "-u", "-m", f"scripts.rres_head_transplant.{module}", *args]


def freeze(run):
    if sha(PRIOR / "freeze.json") != PRIOR_FREEZE_SHA256:
        raise ValueError("Frozen same-pixel runtime ancestor changed")
    audit = read(run / "data/preparation_audit.json")
    for name, digest in audit["artifacts"].items():
        if sha(run / "data" / name) != digest:
            raise ValueError(f"Live preparer output changed before freeze: {name}")
    items = read(run / "data/manifest.json")["items"]
    source = ROOT / PACKAGE
    copies = {PACKAGE / path.name: path for path in source.glob("*.py")}
    prior_source = PRIOR / "snapshot/Qwen_vl"
    inherited = {}
    for entry in read(PRIOR / "freeze.json")["files"]:
        path = Path(entry["path"])
        if path.is_relative_to(prior_source):
            relative = path.relative_to(prior_source)
            if relative.parts[:2] == ("scripts", "rres_shallow_dense"):
                continue
            if sha(path) != entry["sha256"]:
                raise ValueError(f"Historical runtime file changed: {path}")
            copies[Path("Qwen_vl") / relative] = path
        if set(entry.get("roles", ())) - {"full_data"}:
            inherited[path] = entry
    for rel in (PREREG, Path("docs/RESEARCH_CURRENT.md"), Path("AGENTS.md")):
        copies[Path("navigation") / rel] = ROOT / rel
    with TemporaryDirectory(prefix=".snapshot-", dir=run) as temporary:
        staged = Path(temporary) / "snapshot"
        for relative, path in copies.items():
            dest = staged / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        code = staged / "Qwen_vl"
        for module in ("worker", "analyze"):
            with (run / "cpu_import.log").open("ab") as log:
                subprocess.run(command(module, "--help"), cwd=code, env=environment(code, ""), check=True,
                               stdout=log, stderr=subprocess.STDOUT)
        staged.rename(run / "snapshot")

    entries = inherited
    paths = [run / "snapshot" / relative for relative in copies]
    paths += [run / "data" / name for name in (*audit["artifacts"], "preparation_audit.json")]
    paths += [PRIOR / "freeze.json"]
    for path in paths:
        entries[path] = {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)}
    for item in items:
        path = Path(item["image_path"])
        entries[path] = {"path": str(path), "size": path.stat().st_size, "sha256": item["image_sha256"]}
    save(run / "freeze.json", {"schema": 1, "files": [entries[path] for path in sorted(entries)]})
    digest = verify_freeze(run)
    status(run, "prepared", freeze_sha256=digest, dependency_count=len(entries))
    return digest


def supervise(run):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "launch.json", "baselines.jsonl")):
        raise FileExistsError(f"Preserving run artifacts at {run}")
    snapshot = run / "snapshot/Qwen_vl"
    launch = {"supervisor_pid": os.getpid(), "started_unix": time.time()}
    try:
        launch["freeze_sha256"] = freeze(run)
        worker_cmd = command("worker", "--run", str(run))
        with (run / "worker.log").open("xb", buffering=0) as log:
            worker = subprocess.Popen(worker_cmd, cwd=snapshot, env=environment(snapshot, "0"),
                                      stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            launch.update(stage="running", worker_pid=worker.pid, command=worker_cmd)
            save(run / "launch.json", launch)
            if (exit_code := worker.wait()) != 0:
                raise RuntimeError(f"GPU worker exited {exit_code}")
        gpu_status = read(run / "status.json")
        if gpu_status["stage"] != "inference_complete":
            raise RuntimeError(f"Unexpected worker status: {gpu_status}")
        status(run, "analysis", count=gpu_status["count"])
        with (run / "analysis.log").open("xb", buffering=0) as log:
            subprocess.run(command("analyze", "--run-dir", str(run)), cwd=snapshot,
                           env=environment(snapshot, ""), check=True, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        decision = read(run / "analysis/report.json")["gate_decision"]
        status(run, "complete", count=gpu_status["count"], decision=decision,
               post_load_seconds=gpu_status["post_load_seconds"], exit_code=0)
        launch.update(stage="complete", finished_unix=time.time(), worker_status=gpu_status,
                      decision=decision, exit_code=0)
    except BaseException as error:
        prior = read(run / "status.json") if (run / "status.json").exists() else {}
        if prior.get("stage") != "failed":
            status(run, "failed", last_status=prior, error=repr(error), exit_code=1)
        launch.update(stage="failed", finished_unix=time.time(), error=repr(error), exit_code=1)
        raise
    finally:
        save(run / "launch.json", launch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    run = parser.parse_args().run.resolve()
    with (run / "queue.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(run)
