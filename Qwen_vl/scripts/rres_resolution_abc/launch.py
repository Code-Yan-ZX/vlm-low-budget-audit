"""Freeze and supervise the bounded three-input TextVQA run."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_repair.common import ROOT, append, read, save, sha, status, verify_freeze


RUN = ROOT / "Qwen_vl/outputs/rres_resolution_abc/run_20261122"
PRIOR = ROOT / "Qwen_vl/outputs/rres_night_uniform/run_20261120"
PRIOR_SHA = "0ff7d2d22e9807a2f738ddabd2828ae997059112d871e7607aa5ac9d6b62a51b"
PROTOCOL = ROOT / "docs/rres_resolution_abc_prereg_20261122.md"
PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")
EXPECTED = {"gate": 12, "warmup": 3, "timing": 72, "qa": 849}
HARD_SECONDS = 4200
QUEUE_SECONDS = 1800


def fingerprint(path):
    return {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}


def prepare(run):
    snapshot = run / "snapshot"
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "requests.sqlite", "launch.json")):
        raise FileExistsError("Preserving the existing attempt")
    prior_freeze = PRIOR / "freeze.json"
    if sha(prior_freeze) != PRIOR_SHA or read(PRIOR / "status.json")["stage"] != "complete":
        raise ValueError("Pinned runtime predecessor changed")
    data = run / "data"
    manifest = read(data / "manifest.json")
    lineage = read(data / "lineage.json")
    for name, digest in lineage["files"].items():
        if sha(data / name) != digest:
            raise ValueError(f"Prepared input changed: {name}")
    items = {row["id"]: row for row in manifest["items"]}
    expected_groups = {"high_only": 129, "low_only": 26, "ordinary": 128}
    if len(items) != len(manifest["items"]) or Counter(r["group"] for r in items.values()) != expected_groups:
        raise ValueError("Prepared question roster changed")
    timing = [items[uid] for uid in manifest["timing_ids"]]
    if len(timing) != 12 or len({r["parent"] for r in timing}) != 12 or any(r["group"] != "ordinary" for r in timing):
        raise ValueError("Prepared timing roster changed")

    inherited = {row["path"]: row for row in read(prior_freeze)["files"]}
    entries = {path: row for path, row in inherited.items()
               if row.get("roles") and row["roles"] != ["full_data"]}
    entries.update({row["path"]: row for row in lineage["sources"]})
    selected = {str(row["image_path"]): row["image_sha256"] for row in items.values()}
    for path, digest in selected.items():
        prior = inherited[path]
        if prior["sha256"] != digest:
            raise ValueError(f"Image lineage differs from predecessor: {path}")
        entries[path] = prior
    entries[str(prior_freeze)] = fingerprint(prior_freeze)

    base = PRIOR / "snapshot"
    runtime = ["Qwen_vl/model/pruner.py"]
    runtime.extend(f"Qwen_vl/scripts/hawk_full/{name}.py"
                   for name in ("analyze_full", "engine", "resources", "storage", "variants"))
    runtime.extend(f"Qwen_vl/scripts/rres_repair/{name}.py" for name in ("common", "telemetry"))
    copies = {}
    for rel in runtime:
        source = base / rel
        if sha(source) != inherited[str(source)]["sha256"]:
            raise ValueError(f"Pinned executable source changed: {source}")
        copies[source] = snapshot / rel
    for path in Path(__file__).parent.glob("*.py"):
        copies[path] = snapshot / path.relative_to(ROOT)
    for path in (PROTOCOL, ROOT / "docs/RESEARCH_CURRENT.md", ROOT / "AGENTS.md"):
        copies[path] = snapshot / "navigation" / path.relative_to(ROOT)
    for source, target in copies.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        entries[str(target)] = fingerprint(target)

    for path in sorted(data.glob("*.json")):
        entries[str(path)] = fingerprint(path)
    for path in sorted(run.glob("cpu_gate*.json")):
        entries[str(path)] = fingerprint(path)
    save(run / "freeze.json", {
        "schema": 1, "files": [entries[key] for key in sorted(entries)],
        "prior_runtime_sha256": PRIOR_SHA, "expected": EXPECTED,
        "model_weight_verification": "prior byte SHA and current file size and mtime",
    })
    digest = verify_freeze(run)
    status(run, "prepared", freeze_sha256=digest, dependencies=len(entries), expected=EXPECTED)
    print(f"Frozen {len(entries)} inputs at {digest}", flush=True)


def interrupt(signum, frame):
    raise InterruptedError(f"Supervisor received signal {signum}")


def supervise(run):
    launch_file = run / "launch.json"
    snapshot = run / "snapshot/Qwen_vl"
    child = None
    with (run / "queue.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if launch_file.exists() or (run / "requests.sqlite").exists():
            raise FileExistsError("Preserving the existing attempt")
        row = {"supervisor_pid": os.getpid(), "queued_unix": time.time(), "expected": EXPECTED}

        def publish(stage, **fields):
            row.update(stage=stage, **fields)
            save(launch_file, row)

        try:
            signal.signal(signal.SIGTERM, interrupt)
            signal.signal(signal.SIGINT, interrupt)
            publish("verifying")
            digest = verify_freeze(run)
            publish("waiting_gpu", freeze_sha256=digest)
            status(run, "waiting_gpu", freeze_sha256=digest, expected=EXPECTED)
            wait_clear(GPU(), owner=-1, deadline=time.time() + QUEUE_SECONDS,
                       minimum_free_bytes=25 * 2**30, allow_ollama_unload=False,
                       on_observation=lambda sample: append(run / "gpu_wait.jsonl", sample))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1",
                       TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4",
                       MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", PYTHONPATH=str(snapshot))
            command = [str(PYTHON), "-B", "-u", "-m", "scripts.rres_resolution_abc.worker", "--run", str(run)]
            with (run / "worker.log").open("xb", buffering=0) as log:
                child = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            publish("running", worker_pid=child.pid, command=command, started_unix=time.time())
            code = child.wait(timeout=HARD_SECONDS)
            worker_status = read(run / "status.json")
            publish("worker_exited", worker_exit_code=code, worker_status=worker_status,
                    worker_finished_unix=time.time())
            if code != 0 or worker_status["stage"] != "complete":
                raise RuntimeError(f"GPU worker failed with code {code}")
            if worker_status.get("count") != EXPECTED:
                raise ValueError("GPU worker counts differ from the frozen contract")
            publish("analyzing")
            with (run / "report.log").open("xb", buffering=0) as log:
                subprocess.run([str(PYTHON), "-B", "-m", "scripts.rres_resolution_abc.report", "--run", str(run)],
                               cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=120)
            publish("complete", exit_code=0, finished_unix=time.time())
        except BaseException as error:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=10)
            publish("failed", error=repr(error), traceback=traceback.format_exc(),
                    finished_unix=time.time())
            raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "supervise"))
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    action = prepare if args.action == "prepare" else supervise
    action(args.run.resolve())
