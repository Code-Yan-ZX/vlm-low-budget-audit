"""Execute a sequence of frozen training or evaluation commands under the GPU lock."""

from argparse import ArgumentParser
from contextlib import nullcontext
import fcntl
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_repair.common import ROOT, read, save, sha, status

from .panel import HOME


def freeze(output, config):
    output.mkdir(parents=True)
    source = ROOT / "Qwen_vl"
    snapshot = output / "snapshot/Qwen_vl"
    files = {}

    def record(path):
        files[str(path)] = sha(path)

    for rel in config["source"]:
        to = snapshot / rel
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / rel, to)
        record(to)
    for root in config["inputs"]:
        path = Path(root)
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and ".git" not in child.parts and ".cache" not in child.parts:
                    record(child)
        else:
            record(path)
    save(output / "queue.json", config)
    record(output / "queue.json")
    save(output / "freeze.json", files)


def launch(output):
    if (output / "status.json").is_file():
        previous = read(output / "status.json")
        if previous["stage"] == "complete":
            raise RuntimeError("Queue has completed")
        pid = previous.get("pid")
        cmdline = Path(f"/proc/{pid}/cmdline")
        if pid and cmdline.is_file() and str(output).encode() in cmdline.read_bytes().split(b"\0"):
            raise RuntimeError(f"Queue already has live PID {pid}")
    source = ROOT / "Qwen_vl"
    command = [sys.executable, "-B", "-u", "-m", "scripts.rres_evidence_full.queue", "--worker", str(output)]
    with (output / "worker.log").open("ab") as log:
        owner = subprocess.Popen(command, cwd=source, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    save(output / "launch.json", {"pid": owner.pid, "command": command, "started_unix": time.time()})
    return owner.pid


def execute(output):
    config = read(output / "queue.json")
    env = os.environ.copy()
    env.update(PYTHONPATH=str(output / "snapshot/Qwen_vl"), CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1")
    results = []
    try:
        status(output, "verifying")
        for path, digest in read(output / "freeze.json").items():
            if sha(path) != digest:
                raise ValueError(f"Frozen queue input changed: {path}")
        status(output, "waiting_gpu_owner")
        resources = (HOME / "execution.lock").open("a") if config["locked"] else nullcontext()
        with resources as lock:
            if lock is not None:
                fcntl.flock(lock, fcntl.LOCK_EX)
                wait_clear(GPU(), owner=-1, deadline=time.time()+7200, allow_ollama_unload=False)
            for task in config["locked"]:
                command = task["command"]
                name = task["name"]
                start = time.time()
                with (output / f"{name}.log").open("ab") as log:
                    child = subprocess.Popen(command, cwd=output / "snapshot/Qwen_vl",
                                             env=env, stdout=log, stderr=subprocess.STDOUT)
                    status(output, "running", task=name, child_pid=child.pid, done=results)
                    code = child.wait()
                results.append({"name": name, "exit_code": code, "seconds": time.time() - start})
                if code:
                    raise RuntimeError(f"{name} exited {code}")
        for task in config.get("after_unlock", []):
            start = time.time()
            name = task["name"]
            with (output / f"{name}.log").open("ab") as log:
                snapshot = output / "snapshot/Qwen_vl"
                use_snapshot = task.get("snapshot", False)
                child = subprocess.Popen(task["command"], cwd=snapshot if use_snapshot else ROOT / "Qwen_vl",
                                         env=env if use_snapshot else None, stdout=log, stderr=subprocess.STDOUT)
                status(output, "running", task=name, child_pid=child.pid, done=results)
                code = child.wait()
            results.append({"name": name, "exit_code": code, "seconds": time.time() - start})
            if code:
                raise RuntimeError(f"{name} exited {code}")
        status(output, "complete", done=results)
    except BaseException as exc:
        status(output, "failed", error=repr(exc), done=results)
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.worker:
        execute(args.worker)
    else:
        output = args.out.resolve()
        if args.config:
            freeze(output, read(args.config))
        print(launch(output), flush=True)
