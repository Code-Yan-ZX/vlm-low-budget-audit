"""Launch one frozen patch-alignment worker in the pinned HAWK/Qwen environment."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import time

from scripts.rres_repair.common import save, verify_freeze

from .worker import RUN


PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")


def launch(run):
    run = run.resolve()
    freeze_hash = verify_freeze(run)
    snapshot = run / "snapshot/Qwen_vl"
    if not (snapshot / "scripts/rres_patch_alignment/worker.py").is_file():
        raise FileNotFoundError("Frozen worker source is unavailable")
    if (run / "status.json").exists() or (run / "launch.json").exists():
        raise FileExistsError("This experiment already has a recorded owner")
    env = dict(os.environ, PYTHONPATH=str(snapshot), CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    command = [str(PYTHON), "-B", "-u", "-m", "scripts.rres_patch_alignment.worker", "--run-dir", str(run)]
    started = time.time()
    with (run / "worker.log").open("xb") as log:
        process = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    save(run / "launch.json", {"pid": process.pid, "started_unix": started, "command": command,
                               "cwd": str(snapshot), "freeze_sha256": freeze_hash})
    return process.pid


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=RUN, type=Path)
    print(launch(parser.parse_args().run_dir))
