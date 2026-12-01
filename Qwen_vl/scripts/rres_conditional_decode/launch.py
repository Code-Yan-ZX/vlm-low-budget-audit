"""Freeze the exposed token-level study or start its one-card diagnostic worker."""

import argparse
from dataclasses import asdict
import os
from pathlib import Path
import shutil
import subprocess
import time

from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze

from .diagnostic import Config, HISTORY, RUN
from .worker import Panel, plans


SOURCE = ROOT / "Qwen_vl"
PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")
AXIS_STATUS = SOURCE / "outputs/rres_axis_sampling/run_20261127/status.json"
PACKAGES = ("rres_conditional_decode", "rres_repair", "hawk_full", "rres_auto_roi")
PROTOCOL = "rres_conditional_decode_prereg_20261127.md"


def freeze(run, predecessor):
    if any((run / path).exists() for path in ("freeze.json","snapshot","status.json","launch.json")):
        raise FileExistsError("A registered diagnostic owner already exists")
    data = run / "data"
    manifest = read(data / "manifest.json")
    history = read(data / "references_exposed.json")
    targets = read(data / "targets_private.json")["targets"]
    schedule = plans(manifest)
    if (history["roster_sha256"] != sha(data / "manifest.json") or set(targets) != set(schedule["probe"])
            or any(len(label["answers"]) != 10 for label in targets.values())):
        raise ValueError("Historical answer votes or previous same-parent route pair is incomplete")
    stage = {"seconds":900,"wait_seconds":7200,"diagnostic":asdict(Config()),"schedule":schedule,
             "expected_counts":{"gate":4,"probe":128},
             "predecessor_status":str(predecessor.resolve()) if predecessor else None}
    save(run / "stage.json", stage)
    Panel(run).preflight()
    verified = manifest["source_sha256"] | history["source_sha256"]
    if any(sha(path) != digest for path,digest in verified.items()):
        raise ValueError("An exposed historical comparator/label source changed")
    reference = HISTORY / "freeze.json"
    if verified[str(reference)] != sha(reference):
        raise ValueError("Historical source runtime hash did not verify")
    inputs = {run / "stage.json", data / "manifest.json", data / "references_exposed.json", data / "targets_private.json"}
    inputs.update(Path(path) for path in verified)
    inputs.update(Path(item["image_path"]) for item in manifest["items"])
    snapshot = run / "snapshot/Qwen_vl"
    snapshot.mkdir(parents=True, exist_ok=False)
    sources = [path for name in PACKAGES for path in sorted((SOURCE / "scripts" / name).glob("*.py"))]
    sources.append(SOURCE / "model/pruner.py")
    for path in sources:
        target = snapshot / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True,exist_ok=True)
        inputs.add(Path(shutil.copy2(path,target)))
    notes = snapshot.parent / "navigation"
    notes.mkdir()
    for path in (PROTOCOL, "RESEARCH_CURRENT.md"):
        inputs.add(Path(shutil.copy2(ROOT / "docs" / path,notes)))
    dependency = {row["path"]:row for row in read(reference)["files"]
                  if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
                  or "/site-packages/" in row["path"]}
    for path in sorted(inputs):
        dependency[str(path)] = {"path":str(path),"sha256":sha(path),"size":path.stat().st_size}
    save(run / "freeze.json", {"files":list(dependency.values()),"reference_freeze":str(reference),
                               "reference_freeze_sha256":sha(reference)})
    return verify_freeze(run)


def launch(run):
    if any((run / path).exists() for path in ("launch.json","status.json","worker.log")):
        raise FileExistsError("This token probe already has an execution owner")
    frozen = verify_freeze(run)
    snapshot = run / "snapshot/Qwen_vl"
    command = [str(PYTHON),"-B","-u","-m","scripts.rres_conditional_decode.worker","--run-dir",str(run)]
    env = dict(os.environ,PYTHONPATH=str(snapshot),CUDA_VISIBLE_DEVICES="0",PYTHONUTF8="1",HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    with (run / "worker.log").open("xb") as log:
        process = subprocess.Popen(command,cwd=snapshot,env=env,stdin=subprocess.DEVNULL,stdout=log,
                                   stderr=subprocess.STDOUT,start_new_session=True)
    save(run / "launch.json", {"pid":process.pid,"started_unix":time.time(),"command":command,
                               "cwd":str(snapshot),"freeze_sha256":frozen})
    return process.pid


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=RUN)
    parser.add_argument("--after-status",type=Path,default=AXIS_STATUS)
    parser.add_argument("--start",action="store_true")
    options = parser.parse_args()
    work = options.run_dir.resolve()
    print(launch(work) if options.start else freeze(work, options.after_status),flush=True)
