"""Freeze and run the paired prompt diagnosis on previously exposed rasters."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re
import shutil
import subprocess

from scripts.rres_auto_roi.analyze import exact
from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_same_pixel_external.launch import MANIFEST, OUTPUT as EXTERNAL


PACKAGE = "rres_external_prompt_check"
OUTPUT = SOURCE / "outputs" / PACKAGE
REFERENCE = EXTERNAL / "run_20261202"
REFERENCE_DIGEST = "0d050f6f8fa55e241f984ebcc93b92e15c9e94260583e28eb5bfa8cce7c6d49d"
PLAN = "rres_external_prompt_check_20261202.md"
MAX_SECONDS, N = 420, 24
COUNTS = {"qa": 2 * N}
ARMS = ("original", "clean")
FORMAT_WORDS = {"important", "text"}
TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def freeze(run, manifest, reference, command):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json")):
        raise FileExistsError(f"Preserving an existing run at {run}")
    if verify_freeze(reference) != REFERENCE_DIGEST or read(reference / "status.json")["stage"] != "complete":
        raise ValueError("The fully executed external reference did not match its freeze")
    subprocess.run([*command, "--preflight"], cwd=SOURCE,
                   env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    data = read(preflight)
    requests = reference / "requests.jsonl"
    if (data["expected_counts"] != COUNTS or len(set(data["ids"])) != N
            or data["manifest_sha256"] != sha(manifest) or data["reference_requests_sha256"] != sha(requests)):
        raise ValueError("Antecedent, roster or planned requests do not match the CPU receipt")

    paths = {requests, preflight, *(reference / name for name in ("freeze.json", "status.json", "runtime.json", "gpu_gates.json"))}
    snap = run / "snapshot/Qwen_vl"
    nav = snap.parent / "navigation"
    nav.mkdir(parents=True)
    for name in (PLAN, "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(SOURCE.parent / "docs" / name, nav / name)))
    entries = sorted((SOURCE / "scripts" / PACKAGE).glob("*.py"))
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snap / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    roots = (MODEL, UPSTREAM, manifest.parent)
    rows = [row for row in read(reference / "freeze.json")["files"] if "/site-packages/" in row["path"]
            or any(Path(row["path"]).is_relative_to(root) for root in roots)]
    rows.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in sorted(paths))
    save(run / "freeze.json", {"files": rows, "scope": "paired prompt diagnosis on 24 outcome-exposed parents",
                               "expected_counts": COUNTS, "training": False, "reference_freeze_sha256": REFERENCE_DIGEST})
    return verify_freeze(run)


def extraction(text):
    tags = TAG.findall(text)
    return tags[-1] if tags else text


def score(run, manifest):
    terminal = read(run / "status.json")
    preflight = run / "worker_preflight.json"
    ids = read(preflight)["ids"]
    if (terminal["stage"] != "complete" or terminal["counts"] != COUNTS or terminal["completed_parents"] != N
            or terminal["worker_preflight_sha256"] != sha(preflight)):
        raise ValueError("Expected all 48 requests and a matching CPU receipt before scoring")
    request_path = run / "requests.jsonl"
    requests = [json.loads(line) for line in request_path.read_text().splitlines()]
    index = {(row["id"], row["arm"]): row for row in requests}
    if len(requests) != len(index) or set(index) != {(uid, arm) for uid in ids for arm in ARMS}:
        raise ValueError("Exactly one complete request per image and arm is required")
    gold = {item["id"]: item["gold"] for item in read(manifest)["items"]}
    copy, correct = {arm: [] for arm in ARMS}, {arm: [] for arm in ARMS}
    for uid in ids:
        for arm in ARMS:
            row = index[uid, arm]
            if row["kind"] != "qa" or row["status"] != "complete" or row["vision_calls"] != 1:
                raise ValueError(f"Incomplete prompt request for {uid}/{arm}")
            if not row["same_raster_prompt_check"] or not all(row["same_raster_prompt_check"].values()):
                raise ValueError(f"Prompt or visual input changed unexpectedly for {uid}/{arm}")
            if arm == "original" and (not row["original_replay"] or not all(row["original_replay"].values())):
                raise ValueError(f"Archived answer did not replay for {uid}")
            answer = exact(extraction(row["answer"]))
            copy[arm].append(int(answer in FORMAT_WORDS))
            correct[arm].append(int(answer == exact(gold[uid])))
    summary = {"parents": N, "request_counts": COUNTS, "previously_exposed": True,
               "instruction_word_copies": {arm: sum(copy[arm]) for arm in ARMS},
               "literal_correct": {arm: sum(correct[arm]) for arm in ARMS},
               "clean_minus_original_literal": paired(correct["clean"], correct["original"]),
               "clean_minus_original_copies": paired(copy["clean"], copy["original"]),
               "requests_sha256": sha(request_path), "ids": ids}
    save(run / "analysis/report.json", summary)
    print(summary, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT / "run_20261202")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    run, manifest, reference = (path.resolve() for path in (args.run_dir, args.manifest, args.reference))
    if args.report_only:
        score(run, manifest)
        return
    if not run.is_relative_to(OUTPUT) or run == OUTPUT:
        parser.error(f"Use an independent run directory within {OUTPUT}")
    command_args = ["--manifest", str(manifest), "--reference", str(reference), "--run-dir", str(run)]
    cmd = [*BASE, f"scripts.{PACKAGE}.worker", *command_args, "--seconds", str(MAX_SECONDS)]
    digest = freeze(run, manifest, reference, cmd)
    report = [*BASE, f"scripts.{PACKAGE}.launch", *command_args, "--report-only"]
    execute_bound(run, digest, cmd, report, "External prompt diagnosis", post_load_seconds=MAX_SECONDS)


if __name__ == "__main__":
    main()
