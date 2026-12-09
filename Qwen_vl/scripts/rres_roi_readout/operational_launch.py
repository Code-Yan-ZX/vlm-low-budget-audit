"""Bind the real-question, native-budget ROI pilot and execute it on the shared A40."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA


PREP = OUTPUT / "cpu_operational_oracle_20261202"
MANIFEST = PREP / "manifest.json"
PROTOCOL = SOURCE.parent / "docs/rres_roi_operational_pilot_20261202.md"
COUNTS = {"gate": 8, "qa": 224, "timing": 64}
SECONDS = 900
ARMS = ("native", "question_uniform118", "context_lowcrop", "context_sourcecrop")


def ranked(items, tag):
    return sorted((item["id"] for item in items), key=lambda uid: sha256(f"20261202:{tag}:{uid}".encode()).hexdigest())


def panel(run, items):
    bands = sorted({item["height_band"] for item in items})
    groups = [[item for item in items if item["height_band"] == band] for band in bands]
    if [len(group) for group in groups] != [8, 16, 16, 16] or len({item["parent"] for item in items}) != 56:
        raise ValueError("The fixed 56-parent, four-band selection changed")
    for item in items:
        a = item["arms"]
        l, h = a["context_lowcrop"], a["context_sourcecrop"]
        if (set(a) != set(ARMS) or len(item["answers"]) != 10 or not item["topic_upsampled"]
                or l["views"][0] != h["views"][0] or l["grid_thw"] != h["grid_thw"]
                or l["actual_visual_k"] != h["actual_visual_k"] or l["actual_visual_k"] > a["native"]["actual_visual_k"]):
            raise ValueError(f"Expected matched ROI layouts within native budget on {item['id']}")
    gate_ids = [ranked(group, "operational-gate")[0] for group in (groups[0], groups[-1])]
    timing_ids = [uid for group in groups for uid in ranked(group, "operational-timing")[:2]]
    save(run / "panel.json", {"gate_ids": gate_ids, "timing_ids": timing_ids,
                              "timing_repeats": 2, "counts": COUNTS, "manifest_sha256": sha(MANIFEST)})


def freeze(run, command):
    if any((run / name).exists() for name in ("freeze.json", "worker_preflight.json", "snapshot", "status.json")):
        raise FileExistsError(f"Preserving the existing run at {run}")
    prep_sha = verify_freeze(PREP)
    if verify_freeze(REFERENCE) != REFERENCE_SHA:
        raise ValueError("Model and runtime reference changed")
    panel(run, read(MANIFEST)["items"])
    subprocess.run([*command, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if (receipt["passed"] is not True or receipt["manifest_sha256"] != sha(MANIFEST)
            or receipt["panel_sha256"] != sha(run / "panel.json") or receipt["rgb_replays"] != COUNTS["qa"]
            or receipt["gpu_requests"] != 0):
        raise ValueError("The CPU preflight does not bind the expected original images and panel")
    stage = run / "stage.json"
    save(stage, {"scope": "geometry-selected pilot on 56 outcome-exposed TextVQA TRAIN questions",
                 "counts": COUNTS, "training": False, "post_load_seconds": SECONDS,
                 "manifest_sha256": sha(MANIFEST), "preparation_freeze_sha256": prep_sha})

    paths = {PREP / "freeze.json", REFERENCE / "freeze.json", stage, run / "panel.json", preflight}
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for source in (PROTOCOL, PROTOCOL.with_name("RESEARCH_CURRENT.md")):
        paths.add(Path(shutil.copy2(source, navigation / source.name)))
    entries = [SOURCE / "scripts" / PACKAGE / f"operational_{name}.py" for name in ("launch", "worker", "report")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"] if Path(row["path"]).is_relative_to(MODEL)
            or Path(row["path"]).is_relative_to(UPSTREAM) or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in rows.values()):
        raise ValueError("Expected the verified checkpoint shards")
    rows.update({row["path"]: row for row in read(PREP / "freeze.json")["files"]})
    rows.update({str(path): {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)} for path in paths})
    save(run / "freeze.json", {"files": [rows[path] for path in sorted(rows)], "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT / "operational_oracle_20261202")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if run.parent != OUTPUT or run.name.startswith("cpu_"):
        parser.error(f"Use an isolated run directory under {OUTPUT}")
    common = ["--manifest", str(MANIFEST), "--run-dir", str(run), "--panel", str(run / "panel.json")]
    worker = [*BASE, f"scripts.{PACKAGE}.operational_worker", *common, "--seconds", str(SECONDS)]
    report = [*BASE, f"scripts.{PACKAGE}.operational_report", *common]
    digest = freeze(run, worker)
    print(f"Frozen real-question ROI pilot {digest}", flush=True)
    execute_bound(run, digest, worker, report, "Native-budget oracle pilot", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
