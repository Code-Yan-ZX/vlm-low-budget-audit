"""Freeze and run the independent native-budget TextVQA confirmation."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA
from scripts.rres_roi_readout.operational_launch import ARMS


DEFAULT_PREP = OUTPUT / "cpu_operational_confirm_20261202"
PILOT_RUNTIME = OUTPUT / "operational_oracle_20261202_v2/runtime.json"
PROTOCOL = SOURCE.parent / "docs/rres_roi_operational_confirm_design_20261202.md"
COUNTS = {"gate": 8, "qa": 640, "timing": 192}
SECONDS = 1800
HEIGHT_BANDS = ("h00_06", "h06_09", "h09_12", "h12_24", "h24_64")
HEIGHT_EDGES = (0, 6, 9, 12, 24, 64)


def independent_rank(items, purpose):
    return sorted((item["id"] for item in items), key=lambda uid: sha256(
        f"rres-independent-operational-20261202/{purpose}/{uid}".encode()).hexdigest())


def panel(run, manifest):
    data = read(manifest)
    items = data["items"]
    counts = Counter(item["height_band"] for item in items)
    if (len(items) != 160 or len({item["id"] for item in items}) != 160
            or len({item["parent"] for item in items}) != 160 or not set(counts) <= set(HEIGHT_BANDS)):
        raise ValueError("The independent confirmation requires 160 distinct question and parent IDs")
    for item in items:
        index = HEIGHT_BANDS.index(item["height_band"])
        arms = item["arms"]
        low, high = (arms[name] for name in ARMS[2:])
        if (not HEIGHT_EDGES[index] <= item["glyph_height_native"] < HEIGHT_EDGES[index + 1]
                or len(item["answers"]) != 10 or not item["topic_upsampled"] or set(arms) != set(ARMS)
                or arms[ARMS[1]]["actual_visual_k"] <= arms[ARMS[0]]["actual_visual_k"]
                or low["views"][0] != high["views"][0] or low["grid_thw"] != high["grid_thw"]
                or low["actual_visual_k"] != high["actual_visual_k"]
                or low["actual_visual_k"] > arms[ARMS[0]]["actual_visual_k"]
                or low["views"][1]["rgb_sha256"] == high["views"][1]["rgb_sha256"]):
            raise ValueError(f"Unexpected blind admission or visual budget for {item['id']}")
    groups = [[item for item in items if item["height_band"] in names]
              for names in (HEIGHT_BANDS[:3], HEIGHT_BANDS[3:4], HEIGHT_BANDS[4:])]
    if [len(group) for group in groups] != [36, 60, 64]:
        raise ValueError("The independent small, intermediate and guard strata have changed")
    gates = [independent_rank(group, "gate")[0] for group in (groups[0], groups[-1])]
    timing = [uid for group in groups for uid in independent_rank(group, "timing")[:8]]
    output = {"gate_ids": gates, "timing_ids": timing, "timing_repeats": 2, "counts": COUNTS,
              "height_bands": {name: counts[name] for name in HEIGHT_BANDS if counts[name]},
              "manifest_sha256": sha(manifest), "independent": True}
    save(run / "panel.json", output)
    return output


def freeze(run, prep, command):
    if any((run / name).exists() for name in ("freeze.json", "worker_preflight.json", "snapshot", "status.json")):
        raise FileExistsError(f"Preserving the existing run at {run}")
    prep_sha = verify_freeze(prep)
    if verify_freeze(REFERENCE) != REFERENCE_SHA:
        raise ValueError("Model and runtime reference changed")
    manifest = prep / "manifest.json"
    data = read(manifest)
    if (data["outcome_exposure"] != "previously_unanswered_in_project"
            or data["review_receipt_sha256"] != sha(prep / "review_receipt.json")):
        raise ValueError("Independent preregistration requires the finalized exposure and blind box audit")
    roster = panel(run, manifest)
    subprocess.run([*command, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if (receipt["passed"] is not True or receipt["manifest_sha256"] != roster["manifest_sha256"]
            or receipt["panel_sha256"] != sha(run / "panel.json") or receipt["rgb_replays"] != COUNTS["qa"]
            or receipt["gpu_requests"] != 0 or receipt["independent"] is not True
            or receipt["expected_counts"] != COUNTS):
        raise ValueError("The original JPEGs did not replay against the expected 640 independently ordered CPU inputs")
    stage = run / "stage.json"
    save(stage, {"scope": "independent TextVQA TRAIN question and annotated target crop confirmation",
                 "counts": COUNTS, "training": False, "post_load_seconds": SECONDS,
                 "manifest_sha256": roster["manifest_sha256"], "preparation_freeze_sha256": prep_sha,
                 "review_receipt_sha256": data["review_receipt_sha256"], "independent": True})
    paths = {prep / "freeze.json", REFERENCE / "freeze.json", PILOT_RUNTIME, stage, run / "panel.json", preflight}
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for source in (PROTOCOL, PROTOCOL.with_name("RESEARCH_CURRENT.md")):
        paths.add(Path(shutil.copy2(source, navigation / source.name)))
    entries = [SOURCE / "scripts" / PACKAGE / f"operational_confirm_{name}.py" for name in ("launch", "worker", "report")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"] if Path(row["path"]).is_relative_to(MODEL)
            or Path(row["path"]).is_relative_to(UPSTREAM) or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in rows.values()):
        raise ValueError("The checkpoint shards are missing from the reference identity")
    rows.update({row["path"]: row for row in read(prep / "freeze.json")["files"]})
    rows.update({str(path): {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)} for path in paths})
    save(run / "freeze.json", {"files": [rows[path] for path in sorted(rows)], "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT / "operational_confirm_20261202")
    parser.add_argument("--prep-dir", type=Path, default=DEFAULT_PREP)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run, prep = args.run_dir.resolve(), args.prep_dir.resolve(strict=True)
    if run.parent != OUTPUT or run.name.startswith("cpu_") or prep.parent != OUTPUT or not prep.name.startswith("cpu_"):
        parser.error(f"Use separate preparation and run directories under {OUTPUT}")
    manifest = prep / "manifest.json"
    common = ["--manifest", str(manifest), "--run-dir", str(run), "--panel", str(run / "panel.json")]
    worker = [*BASE, f"scripts.{PACKAGE}.operational_confirm_worker", *common, "--seconds", str(SECONDS)]
    report = [*BASE, f"scripts.{PACKAGE}.operational_confirm_report", *common]
    if args.start_frozen:
        digest = verify_freeze(run)
        stage = read(run / "stage.json")
        if (stage["manifest_sha256"] != sha(manifest) or stage["preparation_freeze_sha256"] != verify_freeze(prep)
                or stage["counts"] != COUNTS or stage["independent"] is not True):
            raise ValueError("The selected independent inputs differ from the frozen run")
    else:
        digest = freeze(run, prep, worker)
    print(f"Frozen independent operational study {digest}", flush=True)
    if not args.freeze_only:
        execute_bound(run, digest, worker, report, "Independent native-budget oracle", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
