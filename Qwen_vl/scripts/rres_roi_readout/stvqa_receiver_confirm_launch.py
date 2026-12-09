"""Freeze and run the independent ST-VQA source-by-receiving-size experiment."""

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
from scripts.rres_roi_readout.stvqa_transfer_launch import METRIC_SHA, METRIC_SOURCE, RUNTIME_REFERENCE
from scripts.rres_roi_readout.stvqa_transfer_worker import BAND_COUNTS, COUNTS as TRANSFER_COUNTS, validate_stvqa_roster


PREP = OUTPUT / "cpu_stvqa_receiver_confirm_20261202"
RUN = OUTPUT / "stvqa_receiver_confirm_20261202"
NAME = RUN.name
PROTOCOL = SOURCE.parent / "docs/rres_roi_stvqa_receiver_confirm_20261202.md"
COUNTS = {"gate": 16, "qa": 512, "timing": 96}
SECONDS = 1800
ARMS = ("native", "uniform118", "low_56", "low_112", "src_56", "src_112", "half_56", "half_112")
TIME_ARMS = ("native", "uniform118", "low_112", "src_112")


def rank(purpose, uid):
    return sha256(f"rres-stvqa-receiver-{purpose}-20261202/{uid}".encode()).hexdigest()


def make_panel(manifest, data):
    rows = data["items"]
    items = {item["id"]: item for item in rows}
    if len(rows) != len(items) or len(items) != len({item["parent"] for item in rows}) or len(items) != 64:
        raise ValueError("Expected 64 distinct ST-VQA image parents")
    groups = [[item for item in rows if (item["glyph_height_native"] < 12) == small] for small in (True, False)]
    gate_groups = [[item for item in rows if item["height_band"] == band] for band in ("h00_06", "h24_64")]
    gate_ids = [min(group, key=lambda item: rank("gate", item["id"]))["id"] for group in gate_groups]
    timing_ids = [item["id"] for group in groups
                  for item in sorted(group, key=lambda item: rank("timing", item["id"]))[:6]]
    headroom = {}
    for band, count in BAND_COUNTS.items():
        band_items = []
        for item in rows:
            if item["height_band"] == band:
                factor = item["raw"]["wh"][1] / item["crop_status"]["context_fit_wh"][1]
                band_items.append((factor, rank("headroom", item["id"]), item["id"]))
        if len(band_items) != count:
            raise ValueError(f"Frozen cohort does not have {count} independent photos in {band}")
        for index, (value, _, uid) in enumerate(sorted(band_items)):
            headroom[uid] = {"raw_to_context_y": value, "group": "low" if index < count // 2 else "high"}
    panel = {"manifest_sha256": sha(manifest), "independent": True, "counts": COUNTS, "arms": list(ARMS),
             "gate_ids": gate_ids, "timing_ids": timing_ids, "timing_repeats": 2, "timing_arms": list(TIME_ARMS),
             "headroom": headroom, "target_by_band": data["target_by_band"], "whole_plus18_policy": "unconditional",
             "native_budget_counts": dict(Counter(str(item["arms"]["native"]["actual_visual_k"]) for item in rows))}
    validate_stvqa_roster(data, {**panel, "counts": TRANSFER_COUNTS}, items)
    return panel


def freeze(run, prep, metric, command):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "worker_preflight.json")):
        raise FileExistsError(f"Preserving the existing attempt at {run}")
    preparation = verify_freeze(prep)
    if verify_freeze(REFERENCE) != REFERENCE_SHA or sha(metric) != METRIC_SHA:
        raise ValueError("Frozen model, runtime reference, or official score rule changed")
    metric_paths = {metric}
    for name, expected in read(metric)["files_sha256"].items():
        path = metric.with_name(name)
        if sha(path) != expected:
            raise ValueError(f"The pinned ST-VQA metric evidence changed at {path}")
        metric_paths.add(path)
    manifest = prep / "manifest.json"
    data = read(manifest)
    if data["roster_enrollment"] != NAME or data["review_receipt_sha256"] != sha(prep / "review_receipt.json"):
        raise ValueError("Result-blind independent recruitment and source review are required")
    panel = make_panel(manifest, data)
    panel_path = run / "panel.json"
    if panel_path.exists():
        if read(panel_path) != panel:
            raise ValueError("Existing preparation panel differs from the registered cohort")
    else:
        save(panel_path, panel)
    subprocess.run([*command, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if (receipt["passed"] is not True or receipt["manifest_sha256"] != panel["manifest_sha256"]
            or receipt["panel_sha256"] != sha(panel_path) or receipt["rgb_replays"] != COUNTS["qa"]
            or receipt["packed_replays"] != COUNTS["qa"] or receipt["parents"] != 64
            or receipt["gpu_requests"] != 0 or receipt["independent"] is not True or receipt["expected_counts"] != COUNTS):
        raise ValueError("The 512 planned inputs must pass real RGB and processor replay before execution")
    stage = run / "stage.json"
    save(stage, {"scope": "Independent ST-VQA source-by-receiving-size confirmation", "training": False,
                 "manifest_sha256": panel["manifest_sha256"], "preparation_freeze_sha256": preparation,
                 "review_receipt_sha256": data["review_receipt_sha256"], "metric_sha256": sha(metric),
                 "post_load_seconds": SECONDS, "independent": True, "counts": COUNTS,
                 "whole_plus18_policy": "unconditional"})
    paths = {prep / "freeze.json", REFERENCE / "freeze.json", RUNTIME_REFERENCE, *metric_paths, preflight, stage, panel_path}
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for source in (PROTOCOL, PROTOCOL.with_name("RESEARCH_CURRENT.md")):
        paths.add(Path(shutil.copy2(source, navigation / source.name)))
    entries = [SOURCE / "scripts" / PACKAGE / f"stvqa_receiver_confirm_{name}.py" for name in ("launch", "worker", "report")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"] if Path(row["path"]).is_relative_to(MODEL)
            or Path(row["path"]).is_relative_to(UPSTREAM) or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in rows.values()):
        raise ValueError("Frozen checkpoint shards are missing from the reference identity")
    rows.update({row["path"]: row for row in read(prep / "freeze.json")["files"]})
    rows.update({str(path): {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)} for path in paths})
    save(run / "freeze.json", {"files": [rows[path] for path in sorted(rows)], "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--prep-dir", type=Path, default=PREP)
    parser.add_argument("--metric-source", type=Path, default=METRIC_SOURCE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run, prep = args.run_dir.resolve(), args.prep_dir.resolve(strict=True)
    metric = args.metric_source.resolve(strict=True)
    if run.parent != OUTPUT or run.name.startswith("cpu_") or prep.parent != OUTPUT or not prep.name.startswith("cpu_"):
        parser.error(f"Use separate preparation and run directories under {OUTPUT}")
    manifest = prep / "manifest.json"
    common = ["--manifest", str(manifest), "--run-dir", str(run), "--panel", str(run / "panel.json")]
    worker = [*BASE, f"scripts.{PACKAGE}.stvqa_receiver_confirm_worker", *common, "--seconds", str(SECONDS)]
    report = [*BASE, f"scripts.{PACKAGE}.stvqa_receiver_confirm_report", *common, "--metric-source", str(metric)]
    if args.start_frozen:
        digest = verify_freeze(run)
        stage = read(run / "stage.json")
        if (stage["manifest_sha256"] != sha(manifest) or stage["preparation_freeze_sha256"] != verify_freeze(prep)
                or stage["counts"] != COUNTS or stage["metric_sha256"] != sha(metric)):
            raise ValueError("Requested inputs differ from the frozen experiment")
    else:
        digest = freeze(run, prep, metric, worker)
    print(f"Frozen independent ST-VQA receiving-size experiment {digest}", flush=True)
    if not args.freeze_only:
        execute_bound(run, digest, worker, report, "ST-VQA source-by-receiving-size", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
