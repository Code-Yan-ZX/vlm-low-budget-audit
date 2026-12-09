"""Bind the independent small-text ST-VQA transfer and run it on the shared A40."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import ceil, isclose
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA
from scripts.rres_roi_readout.operational_launch import ARMS


PREP = OUTPUT / "cpu_stvqa_transfer_20261202"
RUN = OUTPUT / "stvqa_transfer_20261202"
PROTOCOL = SOURCE.parent / "docs/rres_roi_stvqa_transfer_design_20261202.md"
RUNTIME_REFERENCE = OUTPUT / "operational_confirm_20261202/runtime.json"
METRIC_SOURCE = OUTPUT / "cpu_stvqa_transfer_metric_20261202/source.json"
METRIC_SHA = "40c3d6e0a79247a5a4b598f67026b2b4b7151f6eb518ca4e10fd6d3bfb5c7d7e"
COUNTS = {"gate": 8, "qa": 256, "timing": 96}
SECONDS = 1200


def rank(items, purpose):
    return sorted(items, key=lambda item: sha256(
        f"rres-stvqa-transfer-20261202/{purpose}/{item['id']}".encode()).hexdigest())


def make_panel(run, manifest, data):
    items = data["items"]
    bins = ((0, 6), (6, 9), (9, 12), (12, 24), (24, 64))
    quotas = (12, 12, 12, 12, 16)
    if not len(items) == len({item["id"] for item in items}) == len({item["parent"] for item in items}) == sum(quotas):
        raise ValueError("Expected 64 distinct and independently reviewed ST-VQA photo parents")
    heights = [item["glyph_height_native"] for item in items]
    if tuple(sum(lo <= value < hi for value in heights) for lo, hi in bins) != quotas:
        raise ValueError("The reviewed roster does not match the registered native-word-height quotas")

    for item in items:
        arms = item["arms"]
        if (set(arms) != set(ARMS) or not item["answers"]
                or not isinstance(item["answers"], list)
                or not all(isinstance(answer, str) and answer.strip() for answer in item["answers"])
                or item["source_box_review"]["decision"] != "accept"):
            raise ValueError(f"Four-arm layout, original references, or outcome-blind review differs at {item['id']}")
        native, uniform, low, original = (arms[arm] for arm in ARMS)
        native_view, uniform_view = native["views"][0], uniform["views"][0]
        native_pixels = native_view["requested_pixels"]
        native_k, uniform_k, low_k, original_k = (arm["actual_visual_k"] for arm in (native, uniform, low, original))
        _, top, _, bottom = item["bbox_normalized_xyxy"]
        if (not 220 <= native_k <= 300 or uniform_k <= native_k or native_pixels % 784 != 0
                or uniform_view["requested_pixels"] != 784 * ceil(1.18 * (native_pixels // 784))
                or not isclose((bottom - top) * native_view["wh"][1], item["glyph_height_native"], abs_tol=1e-8)
                or low_k != original_k or not 0 <= native_k - low_k <= 3
                or low["grid_thw"] != original["grid_thw"] or len(low["grid_thw"]) != 2
                or low["grid_thw"][1] != [1, 8, 8] or low["views"][0] != original["views"][0]):
            raise ValueError(f"Native lattice, unconditional area increase, or matched 16-token crop differs at {item['id']}")

    groups = [[item for item in items if (item["glyph_height_native"] < 12) == small] for small in (True, False)]
    panel = {"manifest_sha256": sha(manifest), "independent": True, "counts": COUNTS,
             "gate_ids": [rank(group, "gate")[0]["id"] for group in groups],
             "timing_ids": [item["id"] for group in groups for item in rank(group, "timing")[:6]],
             "timing_repeats": 2, "whole_plus18_policy": "unconditional", "target_by_band": data["target_by_band"],
             "native_budget_counts": dict(Counter(str(item["arms"]["native"]["actual_visual_k"]) for item in items))}
    save(run / "panel.json", panel)
    return panel


def freeze(run, prep, metric, command):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "worker_preflight.json")):
        raise FileExistsError(f"Preserving the existing attempt at {run}")
    preparation = verify_freeze(prep)
    if verify_freeze(REFERENCE) != REFERENCE_SHA:
        raise ValueError("Frozen model and runtime reference changed")
    if sha(metric) != METRIC_SHA:
        raise ValueError("The pinned official ST-VQA metric receipt changed")
    metric_paths = {metric}
    for name, expected in read(metric)["files_sha256"].items():
        path = metric.with_name(name)
        if sha(path) != expected:
            raise ValueError(f"The pinned ST-VQA metric evidence changed at {path}")
        metric_paths.add(path)
    manifest = prep / "manifest.json"
    data = read(manifest)
    if (data["source_kind"] != "independent_STVQA_COCO_Text_TRAIN"
            or data["outcome_exposure"] != "previously_unanswered_in_project"
            or data["uniform_baseline_unconditional"] is not True
            or data["review_receipt_sha256"] != sha(prep / "review_receipt.json")):
        raise ValueError("Expected the blind ST-VQA review receipt and unconditional whole-image control")
    panel = make_panel(run, manifest, data)
    subprocess.run([*command, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if (receipt["passed"] is not True or receipt["manifest_sha256"] != panel["manifest_sha256"]
            or receipt["panel_sha256"] != sha(run / "panel.json") or receipt["rgb_replays"] != COUNTS["qa"]
            or receipt["gpu_requests"] != 0 or receipt["independent"] is not True or receipt["expected_counts"] != COUNTS):
        raise ValueError("All original JPEGs must pass exact four-arm CPU input replay")
    stage = run / "stage.json"
    save(stage, {"scope": "ST-VQA Task 1 COCO-backed TRAIN, human question and word bounds", "training": False,
                 "manifest_sha256": panel["manifest_sha256"], "preparation_freeze_sha256": preparation,
                 "review_receipt_sha256": data["review_receipt_sha256"], "metric_sha256": sha(metric),
                 "post_load_seconds": SECONDS, "independent": True, "counts": COUNTS,
                 "whole_plus18_policy": "unconditional"})
    paths = {prep / "freeze.json", REFERENCE / "freeze.json", RUNTIME_REFERENCE, *metric_paths,
             preflight, stage, run / "panel.json"}
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for source in (PROTOCOL, PROTOCOL.with_name("RESEARCH_CURRENT.md")):
        paths.add(Path(shutil.copy2(source, navigation / source.name)))
    entries = [SOURCE / "scripts" / PACKAGE / f"stvqa_transfer_{name}.py" for name in ("launch", "worker", "report")]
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
    worker = [*BASE, f"scripts.{PACKAGE}.stvqa_transfer_worker", *common, "--seconds", str(SECONDS)]
    report = [*BASE, f"scripts.{PACKAGE}.stvqa_transfer_report", *common, "--metric-source", str(metric)]
    if args.start_frozen:
        digest = verify_freeze(run)
        stage = read(run / "stage.json")
        if (stage["manifest_sha256"] != sha(manifest) or stage["preparation_freeze_sha256"] != verify_freeze(prep)
                or stage["counts"] != COUNTS or stage["whole_plus18_policy"] != "unconditional"
                or stage["metric_sha256"] != sha(metric)):
            raise ValueError("The requested inputs differ from the frozen ST-VQA run")
    else:
        digest = freeze(run, prep, metric, worker)
    print(f"Frozen independent ST-VQA transfer {digest}", flush=True)
    if not args.freeze_only:
        execute_bound(run, digest, worker, report, "ST-VQA source-detail transfer", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
