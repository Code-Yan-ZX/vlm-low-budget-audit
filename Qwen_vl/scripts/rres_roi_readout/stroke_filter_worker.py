"""Replay and run the fixed-budget TextVQA stroke-filter arms."""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
from math import prod
import os
from pathlib import Path
import time
import traceback

from scripts.rres_crop_probe.inputs import dimensions
from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import operational_worker as operational
from scripts.rres_roi_readout import stvqa_dual_union_worker as dual
from scripts.rres_roi_readout.glyph_dose_prepare import SOURCE_SHA
from scripts.rres_roi_readout.operational_report import check_crop_pair, check_ingress
from scripts.rres_roi_readout.stvqa_paired_field_preflight import raster_pair
from scripts.rres_roi_readout.stvqa_paired_field_worker import LIVE_LAYOUT, MODEL_IDENTITY, WITNESS_FIELDS


STUDY = "stroke_filter_20261202"
ARMS = (*operational.ARMS, "stroke_blur", "sham_blur")
CROPS = ARMS[2:]
SECONDS = 900
PREFLIGHT_STAGE = "exact_cpu_processor_replay"
OUTCOME_FIELDS = ("answer", "token_ids", "generated_tokens", "truncated")


def rank(value):
    return sha256(value.encode()).digest()


def arm_order(uid, kind):
    return sorted(ARMS, key=lambda arm: rank(f"{STUDY}/{kind}/{uid}/{arm}"))


def asset_path(entry, directory):
    return (directory / entry["path"]).resolve(strict=True)


def without_path(entry):
    return {key: value for key, value in entry.items() if key != "path"}


def same_arm(arm, historical):
    return (without_path(arm["views"][0]) == without_path(historical["views"][0])
            and {key: value for key, value in arm.items() if key != "views"}
            == {key: value for key, value in historical.items() if key != "views"})


def load_manifest(prep):
    source_freeze = verify_freeze(prep)
    manifest = prep / "manifest.json"
    bound = {Path(entry["path"]).resolve(): entry.get("sha256") for entry in read(prep / "freeze.json")["files"]}
    manifest_sha = sha(manifest)
    if bound.get(manifest) != manifest_sha:
        raise ValueError("The new TextVQA roster must be included in the preparation freeze")
    inventory = read(manifest)
    original_path = Path(inventory["source_manifest_path"]).resolve(strict=True)
    if (original_path != prep.parent / "cpu_operational_confirm_20261202/manifest.json" or sha(original_path) != SOURCE_SHA
            or inventory["source_manifest_sha256"] != SOURCE_SHA):
        raise ValueError("Expected the previously answered TextVQA cohort manifest")
    historical = {item["id"]: item for item in read(original_path)["items"]}
    items = {}
    bound_assets = set()
    for item in inventory["items"]:
        uid = item["id"]
        old = historical[uid]
        fixed = ("id", "parent", "question", "prompt", "answers", "gold", "height_band", "glyph_height_native", "topic_upsampled")
        if (uid in items or any(item[key] != old[key] for key in fixed)
                or not 0 < item["glyph_height_native"] < 12 or item["topic_upsampled"] is not True
                or without_path(item["raw"]) != without_path(old["raw"]) or set(item["arms"]) != set(ARMS)):
            raise ValueError(f"The historical question or planned arms changed at {uid}")
        raw = asset_path(item["raw"], prep)
        if sha(raw) != item["raw"]["sha256"]:
            raise ValueError(f"The input photograph changed at {uid}")
        bound_assets.add(raw)
        for arm in ARMS:
            spec = item["arms"][arm]
            views = spec["views"]
            grids = [view["grid"] for view in views]
            slots = 2 if arm in CROPS else 1
            if (not len(views) == spec["image_slots"] == slots or grids != spec["grid_thw"]
                    or sum(prod(grid) for grid in grids) != spec["packed_vision_rows"]
                    or spec["packed_vision_rows"] != 4 * spec["actual_visual_k"]
                    or any(list(dimensions(view["grid"])) != view["wh"] for view in views)):
                raise ValueError(f"The frozen view grid, tensor packing or budget differs at {uid}/{arm}")
            if slots == 1 and not same_arm(spec, old["arms"][arm]):
                raise ValueError(f"The original whole-image anchor changed at {uid}/{arm}")
            for idx, view in enumerate(views):
                path = asset_path(view, prep)
                if sha(path) != view["sha256"] or (idx == 1 and bound.get(path) != view["sha256"]):
                    raise ValueError(f"A registered view changed or the local view was not frozen: {uid}/{arm}")
                bound_assets.add(path)
        source = item["arms"]["context_sourcecrop"]
        locals_ = [item["arms"][arm] for arm in CROPS]
        native = item["arms"]["native"]["actual_visual_k"]
        old_context = old["arms"]["context_sourcecrop"]["views"][0]
        if (not 0 <= native - source["actual_visual_k"] <= 3 or source["grid_thw"][1] != [1, 8, 8]
                or any(spec["grid_thw"] != source["grid_thw"] for spec in locals_)
                or any(without_path(spec["views"][0]) != without_path(old_context) for spec in locals_)
                or len({spec["views"][1]["rgb_sha256"] for spec in locals_}) != len(CROPS)):
            raise ValueError(f"Crop intervention changed its original context, receiver, or visual budget at {uid}")
        items[uid] = {**item, "raw_path": str(raw)}
    if not 2 <= len(items) <= 24 or len({item["parent"] for item in items.values()}) != len(items):
        raise ValueError("Expected 2–24 eligible and distinct exposed TextVQA parents")
    gate_ids = sorted(items, key=lambda uid: rank(f"{STUDY}/gate/{uid}"))[:2]
    counts = {"gate": len(gate_ids) * len(ARMS), "qa": len(items) * len(ARMS), "timing": 0}
    panel = {"study_kind": STUDY, "manifest_sha256": manifest_sha, "source_freeze_sha256": source_freeze,
             "parents": len(items), "questions": len(items), "gate_ids": gate_ids, "counts": counts, "arms": list(ARMS)}
    return items, panel, bound_assets


def verify_crop_inputs(uid, rows, *, live=False):
    crop_rows = [rows[arm] for arm in CROPS]
    reference = rows["context_sourcecrop"]
    shared = (*dual.VISUAL, *dual.TEXT, dual.PACKED[0], *(LIVE_LAYOUT if live else ()))
    if (any(reference[key] is None or any(row[key] != reference[key] for row in crop_rows) for key in shared)
            or len({row["view_rgb_sha256"][0] for row in crop_rows}) != 1
            or len({row["view_rgb_sha256"][1] for row in crop_rows}) != len(CROPS)
            or len({row[dual.PACKED[1]] for row in crop_rows}) != len(CROPS)):
        raise ValueError(f"The edited and unedited crop inputs differ outside their local tensor at {uid}")
    if live:
        for arm in CROPS:
            if arm != "context_sourcecrop":
                check_crop_pair(reference, rows[arm], full=True)


def preflight(prep, output):
    if output.exists():
        raise FileExistsError(f"Preserving an existing CPU replay: {output}")
    items, panel, _ = load_manifest(prep)
    processor = load_cpu_processor(MODEL, UPSTREAM)
    import torch
    from qwen_vl_utils.vision_process import fetch_image
    from transformers import AutoConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

    config = AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
    load_pair = partial(raster_pair, prep)
    resolved = {}
    for uid, item in items.items():
        rows = {arm: dual.cpu_arm(item, arm, processor, config, Qwen2_5_VLModel, torch, fetch_image,
                                  pair_loader=load_pair if arm in CROPS else None) for arm in ARMS}
        verify_crop_inputs(uid, rows)
        resolved[uid] = rows
    save(output, {**panel, "stage": PREFLIGHT_STAGE, "packed_replays": panel["counts"]["qa"],
                  "gpu_requests": 0, "resolved_questions": resolved})
    return panel


def load_inputs(prep, run):
    items, panel, _ = load_manifest(prep)
    receipt = read(run / "preflight.json")
    expected = receipt["resolved_questions"]
    if (any(receipt[key] != value for key, value in panel.items()) or receipt["stage"] != PREFLIGHT_STAGE
            or receipt["packed_replays"] != panel["counts"]["qa"] or receipt["gpu_requests"] != 0
            or expected.keys() != items.keys()):
        raise ValueError("The CPU witness must cover every frozen photo and condition")
    for uid, rows in expected.items():
        if set(rows) != set(ARMS) or any(set(row) != WITNESS_FIELDS for row in rows.values()):
            raise ValueError(f"Missing CPU witness fields for {uid}")
        verify_crop_inputs(uid, rows)
    return items, panel, expected


def audit_item(item, rows, expected, kind):
    uid = item["id"]
    if rows.keys() != expected.keys():
        raise ValueError(f"The six-arm request grid is incomplete at {uid}")
    verify_crop_inputs(uid, rows, live=True)
    for arm, row in rows.items():
        if (row["id"] != uid or row["arm"] != arm or row["kind"] != kind or row["repeat"] is not None
                or row["status"] != "complete" or row["force_length"] is not False
                or row["max_new_tokens"] != operational.CAP):
            raise ValueError(f"Question, arm or decoding policy changed at {uid}/{arm}")
        check_ingress(row, item, arm)
        differences = [key for key, value in expected[arm].items() if row.get(key) != value]
        if differences:
            raise ValueError(f"Actual model input differs from the CPU witness at {uid}/{arm}: {differences}")


def run_item(engine, item, kind, deadline, record, expected, pair_loader):
    rows = {}
    for arm in arm_order(item["id"], kind):
        if time.perf_counter() >= deadline:
            raise TimeoutError("The registered request deadline expired")
        row = operational.run_request(engine, item, arm, kind, None, deadline, pair_loader=pair_loader)
        record(row)
        if row["status"] != "complete":
            raise RuntimeError(f"Generation failed at {item['id']}/{arm}")
        rows[arm] = row
    audit_item(item, rows, expected, kind)
    return rows


def run(prep, run_dir, seconds):
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    if any((run_dir / name).exists() for name in ("requests.jsonl", "status.json", "gpu_gates.json")):
        raise FileExistsError(f"Preserving the existing request ledger: {run_dir}")
    digest = verify_freeze(run_dir)
    items, panel, expected = load_inputs(prep, run_dir)
    stage = read(run_dir / "stage.json")
    runtime_reference = run_dir / "snapshot/runtime_reference.json"
    if (read(run_dir / "panel.json") != panel or stage["panel_sha256"] != sha(run_dir / "panel.json")
            or stage["preflight_sha256"] != sha(run_dir / "preflight.json")
            or stage["source_freeze_sha256"] != panel["source_freeze_sha256"]
            or stage["runtime_reference_sha256"] != sha(runtime_reference)
            or stage["expected_counts"] != panel["counts"] or stage["post_load_seconds"] != seconds
            or stage["training"] is not False):
        raise ValueError("The GPU stage does not match the frozen stroke study plan")
    counts = panel["counts"]
    progress = {**panel, "freeze_sha256": digest, "panel_sha256": stage["panel_sha256"],
                "expected_counts": counts, "counts": dict.fromkeys(counts, 0)}
    gpu, monitor, replay = GPU(), None, {}
    pair_loader = partial(raster_pair, prep)

    def record(row):
        append(run_dir / "requests.jsonl", row)
        kind = row["kind"]
        progress["counts"][kind] += 1
        status(run_dir, kind, **progress, current={key: row[key] for key in ("id", "arm")})

    try:
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("External GPU work appeared before the frozen checkpoint load")
        monitor = Monitor(gpu, run_dir / "telemetry.jsonl", os.getpid())
        monitor.thread.start()
        status(run_dir, "loading", **progress)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        reference = read(runtime_reference)
        if any(engine.metadata[key] != reference[key] for key in MODEL_IDENTITY):
            raise ValueError("The actual Qwen runtime differs from its pinned reference")
        save(run_dir / "runtime.json", {**engine.metadata, "study_kind": STUDY, "training": False,
                                       "worker_sha256": sha(Path(__file__)), "worker_preflight_sha256": stage["preflight_sha256"],
                                       "reference_runtime_sha256": sha(runtime_reference)})
        deadline = started + seconds
        for uid in panel["gate_ids"]:
            replay[uid] = run_item(engine, items[uid], "gate", deadline, record, expected[uid], pair_loader)
        save(run_dir / "gpu_gates.json", {"passed": True, "gate_ids": list(replay), "count": progress["counts"]["gate"]})
        for uid, item in items.items():
            rows = run_item(engine, item, "qa", deadline, record, expected[uid], pair_loader)
            if uid in replay and any(replay[uid]["native"][key] != rows["native"][key] for key in OUTCOME_FIELDS):
                raise ValueError(f"Gate and QA native generation differ at {uid}")
        if progress["counts"] != counts:
            raise ValueError("The frozen gate and question ledger is incomplete")
        status(run_dir, "complete", **progress, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        if not (run_dir / "gpu_gates.json").exists():
            save(run_dir / "gpu_gates.json", {"passed": False, "gate_ids": list(replay), "count": progress["counts"]["gate"]})
        status(run_dir, "failed", **progress, error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=SECONDS)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not 0 < args.seconds <= SECONDS:
        parser.error(f"--seconds must be between 1 and {SECONDS}")
    prep, run_dir = args.prep_dir.resolve(strict=True), args.run_dir.resolve(strict=True)
    if args.preflight:
        preflight(prep, run_dir / "preflight.json")
    else:
        run(prep, run_dir, args.seconds)
