"""Measure an independently sealed actual-low anchor before source-arm generation."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from hashlib import sha256
from math import ceil, isclose, prod
import os
from pathlib import Path
import time
import traceback

from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import operational_worker as operational
from scripts.rres_roi_readout import stvqa_dual_union_worker as dual
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.operational_report import check_ingress
from scripts.rres_roi_readout.stvqa_paired_field_preflight import raster_pair
from scripts.rres_roi_readout.stvqa_paired_field_worker import LIVE_LAYOUT, MODEL_IDENTITY, WITNESS_FIELDS
from scripts.rres_roi_readout.stvqa_transfer_worker import ITEM_ID, PROMPT_SUFFIX, SOURCE_KIND, has_reference_aliases


STUDY = "stvqa_source_lowfail_20261202"
NATIVE, TOPIC, LOW, SOURCE = ARMS = operational.ARMS
ANCHOR_ARMS = (LOW, NATIVE, TOPIC)
BANDS = {"h06_09": (6, 9), "h09_12": (9, 12)}
GATES_MIN = (12, 6)
SECONDS = 660
EXPOSURE = "previously_unanswered_in_project"
GENERATED = ("answer", "token_ids", "generated_tokens", "truncated")
SHARED_LAYOUT = (*dual.VISUAL, *dual.TEXT, dual.PACKED[0])


def bound_asset(view, prep, pins):
    path = (prep / view["path"]).resolve(strict=True)
    if pins.get(path) != view["sha256"]:
        raise ValueError(f"Asset is missing from the admitted input freeze: {path}")
    return path


def validate_arms(item):
    uid, arms = item["id"], item["arms"]
    if set(arms) != set(ARMS):
        raise ValueError(f"Four a priori whole-image and same-ROI controls required at {uid}")
    for arm, spec in arms.items():
        views = spec["views"]
        slots = 2 if arm in (LOW, SOURCE) else 1
        grids = [view["grid"] for view in views]
        if (len(views) != slots or spec["image_slots"] != slots or grids != spec["grid_thw"]
                or any(grid[0] != 1 or grid[1] % 2 or grid[2] % 2
                       or view["wh"] != [14 * grid[2], 14 * grid[1]] for view, grid in zip(views, grids, strict=True))
                or spec["packed_vision_rows"] != sum(prod(grid) for grid in grids)
                or spec["actual_visual_k"] * 4 != spec["packed_vision_rows"]):
            raise ValueError(f"Unexpected stock processor lattice at {uid}/{arm}")
    native, topic, low, source = (arms[arm] for arm in ARMS)
    base = native["views"][0]["requested_pixels"]
    if (base % 784 or native["actual_visual_k"] != item["native_visual_k"]
            or not 0 <= native["actual_visual_k"] - low["actual_visual_k"] <= 3
            or low["actual_visual_k"] != item["matched_visual_k"]
            or low["grid_thw"] != source["grid_thw"] or low["grid_thw"][1] != [1, 8, 8]
            or low["views"][0] != source["views"][0]
            or low["views"][1]["requested_pixels"] != source["views"][1]["requested_pixels"]):
        raise ValueError(f"The proposed crop changed receiving grid, budget or whole context at {uid}")
    expected = 784 * ceil(1.18 * (base // 784))
    if item["topic_upsampled"]:
        if topic["views"][0]["requested_pixels"] != expected or topic["actual_visual_k"] <= native["actual_visual_k"]:
            raise ValueError(f"The triggered strong comparator failed to upscale at {uid}")
    elif topic != native:
        raise ValueError(f"The strong comparator must preserve native pixels when the question rule is off at {uid}")


def load_manifest(prep):
    manifest, freeze = prep / "manifest.json", prep / "freeze.json"
    freeze_pin = verify_freeze(prep)
    pins = {Path(entry["path"]).resolve(): entry.get("sha256") for entry in read(freeze)["files"]}
    data = read(manifest)
    window = prep.parent / "cpu_source_lowfail_window_20261202"
    original = read(window / "window.json")
    if (pins.get(manifest) != sha(manifest) or data["study_kind"] != STUDY or data["source_kind"] != SOURCE_KIND
            or data["outcome_exposure"] != EXPOSURE or data["training"] or data["vlm_requests"] != 0
            or data["window_freeze_sha256"] != verify_freeze(window)
            or data["review_receipt_sha256"] != pins.get(prep / "merged_review.json")
            or original["analysis_gate"] != dict(zip(("low_crop_wrong_min", "complete_source_exact_repairs_min"), GATES_MIN, strict=True))):
        raise ValueError("The accepted manifest is outside the prospectively frozen blind window")
    registered = {row["id"]: (band, row) for band, rows in original["windows"].items() for row in rows}
    items = {}
    for item in data["items"]:
        uid = item["id"]
        band, registered_item = registered[uid]
        target = ITEM_ID.fullmatch(uid)
        source_w, source_h = item["raw"]["wh"]
        x, y, w, h = item["ocr_bbox_xywh"]
        native_h = item["arms"][NATIVE]["views"][0]["wh"][1]
        hmin, hmax = BANDS[band]
        if (target is None or item["parent"] != f"COCO:train2014:{int(target[1])}" or uid in items
                or item["height_band"] != band or any(item[key] != registered_item[key] for key in ("parent", "layout", "source_wh"))
                or [source_w, source_h] != item["source_wh"] or not (0 <= x < x + w <= source_w and 0 <= y < y + h <= source_h)
                or not hmin <= item["glyph_height_native"] < hmax
                or not isclose(item["glyph_height_native"], h * native_h / source_h, abs_tol=1e-8)
                or item["blind_referent"]["decision"] != "accept" or not item["question"].strip()
                or item["prompt"] != item["question"] + PROMPT_SUFFIX
                or item["topic_upsampled"] is not bool(question_hints(item["question"])["text_readout"])
                or item["answers"] != item["original_answer_aliases"] or not has_reference_aliases(item)
                or normalized_vote(item["gold"]) not in {normalized_vote(alias) for alias in item["answers"]}):
            raise ValueError(f"Admission, published answers, original geometry or topic rule changed at {uid}")
        validate_arms(item)
        for spec in item["arms"].values():
            for view in spec["views"]:
                bound_asset(view, prep, pins)
        items[uid] = {**item, "raw_path": str(bound_asset(item["raw"], prep, pins))}
    if list(items) != [uid for uid in registered if uid in items] or len({item["parent"] for item in items.values()}) != len(items):
        raise ValueError("The accepted cohort must keep the registered parent order")
    by_band = Counter(item["height_band"] for item in items.values())
    if not items or any(not by_band[band] for band in BANDS):
        raise ValueError("A real identity gate in each of the two frozen height bands requires an admitted photo")
    gates = [min((uid for uid, item in items.items() if item["height_band"] == band),
                 key=lambda uid: sha256(f"{STUDY}/gate/{band}/{uid}".encode()).digest()) for band in BANDS]
    panel = {"study_kind": STUDY, "manifest_sha256": sha(manifest), "source_freeze_sha256": freeze_pin,
             "parents": len(items), "by_height_band": dict(by_band), "gate_ids": gates, "arms": list(ARMS),
             "anchor_arms": list(ANCHOR_ARMS), "source_arm": SOURCE,
             "counts": {"gate": len(gates) * len(ARMS), "qa": len(items) * len(ARMS), "timing": 0}}
    return items, panel


def audit_pair(low, source, *, live=True):
    keys = (*SHARED_LAYOUT, *LIVE_LAYOUT) if live else SHARED_LAYOUT
    if (any(low[key] is None or low[key] != source[key] for key in keys)
            or low["view_rgb_sha256"][0] != source["view_rgb_sha256"][0]):
        raise ValueError("The two source routes did not preserve common context, receiving grid and prompt")
    if live and low[dual.PACKED[1]] == source[dual.PACKED[1]] and any(low[key] != source[key] for key in GENERATED):
        raise ValueError("Identical low/source processor inputs yielded different generated tokens")


def preflight(prep, output):
    if output.exists():
        raise FileExistsError(f"Preserving CPU receipt at {output}")
    items, panel = load_manifest(prep)
    processor = load_cpu_processor(MODEL, UPSTREAM)

    import torch
    from qwen_vl_utils.vision_process import fetch_image
    from transformers import AutoConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

    config = AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
    loader = partial(raster_pair, prep)
    expected = {}
    for uid, item in items.items():
        rows = {arm: dual.cpu_arm(item, arm, processor, config, Qwen2_5_VLModel, torch, fetch_image,
                                  pair_loader=loader if arm in (LOW, SOURCE) else None) for arm in ARMS}
        audit_pair(rows[LOW], rows[SOURCE], live=False)
        if not item["topic_upsampled"] and rows[NATIVE] != rows[TOPIC]:
            raise ValueError(f"An untriggered question-only control changed raw processor input at {uid}")
        expected[uid] = rows
    save(output, {**panel, "stage": "exact_cpu_processor_replay", "resolved_questions": expected, "gpu_requests": 0})


def load_inputs(prep, run):
    items, panel = load_manifest(prep)
    receipt = read(run / "preflight.json")
    expected = receipt["resolved_questions"]
    if (any(receipt[key] != value for key, value in panel.items()) or receipt["gpu_requests"] != 0
            or receipt["stage"] != "exact_cpu_processor_replay" or expected.keys() != items.keys()):
        raise ValueError("The CPU input replay is outside the admitted cohort")
    for uid, rows in expected.items():
        if rows.keys() != set(ARMS) or any(set(row) != WITNESS_FIELDS for row in rows.values()):
            raise ValueError(f"Incomplete CPU witness at {uid}")
        audit_pair(rows[LOW], rows[SOURCE], live=False)
    return items, panel, expected


def request_schedule(items, panel, source=False):
    if source:
        return tuple((kind, uid, SOURCE) for kind, roster in (("gate", panel["gate_ids"]), ("qa", items)) for uid in roster)
    return (*(("gate", uid, arm) for uid in panel["gate_ids"] for arm in ANCHOR_ARMS),
            *(("qa", uid, LOW) for uid in items), *(("qa", uid, arm) for uid in items for arm in (NATIVE, TOPIC)))


def audit_row(item, row, expected, kind, arm):
    if (row["kind"], row["id"], row["arm"], row["repeat"], row["force_length"], row["max_new_tokens"]) != (
            kind, item["id"], arm, None, False, operational.CAP) or row["status"] != "complete":
        raise ValueError(f"Frozen decoding or request identity changed at {item['id']}/{arm}")
    check_ingress(row, item, arm)
    if differences := [key for key, value in expected.items() if row.get(key) != value]:
        raise ValueError(f"Live Qwen input differs from the CPU witness at {item['id']}/{arm}: {differences}")


def run(prep, output):
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    ledger, seal = output / "requests.jsonl", output / "anchor_seal.json"
    if any(path.exists() for path in (ledger, seal, output / "status.json", output / "gpu_gates.json")):
        raise FileExistsError(f"Preserving previously acquired outputs at {output}")
    freeze = verify_freeze(output)
    items, panel, expected = load_inputs(prep, output)
    stage = read(output / "stage.json")
    reference = output / "snapshot/runtime_reference.json"
    bindings = {"panel_sha256": sha(output / "panel.json"), "preflight_sha256": sha(output / "preflight.json"),
                "runtime_reference_sha256": sha(reference), "expected_counts": panel["counts"],
                "source_freeze_sha256": panel["source_freeze_sha256"], "training": False}
    if read(output / "panel.json") != panel or any(stage[key] != value for key, value in bindings.items()):
        raise ValueError("Stage differs from the exact frozen cohort, runtime or schedule")
    progress = {**panel, "freeze_sha256": freeze, "panel_sha256": bindings["panel_sha256"],
                "expected_counts": panel["counts"], "counts": dict.fromkeys(panel["counts"], 0)}
    gpu = GPU()
    monitor = None
    receipts = {}
    loader = partial(raster_pair, prep)
    try:
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("Another GPU job appeared after admission")
        monitor = Monitor(gpu, output / "telemetry.jsonl", os.getpid())
        monitor.thread.start()
        status(output, "loading", **progress)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        frozen_runtime = read(reference)
        if any(frozen_runtime[key] != engine.metadata[key] for key in MODEL_IDENTITY):
            raise ValueError("Qwen checkpoint or software configuration differs from the frozen reference")
        save(output / "runtime.json", {**engine.metadata, "study_kind": STUDY, "training": False,
                                       "worker_sha256": sha(Path(__file__)), "worker_preflight_sha256": bindings["preflight_sha256"],
                                       "reference_runtime_sha256": bindings["runtime_reference_sha256"]})
        for phase in ("anchor", "source"):
            for kind, uid, arm in request_schedule(items, panel, source=phase == "source"):
                row = operational.run_request(engine, items[uid], arm, kind, None, started + SECONDS,
                                              uniform_baseline=False, pair_loader=loader)
                row["phase"] = phase
                append(ledger, row)
                progress["counts"][kind] += 1
                status(output, phase, **progress, current={"kind": kind, "id": uid, "arm": arm})
                audit_row(items[uid], row, expected[uid][arm], kind, arm)
                receipts[kind, uid, arm] = row
                prior = receipts.get(("gate", uid, arm)) if kind == "qa" else None
                if prior is not None and any(row[key] != prior[key] for key in GENERATED):
                    raise ValueError(f"Deterministic identity gate failed at {uid}/{arm}")
                if arm == SOURCE:
                    audit_pair(receipts[kind, uid, LOW], row)
                if arm == TOPIC and not items[uid]["topic_upsampled"]:
                    if any(receipts[kind, uid, NATIVE][key] != row[key] for key in GENERATED):
                        raise ValueError(f"No-trigger native/whole image generation changed at {uid}")
            if phase == "anchor":
                wrong = [uid for uid, item in items.items() if normalized_vote(receipts["qa", uid, LOW]["answer"])
                         not in {normalized_vote(alias) for alias in item["answers"]}]
                save(seal, {"study_kind": STUDY, "manifest_sha256": panel["manifest_sha256"],
                            "anchor_requests_bytes": ledger.stat().st_size, "anchor_requests_sha256": sha(ledger),
                            "anchor_qa_count": progress["counts"]["qa"], "anchor_gate_count": progress["counts"]["gate"],
                            "lowcrop_wrong_ids": wrong, "source_requests_at_seal": 0})
                progress["anchor_seal_sha256"] = sha(seal)
        if progress["counts"] != panel["counts"]:
            raise ValueError("The registered request grid is incomplete")
        save(output / "gpu_gates.json", {"passed": True, "gate_ids": panel["gate_ids"], "count": progress["counts"]["gate"]})
        status(output, "complete", **progress, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        save(output / "gpu_gates.json", {"passed": False, "gate_ids": panel["gate_ids"], "count": progress["counts"]["gate"]})
        status(output, "failed", **progress, error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    prep, output = args.prep_dir.resolve(strict=True), args.out.resolve()
    (run if args.run else preflight)(prep, output)
