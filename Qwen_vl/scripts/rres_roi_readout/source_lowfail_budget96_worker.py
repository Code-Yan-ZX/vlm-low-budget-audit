"""Evaluate six locked views on independent ST-VQA parents at a tighter budget."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from hashlib import sha256
from math import isclose
import os
from pathlib import Path
import time
import traceback

from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import operational_worker as operational
from scripts.rres_roi_readout import source_lowfail_worker as anchor
from scripts.rres_roi_readout import stroke_ring_worker as ring
from scripts.rres_roi_readout import stvqa_dual_union_worker as dual
from scripts.rres_roi_readout.source_lowfail_positions_worker import INSIDE, OUTSIDE
from scripts.rres_roi_readout.stroke_ring_report import OLD_INPUT
from scripts.rres_roi_readout.stvqa_paired_field_preflight import raster_pair
from scripts.rres_roi_readout.stvqa_paired_field_worker import MODEL_IDENTITY, WITNESS_FIELDS
from scripts.rres_roi_readout.stvqa_transfer_worker import ITEM_ID, PROMPT_SUFFIX, has_reference_aliases


STUDY = "stvqa_source_lowfail_budget96_20261202"
BLIND_STUDY = "stvqa_source_lowfail_budget96_blind_20261202"
NATIVE, TOPIC, LOW, SOURCE = anchor.ARMS
CROPS = (LOW, SOURCE, INSIDE, OUTSIDE)
ARMS = (NATIVE, TOPIC, *CROPS)
BANDS = {"h12_15": (12, 15), "h15_18": (15, 18)}
GATES_MIN = (12, 6, 2)
NOMINAL_K = 96
SECONDS = 760
GENERATED = anchor.GENERATED


def selection_key(label):
    return sha256(f"{STUDY}/{label}".encode()).digest()


def load_manifest(prep):
    prep_pin = verify_freeze(prep)
    manifest = prep / "manifest.json"
    dataset = read(manifest)
    pins = {Path(row["path"]).resolve(): row.get("sha256") for row in read(prep / "freeze.json")["files"]}
    blind = prep.parent / "cpu_source_lowfail_budget96_blind_20261202"
    full = prep.parent / "cpu_source_lowfail_budget96_window_20261202"
    blind_manifest = blind / "manifest.json"
    source, window = read(blind_manifest), read(full / "window.json")
    if (pins.get(manifest) != sha(manifest) or dataset["study_kind"] != STUDY or dataset["vlm_requests"] != 0
            or dataset["training"] or dataset["arms"] != list(ARMS) or Path(dataset["source_manifest_path"]) != blind_manifest
            or dataset["source_manifest_sha256"] != sha(blind_manifest) or pins.get(blind_manifest) != sha(blind_manifest)
            or dataset["source_freeze_sha256"] != verify_freeze(blind) or source["study_kind"] != BLIND_STUDY
            or source["window_freeze_sha256"] != verify_freeze(full) or source["outcome_exposure"] != anchor.EXPOSURE
            or window["source_photo_accesses"] or window["vlm_requests"]
            or window["queued_by_height_band"] != dict.fromkeys(BANDS, 56)):
        raise ValueError("The tightened-budget roster is outside the prospectively frozen photo and intervention lineage")
    originals = {item["id"]: item for item in source["items"]}
    enrolled = {item["id"]: (band, item) for band, rows in window["windows"].items() for item in rows}
    if (len(enrolled) != 112 or [item["id"] for item in dataset["items"]] != list(originals)
            or list(originals) != [uid for uid in enrolled if uid in originals]):
        raise ValueError("The position manifest needs the full accepted independent cohort in the original order")
    items = {}
    for item in dataset["items"]:
        uid = item["id"]
        before = originals[uid]
        band, registered = enrolled[uid]
        if (any(item[key] != before[key] for key in ("parent", "question", "prompt", "layout", "raw", "height_band", "answers"))
                or any(item["arms"][arm] != before["arms"][arm] for arm in anchor.ARMS)
                or any(item[key] != registered[key] for key in ("parent", "source_wh", "layout"))):
            raise ValueError(f"A prepared input does not reproduce the blind native record at {uid}")
        if not item["stroke_ring_grid"]["physics_qualified"]:
            continue
        x, y, w, h = item["ocr_bbox_xywh"]
        width, height = item["raw"]["wh"]
        base = item["arms"][NATIVE]["views"][0]
        target = ITEM_ID.fullmatch(uid)
        hmin, hmax = BANDS[band]
        if (target is None or item["parent"] != f"COCO:train2014:{int(target[1])}" or item["height_band"] != band
                or not hmin <= item["glyph_height_native"] < hmax or [width, height] != item["source_wh"]
                or not 0 <= x < x + w <= width or not 0 <= y < y + h <= height
                or base["requested_pixels"] != NOMINAL_K * 784 or not 80 <= item["native_visual_k"] <= 90
                or not isclose(item["budget96_glyph_height_native"], h * base["wh"][1] / height, abs_tol=1e-7)
                or not isclose(item["budget96_glyph_height_context"], h * item["context_fit_wh"][1] / height, abs_tol=1e-7)
                or item["blind_referent"]["decision"] != "accept" or item["prompt"] != item["question"] + PROMPT_SUFFIX
                or item["topic_upsampled"] is not bool(question_hints(item["question"])["text_readout"])
                or item["answers"] != item["original_answer_aliases"] or not has_reference_aliases(item)):
            raise ValueError(f"Fresh source, actual budget, geometric allocation or publisher target changed at {uid}")
        arms = item["arms"]
        anchor.validate_arms({**item, "arms": {arm: arms[arm] for arm in anchor.ARMS}})
        if (set(arms) != set(ARMS) or any(arms[arm]["views"][0] != arms[LOW]["views"][0]
                or {k: v for k, v in arms[arm].items() if k != "views"} != {k: v for k, v in arms[LOW].items() if k != "views"}
                or arms[arm]["views"][1]["grid"] != [1, 8, 8] or arms[arm]["views"][1]["wh"] != [112, 112]
                for arm in CROPS)):
            raise ValueError(f"Closure support changes the registered local layout at {uid}")
        for spec in arms.values():
            for view in spec["views"]:
                anchor.bound_asset(view, prep, pins)
        items[uid] = {**item, "raw_path": str(anchor.bound_asset(item["raw"], prep, pins))}
    by_band = Counter(item["height_band"] for item in items.values())
    if set(by_band) != set(BANDS) or len({item["parent"] for item in items.values()}) != len(items):
        raise ValueError("Each frozen height band needs independent, blind-admitted source photos")
    gates = [min((uid for uid, item in items.items() if item["height_band"] == band),
                 key=lambda uid: selection_key(f"gate/{band}/{uid}")) for band in BANDS]
    panel = {"study_kind": STUDY, "manifest_sha256": sha(manifest), "source_freeze_sha256": prep_pin,
             "parents": len(items), "blind_accepted_before_physics": len(originals), "window_parents": len(enrolled),
             "by_height_band": dict(by_band), "gate_ids": gates, "arms": list(ARMS), "nominal_native_k": NOMINAL_K,
             "counts": {"gate": len(gates) * len(ARMS), "qa": len(items) * len(ARMS), "timing": 0}}
    return items, panel


def verify_layout(uid, rows, item, *, live):
    ring.verify_layout(uid, {arm: rows[arm] for arm in CROPS}, live=live)
    if not item["topic_upsampled"]:
        keys = tuple(rows[NATIVE]) if not live else (*OLD_INPUT, *GENERATED)
        if any(rows[NATIVE][key] != rows[TOPIC][key] for key in keys):
            raise ValueError(f"Untriggered question-only strong comparator differs at {uid}")


def preflight(prep, output, *, roster_loader=load_manifest, layout_audit=verify_layout):
    if output.exists():
        raise FileExistsError(f"Preserving existing preflight at {output}")
    items, panel = roster_loader(prep)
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
                                  pair_loader=loader if item["arms"][arm]["image_slots"] == 2 else None)
                for arm in panel["arms"]}
        layout_audit(uid, rows, item, live=False)
        expected[uid] = rows
    save(output, {**panel, "stage": "exact_cpu_processor_replay", "resolved_questions": expected, "gpu_requests": 0})


def load_inputs(prep, run, *, roster_loader=load_manifest, layout_audit=verify_layout):
    items, panel = roster_loader(prep)
    receipt = read(run / "preflight.json")
    expected = receipt["resolved_questions"]
    if (any(receipt[key] != value for key, value in panel.items()) or receipt["gpu_requests"] != 0
            or receipt["stage"] != "exact_cpu_processor_replay" or expected.keys() != items.keys()):
        raise ValueError("The stock CPU replay is outside the admitted independent cohort")
    for uid, rows in expected.items():
        if rows.keys() != set(panel["arms"]) or any(set(row) != WITNESS_FIELDS for row in rows.values()):
            raise ValueError(f"Incomplete stock evidence at {uid}")
        layout_audit(uid, rows, items[uid], live=False)
    return items, panel, expected


def request_schedule(items, panel):
    return tuple((kind, uid, arm) for kind, roster in (("gate", panel["gate_ids"]), ("qa", items)) for uid in roster
                 for arm in sorted(panel["arms"], key=lambda name: selection_key(f"{kind}/{uid}/{name}")))


def audit_rows(item, rows, expected, kind, *, layout_audit=verify_layout):
    if rows.keys() != expected.keys():
        raise ValueError(f"Nonmatching six-arm family at {item['id']}")
    layout_audit(item["id"], rows, item, live=True)
    for arm, row in rows.items():
        anchor.audit_row(item, row, expected[arm], kind, arm)


def run(prep, output, *, roster_loader=load_manifest, layout_audit=verify_layout):
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    ledger = output / "requests.jsonl"
    if any(path.exists() for path in (ledger, output / "status.json", output / "gpu_gates.json")):
        raise FileExistsError(f"Preserving previously acquired outputs at {output}")
    freeze = verify_freeze(output)
    items, panel, expected = load_inputs(prep, output, roster_loader=roster_loader, layout_audit=layout_audit)
    study = panel["study_kind"]
    stage = read(output / "stage.json")
    reference = output / "snapshot/runtime_reference.json"
    bindings = {"panel_sha256": sha(output / "panel.json"), "preflight_sha256": sha(output / "preflight.json"),
                "runtime_reference_sha256": sha(reference), "expected_counts": panel["counts"], "training": False,
                "source_freeze_sha256": panel["source_freeze_sha256"]}
    if read(output / "panel.json") != panel or any(stage[key] != value for key, value in bindings.items()):
        raise ValueError("The runtime and stock processor receipts were not frozen with this family")
    progress = {**panel, "freeze_sha256": freeze, "panel_sha256": bindings["panel_sha256"], "expected_counts": panel["counts"],
                "training": False, "counts": dict.fromkeys(panel["counts"], 0)}
    gpu, monitor = GPU(), None
    gates, rows = {}, {}
    loader = partial(raster_pair, prep)
    try:
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("External GPU work appeared after admission")
        monitor = Monitor(gpu, output / "telemetry.jsonl", os.getpid())
        monitor.thread.start()
        status(output, "loading", **progress)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        frozen_runtime = read(reference)
        if any(frozen_runtime[key] != engine.metadata[key] for key in MODEL_IDENTITY):
            raise ValueError("Qwen checkpoint or software configuration differs from frozen reference")
        save(output / "runtime.json", {**engine.metadata, "study_kind": study, "training": False,
                                       "worker_sha256": sha(Path(__file__)), "worker_preflight_sha256": bindings["preflight_sha256"],
                                       "reference_runtime_sha256": bindings["runtime_reference_sha256"]})
        for kind, uid, arm in request_schedule(items, panel):
            row = operational.run_request(engine, items[uid], arm, kind, None, started + SECONDS,
                                          uniform_baseline=False, pair_loader=loader)
            append(ledger, row)
            anchor.audit_row(items[uid], row, expected[uid][arm], kind, arm)
            if kind == "gate":
                gates[uid, arm] = row
            elif (uid, arm) in gates and any(row[key] != gates[uid, arm][key] for key in (*OLD_INPUT, *GENERATED)):
                raise ValueError(f"The recorded real generation failed identity replay at {uid}/{arm}")
            rows[arm] = row
            if len(rows) == len(panel["arms"]):
                audit_rows(items[uid], rows, expected[uid], kind, layout_audit=layout_audit)
                rows.clear()
            progress["counts"][kind] += 1
            status(output, kind, **progress, current={"id": uid, "arm": arm})
        if progress["counts"] != panel["counts"]:
            raise ValueError("The frozen six-arm request grid is incomplete")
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
