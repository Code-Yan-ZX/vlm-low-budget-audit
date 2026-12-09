"""Run complementary source/seen crops on frozen ST-VQA panels."""

from argparse import ArgumentParser
from functools import partial
import os
from pathlib import Path
import time
import traceback

from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import operational_worker as operational
from scripts.rres_roi_readout import stvqa_dual_union_worker as dual
from scripts.rres_roi_readout.operational_report import check_ingress
from scripts.rres_roi_readout.stroke_filter_worker import asset_path, rank, without_path
from scripts.rres_roi_readout.stvqa_paired_field_preflight import raster_pair
from scripts.rres_roi_readout.stvqa_paired_field_worker import LIVE_LAYOUT, MODEL_IDENTITY, WITNESS_FIELDS


STUDY = "stvqa_stroke_ring_witnesses_20261202"
EXPOSURE = "selected_previously_observed_natural_repair_witnesses"
ARCHIVE = "stroke_actual_transfer_final_replay_20261202"
ARCHIVE_FREEZE = "46157f5013530b9b2a4699a8045ef42c76768a6536740fe3776de32fd1f623ff"
ANCHORS = ("context_lowcrop", "context_sourcecrop", "stroke_blur", "stroke_restore")
ARMS = (*ANCHORS, *(f"source_{side}_r{px}" for px in (1, 2, 4) for side in ("inside", "outside")),
        "source_only_near_r4", "source_core_and_far_r4")
GRID_STUDY = "stvqa_stroke_ring_grid_witnesses_20261202"
GRID_ARCHIVE = "stroke_ring_witnesses_20261202"
GRID_ARCHIVE_FREEZE = "7679e1dcdc9b4a678ff301100481960e90bb2bb710c1fa46068404feda3fff0a"
GRID_ANCHORS = (*ANCHORS, "source_outside_r4")
GRID_ARMS = (*GRID_ANCHORS, *(f"source_{side}_{size}_closure" for size in ("patch", "merge")
                             for side in ("inside", "outside")))
FRESH_STUDY = "stvqa_stroke_ring_fresh_pilot_20261202"
FRESH_EXPOSURE = "previously_unanswered_in_project"
FRESH_ARCHIVE = "stroke_ring_grid_witnesses_20261202"
FRESH_ARCHIVE_FREEZE = "9cc0e7aab04aa385c3351e9221b9659e5118d1002d9a7a1bb2657cc1c2c047cd"
FRESH_ANCHORS = ("context_lowcrop", "context_sourcecrop")
FRESH_ARMS = (*FRESH_ANCHORS, "stroke_restore", "stroke_blur", "source_outside_r4",
              "source_inside_merge_closure", "source_outside_merge_closure")
FRESH_GROUPS = {"source_only": 6, "both": 18}
PANELS = {STUDY: (ARMS, ANCHORS), GRID_STUDY: (GRID_ARMS, GRID_ANCHORS), FRESH_STUDY: (FRESH_ARMS, FRESH_ANCHORS)}
COUNTS = {"gate": 12, "qa": 36, "timing": 0}
SECONDS = 300
PREFLIGHT_STAGE = "exact_cpu_processor_replay"
GENERATED = ("answer", "token_ids", "generated_tokens", "truncated")


def arm_order(uid, kind, arms=ARMS):
    study = next(study for study, (registered, _) in PANELS.items() if tuple(arms) == registered)
    return sorted(arms, key=lambda arm: rank(f"{study}/{kind}/{uid}/{arm}"))


def load_manifest(prep):
    prep_pin = verify_freeze(prep)
    manifest = prep / "manifest.json"
    bound = {Path(entry["path"]).resolve(): entry.get("sha256") for entry in read(prep / "freeze.json")["files"]}
    data = read(manifest)
    original = Path(data["source_manifest_path"]).resolve(strict=True)
    original_pin = sha(original)
    study = data["study_kind"]
    if study not in PANELS:
        raise ValueError(f"Unknown ring panel {study}")
    arms, anchors = PANELS[study]
    fresh = study == FRESH_STUDY
    source = read(original)
    fields = ("parent", "question", "prompt", "answers", "original_answer_aliases", "gold")
    if fresh:
        if original != prep.parent / "cpu_stroke_ring_fresh_blind_20261202/pilot_strata.json" or source["vlm_requests"] != 0:
            raise ValueError("The fresh run requires its frozen pre-inference blind admission")
        selected = {row["id"] for row in source["items"] if row["eligible_for_primary_stratum"]
                    and row["merge_geometry"]["witness_geometry_pass"]}
        fields += ("layout", "height_band", "ocr_groups", "merge_geometry", "blind_referent")
        exposure, size = FRESH_EXPOSURE, sum(FRESH_GROUPS.values())
    else:
        if study == GRID_STUDY and (original != prep.parent / "cpu_stroke_ring_witnesses_20261202/manifest.json"
                                   or source["study_kind"] != STUDY):
            raise ValueError("Grid closures must use the exact admitted r4 raster panel")
        followup = prep.parent / "cpu_stroke_actual_transfer_followup_20261202"
        verify_freeze(followup)
        selected = {row["id"] for row in read(followup / "report.json")["matched_source_and_low_gain_witnesses"]}
        fields += ("crop_status", "stroke_filter")
        exposure, size = EXPOSURE, 3
    if (bound.get(manifest) != sha(manifest) or data["outcome_exposure"] != exposure
            or bound.get(original) != original_pin or data["source_manifest_sha256"] != original_pin
            or data["source_freeze_sha256"] != verify_freeze(original.parent)
            or len(data["items"]) != size or {item["id"] for item in data["items"]} != selected):
        raise ValueError("The panel differs from the exact admitted roster")
    registered = {row["id"]: row for row in source["items"]}
    items = {}
    for item in data["items"]:
        uid = item["id"]
        old = registered[uid]
        if (any(item[key] != old[key] for key in fields) or set(item["arms"]) != set(arms)
                or fresh and item["ocr_stratum"] != old["ocr_groups"]["tight"]
                or without_path(item["raw"]) != without_path(old["raw"])):
            raise ValueError(f"Original photo/question layout or the planned arms changed at {uid}")
        raw = asset_path(item["raw"], prep)
        if bound.get(raw) != item["raw"]["sha256"]:
            raise ValueError(f"Raw asset is not bound at {uid}")
        for arm, spec in item["arms"].items():
            anchor = old["arms"].get(arm, old["arms"]["context_lowcrop"])
            context, crop = spec["views"]
            if (spec["image_slots"] != 2 or spec["grid_thw"][1] != [1, 8, 8] or crop["wh"] != [112, 112]
                    or without_path(context) != without_path(anchor["views"][0])
                    or {k: v for k, v in spec.items() if k != "views"} != {k: v for k, v in anchor.items() if k != "views"}
                    or arm in anchors and without_path(crop) != without_path(anchor["views"][1])):
                raise ValueError(f"Local receiving lattice or exact historical arm changed at {uid}/{arm}")
            if any(bound.get(asset_path(view, prep)) != view["sha256"] for view in (context, crop)):
                raise ValueError(f"Unfrozen receiver image at {uid}/{arm}")
        items[uid] = {**item, "raw_path": str(raw)}
    groups = [list(items)]
    if fresh:
        groups = [[uid for uid, item in items.items() if item["ocr_stratum"] == label] for label in FRESH_GROUPS]
        if [len(group) for group in groups] != list(FRESH_GROUPS.values()):
            raise ValueError("The blind OCR stratum sizes changed")
    gates = [min(group, key=lambda uid: rank(f"{study}/gate/{uid}")) for group in groups]
    panel = {"study_kind": study, "manifest_sha256": sha(manifest), "source_freeze_sha256": prep_pin,
             "parents": len(items), "gate_ids": gates, "arms": list(arms),
             "counts": {"gate": len(arms) * len(gates), "qa": len(arms) * len(items), "timing": 0}}
    return items, panel


def verify_layout(uid, rows, *, live=False):
    reference = rows["context_sourcecrop"]
    shared = (*dual.VISUAL, *dual.TEXT, dual.PACKED[0], *(LIVE_LAYOUT if live else ()))
    if any(reference[key] is None or reference[key] != row[key] for row in rows.values() for key in shared):
        raise ValueError(f"Shared context tensor, budget, position or prompt changed at {uid}")
    if live and any([row["context_rgb_sha256"], row["crop_rgb_sha256"]] != row["view_rgb_sha256"] for row in rows.values()):
        raise ValueError(f"Missing admitted per-image live input hash at {uid}")


def preflight(prep, output):
    processor = load_cpu_processor(MODEL, UPSTREAM)
    import torch
    from qwen_vl_utils.vision_process import fetch_image
    from transformers import AutoConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

    if output.exists():
        raise FileExistsError(f"Preserving the existing preflight {output}")
    items, panel = load_manifest(prep)
    config = AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
    loader = partial(raster_pair, prep)
    expected = {}
    for uid, item in items.items():
        rows = {arm: dual.cpu_arm(item, arm, processor, config, Qwen2_5_VLModel, torch, fetch_image,
                                  pair_loader=loader) for arm in panel["arms"]}
        verify_layout(uid, rows)
        expected[uid] = rows
    save(output, {**panel, "stage": PREFLIGHT_STAGE, "resolved_questions": expected, "gpu_requests": 0})


def load_inputs(prep, run):
    items, panel = load_manifest(prep)
    preflight_result = read(run / "preflight.json")
    expected = preflight_result["resolved_questions"]
    if (any(preflight_result[key] != value for key, value in panel.items()) or expected.keys() != items.keys()
            or preflight_result["stage"] != PREFLIGHT_STAGE or preflight_result["gpu_requests"] != 0):
        raise ValueError("Preflight does not bind the entire registered ring panel")
    for uid, rows in expected.items():
        if set(rows) != set(panel["arms"]) or any(set(row) != WITNESS_FIELDS for row in rows.values()):
            raise ValueError(f"Missing grid arms or CPU witness fields at {uid}")
        verify_layout(uid, rows)
    return items, panel, expected


def audit_item(item, rows, expected, kind):
    uid = item["id"]
    if rows.keys() != expected.keys():
        raise ValueError(f"Missing live family members at {uid}")
    verify_layout(uid, rows, live=True)
    for arm, row in rows.items():
        if (row["kind"], row["id"], row["arm"], row["repeat"], row["force_length"], row["max_new_tokens"]) != (kind, uid, arm, None, False, operational.CAP):
            raise ValueError(f"Request or frozen generation cap changed at {uid}/{arm}")
        check_ingress(row, item, arm)
        if different := [key for key, value in expected[arm].items() if row.get(key) != value]:
            raise ValueError(f"CPU/live Qwen ingress mismatch at {uid}/{arm}: {different}")


def run(prep, output):
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    if any((output / name).exists() for name in ("requests.jsonl", "status.json", "gpu_gates.json")):
        raise FileExistsError(f"Preserving existing run artifacts at {output}")
    digest = verify_freeze(output)
    items, panel, expected = load_inputs(prep, output)
    counts, arms = panel["counts"], panel["arms"]
    stage = read(output / "stage.json")
    runtime_reference = output / "snapshot/runtime_reference.json"
    bindings = {"panel_sha256": sha(output / "panel.json"), "preflight_sha256": sha(output / "preflight.json"),
                "runtime_reference_sha256": sha(runtime_reference), "expected_counts": counts,
                "source_freeze_sha256": panel["source_freeze_sha256"], "training": False}
    if read(output / "panel.json") != panel or any(stage[key] != value for key, value in bindings.items()):
        raise ValueError("Stage lineage does not match the frozen ring preflight")
    progress = {**panel, "freeze_sha256": digest, "panel_sha256": bindings["panel_sha256"],
                "expected_counts": counts, "counts": dict.fromkeys(counts, 0)}
    gpu = GPU()
    monitor = None
    replay = {}
    loader = partial(raster_pair, prep)
    try:
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("Another GPU job appeared after admission")
        monitor = Monitor(gpu, output / "telemetry.jsonl", os.getpid())
        monitor.thread.start()
        status(output, "loading", **progress)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        reference = read(runtime_reference)
        if any(reference[key] != engine.metadata[key] for key in MODEL_IDENTITY):
            raise ValueError("Qwen checkpoint or software configuration differs from reference")
        save(output / "runtime.json", {**engine.metadata, "study_kind": panel["study_kind"], "training": False,
                                       "worker_sha256": sha(Path(__file__)), "worker_preflight_sha256": bindings["preflight_sha256"],
                                       "reference_runtime_sha256": bindings["runtime_reference_sha256"]})
        for kind, parents in (("gate", panel["gate_ids"]), ("qa", items)):
            for uid in parents:
                rows = {}
                for arm in arm_order(uid, kind, arms):
                    row = operational.run_request(engine, items[uid], arm, kind, None, started + SECONDS,
                                                  uniform_baseline=True, pair_loader=loader)
                    append(output / "requests.jsonl", row)
                    progress["counts"][kind] += 1
                    status(output, kind, **progress, current={"id": uid, "arm": arm})
                    if row["status"] != "complete":
                        raise RuntimeError(f"Frozen inference failed at {uid}/{arm}")
                    rows[arm] = row
                audit_item(items[uid], rows, expected[uid], kind)
                if kind == "gate":
                    replay[uid] = rows
                elif uid in replay and any(rows[arm][key] != replay[uid][arm][key] for arm in arms for key in GENERATED):
                    raise ValueError(f"Gate replays disagree for {uid}")
            if kind == "gate":
                save(output / "gpu_gates.json", {"passed": True, "gate_ids": panel["gate_ids"], "count": progress["counts"][kind]})
        if progress["counts"] != counts:
            raise ValueError("The request grid is incomplete")
        status(output, "complete", **progress, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        if not (output / "gpu_gates.json").exists():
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
    if args.run:
        run(prep, output)
    else:
        preflight(prep, output)
