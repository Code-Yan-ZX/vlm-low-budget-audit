"""Qualify and replay the exact complementary position inputs on frozen Qwen2.5-VL."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
import time
import traceback

from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import operational_worker as operational
from scripts.rres_roi_readout import source_lowfail_worker as anchor
from scripts.rres_roi_readout import stroke_ring_worker as ring
from scripts.rres_roi_readout import stvqa_dual_union_worker as dual
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.stroke_ring_report import OLD_INPUT
from scripts.rres_roi_readout.stvqa_paired_field_preflight import raster_pair
from scripts.rres_roi_readout.stvqa_paired_field_worker import MODEL_IDENTITY, WITNESS_FIELDS


STUDY = "stvqa_source_lowfail_positions_20261202"
LOW, SOURCE = anchor.LOW, anchor.SOURCE
INSIDE, OUTSIDE = "source_inside_merge_closure", "source_outside_merge_closure"
ARMS = (LOW, SOURCE, INSIDE, OUTSIDE)
SECONDS = 600
GENERATED = anchor.GENERATED


def load_manifest(prep):
    freeze_pin = verify_freeze(prep)
    manifest = prep / "manifest.json"
    pins = {Path(row["path"]).resolve(): row.get("sha256") for row in read(prep / "freeze.json")["files"]}
    data = read(manifest)
    base = prep.parent / "cpu_source_lowfail_blind_20261202"
    originals, anchor_panel = anchor.load_manifest(base)
    if (pins.get(manifest) != sha(manifest) or data["study_kind"] != STUDY
            or data["vlm_requests"] != 0 or data["training"] is not False
            or Path(data["source_manifest_path"]) != base / "manifest.json"
            or data["source_manifest_sha256"] != anchor_panel["manifest_sha256"]
            or data["source_freeze_sha256"] != anchor_panel["source_freeze_sha256"]
            or pins.get(base / "manifest.json") != anchor_panel["manifest_sha256"]
            or [row["id"] for row in data["items"]] != list(originals)):
        raise ValueError("Rendered position inputs did not preserve the full accepted parent roster")
    items = {}
    for item in data["items"]:
        uid = item["id"]
        old = originals[uid]
        geometry = item["stroke_ring_grid"]
        frozen = ("parent", "raw", "height_band", "layout", "question", "prompt", "answers", "original_answer_aliases", "gold")
        if any(item[key] != old[key] for key in frozen) or any(item["arms"][arm] != old["arms"][arm] for arm in (LOW, SOURCE)):
            raise ValueError(f"An accepted original anchor changed at {uid}")
        if not geometry["physics_qualified"]:
            continue
        rows, match = item["arms"], item["arms"][LOW]
        if (set(rows) != set(ARMS) or any(row["views"][0] != match["views"][0] or row["grid_thw"] != match["grid_thw"]
                or row["actual_visual_k"] != match["actual_visual_k"] or row["image_slots"] != 2
                or row["packed_vision_rows"] != match["packed_vision_rows"] for row in rows.values())):
            raise ValueError(f"A closure condition changed the frozen receiving grid at {uid}")
        for spec in rows.values():
            for view in spec["views"]:
                anchor.bound_asset(view, prep, pins)
        items[uid] = {**item, "raw_path": str(anchor.bound_asset(item["raw"], prep, pins))}
    bands = Counter(item["height_band"] for item in items.values())
    if set(bands) != set(anchor.BANDS):
        raise ValueError("Both frozen height bands need geometry-qualified parents")
    gates = [min((uid for uid in items if items[uid]["height_band"] == band),
                 key=lambda uid: sha256(f"{STUDY}/gate/{band}/{uid}".encode()).digest()) for band in anchor.BANDS]
    panel = {"study_kind": STUDY, "manifest_sha256": sha(manifest), "source_freeze_sha256": freeze_pin,
             "parents": len(items), "all_physically_admitted_before_closure": len(originals), "by_height_band": dict(bands),
             "gate_ids": gates, "arms": list(ARMS), "counts": {"gate": len(gates) * len(ARMS), "qa": len(items) * len(ARMS), "timing": 0}}
    return items, panel


def load_archive(run):
    freeze = verify_freeze(run)
    ledger = run / "requests.jsonl"
    report = read(run / "analysis/report.json")
    decision = report["decision"]
    if (report["audit"]["run_freeze_sha256"] != freeze or report["audit"]["ledger_sha256"] != sha(ledger)
            or read(run / "status.json")["stage"] != "complete" or report["training"] is not False
            or not decision["advance_position_comparison"]
            or decision["low_wrong_count"] < anchor.GATES_MIN[0] or decision["full_source_exact_repairs_count"] < anchor.GATES_MIN[1]):
        raise ValueError("The sealed source stage did not pass the registered availability gate")
    return freeze, report, load_rows(ledger)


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
                                  pair_loader=loader) for arm in ARMS}
        ring.verify_layout(uid, rows)
        expected[uid] = rows
    save(output, {**panel, "stage": "exact_cpu_processor_replay", "resolved_questions": expected, "gpu_requests": 0})


def load_inputs(prep, run):
    items, panel = load_manifest(prep)
    receipt = read(run / "preflight.json")
    expected = receipt["resolved_questions"]
    if (any(receipt[key] != value for key, value in panel.items()) or receipt["gpu_requests"] != 0
            or receipt["stage"] != "exact_cpu_processor_replay" or expected.keys() != items.keys()):
        raise ValueError("The position input preflight is outside the admitted cohort")
    for uid, rows in expected.items():
        if rows.keys() != set(ARMS) or any(set(row) != WITNESS_FIELDS for row in rows.values()):
            raise ValueError(f"Incomplete position CPU witness at {uid}")
        ring.verify_layout(uid, rows)
    return items, panel, expected


def request_schedule(items, panel):
    return tuple((kind, uid, arm) for kind, roster in (("gate", panel["gate_ids"]), ("qa", items)) for uid in roster
                 for arm in sorted(ARMS, key=lambda name: sha256(f"{STUDY}/{kind}/{uid}/{name}".encode()).digest()))


def audit_rows(item, rows, expected, kind):
    ring.audit_item(item, rows, expected, kind)


def run(prep, output):
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    ledger = output / "requests.jsonl"
    if any(path.exists() for path in (ledger, output / "status.json", output / "gpu_gates.json")):
        raise FileExistsError(f"Preserving previously acquired outputs at {output}")
    freeze = verify_freeze(output)
    items, panel, expected = load_inputs(prep, output)
    stage = read(output / "stage.json")
    reference = output / "snapshot/runtime_reference.json"
    archive = Path(stage["archive_run"])
    archive_pin, report, archived = load_archive(archive)
    bindings = {"panel_sha256": sha(output / "panel.json"), "preflight_sha256": sha(output / "preflight.json"),
                "runtime_reference_sha256": sha(reference), "expected_counts": panel["counts"], "training": False,
                "source_freeze_sha256": panel["source_freeze_sha256"], "archive_freeze_sha256": archive_pin,
                "archive_requests_sha256": report["audit"]["ledger_sha256"]}
    if read(output / "panel.json") != panel or any(stage[key] != value for key, value in bindings.items()):
        raise ValueError("Position run stage differs from the exact archive and preflight lineage")
    progress = {**panel, "freeze_sha256": freeze, "panel_sha256": bindings["panel_sha256"], "expected_counts": panel["counts"],
                "counts": dict.fromkeys(panel["counts"], 0), "archive_anchor_exact": 0}
    gpu = GPU()
    monitor = None
    gates = {}
    rows = {}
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
        for kind, uid, arm in request_schedule(items, panel):
            row = operational.run_request(engine, items[uid], arm, kind, None, started + SECONDS,
                                          uniform_baseline=False, pair_loader=loader)
            append(ledger, row)
            progress["counts"][kind] += 1
            status(output, kind, **progress, current={"id": uid, "arm": arm})
            anchor.audit_row(items[uid], row, expected[uid][arm], kind, arm)
            if arm in (LOW, SOURCE):
                previous = archived["qa", uid, arm, None]
                if any(row[key] != previous[key] for key in (*OLD_INPUT, *GENERATED)):
                    raise ValueError(f"First-stage L/S anchor did not reproduce at {uid}/{arm}")
                progress["archive_anchor_exact"] += 1
            if kind == "gate":
                gates[uid, arm] = row
            elif (uid, arm) in gates and any(row[key] != gates[uid, arm][key] for key in (*OLD_INPUT, *GENERATED)):
                raise ValueError(f"Deterministic exact gate replay failed at {uid}/{arm}")
            rows[arm] = row
            if len(rows) == len(ARMS):
                audit_rows(items[uid], rows, expected[uid], kind)
                rows.clear()
        if progress["counts"] != panel["counts"]:
            raise ValueError("The registered position request grid is incomplete")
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
