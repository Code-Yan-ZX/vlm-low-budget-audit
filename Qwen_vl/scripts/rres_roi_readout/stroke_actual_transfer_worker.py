"""Verify the registered reciprocal ST-VQA input panel with the stock processor."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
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
from scripts.rres_roi_readout.operational_report import check_crop_pair, check_ingress
from scripts.rres_roi_readout.stroke_actual_transfer_prepare import BANDS, SOURCE_KIND, STUDY
from scripts.rres_roi_readout.stroke_filter_worker import MODEL_IDENTITY, PREFLIGHT_STAGE, asset_path, rank, same_arm, without_path
from scripts.rres_roi_readout.stvqa_paired_field_preflight import raster_pair
from scripts.rres_roi_readout.stvqa_paired_field_worker import LIVE_LAYOUT, WITNESS_FIELDS


ARMS = (*operational.ARMS, "stroke_blur", "sham_blur", "stroke_restore", "sham_restore")
CROPS = ARMS[2:]
SECONDS = 900


def arm_order(uid, kind):
    return sorted(ARMS, key=lambda arm: rank(f"{STUDY}/{kind}/{uid}/{arm}"))


def load_manifest(prep):
    digest = verify_freeze(prep)
    manifest = prep / "manifest.json"
    bound = {Path(entry["path"]).resolve(): entry.get("sha256") for entry in read(prep / "freeze.json")["files"]}
    inventory = read(manifest)
    source = Path(inventory["source_manifest_path"]).resolve(strict=True)
    old = read(source)
    source_sha = sha(source)
    exposure = "previously_unanswered_in_project"
    if (bound.get(manifest) != sha(manifest) or inventory["study_kind"] != STUDY
            or inventory["outcome_exposure"] != exposure or old["outcome_exposure"] != exposure
            or inventory["source_kind"] != SOURCE_KIND or old["source_kind"] != SOURCE_KIND
            or inventory["uniform_baseline_unconditional"] is not True or old["uniform_baseline_unconditional"] is not True
            or bound.get(source) != source_sha or inventory["source_manifest_sha256"] != source_sha
            or inventory["source_freeze_sha256"] != verify_freeze(source.parent)):
        raise ValueError("Expected the independent reciprocal panel and its frozen source ancestry")
    old_items = {item["id"]: item for item in old["items"]}
    items, paths = {}, set()
    for item in inventory["items"]:
        uid = item["id"]
        registered = old_items[uid]
        fixed = ("parent", "question", "prompt", "answers", "gold", "height_band", "glyph_height_native")
        if (uid in items or any(registered[key] != item[key] for key in fixed)
                or registered["source_box_review"]["decision"] != "accept"
                or item["height_band"] not in BANDS or not item["answers"] or set(item["arms"]) != set(ARMS)
                or without_path(item["raw"]) != without_path(registered["raw"])):
            raise ValueError(f"Source question, references or blind decision changed at {uid}")
        raw = asset_path(item["raw"], prep)
        if bound.get(raw) != item["raw"]["sha256"]:
            raise ValueError(f"Original photograph not pinned at {uid}")
        paths.add(raw)
        source_arm = item["arms"]["context_sourcecrop"]
        native = item["arms"]["native"]["actual_visual_k"]
        if not 0 <= native - source_arm["actual_visual_k"] <= 3 or source_arm["grid_thw"][1] != [1, 8, 8]:
            raise ValueError(f"Original local arm exceeds the matched visual budget at {uid}")
        for arm, spec in item["arms"].items():
            views, grids = spec["views"], spec["grid_thw"]
            if (not len(views) == spec["image_slots"] == (2 if arm in CROPS else 1)
                    or grids != [view["grid"] for view in views]
                    or sum(prod(grid) for grid in grids) != spec["packed_vision_rows"]
                    or spec["packed_vision_rows"] != 4 * spec["actual_visual_k"]
                    or any(list(dimensions(view["grid"])) != view["wh"] for view in views)):
                raise ValueError(f"Invalid image packing at {uid}/{arm}")
            if arm in CROPS:
                context = registered["arms"]["context_sourcecrop"]["views"][0]
                if grids != source_arm["grid_thw"] or without_path(views[0]) != without_path(context):
                    raise ValueError(f"Context or local receiver changed at {uid}/{arm}")
            elif not same_arm(spec, registered["arms"][arm]):
                raise ValueError(f"Whole-image baseline changed at {uid}/{arm}")
            for view in views:
                path = asset_path(view, prep)
                if bound.get(path) != view["sha256"]:
                    raise ValueError(f"View is not in the raster freeze at {uid}/{arm}")
                paths.add(path)
        items[uid] = {**item, "raw_path": str(raw)}
    groups = Counter(item["height_band"] for item in items.values())
    if len(items) != len({item["parent"] for item in items.values()}) or not all(1 <= groups[band] <= 16 for band in BANDS):
        raise ValueError("Expected distinct photos with each preregistered word-height band represented")
    gate = [min((uid for uid, item in items.items() if item["height_band"] == band),
                key=lambda uid: rank(f"{STUDY}/gate/{uid}")) for band in BANDS]
    panel = {"study_kind": STUDY, "source_freeze_sha256": digest, "manifest_sha256": sha(manifest),
             "parents": len(items), "height_bands": dict(groups), "gate_ids": gate, "arms": list(ARMS),
             "counts": {"gate": len(gate) * len(ARMS), "qa": len(items) * len(ARMS), "timing": 0}}
    return items, panel, paths


def check_local(uid, rows, live=False):
    keys = (*dual.VISUAL, *dual.TEXT, dual.PACKED[0], *(LIVE_LAYOUT if live else ()))
    source = rows["context_sourcecrop"]
    if any(source[key] is None or rows[arm][key] != source[key] for arm in CROPS for key in keys):
        raise ValueError(f"Local conditions changed context, packing, prompt or positions at {uid}")
    if live:
        for arm in CROPS:
            if arm != "context_sourcecrop":
                check_crop_pair(source, rows[arm], full=True)


def preflight(prep, output):
    if output.exists():
        raise FileExistsError(f"Preserving the existing replay at {output}")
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
        check_local(uid, rows)
        resolved[uid] = rows
    save(output, {**panel, "stage": PREFLIGHT_STAGE, "gpu_requests": 0, "resolved_questions": resolved})
    return panel


def load_inputs(prep, run):
    items, panel, _ = load_manifest(prep)
    witness = read(run / "preflight.json")
    expected = witness["resolved_questions"]
    if (any(witness[key] != value for key, value in panel.items()) or witness["stage"] != PREFLIGHT_STAGE
            or witness["gpu_requests"] != 0 or expected.keys() != items.keys()):
        raise ValueError("CPU preflight does not cover the frozen reciprocal roster")
    for uid, rows in expected.items():
        if set(rows) != set(ARMS) or any(set(row) != WITNESS_FIELDS for row in rows.values()):
            raise ValueError(f"Missing CPU witness fields at {uid}")
        check_local(uid, rows)
    return items, panel, expected


def audit_item(item, rows, expected, kind):
    uid = item["id"]
    if rows.keys() != expected.keys():
        raise ValueError(f"Incomplete reciprocal request family at {uid}")
    check_local(uid, rows, live=True)
    for arm, row in rows.items():
        identity = (row["id"], row["arm"], row["kind"], row["repeat"], row["status"], row["force_length"], row["max_new_tokens"])
        if identity != (uid, arm, kind, None, "complete", False, operational.CAP):
            raise ValueError(f"Question or decoding settings changed at {uid}/{arm}")
        check_ingress(row, item, arm)
        different = [key for key, value in expected[arm].items() if row.get(key) != value]
        if different:
            raise ValueError(f"Actual model inputs differ from CPU preflight at {uid}/{arm}: {different}")


def run(prep, output):
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    if any((output / name).exists() for name in ("requests.jsonl", "status.json", "gpu_gates.json")):
        raise FileExistsError(f"Preserving previous actual requests: {output}")
    digest = verify_freeze(output)
    items, panel, expected = load_inputs(prep, output)
    stage = read(output / "stage.json")
    reference_path = output / "snapshot/runtime_reference.json"
    freeze_fields = {"panel_sha256": sha(output / "panel.json"), "preflight_sha256": sha(output / "preflight.json"),
                     "runtime_reference_sha256": sha(reference_path), "expected_counts": panel["counts"],
                     "training": False, "source_freeze_sha256": panel["source_freeze_sha256"]}
    if any(stage[key] != value for key, value in freeze_fields.items()) or read(output / "panel.json") != panel:
        raise ValueError("The sealed stage and CPU roster differ")
    counts = panel["counts"]
    progress = {**panel, "counts": dict.fromkeys(counts, 0), "expected_counts": counts,
                "freeze_sha256": digest, "panel_sha256": freeze_fields["panel_sha256"]}
    gpu = GPU()
    monitor, replay = None, {}
    load_pair = partial(raster_pair, prep)
    generation = ("answer", "token_ids", "generated_tokens", "truncated")
    try:
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("Another GPU job appeared after admission")
        monitor = Monitor(gpu, output / "telemetry.jsonl", os.getpid())
        monitor.thread.start()
        status(output, "loading", **progress)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        deadline = started + SECONDS
        reference = read(reference_path)
        if any(engine.metadata[key] != reference[key] for key in MODEL_IDENTITY):
            raise ValueError("Checkpoint and decode runtime differ from the bound reference")
        save(output / "runtime.json", {**engine.metadata, "study_kind": STUDY, "training": False,
                                       "worker_sha256": sha(Path(__file__)),
                                       "worker_preflight_sha256": freeze_fields["preflight_sha256"],
                                       "reference_runtime_sha256": freeze_fields["runtime_reference_sha256"]})
        for kind, parents in (("gate", panel["gate_ids"]), ("qa", items)):
            for uid in parents:
                rows = {}
                for arm in arm_order(uid, kind):
                    if time.perf_counter() >= deadline:
                        raise TimeoutError("The registered request deadline expired")
                    row = operational.run_request(engine, items[uid], arm, kind, None, deadline,
                                                  uniform_baseline=True, pair_loader=load_pair)
                    append(output / "requests.jsonl", row)
                    progress["counts"][kind] += 1
                    status(output, kind, **progress, current={"id": uid, "arm": arm})
                    if row["status"] != "complete":
                        raise RuntimeError(f"Generation failed at {uid}/{arm}")
                    rows[arm] = row
                audit_item(items[uid], rows, expected[uid], kind)
                if kind == "gate":
                    replay[uid] = rows["native"]
                elif uid in replay and any(replay[uid][key] != rows["native"][key] for key in generation):
                    raise ValueError(f"Native gate and QA generation differ at {uid}")
            if kind == "gate":
                save(output / "gpu_gates.json", {"passed": True, "gate_ids": list(replay), "count": progress["counts"][kind]})
        if progress["counts"] != counts:
            raise ValueError("Frozen request ledger is incomplete")
        status(output, "complete", **progress, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        if not (output / "gpu_gates.json").exists():
            save(output / "gpu_gates.json", {"passed": False, "gate_ids": list(replay), "count": progress["counts"]["gate"]})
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
        print(preflight(prep, output), flush=True)
