"""Evaluate a frozen same-carrier ST-VQA target/decoy and source-pixel factorial."""

from argparse import ArgumentParser
from collections import Counter
import json
from math import ceil, isclose, isfinite, prod
import os
from pathlib import Path
import re
import time
import traceback
from types import SimpleNamespace

from scripts.rres_crop_probe.inputs import PairPrompt, dimensions
from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status
from scripts.rres_roi_readout import operational_worker as operational
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.stvqa_transfer_worker import ITEM_ID, PROMPT_SUFFIX, has_reference_aliases


STUDY = "stvqa_field_binding_20261202"
SOURCE_KIND = "independent_STVQA_COCO_Text_TRAIN_same_carrier"
ARMS = ("native", "question_uniform118", "target_low", "target_source", "decoy_low", "decoy_source")
CROP_ARMS = ARMS[2:]
TIMED_ARMS = ARMS[:4]
SECONDS = 1800
BANDS = {"h06_09": (6, 9), "h09_12": (9, 12), "h12_24": (12, 24), "h24_64": (24, 64)}
QUOTAS = tuple(dict(zip(BANDS, counts, strict=True)) for counts in ((10, 10, 14, 14), (9, 9, 12, 10)))
LAYOUT_FIELDS = ("input_ids_sha256", "attention_mask_sha256", "prefill_position_ids_sha256", "rope_deltas_sha256")
CAPTURE_FIELDS = ("rendered_prompt_sha256", *LAYOUT_FIELDS, "context_patch_sha256", "crop_patch_sha256")


def request_counts(parents):
    return {"gate": len(ARMS) * 2, "qa": len(ARMS) * parents, "timing": len(TIMED_ARMS) * 12 * operational.REPEATS}


def ranked(rows, purpose):
    return sorted((row["id"] for row in rows), key=lambda uid: operational.digest(f"{STUDY}/{purpose}/{uid}".encode()))


def panel_for(manifest, data):
    rows = data["items"]
    band_counts = Counter(row["height_band"] for row in rows)
    if band_counts not in QUOTAS:
        raise ValueError(f"Expected exactly one registered 48- or 40-parent quota, got {dict(band_counts)}")
    small = [row for row in rows if row["glyph_height_native"] < 12]
    guard = [row for row in rows if row["height_band"] == "h24_64"]
    timing = [uid for band in BANDS for uid in ranked([row for row in rows if row["height_band"] == band], "timing")[:3]]
    return {"manifest_sha256": sha(manifest), "study_kind": STUDY, "independent": True,
            "counts": request_counts(len(rows)), "target_by_band": dict(band_counts),
            "gate_ids": [ranked(small, "gate")[0], ranked(guard, "gate")[0]], "timing_ids": timing,
            "timing_repeats": operational.REPEATS, "whole_plus18_policy": "unconditional",
            "native_budget_counts": dict(Counter(str(row["arms"]["native"]["actual_visual_k"]) for row in rows))}


def build_panel(manifest, output):
    if output.exists():
        raise FileExistsError(f"Preserving the original request panel: {output}")
    save(output, panel_for(manifest, read(manifest)))
    return output


def same(first, second):
    return all(isclose(a, b, rel_tol=0., abs_tol=1e-8) for a, b in zip(first, second, strict=True))


def span(box):
    return box[2] - box[0], box[3] - box[1]


def area_overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def box_xyxy(bbox_xywh):
    x, y, w, h = bbox_xywh
    return x, y, x + w, y + h


def validate_field_geometry(item, context_wh):
    pair, raw_wh = item["field_pair"], item["raw"]["wh"]
    target, decoy = pair["target_crop_source_xyxy"], pair["decoy_crop_source_xyxy"]
    target_low, decoy_low = pair["target_crop_context_xyxy"], pair["decoy_crop_context_xyxy"]
    target_annot, decoy_annot = (box_xyxy(pair[f"{arm}_annotation_bbox_xywh"]) for arm in ("target", "decoy"))
    fit, xy = pair["context_fit_wh"], pair["context_origin_xy"]
    crop_fit, crop_xy = pair["common_roi_fit_wh"], pair["common_roi_origin_xy"]
    fields = (target, decoy, target_low, decoy_low, target_annot, decoy_annot)
    if not all(len(box) == 4 and all(isfinite(x) for x in box) and min(span(box)) > 0 for box in fields):
        raise ValueError(f"Nonfinite or empty field receiving geometry at {item['id']}")
    for high, low in ((target, target_low), (decoy, decoy_low)):
        projected = [value * fit[i % 2] / raw_wh[i % 2] + xy[i % 2] for i, value in enumerate(high)]
        if (not same(projected, low) or not 0 <= high[0] < high[2] <= raw_wh[0] + 1e-8
                or not 0 <= high[1] < high[3] <= raw_wh[1] + 1e-8):
            raise ValueError(f"Field sampling is outside the frozen continuous projection at {item['id']}")
    if (not same(span(target), span(decoy)) or not same(span(target_low), span(decoy_low))
            or not same(span(target), pair["common_source_crop_wh"])
            or not same(span(target_low), pair["common_context_crop_wh"])
            or area_overlap(target, decoy_annot) != 0.
            or area_overlap(decoy, target_annot) != 0.
            or not isclose(area_overlap(target, target_annot), prod(span(target_annot)), rel_tol=0., abs_tol=1e-8)
            or not isclose(area_overlap(decoy, decoy_annot), prod(span(decoy_annot)), rel_tol=0., abs_tol=1e-8)
            or any(not 0 < part <= whole or start != (whole - part) // 2
                   for part, whole, start in zip(fit, context_wh, xy, strict=True))
            or any(not 0 < part <= 112 or start != (112 - part) // 2
                   for part, start in zip(crop_fit, crop_xy, strict=True))
            or not same(pair["target_annotation_bbox_xywh"], item["ocr_bbox_xywh"])):
        raise ValueError(f"Target/decoy source boxes or continuous context crop sizes differ at {item['id']}")


def validate_roster(data, panel, items):
    rows = list(items.values())
    quotas = Counter(item["height_band"] for item in rows)
    if (quotas not in QUOTAS or len(rows) != len(data["items"])
            or len(rows) != len({row["parent"] for row in rows})
            or data["target_by_band"] != quotas or panel["target_by_band"] != quotas
            or data["qa_model_outcomes_accessed"] is not False or data["gpu_requests"] != 0
            or panel["study_kind"] != STUDY or panel["independent"] is not True
            or panel["counts"] != request_counts(len(rows)) or panel["whole_plus18_policy"] != "unconditional"
            or panel["timing_repeats"] != operational.REPEATS):
        raise ValueError("Fresh source exposure, registered quotas, or planned requests differ")
    layouts = Counter(row.get("field_pair_layout", "same_line") for row in rows)
    adjacent = [row for row in rows if row.get("field_pair_layout") == "adjacent_line"]
    if (set(layouts) - {"same_line", "adjacent_line"}
            or (adjacent and (data.get("layout_counts") != layouts
                              or len(adjacent) != quotas["h24_64"] - 5
                              or any(row["height_band"] != "h24_64" for row in adjacent)))):
        raise ValueError("The adjacent-row supplement must fill only the preregistered large-glyph deficit")
    for item in rows:
        uid, question, pair = item["id"], item["question"], item["field_pair"]
        match = ITEM_ID.fullmatch(uid)
        if (match is None or item["parent"] != "COCO:train2014:" + str(int(match[1]))
                or item["source_image_id"] != f"COCO_train2014_{match[1]}.jpg"
                or item["prompt"] != question + PROMPT_SUFFIX or not question.strip()
                or not has_reference_aliases(item) or item["answers"] != item["original_answer_aliases"]
                or normalized_vote(item["gold"]) not in map(normalized_vote, item["answers"])
                or item["review"]["decision"] != "accept" or item["review"]["blind_id"] != item["blind_id"]
                or item["review"]["answer_tag"] != item["blind_target_tag"]
                or {item["blind_target_tag"], item["blind_decoy_tag"]} != {"A", "B"}
                or item["uniform_baseline_unconditional"] is not True or item["topic_upsampled"] is not True):
            raise ValueError(f"Source question, original references, or blinded same-carrier verdict changed at {uid}")
        decoy = normalized_vote(pair["decoy_label"])
        if (not decoy or decoy != pair["decoy_normalized"] or decoy in map(normalized_vote, item["answers"])
                or re.search(r"(?<!\w)" + re.escape(decoy) + r"(?!\w)", normalized_vote(question))
                or pair["target_annotation_id"] != item["ocr_annotation_id"]
                or pair["target_annotation_id"] == pair["decoy_annotation_id"]
                or pair["decoy_occurrences_in_annotated_image"] != 1
                or pair["decoy_occurrences_in_annotated_target_crop"] != 0
                or pair["gold_occurrences_in_annotated_decoy_crop"] != 0):
            raise ValueError(f"Ambiguous or contaminated retrieval label at {uid}")

        arms = item["arms"]
        if set(arms) != set(ARMS):
            raise ValueError(f"Unexpected request conditions at {uid}")
        native, uniform, target = (arms[name] for name in ARMS[:3])
        context = target["views"][0]
        native_pixels = native["views"][0]["requested_pixels"]
        native_k, target_k = native["actual_visual_k"], target["actual_visual_k"]
        glyph = item["ocr_bbox_xywh"][3] * native["views"][0]["wh"][1] / item["raw"]["wh"][1]
        lo, hi = BANDS[item["height_band"]]
        if (not lo <= glyph < hi or not isclose(glyph, item["glyph_height_native"], abs_tol=1e-8)
                or not 220 <= native_k <= 300 or not 0 <= native_k - target_k <= 3
                or native_pixels % 784
                or uniform["views"][0]["requested_pixels"] != 784 * ceil(1.18 * (native_pixels // 784))
                or uniform["actual_visual_k"] <= native_k or target["grid_thw"][1:] != [[1, 8, 8]]
                or not all(arms[name]["views"][0] == context and arms[name]["grid_thw"] == target["grid_thw"]
                           and arms[name]["actual_visual_k"] == target_k for name in CROP_ARMS)
                or len({arms[name]["views"][1]["rgb_sha256"] for name in CROP_ARMS}) != len(CROP_ARMS)):
            raise ValueError(f"Native/whole+18, local 16-token layout, or context matching changed at {uid}")
        validate_field_geometry(item, context["wh"])


def load_roster(manifest, panel):
    data, plan = read(manifest), read(panel)
    items = {item["id"]: item for item in data["items"]}
    validate_roster(data, plan, items)
    if plan != panel_for(manifest, data):
        raise ValueError("Frozen 2-parent gate or 12-parent timing rank/treatment plan changed")
    for uid, item in items.items():
        raw_path = operational.inside(manifest.parent, item["raw"]["path"])
        if sha(raw_path) != item["raw"]["sha256"]:
            raise ValueError(f"Original JPEG changed at {uid}")
        item["raw_path"] = str(raw_path)
        for arm, spec in item["arms"].items():
            views = spec["views"]
            slots = 2 if arm in CROP_ARMS else 1
            grids = [view["grid"] for view in views]
            if (spec["image_slots"] != slots or len(views) != slots or grids != spec["grid_thw"]
                    or spec["actual_visual_k"] <= 0
                    or sum(prod(grid) for grid in grids) != spec["packed_vision_rows"]
                    or spec["packed_vision_rows"] != spec["actual_visual_k"] * 4
                    or any(list(dimensions(view["grid"])) != view["wh"]
                           or sha(operational.inside(manifest.parent, view["path"])) != view["sha256"] for view in views)):
                raise ValueError(f"Checked frozen visual lattice or raster bytes differ at {uid}/{arm}")
    return items, plan["gate_ids"], plan["timing_ids"]


def make_pair(item, arm):
    family, sampling = arm.split("_", 1)
    pair = item["field_pair"]
    geometry = {"context_fit_wh": pair["context_fit_wh"], "context_origin_xy": pair["context_origin_xy"],
                "crop_fit_wh": pair["common_roi_fit_wh"], "crop_origin_xy": pair["common_roi_origin_xy"],
                "context_box": pair[f"{family}_crop_context_xyxy"], "source_box": pair[f"{family}_crop_source_xyxy"]}
    legacy = "context_lowcrop" if sampling == "low" else "context_sourcecrop"
    return operational.make_pair({**item, "crop_status": geometry, "arms": {legacy: item["arms"][arm]}}, legacy)


def cpu_arm(item, arm, processor, runtime_config, model_class, torch, fetch_image):
    spec = item["arms"][arm]
    pixel = spec["views"][0]["requested_pixels"]
    image = {"type": "image", "image": "file://" + item["raw_path"], "min_pixels": pixel, "max_pixels": pixel}
    messages = [{"role": "user", "content": [image, {"type": "text", "text": item["prompt"]}]}]
    crop = arm in CROP_ARMS
    prompt_processor = PairPrompt(processor, capture=False) if crop else processor
    rendered = prompt_processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
    images = make_pair(item, arm) if crop else [fetch_image(image)]
    if item["prompt"] not in rendered[0] or not all(
            raster.mode == "RGB" and list(raster.size) == view["wh"] and operational.digest(raster.tobytes()) == view["rgb_sha256"]
            for raster, view in zip(images, spec["views"], strict=True)):
        raise ValueError(f"Actual CPU text or physical pixels differ at {item['id']}/{arm}")
    batch = processor(text=rendered, images=images, videos=None, padding=True, return_tensors="pt")
    positions, delta = model_class.get_rope_index(SimpleNamespace(config=runtime_config), input_ids=batch.input_ids,
                image_grid_thw=batch.image_grid_thw, attention_mask=batch.attention_mask)
    grids, packed = batch.image_grid_thw.tolist(), batch.pixel_values.bfloat16()
    retained = int((batch.input_ids == runtime_config.image_token_id).sum())
    if grids != spec["grid_thw"] or len(packed) != spec["packed_vision_rows"] or retained != spec["actual_visual_k"]:
        raise ValueError(f"Stock processor visual lattice differs at {item['id']}/{arm}")
    boundary = prod(grids[0])
    return {**spec, "rendered_prompt_sha256": operational.digest(json.dumps(rendered, ensure_ascii=False).encode("utf-8")),
            **dict(zip(LAYOUT_FIELDS, (operational.tensor_digest(signal, torch)
                      for signal in (batch.input_ids, batch.attention_mask, positions, delta)), strict=True)),
            "context_patch_sha256": operational.tensor_digest(packed[:boundary], torch),
            "crop_patch_sha256": operational.tensor_digest(packed[boundary:], torch) if crop else None}


def preflight(items, gates, timing, manifest, panel, run):
    processor = load_cpu_processor(MODEL, UPSTREAM)
    import torch
    from qwen_vl_utils.vision_process import fetch_image
    from transformers import AutoConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

    config = AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
    resolved = {}
    for uid, item in items.items():
        arms = {arm: cpu_arm(item, arm, processor, config, Qwen2_5_VLModel, torch, fetch_image) for arm in ARMS}
        if (not all(len({arms[arm][key] for arm in CROP_ARMS}) == 1 for key in CAPTURE_FIELDS[:-1])
                or len({arms[arm]["crop_patch_sha256"] for arm in CROP_ARMS}) != 4):
            raise ValueError(f"Shared prompt/positions/context or distinct actual crop embeddings differ at {uid}")
        resolved[uid] = arms
    save(run / "worker_preflight.json", {"passed": True, "study_kind": STUDY, "source_kind": SOURCE_KIND,
          "manifest_sha256": sha(manifest), "panel_sha256": sha(panel), "parents": len(items),
          "gate_ids": gates, "timing_ids": timing, "expected_counts": request_counts(len(items)),
          "gpu_requests": 0, "rgb_replays": len(items) * len(ARMS), "packed_replays": len(items) * len(ARMS),
          "independent": True, "uniform118_scope": "all_parents", "resolved_arms": resolved})


def validate_cpu_preflight(run, manifest, panel, items, gates, timing):
    receipt = read(run / "worker_preflight.json")
    counts = request_counts(len(items))
    if (receipt["passed"] is not True or receipt["study_kind"] != STUDY or receipt["source_kind"] != SOURCE_KIND
            or receipt["manifest_sha256"] != sha(manifest) or receipt["panel_sha256"] != sha(panel)
            or receipt["gate_ids"] != gates or receipt["timing_ids"] != timing or receipt["expected_counts"] != counts
            or receipt["parents"] != len(items) or receipt["gpu_requests"] != 0
            or receipt["rgb_replays"] != counts["qa"] or receipt["packed_replays"] != counts["qa"]
            or receipt["resolved_arms"].keys() != items.keys() or receipt["independent"] is not True
            or receipt["uniform118_scope"] != "all_parents"):
        raise ValueError("Missing exact SHA-bound CPU identity of the entire registered roster")
    return receipt["resolved_arms"]


def verify_crop_matches(rows, expected, capture=True):
    crops = [rows[arm] for arm in CROP_ARMS if arm in rows]
    reference = rows["target_source"]
    comparisons = {key: reference[key] is not None and all(row[key] == reference[key] for row in crops)
                   for key in (operational.GATE_KEYS if capture else operational.PAIR_KEYS)}
    comparisons["all_rows_match_geometry"] = all(
        row["image_grid_thw"] == expected[arm]["grid_thw"]
        and row["visual_k"] == expected[arm]["actual_visual_k"]
        and row["image_slots"] == expected[arm]["image_slots"]
        and row["packed_vision_rows"] == expected[arm]["packed_vision_rows"]
        for arm, row in rows.items())
    comparisons["all_live_requests_valid"] = all(row["status"] == "complete" and row["vision_calls"] == 1
        and all(value is True for value in row["runtime_integrity"].values()) and not row.get("resource_competed", False)
        for row in rows.values())
    if capture:
        comparisons["all_rgb_and_processor_hashes_replayed"] = all(
            row["view_rgb_sha256"] == [view["rgb_sha256"] for view in expected[arm]["views"]]
            and all(row[key] == expected[arm][key] for key in CAPTURE_FIELDS)
            for arm, row in rows.items())
        comparisons["all_four_local_hashes_distinct"] = all(
            len({row[key] for row in crops}) == len(CROP_ARMS) for key in ("crop_rgb_sha256", "crop_patch_sha256"))
    return comparisons


def run_requests(engine, monitor, items, gates, timing, resolved, run, deadline, progress):
    def group(kind, uid, arms, repeat=None):
        order = sorted(arms, key=lambda arm: operational.digest(f"{STUDY}/{kind}/{uid}/{repeat}/{arm}".encode()))
        rows = {}
        for arm in order:
            if time.perf_counter() >= deadline:
                raise TimeoutError("Registered post-load deadline expired")
            before = monitor.sample() if kind == "timing" else None
            if before is not None and monitor.gpu.external(before):
                raise RuntimeError("External GPU work appeared before a fixed-length timed request")
            row = operational.run_request(engine, items[uid], arm, kind, repeat, deadline,
                                          uniform_baseline=True, pair_loader=make_pair)
            if before is not None:
                after = monitor.sample()
                resource = monitor.competition(before["unix"], after["unix"])
                row.update(resource=resource, resource_competed=resource["resource_competed"])
            rows[arm] = row
            append(run / "requests.jsonl", row)
            progress["counts"][kind] += 1
            status(run, kind, **progress, current={"id": uid, "arm": arm, "repeat": repeat})
            if row["status"] != "complete" or not all(row["runtime_integrity"].values()) or row.get("resource_competed"):
                raise RuntimeError(f"Actual generation, visual intake or resource checks failed at {uid}/{arm}/{kind}")
        return verify_crop_matches(rows, resolved[uid], capture=kind != "timing")

    comparisons = {uid: group("gate", uid, ARMS) for uid in gates}
    passed = all(all(checks.values()) for checks in comparisons.values())
    save(run / "gpu_gates.json", {"passed": passed, "comparisons": comparisons, "expected_count": progress["expected_counts"]["gate"]})
    if not passed:
        raise RuntimeError("Actual six-arm ingress or four-way matched crop identity drifted")
    for repeat in range(operational.REPEATS):
        for uid in timing:
            if not all(group("timing", uid, TIMED_ARMS, repeat).values()):
                raise RuntimeError(f"Fixed-length timed request ingress differs at {uid}/{repeat}")
    for uid in items:
        if not all(group("qa", uid, ARMS).values()):
            raise RuntimeError(f"Actual four-way crop matching changed at {uid}")
    if progress["counts"] != progress["expected_counts"]:
        raise RuntimeError("The final ledger does not cover the frozen six-arm request roster")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seconds", type=float, default=SECONDS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--make-panel", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    manifest, panel = args.manifest.resolve(strict=True), args.panel.resolve()
    if args.make_panel:
        build_panel(manifest, panel)
        return
    if args.run_dir is None or not 0 < args.seconds <= SECONDS:
        parser.error("require --run-dir and a positive --seconds of at most 1800")
    run = args.run_dir.resolve()
    items, gates, timing = load_roster(manifest, panel)
    if args.preflight:
        if (run / "worker_preflight.json").exists():
            raise FileExistsError("Preserving the original CPU preflight")
        preflight(items, gates, timing, manifest, panel, run)
        return
    if any((run / name).exists() for name in ("status.json", "requests.jsonl", "gpu_gates.json")):
        raise FileExistsError("Preserving the original bound request ledger")
    resolved = validate_cpu_preflight(run, manifest, panel, items, gates, timing)

    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    counts = request_counts(len(items))
    progress = {"manifest_sha256": sha(manifest), "panel_sha256": sha(panel), "parents": len(items), "arms": ARMS,
                "study_kind": STUDY, "source_kind": SOURCE_KIND, "gate_ids": gates, "timing_ids": timing,
                "independent": True, "uniform118_scope": "all_parents", "expected_counts": counts,
                "counts": dict.fromkeys(counts, 0)}
    monitor = None
    try:
        gpu = GPU()
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("External GPU work appeared before load")
        status(run, "loading", **progress)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        save(run / "runtime.json", {**engine.metadata, "worker_sha256": sha(Path(__file__)),
                                    "worker_preflight_sha256": sha(run / "worker_preflight.json"),
                                    "study_kind": STUDY, "source_kind": SOURCE_KIND, "training": False,
                                    "independent": True, "uniform118_scope": "all_parents", "oracle_crop_box_given": True})
        monitor = Monitor(gpu, run / "telemetry.jsonl", os.getpid())
        monitor.thread.start()
        run_requests(engine, monitor, items, gates, timing, resolved, run, started + args.seconds, progress)
        status(run, "complete", **progress, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        status(run, "failed", **progress, error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    main()
