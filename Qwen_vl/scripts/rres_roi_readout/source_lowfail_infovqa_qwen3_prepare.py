"""Prepare native Qwen3 four-arm InfographicVQA packets with weights left unloaded."""

from argparse import ArgumentParser
from collections import Counter
from inspect import getfile
from pathlib import Path
from shutil import copy2

import numpy as np
from PIL import Image

from scripts.rres_budget_boundary.qwen3_launch import RUNTIME, SITE, WEIGHTS
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_preflight as stock
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import (
    box_from_xywh, clip_box, integer_box, intersection_area, pin, project_box, read_rgb,
)
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure
from scripts.rres_roi_readout.stroke_ring_grid_support import block_rows, intersects
from scripts.rres_roi_readout.stroke_ring_prepare import rect_mask
from scripts.rres_roi_readout.stvqa_transfer_worker import PROMPT_SUFFIX


ROOT = stock.ROOT
STUDY = "infovqa_source_lowfail_qwen3_20261202"
WINDOW = ROOT / "cpu_source_lowfail_infovqa_budget96_window_20261202"
INTAKE = ROOT / "cpu_source_lowfail_infovqa_budget96_intake_20261202"
BLIND = ROOT / "cpu_source_lowfail_infovqa_budget96_blind_20261202"
REFERENCE = ROOT / "cpu_source_lowfail_infovqa_budget96_positions_20261202_v2"
OUTPUT = ROOT / "cpu_source_lowfail_infovqa_qwen3_20261202"
WINDOW_PIN = "d592444f1ab80191515e71fbdabf94389415d5e7b165f286fce52c21e62bcebb"
INTAKE_PIN = "9101211174c496249b20815980d6bee5c13d569d3bc24a7d37920d5aebd8c4a1"
ARMS = stock.ARMS
LOW, SOURCE, INSIDE, OUTSIDE = ARMS
BANDS = ("strict_geometry", "other_geometry")


def band(item):
    return BANDS[0] if item["strict_geometry_flag"] else BANDS[1]


def accepted_roster(window, intake, blind):
    source = read(window / "window.json")["items"]
    physical = read(intake / "private_index.json")
    adjudication = read(blind / "merged_review.json")
    decisions = {row["candidate_id"]: row for row in adjudication["decisions"]}
    originals = physical["items"]
    if (len(source) != 76 or len(originals) != 76 or len(decisions) != 76
            or decisions.keys() != {item["candidate_id"] for item in originals}
            or adjudication["vlm_requests"] or physical["vlm_requests"]):
        raise ValueError("The outcome-blind InfographicVQA roster differs from the audited physical intake")
    accepted = []
    for item, locked in zip(originals, source, strict=True):
        if any(item[key] != value for key, value in locked.items()):
            raise ValueError(f"Original question, annotations and raster binding changed at {item['id']}")
        decision = decisions[item["candidate_id"]]
        if decision["status"] == "accept":
            accepted.append({**item, "blind_referent": decision, "height_band": band(item),
                             "prompt": item["question"] + PROMPT_SUFFIX})
    return accepted, adjudication["counts"]


def native_geometry(item, renderer):
    local_wh, merge_side = stock.LOCAL_WH, stock.MERGE_SIDE
    rows, cols = item["context_grid_hw"]
    context_wh = (cols * merge_side, rows * merge_side)
    width, height = item["source_wh"]
    fit_context = renderer.fitted_size(width, height, context_wh)
    box = item["layout"]["source_box"]
    fit_local = renderer.fitted_size(box[2] - box[0], box[3] - box[1], local_wh)
    origin = tuple((side - fit) // 2 for side, fit in zip(local_wh, fit_local, strict=True))
    content = (*origin, origin[0] + fit_local[0], origin[1] + fit_local[1])
    core = integer_box(project_box(box_from_xywh(item["ocr_bbox_xywh"]), box, fit_local, origin))
    old_cover = stock.scale_box(item["layout"]["expanded_target_xyxy"])
    # Conservatively contain both the old normalized cover and one full native guard
    # after independently rounding the 128px content dimensions.
    guard = (min(core[0] - 4, old_cover[0]), min(core[1] - 4, old_cover[1]),
             max(core[2] + 4, old_cover[2]), max(core[3] + 4, old_cover[3]))
    closure = lattice_closure(guard, merge_side)
    protection = []
    for word in item["official_ocr_words"]:
        if word["id"] == item["ocr_annotation_id"]:
            continue
        candidate = integer_box(project_box(box_from_xywh(word["bbox"]), box, fit_local, origin), margin=1)
        clipped = clip_box(candidate, content)
        if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
            protection.append({"id": word["id"], "text": word["text"], "protected_roi_xyxy": clipped,
                               "target_closure_overlap_px": intersection_area(closure, clipped)})
    closed_rows = [index for index, (_, _, cell) in enumerate(block_rows(8, 8, stock.PATCH_SIDE, 2))
                   if intersects(closure, cell)]
    geometry = {"source_box": box, "target_xyxy": core, "expanded_target_xyxy": guard,
                "content_xyxy": content, "fit_local_wh": fit_local, "origin_local_xy": origin,
                "context_wh": context_wh, "fit_context_wh": fit_context, "closure_roi_xyxy": closure,
                "registered_112_closure_scaled": stock.scale_box(item["layout"]["merge_lattice_closure_xyxy"]),
                "projected_neighbors": protection, "closed_roi_patch_rows_zero_based": closed_rows,
                "actual_context_glyph_height": item["ocr_bbox_xywh"][3] * fit_context[1] / height}
    if clip_box(guard, content) != guard:
        return geometry, "guard_crosses_local_content"
    if not 0 < len(closed_rows) < 64 or clip_box(closure, content) == content:
        return geometry, "native_target_closure_encloses_entire_content"
    if any(row["target_closure_overlap_px"] for row in protection):
        return geometry, "other_official_word_crosses_native_target_closure"
    return geometry, None


def prepare_item(item, output, renderer, processor, config, model_class, torch):
    layout, exclusion = native_geometry(item, renderer)
    audit = {"id": item["id"], "parent": item["parent"], "height_band": item["height_band"],
             "historical_fingerprint_scan_known": item["historical_fingerprint_scan_known"], **layout}
    if exclusion:
        return None, {**audit, "exclusion": exclusion}
    original = read_rgb(item["raw"])
    context, context_origin = renderer.canvas(original, layout["context_wh"], layout["fit_context_wh"])
    source_box, fit = layout["source_box"], layout["fit_context_wh"]
    low_box = [value * fit[i % 2] / original.size[i % 2] + context_origin[i % 2] for i, value in enumerate(source_box)]
    low, low_origin = renderer.canvas(context, stock.LOCAL_WH, layout["fit_local_wh"], box=low_box)
    high, source_origin = renderer.canvas(original, stock.LOCAL_WH, layout["fit_local_wh"], box=source_box)
    if low_origin != source_origin or low_origin != layout["origin_local_xy"]:
        raise ValueError(f"The actual target and low crop physical placements differ at {item['id']}")
    low, high = map(np.asarray, (low, high))
    closed = rect_mask(stock.LOCAL_WH, layout["closure_roi_xyxy"])
    local = {LOW: low, SOURCE: high, INSIDE: np.where(closed[..., None], high, low),
             OUTSIDE: np.where(closed[..., None], low, high)}
    changed = np.any(low != high, axis=2)
    squared = np.square(high.astype(np.int32) - low).sum(axis=2)
    audit.update(low_context_crop_box=low_box, context_origin_xy=context_origin,
                 source_low_squared_rgb_inside=int(squared[closed].sum()),
                 source_low_squared_rgb_outside=int(squared[~closed].sum()))
    if not (changed[closed].any() and changed[~closed].any()):
        return None, {**audit, "exclusion": "nonzero_RGB_delta_missing_on_one_side"}
    if not np.array_equal(local[INSIDE].astype(np.int16) + local[OUTSIDE], low.astype(np.int16) + high):
        raise ValueError(f"The exact complementary RGB arms broke at {item['id']}")
    directory = output / "images" / item["id"]
    directory.mkdir(parents=True)
    context_view = stock.write_view(context, directory / "whole_context.png", "whole_context")
    arms, packs, receipts = {}, {}, {}
    for arm, array in local.items():
        raster = Image.fromarray(array)
        view = stock.write_view(raster, directory / f"{arm}.png", arm)
        packed, receipt = stock.stock_pack(context, raster, item["prompt"], processor, config, model_class, torch)
        k = item["native"]["actual_visual_k"] - item["context_slack"]
        if receipt["actual_visual_k"] != k or receipt["rgb_sha256"] != [context_view["rgb_sha256"], view["rgb_sha256"]]:
            raise ValueError(f"Qwen3 visual budget or raster SHA changed at {item['id']}/{arm}")
        arms[arm] = {"views": [context_view, view], "actual_visual_k": k, "grid_thw": receipt["image_grid_thw"]}
        packs[arm] = packed.pixel_values[-64:].bfloat16()
        receipts[arm] = receipt
    selector = torch.zeros(64, dtype=torch.bool)
    selector[layout["closed_roi_patch_rows_zero_based"]] = True
    if (any(any(receipts[arm][key] != receipts[LOW][key] for key in stock.PACKED_FIELDS) for arm in ARMS[1:])
            or not torch.equal(packs[INSIDE][selector], packs[SOURCE][selector])
            or not torch.equal(packs[INSIDE][~selector], packs[LOW][~selector])
            or not torch.equal(packs[OUTSIDE][selector], packs[LOW][selector])
            or not torch.equal(packs[OUTSIDE][~selector], packs[SOURCE][~selector])):
        raise ValueError(f"Qwen3 CPU packing changed actual target/exterior roles at {item['id']}")
    delta = (packs[LOW] != packs[SOURCE]).any(dim=1)
    audit.update(actual_bf16_delta_inside_rows=int(delta[selector].sum()),
                 actual_bf16_delta_outside_rows=int(delta[~selector].sum()))
    if not (audit["actual_bf16_delta_inside_rows"] and audit["actual_bf16_delta_outside_rows"]):
        return None, {**audit, "exclusion": "nonzero_BF16_delta_missing_on_one_side"}
    proof = {**audit, "matching_context_language_layout": True, "complementary_roi_bf16_patch_rows_exact": True}
    saved = {key: item[key] for key in ("id", "parent", "candidate_id", "question", "answers", "gold", "prompt",
                                       "height_band", "historical_fingerprint_scan_known", "raw", "blind_referent")}
    return {**saved, "arms": arms, "layout": proof}, {**proof, "arms": receipts}


def prepare(window, intake, blind, reference, output):
    window_pin, intake_pin, blind_pin = map(verify_freeze, (window, intake, blind))
    if (window_pin, intake_pin) != (WINDOW_PIN, INTAKE_PIN):
        raise ValueError("The frozen original infographic window or raw intake changed")
    candidates, review_counts = accepted_roster(window, intake, blind)
    reference_pin = verify_freeze(reference)
    reference_path = reference / "manifest.json"
    reference_rows = read(reference_path)["items"]
    if [row["id"] for row in candidates] != [row["id"] for row in reference_rows]:
        raise ValueError("Qwen3 and Qwen2.5 do not share the same blind intake")
    for candidate, previous in zip(candidates, reference_rows, strict=True):
        crop = previous["arms"][LOW]
        if (candidate["raw"] != previous["raw"] or candidate["layout"] != previous["layout"]
                or candidate["prompt"] != previous["prompt"] or not previous["stroke_ring_grid"]["physics_qualified"]
                or crop["actual_visual_k"] != candidate["native"]["actual_visual_k"] - candidate["context_slack"]):
            raise ValueError(f"A candidate does not share the frozen source box or K at {candidate['id']}")
    configurations, shards = stock.verify_checkpoint()
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    torch.set_num_threads(4)
    processor = stock.qwen3.load_processor()
    config = AutoConfig.from_pretrained(stock.qwen3.MODEL, local_files_only=True)
    if (processor.image_processor.patch_size, processor.image_processor.merge_size) != (16, 2):
        raise ValueError("Unexpected Qwen3 native input lattice")
    renderer = frozen_renderer()
    output.mkdir(parents=True, exist_ok=False)
    attempts, items, cpu = [], [], []
    for item in candidates:
        prepared, proof = prepare_item(item, output, renderer, processor, config, Qwen3VLModel, torch)
        attempts.append({key: value for key, value in proof.items() if key != "arms"})
        if prepared is not None:
            items.append(prepared)
            cpu.append(proof)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preprocessing initialized CUDA")
    bands = Counter(row["height_band"] for row in items)
    if set(bands) != set(BANDS):
        raise ValueError("The admitted Qwen3 roster must cover both original geometry strata")
    manifest, report = output / "manifest.json", output / "report.json"
    source_pins = {"window_freeze_sha256": window_pin, "intake_freeze_sha256": intake_pin,
                   "blind_freeze_sha256": blind_pin, "reference_cpu_freeze_sha256": reference_pin}
    lineage = {"study_kind": STUDY, "training": False, "gpu_requests": 0, "weight_tensors_loaded": False,
               "source_kind": "InfographicVQA_TRAIN", "arms": ARMS, **source_pins}
    save(manifest, {**lineage, "items": items})
    processor_files = {Path(getfile(cls)).resolve() for cls in (type(processor), type(processor.image_processor), Qwen3VLModel)}
    save(report, {**lineage, "manifest_sha256": sha(manifest), "runtime": stock.qwen3.versions(processor),
                  "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes,
                  "physical_reviews": review_counts, "blind_acceptances": len(candidates), "parents": len(items),
                  "by_height_band": bands, "cpu_packs": len(cpu) * len(ARMS), "roi_visual_k": 16,
                  "exclusion_counts": Counter(row["exclusion"] for row in attempts if "exclusion" in row),
                  "placement": "Render original RGB at native 32px context grid and 128px local canvas. "
                               "Crop low from the actual shared Qwen3 context and compose disjoint source support afterward.",
                  "attempts": attempts, "rows": cpu, "uses_qwen2_5_answers_for_selection": False})
    snapshot = Path(copy2(__file__, output / Path(__file__).name))
    files = {manifest, report, snapshot, window / "window.json", window / "freeze.json", intake / "private_index.json",
             intake / "freeze.json", blind / "merged_review.json", blind / "freeze.json", RENDERER, WEIGHTS,
             reference_path, reference / "freeze.json",
             stock.qwen3.PYTHON.resolve(), Path(stock.__file__), *configurations, *processor_files,
             *(SITE / name for name in RUNTIME), *(Path(row["raw"]["path"]) for row in candidates),
             *(path for path in output.glob("images/*/*.png"))}
    pins = {row["path"]: row for row in shards}
    pins.update({str(path): pin(path) for path in files})
    save(output / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    print(f"Qwen3 infographic CPU freeze {verify_freeze(output)} with {len(items)} confirmed parents, {dict(bands)}",
          flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--window", default=WINDOW, type=Path)
    parser.add_argument("--intake", default=INTAKE, type=Path)
    parser.add_argument("--blind", default=BLIND, type=Path)
    parser.add_argument("--reference", default=REFERENCE, type=Path)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    args = parser.parse_args()
    prepare(*(path.resolve() for path in (args.window, args.intake, args.blind, args.reference, args.output)))
