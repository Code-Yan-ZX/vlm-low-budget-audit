"""Freeze all six InfographicVQA inputs and verify native RGB/BF16 source support."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2
import sys

import numpy as np

from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_infovqa_budget96_worker as worker
from scripts.rres_roi_readout import source_lowfail_intake as stock
from scripts.rres_roi_readout.source_lowfail_positions_prepare import position_arms
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb
from scripts.rres_roi_readout.stvqa_transfer_worker import PROMPT_SUFFIX


OUTPUT = stock.ROOT


def annotation_audit(item, effective, words):
    uid = item["ocr_annotation_id"]
    if words[uid] != item["ocr_target_evidence"]:
        raise ValueError(f"Original OCR target evidence changed at {item['id']}")
    inside, outside = [], []
    for neighbor in item["layout"]["projected_neighbors"]:
        overlap = intersection_area(effective, neighbor["protected_roi_xyxy"])
        record = {**neighbor, "text": words[str(neighbor["id"])]["text"], "overlap_px": overlap}
        (inside if overlap else outside).append(record)
    duplicates = [{"id": key, "text": row["text"], "native_bbox_xywh": row["bbox"]}
                  for key, row in words.items() if key != uid and row["normalized"] == item["answer_normalized"]]
    return {"overlapping_protected_words": inside, "other_protected_words_outside_closure_in_crop": outside,
            "duplicate_target_annotations_outside_closure_in_photo": duplicates}


def render_anchors(row, decision, destination, renderer, fetch_image):
    item = {**row, "height_band": worker.BANDS[0] if row["strict_geometry_flag"] else worker.BANDS[1],
            "prompt": row["question"] + PROMPT_SUFFIX, "blind_referent": {**decision, "decision": "accept"}}
    original = read_rgb(item["raw"])
    native, layout = item["geometry"], item["layout"]
    allocation = renderer.context_grid(native["A_grid"])
    rows, cols = item["context_grid_hw"]
    if (allocation is None or allocation[:2] != (item["context_slack"], item["context_aspect_distortion"])
            or allocation[3:] != (rows, cols) or list(original.size) != item["source_wh"]):
        raise ValueError(f"Frozen allocation or source image changed for {item['id']}")
    context_wh = (cols * 28, rows * 28)
    fit = renderer.fitted_size(*original.size, context_wh)
    context, origin = renderer.canvas(original, context_wh, fit)
    source_box = layout["source_box"]
    low_box = [coordinate * fit[index % 2] / original.size[index % 2] + origin[index % 2]
               for index, coordinate in enumerate(source_box)]
    crop_origin = tuple(layout["origin_xy"])
    lower = stock.GEOMETRY.paste_crop(context, layout["fit_wh"], crop_origin, low_box)
    source = stock.GEOMETRY.paste_crop(original, layout["fit_wh"], crop_origin, source_box)
    destination.mkdir(parents=True)
    save_png = stock.prior.save_png
    context_view = save_png(destination / "whole_context.png", context, [1, rows * 2, cols * 2], "whole_context")
    arms = stock.whole_arms(item, Path(item["raw"]["path"]), destination, renderer, fetch_image)
    for arm, image, role in ((worker.LOW, lower, "roi_from_context"), (worker.SOURCE, source, "roi_from_original")):
        view = save_png(destination / f"{arm}.png", image, [1, 8, 8], role)
        arms[arm] = renderer.arm([context_view, view])
    changed = np.any(np.asarray(lower) != np.asarray(source), axis=2)
    core = int(stock.GEOMETRY.raster_values(changed, layout["target_xyxy"]).sum())
    expanded = int(stock.GEOMETRY.raster_values(changed, layout["expanded_target_xyxy"]).sum())
    return {**item, "native_visual_k": arms[worker.NATIVE]["actual_visual_k"], "matched_visual_k": rows * cols + 16,
            "context_fit_wh": fit, "context_origin_xy": origin, "low_context_crop_box": low_box, "arms": arms,
            "changed_pixels": {"core": core, "annulus": expanded - core, "far": int(changed.sum()) - expanded}}


def prepare(output):
    window, intake, blind = (output.parent / name for name in (worker.WINDOW, worker.INTAKE, worker.BLIND))
    window_pin, intake_pin, blind_pin = (verify_freeze(folder) for folder in (window, intake, blind))
    intake_file, blind_file = intake / "private_index.json", blind / "merged_review.json"
    if window_pin != worker.WINDOW_PIN:
        raise ValueError("The original locked cross-domain window differs")
    physical, reviews = read(intake_file)["items"], read(blind_file)
    decisions = {row["candidate_id"]: row for row in reviews["decisions"]}
    if ({row["candidate_id"] for row in physical} != decisions.keys()
            or len(decisions) != len(physical) or reviews["vlm_requests"] != 0):
        raise ValueError("Blind decisions must cover the full physical intake")
    output.mkdir(parents=True, exist_ok=False)
    renderer = stock.TOOLS.frozen_renderer()
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import fetch_image
    import torch

    torch.set_num_threads(4)
    processor = load_cpu_processor(MODEL, UPSTREAM).image_processor
    if (processor.patch_size, processor.merge_size, processor.temporal_patch_size) != (14, 2, 2):
        raise ValueError("Stock processor uses a different merger grid")
    anchors = output / "anchors.json"
    items, dependencies = [], {}
    for row in physical:
        decision = decisions[row["candidate_id"]]
        if decision["status"] != "accept":
            continue
        item = render_anchors(row, decision, output / "rasters" / row["id"], renderer, fetch_image)
        reference_files = [item["raw"], *(view for arm in item["arms"].values() for view in arm["views"])]
        for view in reference_files:
            path = Path(view["path"])
            if sha(path) != view["sha256"]:
                raise ValueError(f"Unbound rendered asset {path}")
            dependencies[path] = view["sha256"]
        words = {row["id"]: row for row in item["official_ocr_words"]}
        placed = position_arms(item, words, anchors, dependencies, output, processor, torch,
                               audit_annotations=annotation_audit)
        placed["arms"] = {**item["arms"], **placed["arms"]}
        items.append(placed)
        print(f"Cross-domain CPU input {len(items)} {item['id']}", flush=True)
    if not items:
        raise ValueError("No blind acceptance has physically renderable inputs")

    lineage = {"study_kind": worker.STUDY, "source_kind": "InfographicVQA_TRAIN",
               "window_freeze_sha256": window_pin, "intake_freeze_sha256": intake_pin, "blind_freeze_sha256": blind_pin,
               "vlm_requests": 0, "training": False}
    manifest, report = output / "manifest.json", output / "report.json"
    save(manifest, {**lineage, "arms": worker.ARMS, "items": items})
    audited = [{"id": row["id"], "parent": row["parent"], "height_band": row["height_band"],
                "historical_fingerprint_scan_known": row["historical_fingerprint_scan_known"],
                **row["stroke_ring_grid"]} for row in items]
    save(report, {**lineage, "physical_reviews": reviews["counts"], "accepted": len(items),
                  "physics_qualified": sum(row["physics_qualified"] for row in audited),
                  "qualification_exception_counts": Counter(key for row in audited for key in row["qualification_exceptions"]),
                  "items": audited})
    sources = {manifest, report, window / "freeze.json", window / "window.json", intake / "freeze.json",
               intake_file, blind / "freeze.json", blind_file, stock.TOOLS.RENDERER}
    sources.update(Path(copy2(path, output / path.name)) for path in (
        Path(__file__), Path(stock.__file__), Path(sys.modules[position_arms.__module__].__file__)))
    sources.update(Path(view["path"]) for item in items for spec in item["arms"].values() for view in spec["views"])
    sources.update(Path(item["raw"]["path"]) for item in items)
    save(output / "freeze.json", {"files": [pin(path) for path in sorted(sources)]})
    _, panel = worker.load_manifest(output)
    print("Infographic inputs frozen", panel, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT / worker.PREP)
    args = parser.parse_args()
    prepare(args.out.resolve())
