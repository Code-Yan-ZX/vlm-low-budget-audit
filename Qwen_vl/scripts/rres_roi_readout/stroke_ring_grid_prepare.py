"""Freeze complementary whole-cell closures on three exposed ST-VQA crops."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from shutil import copy2

import numpy as np
from PIL import Image

from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_actual_transfer_prepare import frozen_spec
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb, rgb_sha
from scripts.rres_roi_readout.stroke_ring_grid_support import FAR, block_rows, intersects
from scripts.rres_roi_readout.stroke_ring_prepare import (ANCHORS, EXPOSURE, LOW, SOURCE_ARM, input_dependencies,
                                                        rect_mask, verify_partition)


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
SOURCE = ROOT / "cpu_stroke_ring_witnesses_20261202/manifest.json"
SUPPORT = ROOT / "cpu_stroke_ring_grid_support_20261202/report.json"
OUTPUT = ROOT / "cpu_stroke_ring_grid_witnesses_20261202"
STUDY = "stvqa_stroke_ring_grid_witnesses_20261202"
FIXED = (*ANCHORS, FAR)
CLOSURES = ("patch", "merge")


def lattice_closure(box, side):
    x0, y0, x1, y1 = box
    return [x0 // side * side, y0 // side * side,
            (x1 + side - 1) // side * side, (y1 + side - 1) // side * side]


def packed_crop(processor, raster):
    batch = processor(images=[raster], return_tensors="pt")
    if batch.image_grid_thw.tolist() != [[1, 8, 8]] or batch.pixel_values.shape[0] != 64:
        raise ValueError("The active Qwen2.5 processor changed the fixed crop patch lattice")
    return batch.pixel_values.bfloat16()


def materialize(item, source, dependencies, output, processor, torch):
    item = deepcopy(item)
    raw = frozen_spec(item["raw"], source, dependencies)
    arms = {name: {**item["arms"][name], "views": [frozen_spec(view, source, dependencies)
                                                       for view in item["arms"][name]["views"]]} for name in FIXED}
    item.update(raw=raw, arms=arms)
    base = arms[LOW]
    if any(spec["views"][0] != base["views"][0] or spec["grid_thw"] != base["grid_thw"]
           or spec["actual_visual_k"] != base["actual_visual_k"] for spec in arms.values()):
        raise ValueError(f"The inherited arms differ in context or receiving grid on {item['id']}")
    low_image, source_image = (read_rgb(arms[name]["views"][1]) for name in (LOW, SOURCE_ARM))
    low, original = np.array(low_image), np.array(source_image)
    content_xyxy = item["stroke_filter"]["content_bounds_xyxy"]
    content = rect_mask(low.shape[:2], content_xyxy)
    if low.shape != original.shape or low.shape != (112, 112, 3) or not np.array_equal(low[~content], original[~content]):
        raise ValueError(f"Frozen 112×112 geometry or common padding changed on {item['id']}")
    r4 = item["stroke_ring"]["dilation_roi_xyxy"]["4"]
    patch, merge = processor.patch_size, processor.merge_size
    expected_rows = list(block_rows(8, 8, patch, merge))
    reference = {name: packed_crop(processor, image) for name, image in ((LOW, low_image), (SOURCE_ARM, source_image))}
    reference_sum = original.astype(np.int16) + low.astype(np.int16)
    delta = np.square(original.astype(np.int32) - low.astype(np.int32)).sum(axis=2)
    directory = output / "images" / item["id"]
    directory.mkdir(parents=True)
    closures, clipped, closure_audit, arm_audit = {}, {}, {}, {}
    other_words = [row["protected_roi_xyxy"] for row in item["stroke_filter"]["projected_protected_words"]
                   if str(row["id"]) != str(item["ocr_annotation_id"])]
    for label, side in zip(CLOSURES, (patch, patch * merge), strict=True):
        closure = lattice_closure(r4, side)
        closures[label] = closure
        cx0, cy0, cx1, cy1 = content_xyxy
        x0, y0, x1, y1 = closure
        effective = [max(cx0, x0), max(cy0, y0), min(cx1, x1), min(cy1, y1)]
        clipped[label] = effective
        if any(intersection_area(effective, other) > 0 for other in other_words):
            raise ValueError(f"The {label} closure touches protected non-target text on {item['id']}")
        patch_rows = [i for i, (_, _, box) in enumerate(expected_rows) if intersects(closure, box)]
        support_rows = [i for i, (_, _, box) in enumerate(expected_rows) if intersects(r4, box)]
        if not set(patch_rows).issuperset(support_rows):
            raise ValueError(f"Incomplete {label} closure at {item['id']}")
        patch_closed = torch.zeros(64, dtype=torch.bool)
        patch_closed[patch_rows] = True
        mask = rect_mask(low.shape[:2], effective)
        variants = []
        for name, support, row_support in ((f"source_inside_{label}_closure", mask, patch_closed),
                                           (f"source_outside_{label}_closure", content & ~mask, ~patch_closed)):
            result = Image.fromarray(np.where(support[..., None], original, low))
            path = directory / f"{name}.png"
            result.save(path)
            view = {**base["views"][1], "path": str(path), "role": name,
                    "sha256": sha(path), "rgb_sha256": rgb_sha(result)}
            result = read_rgb(view)
            value = np.asarray(result)
            if not verify_partition(value, original, low, support):
                raise ValueError(f"Stored pixels do not match the intended partition at {item['id']}/{name}")
            packed = packed_crop(processor, result)
            if (not torch.equal(packed[row_support], reference[SOURCE_ARM][row_support])
                    or not torch.equal(packed[~row_support], reference[LOW][~row_support])):
                raise ValueError(f"A supposedly closed whole-cell row mixed sources at {item['id']}/{name}")
            variants.append(value.astype(np.int16))
            arms[name] = {**base, "views": [base["views"][0], view]}
            dose = int(delta[support].sum())
            arm_audit[name] = {"source_mask_pixels": int(support.sum()),
                               "source_different_pixels": int(np.count_nonzero(delta[support])),
                               "source_low_delta_sum_squared_rgb": dose,
                               "share_of_total_source_low_squared_difference": dose / int(delta.sum())}
        if not np.array_equal(variants[0] + variants[1], reference_sum):
            raise ValueError(f"Inside and outside closure are not exact signed counterparts on {item['id']}/{label}")
        closure_audit[label] = {"cell_side_px": side, "closure_patch_rows_zero_based": patch_rows,
                                "r4_intersecting_patch_rows_zero_based": support_rows,
                                "source_outside_closure_patch_rows_match_low": True,
                                "non_target_annotation_overlap": 0}
    duplicates = defaultdict(list)
    for name, spec in arms.items():
        duplicates[spec["views"][1]["rgb_sha256"]].append(name)
    item["stroke_ring_grid"] = {"closure_roi_xyxy": closures, "effective_closure_roi_xyxy": clipped,
                                "closure_audit": closure_audit, "arms": arm_audit,
                                "duplicate_rgb_arm_groups": [values for values in duplicates.values() if len(values) > 1]}
    return item


def prepare(source, support, output):
    source_freeze, dependencies = input_dependencies(source)
    support_freeze, _ = input_dependencies(support)
    source_data, support_data = read(source), read(support)
    if (source_data["outcome_exposure"] != EXPOSURE or len(source_data["items"]) != 3
            or support_data["raster_freeze_sha256"] != source_freeze
            or {item["id"] for item in source_data["items"]} != {item["id"] for item in support_data["items"]}):
        raise ValueError("The geometry audit must attest the fixed ring witnesses before grid expansion")
    import torch

    image_processor = load_cpu_processor(MODEL, UPSTREAM).image_processor
    if (image_processor.patch_size, image_processor.merge_size, image_processor.temporal_patch_size) != (14, 2, 2):
        raise ValueError("The active model does not use the expected 14×14 / 28×28 Qwen2.5 geometry")
    output.mkdir(parents=True, exist_ok=False)
    items = [materialize(item, source, dependencies, output, image_processor, torch) for item in source_data["items"]]
    manifest, report = output / "manifest.json", output / "report.json"
    script = Path(copy2(__file__, output / Path(__file__).name))
    save(manifest, {"schema": 1, "study_kind": STUDY, "source_kind": source_data["source_kind"],
                    "uniform_baseline_unconditional": source_data["uniform_baseline_unconditional"],
                    "source_manifest_path": str(source), "source_manifest_sha256": sha(source),
                    "source_freeze_sha256": source_freeze, "grid_support_report_path": str(support),
                    "grid_support_report_sha256": sha(support), "grid_support_freeze_sha256": support_freeze,
                    "outcome_exposure": EXPOSURE, "items": items})
    save(report, {"study_kind": STUDY, "outcome_exposure": EXPOSURE, "parents": len(items),
                  "requests_prepared": sum(len(item["arms"]) for item in items), "new_model_requests": 0,
                  "source_manifest_sha256": sha(source), "grid_support_report_sha256": sha(support),
                  "items": [{"id": item["id"], **item["stroke_ring_grid"]} for item in items]})
    assets = {Path(item["raw"]["path"]) for item in items}
    assets.update(Path(view["path"]) for item in items for arm in item["arms"].values() for view in arm["views"])
    pins = (script, manifest, report, source, source.parent / "freeze.json", support, support.parent / "freeze.json", *sorted(assets))
    save(output / "freeze.json", {"files": [pin(path) for path in pins]})
    print(verify_freeze(output), report, f"parents={len(items)}, arms={len(items[0]['arms'])}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--support", type=Path, default=SUPPORT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.source.resolve(strict=True), args.support.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
