"""Audit the source-outside-r4 footprint on the frozen Qwen2.5 crop lattice."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2

import numpy as np
from PIL import Image

from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout.operational_worker import tensor_digest
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
RASTERS = ROOT / "cpu_stroke_ring_witnesses_20261202"
RUN = ROOT / "stroke_ring_witnesses_20261202"
OUTPUT = ROOT / "cpu_stroke_ring_grid_support_20261202"
LOW, SOURCE, FAR = "context_lowcrop", "context_sourcecrop", "source_outside_r4"


def block_rows(height, width, patch, merge):
    """Use the processor's merge-group-major ordering, then intra-group row and column."""
    for gy in range(height // merge):
        for gx in range(width // merge):
            for dy in range(merge):
                for dx in range(merge):
                    row, col = gy * merge + dy, gx * merge + dx
                    yield (gy, gx), (row, col), (col * patch, row * patch, (col + 1) * patch, (row + 1) * patch)


def intersects(left, right):
    return (max(left[0], right[0]) < min(left[2], right[2])
            and max(left[1], right[1]) < min(left[3], right[3]))


def inside(shape, xyxy):
    x0, y0, x1, y1 = xyxy
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def footprint(rows, key, far_delta):
    denominator = sum(row["far_rgb_squared_difference"] for row in rows)
    shared = [row for row in rows if row[key]]
    energy = sum(row["far_rgb_squared_difference"] for row in shared)
    pixels = sum(row["far_source_differing_pixels"] for row in shared)
    return {"shared_patch_rows": len(shared), "shared_source_differing_pixels": pixels,
            "disjoint_source_differing_pixels": far_delta - pixels, "shared_rgb_squared_difference": energy,
            "disjoint_rgb_squared_difference": denominator - energy,
            "shared_fraction_of_far_rgb_squared_difference": energy / denominator if denominator else None}


def audit_item(item, expected, processor, torch):
    crop_processor = processor.image_processor
    patch, merge = crop_processor.patch_size, crop_processor.merge_size
    if (patch, merge, crop_processor.temporal_patch_size) != (14, 2, 2):
        raise ValueError("The actual Qwen2.5 processor does not use the expected spatial patch and merge")
    packed, rgb = {}, {}
    for arm in (LOW, SOURCE, FAR):
        spec = item["arms"][arm]["views"][1]
        path = Path(spec["path"])
        if sha(path) != spec["sha256"]:
            raise ValueError(f"Changed frozen crop {path}")
        with Image.open(path) as raster:
            if raster.mode != "RGB" or list(raster.size) != [112, 112] or rgb_sha(raster) != spec["rgb_sha256"]:
                raise ValueError(f"Changed crop mode, geometry, or RGB {path}")
            rgb[arm] = np.array(raster)
            batch = crop_processor(images=[raster], return_tensors="pt")
        tensor = batch.pixel_values.bfloat16()
        if (batch.image_grid_thw.tolist() != [[1, 8, 8]]
                or expected[arm]["image_grid_thw"][1] != [1, 8, 8]
                or tensor_digest(tensor, torch) != expected[arm]["crop_patch_sha256"]):
            raise ValueError(f"The CPU ingress differs from the actual frozen preflight at {item['id']}/{arm}")
        packed[arm] = tensor
    low, source, far = (rgb[arm].astype(np.int16) for arm in (LOW, SOURCE, FAR))
    target = item["stroke_ring"]["dilation_roi_xyxy"]["0"]
    expanded = item["stroke_ring"]["dilation_roi_xyxy"]["4"]
    expanded_mask = inside(low.shape[:2], expanded)
    if not np.array_equal(far - low, np.where(expanded_mask[..., None], 0, source - low)):
        raise ValueError(f"The signed outside-r4 raster differs from the declared source exchange at {item['id']}")
    actual_delta = np.square(far.astype(np.int32) - low).sum(axis=2)
    full_delta = np.square(source.astype(np.int32) - low).sum(axis=2)
    rows, groups = [], set()
    bounds = list(block_rows(8, 8, patch, merge))
    target_groups = {group for group, _, box in bounds if intersects(box, target)}
    expanded_groups = {group for group, _, box in bounds if intersects(box, expanded)}
    for index, (group, xy, box) in enumerate(bounds):
        groups.add(group)
        x0, y0, x1, y1 = box
        diff, whole_diff = actual_delta[y0:y1, x0:x1], full_delta[y0:y1, x0:x1]
        matches_low = torch.equal(packed[FAR][index], packed[LOW][index])
        matches_source = torch.equal(packed[FAR][index], packed[SOURCE][index])
        expected_low = not np.any(diff)
        expected_source = np.array_equal(diff, whole_diff)
        if (matches_low, matches_source) != (expected_low, expected_source):
            raise ValueError(f"Packed row {index} does not reflect its measured image support at {item['id']}")
        label = "both" if matches_low and matches_source else "low" if matches_low else "source" if matches_source else "mixed"
        rows.append({"packed_crop_row_zero_based": index, "patch_rc_zero_based": xy, "merger_rc_zero_based": group,
                     "patch_xyxy": box, "intersects_target_patch_closure": intersects(box, target),
                     "intersects_expanded_patch_closure": intersects(box, expanded),
                     "in_target_merger_closure": group in target_groups,
                     "in_expanded_merger_closure": group in expanded_groups,
                     "ingress_equal_to": label, "far_source_differing_pixels": int(np.count_nonzero(diff)),
                     "far_rgb_squared_difference": int(diff.sum())})
    far_pixels = int(np.count_nonzero(actual_delta))
    footprint_keys = ("intersects_target_patch_closure", "intersects_expanded_patch_closure",
                      "in_target_merger_closure", "in_expanded_merger_closure")
    return {"id": item["id"], "target_roi_xyxy": target, "expanded_r4_roi_xyxy": expanded,
            "target_merger_slots": len(target_groups), "expanded_merger_slots": len(expanded_groups),
            "far_source_differing_pixels": far_pixels, "far_total_rgb_squared_difference": int(actual_delta.sum()),
            "crop_patch_rows": len(rows), "crop_merger_slots": len(groups),
            "packed_row_counts": dict(Counter(row["ingress_equal_to"] for row in rows)),
            "footprints": {key: footprint(rows, key, far_pixels) for key in footprint_keys}, "rows": rows}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rasters", type=Path, default=RASTERS)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    rasters, run, output = (path.resolve() for path in (options.rasters, options.run, options.output))
    raster_freeze, run_freeze = verify_freeze(rasters), verify_freeze(run)
    manifest_path, preflight_path = rasters / "manifest.json", run / "preflight.json"
    manifest, preflight = read(manifest_path), read(preflight_path)
    preflight_bindings = {entry["path"]: entry.get("sha256") for entry in read(run / "freeze.json")["files"]}
    if (preflight_bindings.get(str(preflight_path)) != sha(preflight_path)
            or preflight["manifest_sha256"] != sha(manifest_path) or preflight["source_freeze_sha256"] != raster_freeze):
        raise ValueError("The preflight does not attest this exact raster freeze")
    processor = load_cpu_processor(MODEL, UPSTREAM)
    import torch

    results = [audit_item(item, preflight["resolved_questions"][item["id"]], processor, torch)
               for item in manifest["items"]]
    output.mkdir(parents=True, exist_ok=False)
    report = output / "report.json"
    script = Path(copy2(__file__, output / Path(__file__).name))
    save(report, {"scope": "Frozen Qwen2.5 BF16 visual ingress footprint only, before attention or merger computation",
                  "layout": "112×112 RGB, 8×8 spatial 14×14 patches, 4×4 spatial 28×28 groups, zero-based indexing",
                  "source_outside_r4_arm": FAR, "raster_freeze_sha256": raster_freeze, "run_freeze_sha256": run_freeze,
                  "preflight_sha256": sha(preflight_path), "gpu_requests": 0, "items": results})
    files = (script, report, manifest_path, rasters / "freeze.json", preflight_path, run / "freeze.json")
    save(output / "freeze.json", {"files": [pin(path) for path in files]})
    print(verify_freeze(output), report, flush=True)


if __name__ == "__main__":
    main()
