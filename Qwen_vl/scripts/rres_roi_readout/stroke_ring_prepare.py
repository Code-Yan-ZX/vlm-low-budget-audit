"""Freeze complementary real low/source RGB rings on three exposed ST-VQA photos."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from shutil import copy2

import numpy as np
from PIL import Image

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_actual_transfer_prepare import frozen_spec
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb, rgb_sha


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
SOURCE = ROOT / "cpu_stroke_actual_transfer_final_20261202/manifest.json"
WITNESSES = ROOT / "cpu_stroke_actual_transfer_followup_20261202/report.json"
OUTPUT = ROOT / "cpu_stroke_ring_witnesses_20261202"
STUDY = "stvqa_stroke_ring_witnesses_20261202"
EXPOSURE = "selected_previously_observed_natural_repair_witnesses"
LOW, SOURCE_ARM = "context_lowcrop", "context_sourcecrop"
RADII = (0, 1, 2, 4)
ANCHORS = (LOW, SOURCE_ARM, "stroke_blur", "stroke_restore")


def input_dependencies(path):
    freeze_hash = verify_freeze(path.parent)
    frozen = {Path(row["path"]): row.get("sha256") for row in read(path.parent / "freeze.json")["files"]}
    if frozen.get(path) != sha(path):
        raise ValueError(f"Input is not bound by its frozen provenance: {path}")
    return freeze_hash, frozen


def rect_mask(shape, xyxy):
    x, y, right, bottom = xyxy
    height, width = shape
    if not (0 <= x < right <= width and 0 <= y < bottom <= height):
        raise ValueError(f"Invalid half-open RGB support {xyxy} for canvas {shape}")
    mask = np.zeros(shape, dtype=bool)
    mask[y:bottom, x:right] = True
    return mask


def ring_masks(item, witness, shape):
    meta = item["stroke_filter"]
    left, top, right, bottom = meta["target_roi_xyxy"]
    x, y, width, height = meta["content_bounds_xyxy"]
    if not (x <= left < right <= width and y <= top < bottom <= height):
        raise ValueError(f"Target crosses content bounds on {item['id']}")
    content = rect_mask(shape, meta["content_bounds_xyxy"])
    regions = {radius: [max(x, left - radius), max(y, top - radius),
                        min(width, right + radius), min(height, bottom + radius)] for radius in RADII}
    witness_regions = {row["margin_px"]: row for row in witness["local_annotation_margin_geometry"]}
    protected = [row["protected_roi_xyxy"] for row in meta["projected_protected_words"]
                 if str(row["id"]) != str(item["ocr_annotation_id"])]
    overlaps = {radius: sum(intersection_area(bounds, other) > 0 for other in protected)
                for radius, bounds in regions.items()}
    if any(regions[r] != witness_regions[r]["region"] or overlaps[r] != witness_regions[r]["other_annotation_overlaps"]
           or overlaps[r] > 0 for r in RADII):
        raise ValueError(f"Ring extent or protection differs from the witness audit on {item['id']}")
    near = {radius: rect_mask(shape, bounds) for radius, bounds in regions.items()}
    distances = {LOW: np.zeros(shape, dtype=bool), SOURCE_ARM: content,
                 "stroke_blur": content & ~near[0], "stroke_restore": near[0]}
    complement_pairs = [(LOW, SOURCE_ARM), ("stroke_blur", "stroke_restore")]
    for radius in RADII[1:]:
        inside, outside = f"source_inside_r{radius}", f"source_outside_r{radius}"
        distances.update({inside: near[radius], outside: content & ~near[radius]})
        complement_pairs.append((inside, outside))
    annulus = near[4] & ~near[0]
    only_near, except_near = "source_only_near_r4", "source_core_and_far_r4"
    distances.update({only_near: annulus, except_near: content & ~annulus})
    complement_pairs.append((only_near, except_near))
    return content, distances, complement_pairs, regions, overlaps


def verify_partition(value, source_rgb, low_rgb, support):
    return np.array_equal(value[support], source_rgb[support]) and np.array_equal(value[~support], low_rgb[~support])


def materialize(item, witness, source, dependencies, output):
    item = deepcopy(item)
    item["raw"] = frozen_spec(item["raw"], source, dependencies)
    arms = {name: {**item["arms"][name], "views": [frozen_spec(view, source, dependencies)
                                                       for view in item["arms"][name]["views"]]} for name in ANCHORS}
    base = arms[LOW]
    if any(spec["views"][0] != base["views"][0] or spec["grid_thw"] != base["grid_thw"]
           or spec["actual_visual_k"] != base["actual_visual_k"] for spec in arms.values()):
        raise ValueError(f"The four anchors differ in context or vision budget on {item['id']}")
    anchor_rgb = {arm: np.asarray(read_rgb(spec["views"][1])) for arm, spec in arms.items()}
    original, low = anchor_rgb[SOURCE_ARM], anchor_rgb[LOW]
    if original.shape != low.shape or original.shape != (112, 112, 3):
        raise ValueError(f"Expected the locked 112×112 RGB crop on {item['id']}")
    content, masks, pairs, regions, overlaps = ring_masks(item, witness, low.shape[:2])
    if not np.array_equal(original[~content], low[~content]):
        raise ValueError(f"Source and low padding differ on {item['id']}")
    squared_delta = np.square(original.astype(np.int32) - low.astype(np.int32)).sum(axis=2)
    energy_total = int(squared_delta.sum())
    if energy_total <= 0:
        raise ValueError(f"The selected witness has identical source and low views: {item['id']}")
    directory = output / "images" / item["id"]
    directory.mkdir(parents=True)
    images, audit = {}, {}
    for name, mask in masks.items():
        if name in anchor_rgb:
            value = anchor_rgb[name]
        else:
            value = np.where(mask[..., None], original, low)
            path = directory / f"{name}.png"
            image = Image.fromarray(value)
            image.save(path)
            view = {**base["views"][1], "path": str(path), "role": name,
                    "sha256": sha(path), "rgb_sha256": rgb_sha(image)}
            arms[name] = {**base, "views": [base["views"][0], view]}
            value = np.asarray(read_rgb(view))
        if not verify_partition(value, original, low, mask):
            raise ValueError(f"RGB contents do not reproduce the registered source partition on {item['id']}/{name}")
        images[name] = value
        pixels = int(mask.sum())
        energy = int(squared_delta[mask].sum())
        audit[name] = {"source_mask_pixels": pixels, "changed_from_low_pixels": int(np.count_nonzero(squared_delta[mask])),
                       "source_low_delta_sum_squared_rgb": energy, "share_of_total_source_low_squared_difference": energy / energy_total,
                       "rms_delta_in_source_mask_rgb": (energy / (3 * pixels)) ** .5 if pixels else 0.0}
    reference_sum = original.astype(np.int16) + low.astype(np.int16)
    for name, opposite in pairs:
        if not np.array_equal(masks[name] | masks[opposite], content) or np.any(masks[name] & masks[opposite]):
            raise ValueError(f"Masks do not partition content on {item['id']}/{name}/{opposite}")
        if not np.array_equal(images[name].astype(np.int16) + images[opposite].astype(np.int16), reference_sum):
            raise ValueError(f"Stored RGB does not sum to the matched source and low anchors on {item['id']}/{name}/{opposite}")
    duplicate_groups = defaultdict(list)
    for name, arm in arms.items():
        duplicate_groups[arm["views"][1]["rgb_sha256"]].append(name)
    item["arms"] = arms
    item["stroke_ring"] = {"dilation_roi_xyxy": {str(key): value for key, value in regions.items()},
                           "other_annotation_overlaps": {str(key): value for key, value in overlaps.items()},
                           "content_pixels": int(content.sum()), "source_low_total_sum_squared_rgb": energy_total,
                           "arms": audit, "exact_complement_pairs": pairs,
                           "duplicate_rgb_arm_groups": [names for names in duplicate_groups.values() if len(names) > 1]}
    return item


def prepare(source, witnesses, output, protocol):
    source_freeze, dependencies = input_dependencies(source)
    witness_freeze, _ = input_dependencies(witnesses)
    source_data, evidence = read(source), read(witnesses)
    observed = evidence["matched_source_and_low_gain_witnesses"]
    selected = {sample["id"]: sample for sample in source_data["items"]}
    if (evidence["prep_freeze_sha256"] != source_freeze or len(observed) != 3
            or len({selected[witness["id"]]["parent"] for witness in observed}) != 3):
        raise ValueError("Witnesses must be the three observed natural repairs from the specified raster freeze")
    output.mkdir(parents=True, exist_ok=False)
    script = Path(copy2(__file__, output / Path(__file__).name))
    items = [materialize(selected[w["id"]], w, source, dependencies, output) for w in observed]
    manifest, report, freeze = (output / f"{name}.json" for name in ("manifest", "report", "freeze"))
    snapshot = Path(copy2(protocol, output / protocol.name)) if protocol else None
    info = {"schema": 1, "study_kind": STUDY, "source_kind": source_data["source_kind"],
            "uniform_baseline_unconditional": source_data["uniform_baseline_unconditional"],
            "source_manifest_path": str(source), "source_manifest_sha256": sha(source),
            "source_freeze_sha256": source_freeze, "witness_report_path": str(witnesses),
            "witness_report_sha256": sha(witnesses), "witness_freeze_sha256": witness_freeze,
            "outcome_exposure": EXPOSURE, "items": items}
    if snapshot is not None:
        info.update(protocol_path=str(snapshot), protocol_sha256=sha(snapshot))
    save(manifest, info)
    save(report, {"study_kind": STUDY, "outcome_exposure": EXPOSURE, "parents": len(items),
                  "requests_prepared": sum(len(item["arms"]) for item in items), "new_model_requests": 0,
                  "source_manifest_sha256": sha(source), "witness_report_sha256": sha(witnesses),
                  "items": [{"id": item["id"], **item["stroke_ring"]} for item in items]})
    assets = {Path(item["raw"]["path"]) for item in items}
    assets.update(Path(view["path"]) for item in items for arm in item["arms"].values() for view in arm["views"])
    files = (script, manifest, report, source, source.parent / "freeze.json", witnesses,
             witnesses.parent / "freeze.json", *sorted(assets))
    if snapshot is not None:
        files += (snapshot,)
    save(freeze, {"files": [pin(path) for path in files]})
    print(verify_freeze(output), report, f"parents={len(items)}, arms={len(items[0]['arms'])}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--witness-report", type=Path, default=WITNESSES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    prepare(args.source.resolve(strict=True), args.witness_report.resolve(strict=True), args.output.resolve(),
            args.protocol.resolve(strict=True) if args.protocol else None)


if __name__ == "__main__":
    main()
