"""Prepare seven complementary real-pixel inputs for the blind ST-VQA pilot."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
from shutil import copy2
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_actual_transfer_prepare import ANNOTATION_SHA, ANNOTATIONS, frozen_spec
from scripts.rres_roi_readout.stroke_filter_prepare import clip_box, intersection_area, pin, read_rgb, rgb_sha
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure, packed_crop
from scripts.rres_roi_readout.stroke_ring_grid_support import FAR, block_rows, intersects
from scripts.rres_roi_readout.stroke_ring_prepare import ANCHORS, LOW, SOURCE_ARM, input_dependencies, rect_mask, verify_partition
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import normalize


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
SOURCE = ROOT / "cpu_stroke_ring_fresh_blind_20261202/pilot_strata.json"
INTAKE = ROOT / "cpu_stroke_ring_fresh_pilot_20261202"
OUTPUT = ROOT / "cpu_stroke_ring_fresh_prepared_20261202"
PROTOCOL = ROOT.parents[2] / "docs/rres_roi_stroke_ring_fresh_pilot_20261202.md"
STUDY = "stvqa_stroke_ring_fresh_pilot_20261202"
EXPOSURE = "previously_unanswered_in_project"
INSIDE_MERGE, OUTSIDE_MERGE = "source_inside_merge_closure", "source_outside_merge_closure"
ARMS = (*ANCHORS, FAR, INSIDE_MERGE, OUTSIDE_MERGE)
MIN_COUNTS = {"source_only": 4, "both": 8}


def annotation_audit(item, effective, annotations):
    word = annotations["anns"][str(item["ocr_annotation_id"])]
    if word["image_id"] != int(item["parent"].rsplit(":", 1)[1]):
        raise ValueError(f"The target annotation points at a different photo for {item['id']}")
    image_words = annotations["imgToAnns"][str(word["image_id"])]
    inside, outside = [], []
    for neighbor in item["layout"]["projected_neighbors"]:
        key = str(neighbor["id"])
        overlap = intersection_area(effective, neighbor["protected_roi_xyxy"])
        entry = {**neighbor, "text": annotations["anns"][key].get("utf8_string", ""), "overlap_px": overlap}
        (inside if overlap else outside).append(entry)
    reference = normalize(item["gold"])
    duplicate_outside = [{"id": row["id"], "text": row.get("utf8_string", ""), "native_bbox_xywh": row["bbox"]}
                         for candidate in image_words if str(candidate) != str(word["id"])
                         for row in (annotations["anns"][str(candidate)],)
                         if normalize(row.get("utf8_string", "")) == reference
                         and str(candidate) not in {str(neighbor["id"]) for neighbor in inside}]
    return {"overlapping_protected_words": inside, "other_protected_words_outside_closure_in_crop": outside,
            "duplicate_target_annotations_outside_closure_in_photo": duplicate_outside}


def screen(item, annotations):
    layout = item["layout"]
    content, core, r4 = (layout[key] for key in ("content_bounds_xyxy", "target_xyxy", "expanded_target_xyxy"))
    closure = lattice_closure(r4, 28)
    effective = list(clip_box(closure, content))
    audit = annotation_audit(item, effective, annotations)
    old = item["merge_geometry"]
    if (closure != old["closure_roi_xyxy"] or effective != old["effective_closure_roi_xyxy"]
            or [row["id"] for row in audit["overlapping_protected_words"]]
            != [row["id"] for row in old["overlapping_protected_words"]]):
        raise ValueError(f"Recomputed closure geometry differs from frozen strata at {item['id']}")
    audit.update(closure_roi_xyxy=closure, effective_closure_roi_xyxy=effective)
    reasons = []
    if item["blind_referent"]["decision"] != "accept":
        reasons.append("blind_referent_not_accepted")
    if item["ocr_groups"]["tight"] not in MIN_COUNTS:
        reasons.append("outside_primary_tight_ocr_strata")
    if not item["ring_has_changed_pixels_in_all_three_regions"]:
        reasons.append("zero_actual_rgb_difference_in_ring_partition")
    if r4 != [core[0] - 4, core[1] - 4, core[2] + 4, core[3] + 4] or list(clip_box(r4, content)) != r4:
        reasons.append("clipped_or_inconsistent_r4_geometry")
    if audit["overlapping_protected_words"]:
        reasons.append("merge_closure_overlaps_other_annotated_word")
    if not old["changed_pixels_inside"] or not old["changed_pixels_outside"]:
        reasons.append("zero_actual_rgb_difference_in_merge_partition")
    return {"id": item["id"], "parent": item["parent"], "height_band": item["height_band"],
            "ocr_stratum": item["ocr_groups"]["tight"], "admitted": not reasons, "exclusions": reasons, **audit}


def materialize(item, audit, source, dependencies, output, processor, torch):
    item = deepcopy(item)
    raw = frozen_spec(item["raw"], source, dependencies)
    arms = {name: {**spec, "views": [frozen_spec(view, source, dependencies) for view in spec["views"]]}
            for name, spec in item["arms"].items()}
    if raw != item["raw"] or arms != item["arms"] or set(arms) != {LOW, SOURCE_ARM}:
        raise ValueError(f"The exact frozen source and anchor image specs are required at {item['id']}")
    base, source_arm = arms[LOW], arms[SOURCE_ARM]
    if (base["views"][0] != source_arm["views"][0] or base["grid_thw"][1] != [1, 8, 8]
            or {key: val for key, val in base.items() if key != "views"}
            != {key: val for key, val in source_arm.items() if key != "views"}
            or base["actual_visual_k"] != item["matched_visual_k"]):
        raise ValueError(f"The matched context or receiving layout changed at {item['id']}")
    low_raster, source_raster = (read_rgb(arms[name]["views"][1]) for name in (LOW, SOURCE_ARM))
    low, original = np.asarray(low_raster), np.asarray(source_raster)
    if low.shape != (112, 112, 3) or original.shape != low.shape:
        raise ValueError(f"The fixed crop shape changed at {item['id']}")
    layout = item["layout"]
    core, r4 = layout["target_xyxy"], layout["expanded_target_xyxy"]
    closure, effective = audit["closure_roi_xyxy"], audit["effective_closure_roi_xyxy"]
    content_mask, core_mask, r4_mask, merge_mask = (rect_mask(low.shape[:2], box)
                                                   for box in (layout["content_bounds_xyxy"], core, r4, effective))
    if not np.array_equal(low[~content_mask], original[~content_mask]):
        raise ValueError(f"The common crop padding changed at {item['id']}")
    delta = np.square(original.astype(np.int32) - low.astype(np.int32)).sum(axis=2)
    total = int(delta.sum())
    old = item["merge_geometry"]
    if (int(np.count_nonzero(delta[merge_mask])) != old["changed_pixels_inside"]
            or int(np.count_nonzero(delta[~merge_mask])) != old["changed_pixels_outside"]
            or int(np.count_nonzero(delta[core_mask])) != item["changed_pixels"]["core"]
            or int(np.count_nonzero(delta[r4_mask & ~core_mask])) != item["changed_pixels"]["annulus"]
            or int(np.count_nonzero(delta[~r4_mask])) != item["changed_pixels"]["far"]):
        raise ValueError(f"Actual source difference disagrees with frozen strata at {item['id']}")
    raster_masks = {LOW: np.zeros_like(content_mask), SOURCE_ARM: content_mask, "stroke_blur": content_mask & ~core_mask,
                    "stroke_restore": core_mask, FAR: content_mask & ~r4_mask, INSIDE_MERGE: merge_mask,
                    OUTSIDE_MERGE: content_mask & ~merge_mask}
    directory = output / "images" / item["id"]
    directory.mkdir(parents=True)
    arrays, arm_audit = {LOW: low, SOURCE_ARM: original}, {}
    for name, support in raster_masks.items():
        if name not in arrays:
            result = Image.fromarray(np.where(support[..., None], original, low))
            path = directory / f"{name}.png"
            result.save(path)
            view = {**base["views"][1], "path": str(path), "role": name,
                    "sha256": sha(path), "rgb_sha256": rgb_sha(result)}
            arms[name] = {**base, "views": [base["views"][0], view]}
            arrays[name] = np.asarray(read_rgb(view))
        if not verify_partition(arrays[name], original, low, support):
            raise ValueError(f"Saved crop has an unintended pixel source at {item['id']}/{name}")
        dose = int(delta[support].sum())
        arm_audit[name] = {"source_mask_pixels": int(support.sum()),
                           "source_different_pixels": int(np.count_nonzero(delta[support])),
                           "source_low_delta_sum_squared_rgb": dose,
                           "share_of_total_source_low_squared_difference": dose / total}
    target_sum = original.astype(np.int16) + low.astype(np.int16)
    for left, right in (("stroke_restore", "stroke_blur"), (INSIDE_MERGE, OUTSIDE_MERGE)):
        if not np.array_equal(arrays[left].astype(np.int16) + arrays[right].astype(np.int16), target_sum):
            raise ValueError(f"Signed source partitions disagree at {item['id']}/{left}/{right}")
    patches = list(block_rows(8, 8, 14, 2))
    close_rows = [i for i, (_, _, box) in enumerate(patches) if intersects(closure, box)]
    r4_rows = [i for i, (_, _, box) in enumerate(patches) if intersects(r4, box)]
    closed = torch.zeros(64, dtype=torch.bool)
    closed[close_rows] = True
    packed = {name: packed_crop(processor, Image.fromarray(arrays[name]))
              for name in (LOW, SOURCE_ARM, INSIDE_MERGE, OUTSIDE_MERGE)}
    if (not set(r4_rows).issubset(close_rows)
            or not torch.equal(packed[OUTSIDE_MERGE][closed], packed[LOW][closed])
            or not torch.equal(packed[OUTSIDE_MERGE][~closed], packed[SOURCE_ARM][~closed])
            or not torch.equal(packed[INSIDE_MERGE][closed], packed[SOURCE_ARM][closed])
            or not torch.equal(packed[INSIDE_MERGE][~closed], packed[LOW][~closed])):
        raise ValueError(f"Stock Qwen CPU packed ingress mixes sources at {item['id']}")
    duplicate_groups = defaultdict(list)
    for name, spec in arms.items():
        duplicate_groups[spec["views"][1]["rgb_sha256"]].append(name)
    item["arms"] = arms
    item["ocr_stratum"] = audit["ocr_stratum"]
    item["stroke_ring"] = {"dilation_roi_xyxy": {"0": core, "4": r4}, "arms": arm_audit}
    item["stroke_ring_grid"] = {"closure_roi_xyxy": {"merge": closure}, "effective_closure_roi_xyxy": {"merge": effective},
                                "closure_audit": {"merge": {"cell_side_px": 28, "closure_patch_rows_zero_based": close_rows,
                                                            "r4_intersecting_patch_rows_zero_based": r4_rows,
                                                            "source_outside_closure_patch_rows_match_low": True,
                                                            "non_target_annotation_overlap": 0}},
                                "annotation_audit": {key: audit[key] for key in ("overlapping_protected_words",
                                                    "other_protected_words_outside_closure_in_crop",
                                                    "duplicate_target_annotations_outside_closure_in_photo")},
                                "duplicate_rgb_arm_groups": [names for names in duplicate_groups.values() if len(names) > 1]}
    return item


def prepare(source, output, protocol):
    source_freeze, source_dependencies = input_dependencies(source)
    source_data = read(source)
    intake_freeze, intake_dependencies = input_dependencies(INTAKE / "private_index.json")
    if (source_data["pilot_freeze_sha256"] != intake_freeze or source_dependencies[INTAKE / "freeze.json"] != intake_freeze
            or source_data["vlm_requests"] != 0 or set(source_data["primary_groups"]) != set(MIN_COUNTS)
            or sha(ANNOTATIONS) != ANNOTATION_SHA):
        raise ValueError("The blind strata, intake lineage or COCO annotations changed")
    with ZipFile(ANNOTATIONS) as archive, archive.open("cocotext.v2.json") as payload:
        annotations = json.load(payload)
    roster = source_data["items"]
    audit = [screen(item, annotations) for item in roster]
    screened = [(item, result) for item, result in zip(roster, audit, strict=True) if result["admitted"]]
    counts = Counter(result["ocr_stratum"] for _, result in screened)
    if len({item["parent"] for item, _ in screened}) != len(screened):
        raise ValueError("Multiple admitted questions use the same parent image")
    if any(counts[key] < minimum for key, minimum in MIN_COUNTS.items()):
        raise ValueError(f"Fresh pilot has insufficient geometry after the blind review: {dict(counts)}")

    import torch

    torch.set_num_threads(4)
    processor = load_cpu_processor(MODEL, UPSTREAM).image_processor
    if (processor.patch_size, processor.merge_size, processor.temporal_patch_size) != (14, 2, 2):
        raise ValueError("The stock processor does not use the required 14/28-pixel spatial lattice")
    output.mkdir(parents=True, exist_ok=False)
    items = [materialize(item, result, source, intake_dependencies, output, processor, torch) for item, result in screened]
    manifest, report = output / "manifest.json", output / "report.json"
    snapshot = Path(copy2(__file__, output / Path(__file__).name))
    protocol_snapshot = Path(copy2(protocol, output / "protocol.md"))
    lineage = {"study_kind": STUDY, "outcome_exposure": EXPOSURE, "source_manifest_path": str(source),
               "source_manifest_sha256": sha(source), "source_freeze_sha256": source_freeze,
               "intake_freeze_sha256": intake_freeze, "protocol_sha256": sha(protocol_snapshot)}
    save(manifest, {"schema": 1, **lineage, "source_kind": "ST-VQA COCO", "uniform_baseline_unconditional": True,
                    "arms": ARMS, "primary_strata_counts": counts, "items": items})
    save(report, {**lineage, "source_rows": len(roster), "parents": len(items), "primary_strata_counts": counts,
                  "requests_prepared": sum(len(item["arms"]) for item in items), "new_model_requests": 0,
                  "exclusion_counts": Counter(reason for row in audit for reason in row["exclusions"]), "screening": audit,
                  "items": [{"id": item["id"], "parent": item["parent"], "ocr_stratum": item["ocr_stratum"],
                             "height_band": item["height_band"], "stroke_ring": item["stroke_ring"],
                             "stroke_ring_grid": item["stroke_ring_grid"]} for item in items]})
    assets = {Path(item["raw"]["path"]) for item in items}
    assets.update(Path(view["path"]) for item in items for arm in item["arms"].values() for view in arm["views"])
    pins = (manifest, report, snapshot, protocol_snapshot, source, source.parent / "freeze.json", INTAKE / "freeze.json",
            ANNOTATIONS, *sorted(assets))
    save(output / "freeze.json", {"files": [pin(path) for path in pins]})
    print(verify_freeze(output), len(items), dict(counts), report, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    args = parser.parse_args()
    prepare(args.source.resolve(strict=True), args.output.resolve(), args.protocol.resolve(strict=True))
