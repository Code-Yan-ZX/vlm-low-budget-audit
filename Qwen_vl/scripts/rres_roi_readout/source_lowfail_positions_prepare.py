"""Stage whole-cell source-pixel partitions before observing any QA outcomes."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from shutil import copy2
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_actual_transfer_prepare import ANNOTATION_SHA, ANNOTATIONS, frozen_spec
from scripts.rres_roi_readout.stroke_filter_prepare import clip_box, pin, read_rgb, rgb_sha
from scripts.rres_roi_readout.stroke_ring_fresh_prepare import INSIDE_MERGE, OUTSIDE_MERGE, annotation_audit
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure, packed_crop
from scripts.rres_roi_readout.stroke_ring_grid_support import block_rows, intersects
from scripts.rres_roi_readout.stroke_ring_prepare import LOW, SOURCE_ARM, input_dependencies, rect_mask, verify_partition


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
SOURCE = ROOT / "cpu_source_lowfail_blind_20261202/manifest.json"
OUTPUT = ROOT / "cpu_source_lowfail_positions_20261202"
STUDY = "stvqa_source_lowfail_positions_20261202"
SOURCE_STUDY = "stvqa_source_lowfail_20261202"
EXPOSURE = "position_rasters_prepared_without_inspecting_model_outcomes"
SOURCE_EXPOSURE = "previously_unanswered_in_project"
ARMS = LOW, SOURCE_ARM, INSIDE_MERGE, OUTSIDE_MERGE
CANVAS = (112, 112)
PATCH_SIDE = 14
MERGE_SIDE = 28


def position_arms(item, annotations, source, dependencies, output, processor, torch, *,
                  audit_annotations=annotation_audit):
    raw = frozen_spec(item["raw"], source, dependencies)
    arms = {name: {**item["arms"][name], "views": [frozen_spec(view, source, dependencies)
                                                 for view in item["arms"][name]["views"]]}
            for name in (LOW, SOURCE_ARM)}
    base, anchor = arms[LOW], arms[SOURCE_ARM]
    if (raw != item["raw"] or any(spec != item["arms"][name] for name, spec in arms.items())
            or base["views"][0] != anchor["views"][0] or base["grid_thw"][1] != [1, 8, 8]
            or {key: value for key, value in base.items() if key != "views"}
            != {key: value for key, value in anchor.items() if key != "views"}
            or base["actual_visual_k"] != item["matched_visual_k"]):
        raise ValueError(f"The frozen anchor pair or receiving layout changed at {item['id']}")
    images = {arm: read_rgb(arms[arm]["views"][1]) for arm in (LOW, SOURCE_ARM)}
    low, original = (np.asarray(images[arm]) for arm in (LOW, SOURCE_ARM))
    if low.shape != (*CANVAS, 3) or original.shape != low.shape:
        raise ValueError(f"The fixed crop canvas changed at {item['id']}")

    layout = item["layout"]
    content, core, r4 = (layout[key] for key in ("content_bounds_xyxy", "target_xyxy", "expanded_target_xyxy"))
    canonical_r4 = [core[0] - 4, core[1] - 4, core[2] + 4, core[3] + 4]
    intact_r4 = r4 == canonical_r4 and list(clip_box(r4, content)) == r4
    closure = lattice_closure(r4, MERGE_SIDE)
    effective = list(clip_box(closure, content))
    annotation = audit_annotations(item, effective, annotations)
    content_mask, core_mask, r4_mask, merge_mask = (rect_mask(CANVAS, box) for box in (content, core, r4, effective))
    if not np.array_equal(low[~content_mask], original[~content_mask]):
        raise ValueError(f"The frozen anchor padding differs at {item['id']}")
    squared_delta = np.square(original.astype(np.int32) - low.astype(np.int32)).sum(axis=2)
    total = int(squared_delta.sum())
    changed = np.count_nonzero
    if item["changed_pixels"] != {"core": int(changed(squared_delta[core_mask])),
                                  "annulus": int(changed(squared_delta[r4_mask & ~core_mask])),
                                  "far": int(changed(squared_delta[~r4_mask]))}:
        raise ValueError(f"Actual source difference disagrees with the blind input at {item['id']}")
    source_support = {LOW: np.zeros_like(content_mask), SOURCE_ARM: content_mask,
                      INSIDE_MERGE: merge_mask, OUTSIDE_MERGE: content_mask & ~merge_mask}
    anchor_sum = original.astype(np.int16) + low.astype(np.int16)
    directory = output / "images" / item["id"]
    directory.mkdir(parents=True)
    arrays, dose = {LOW: low, SOURCE_ARM: original}, {}
    for name, support in source_support.items():
        if name not in images:
            rendered = Image.fromarray(np.where(support[..., None], original, low))
            path = directory / f"{name}.png"
            rendered.save(path)
            view = {**base["views"][1], "path": str(path), "role": name,
                    "sha256": sha(path), "rgb_sha256": rgb_sha(rendered)}
            arms[name] = {**base, "views": [base["views"][0], view]}
            images[name] = read_rgb(view)
            arrays[name] = np.asarray(images[name])
        if not verify_partition(arrays[name], original, low, support):
            raise ValueError(f"The stored pixels do not match the intended partition at {item['id']}/{name}")
        energy = int(squared_delta[support].sum())
        dose[name] = {"source_mask_pixels": int(support.sum()),
                      "source_different_pixels": int(changed(squared_delta[support])),
                      "source_low_delta_sum_squared_rgb": energy,
                      "share_of_total_source_low_squared_difference": energy / total if total else None}
    if not np.array_equal(arrays[INSIDE_MERGE].astype(np.int16) + arrays[OUTSIDE_MERGE], anchor_sum):
        raise ValueError(f"Signed source partitions do not sum to the same pixel pair at {item['id']}")

    patches = list(block_rows(8, 8, PATCH_SIDE, MERGE_SIDE // PATCH_SIDE))
    closed_rows = [index for index, (_, _, box) in enumerate(patches) if intersects(closure, box)]
    r4_rows = [index for index, (_, _, box) in enumerate(patches) if intersects(r4, box)]
    if not set(r4_rows).issubset(closed_rows) or len(closed_rows) % 4:
        raise ValueError(f"Incomplete merger closure at {item['id']}")
    closed = torch.zeros(64, dtype=torch.bool)
    closed[closed_rows] = True
    packed = {name: packed_crop(processor, image) for name, image in images.items()}
    for arm, selector in ((INSIDE_MERGE, closed), (OUTSIDE_MERGE, ~closed)):
        if (not torch.equal(packed[arm][selector], packed[SOURCE_ARM][selector])
                or not torch.equal(packed[arm][~selector], packed[LOW][~selector])):
            raise ValueError(f"Stock CPU BF16 ingress mixes sources at {item['id']}/{arm}")
    inside, outside = (dose[name]["source_different_pixels"] for name in (INSIDE_MERGE, OUTSIDE_MERGE))
    overlapping = annotation["overlapping_protected_words"]
    issues = []
    if not intact_r4:
        issues.append("clipped_or_inconsistent_r4_geometry")
    if not inside:
        issues.append("no_actual_rgb_delta_inside_closure")
    if not outside:
        issues.append("no_actual_rgb_delta_outside_closure")
    if overlapping:
        issues.append("merge_closure_overlaps_other_annotated_word")
    proof = {
        "raster_contrast_available": bool(intact_r4 and inside and outside),
        "physics_qualified": not issues, "qualification_exceptions": issues,
        "closure_roi_xyxy": {"merge": closure}, "effective_closure_roi_xyxy": {"merge": effective},
        "closure_audit": {"merge": {"cell_side_px": MERGE_SIDE, "closure_patch_rows_zero_based": closed_rows,
                                    "r4_intersecting_patch_rows_zero_based": r4_rows,
                                    "source_outside_closure_patch_rows_match_low": True,
                                    "source_inside_closure_patch_rows_match_source": True,
                                    "complementary_patch_rows_exact": True, "signed_rgb_complement_exact": True,
                                    "non_target_annotation_overlap": len(overlapping)}},
        "annotation_audit": annotation, "arms": dose,
    }
    return {**item, "raw": raw, "arms": arms, "stroke_ring_grid": proof}


def prepare(source, output, *, source_study=SOURCE_STUDY, study=STUDY, keep_whole=False):
    source_freeze, dependencies = input_dependencies(source)
    document = read(source)
    roster = document["items"]
    if (document["study_kind"] != source_study or document["outcome_exposure"] != SOURCE_EXPOSURE
            or document["vlm_requests"] or document["training"]
            or len(roster) != len({item["parent"] for item in roster}) or not roster
            or any(item["blind_referent"]["decision"] != "accept" for item in roster)
            or sha(ANNOTATIONS) != ANNOTATION_SHA):
        raise ValueError("Expected the full accepted, previously unanswered ST-VQA roster and pinned COCO annotations")
    with ZipFile(ANNOTATIONS) as archive, archive.open("cocotext.v2.json") as payload:
        annotations = json.load(payload)

    import torch

    torch.set_num_threads(4)
    processor = load_cpu_processor(MODEL, UPSTREAM).image_processor
    if (processor.patch_size, processor.merge_size, processor.temporal_patch_size) != (PATCH_SIDE, 2, 2):
        raise ValueError("Stock Qwen2.5 CPU processor uses a different receiving lattice")

    output.mkdir(parents=True, exist_ok=False)
    arms_order = ("native", "question_uniform118", *ARMS) if keep_whole else ARMS
    items = []
    for item in roster:
        placed = position_arms(item, annotations, source, dependencies, output, processor, torch)
        if keep_whole:
            whole = {arm: item["arms"][arm] for arm in arms_order[:2]}
            if any(frozen_spec(view, source, dependencies) != view for spec in whole.values() for view in spec["views"]):
                raise ValueError(f"A retained whole-image control is not an absolute frozen asset at {item['id']}")
            placed["arms"] = {**whole, **placed["arms"]}
        items.append(placed)
    audits = [{"id": item["id"], "parent": item["parent"], "height_band": item["height_band"],
               **item["stroke_ring_grid"]} for item in items]
    lineage = {"study_kind": study, "source_kind": document["source_kind"], "outcome_exposure": EXPOSURE,
               "source_manifest_path": str(source), "source_manifest_sha256": sha(source),
               "source_freeze_sha256": source_freeze, "vlm_requests": 0, "training": False}
    report, manifest = output / "report.json", output / "manifest.json"
    save(manifest, {"schema": 1, **lineage, "arms": arms_order, "items": items})
    rejected = Counter(issue for audit in audits for issue in audit["qualification_exceptions"])
    save(report, {**lineage, "parents": len(items), "requests_prepared": len(items) * len(arms_order),
                  "physics_qualified": [audit["id"] for audit in audits if audit["physics_qualified"]],
                  "raster_contrast_available": [audit["id"] for audit in audits if audit["raster_contrast_available"]],
                  "qualification_exception_counts": rejected, "items": audits})
    script = Path(copy2(__file__, output / Path(__file__).name))
    assets = {Path(item["raw"]["path"]) for item in items}
    assets.update(Path(view["path"]) for item in items for arm in item["arms"].values() for view in arm["views"])
    pins = {manifest, report, script, source, source.parent / "freeze.json", ANNOTATIONS, *assets}
    save(output / "freeze.json", {"files": [pin(path) for path in sorted(pins)]})
    print(verify_freeze(output), len(items), "qualified",
          sum(audit["physics_qualified"] for audit in audits), "exceptions", dict(rejected), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.source.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
