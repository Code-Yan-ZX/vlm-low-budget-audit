"""Freeze actual low-resolution target and annotation-free sham replacements in ST-VQA."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import hypot, isclose
from pathlib import Path
from shutil import copy2
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import stroke_filter_prepare as previous


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
SEEN = ROOT / "cpu_stvqa_receiver_confirm_20261202/manifest.json"
ANNOTATIONS = ROOT / "cpu_stvqa_transfer_candidates_20261202/cocotext.v2.zip"
ANNOTATION_SHA = "1444893ce7dbcd8419b2ec9be6beb0dba9cf8a43bf36cab4293d5ba6cecb7fb1"
SOURCE_KIND = "independent_STVQA_COCO_Text_TRAIN"
STUDY = "stvqa_stroke_actual_transfer_20261202"
BANDS = ("h06_09", "h09_12", "h12_24")
LAYOUTS = ((0.0, 0.0), (-0.5, 0.0), (0.5, 0.0), (0.0, -0.5), (0.0, 0.5))
STRICT_SHAPES = ((2.5, 2.5),)
WIDER_SHAPES = ((2.5, 3.5), (3.5, 2.5))
RESTORE_ARMS = ("stroke_restore", "sham_restore")
MIN_PROJECTED_SIDE, MIN_RMS, MAX_DOSE_GAP = 8, 2.0, 0.10
PER_BAND = 16


def frozen_spec(spec, source, dependencies):
    path = (source.parent / spec["path"]).resolve(strict=True)
    if dependencies.get(path) != spec["sha256"]:
        raise ValueError(f"Source freeze does not bind {path}")
    return {**spec, "path": str(path)}


def apply_actual_difference(source, low, target, protected, bounds):
    source_rgb = np.asarray(source)
    low_rgb = np.asarray(low)
    difference = low_rgb.astype(np.int16) - source_rgb.astype(np.int16)
    target_difference = previous.raster_values(difference, target)
    target_rms = previous.rms(target_difference)
    if target_rms < MIN_RMS:
        return None, {"failure": "actual_target_dose_below_min", "target_rms": target_rms}

    options = []
    for sham in previous.candidate_boxes(protected, target, bounds):
        sham_rms = previous.rms(previous.raster_values(difference, sham))
        distance = hypot(sham[0] - target[0], sham[1] - target[1])
        options.append((min(target_rms, sham_rms), distance, sham, sham_rms))
    if not options:
        return None, {"failure": "no_footprint_clear_of_annotations", "target_rms": target_rms}
    options.sort(key=lambda row: (-row[0], row[1], row[2]))
    for common, distance, sham, sham_full in options:
        if common < max(MIN_RMS, (1 - MAX_DOSE_GAP) * target_rms):
            break
        sham_difference = previous.raster_values(difference, sham)
        alpha, sham_rms = previous.match_strength(sham_difference, target_rms)
        gap = abs(target_rms - sham_rms) / max(target_rms, sham_rms)
        if sham_rms < MIN_RMS or gap > MAX_DOSE_GAP:
            continue

        target_rgb = source_rgb.copy()
        previous.raster_values(target_rgb, target)[:] = previous.raster_values(low_rgb, target)
        sham_rgb = previous.blur_variant(source_rgb, sham, sham_difference, alpha)
        restore_target_rgb = low_rgb.copy()
        previous.raster_values(restore_target_rgb, target)[:] = previous.raster_values(source_rgb, target)
        restore_sham_rgb = previous.blur_variant(low_rgb, sham, -sham_difference, alpha)
        if not np.array_equal(previous.raster_values(target_rgb, target), previous.raster_values(low_rgb, target)):
            raise ValueError("The target replacement did not copy the actual low raster")
        if not np.array_equal(previous.raster_values(sham_rgb, target), previous.raster_values(source_rgb, target)):
            raise ValueError("The sham touched the target word")
        if not np.array_equal(previous.raster_values(restore_target_rgb, target),
                              previous.raster_values(source_rgb, target)):
            raise ValueError("The target restoration did not copy the actual source raster")
        if not np.array_equal(previous.raster_values(restore_sham_rgb, target),
                              previous.raster_values(low_rgb, target)):
            raise ValueError("The sham restoration touched the target word")
        changes = []
        for raster, reference, support in ((target_rgb, source_rgb, target), (sham_rgb, source_rgb, sham),
                                           (restore_target_rgb, low_rgb, target), (restore_sham_rgb, low_rgb, sham)):
            changed = np.any(raster != reference, axis=2)
            count = int(changed.sum())
            if count == 0 or count != int(previous.raster_values(changed, support).sum()):
                raise ValueError("The replacement leaked outside its registered support")
            changes.append(count)
        for raster, reverse in ((target_rgb, restore_target_rgb), (sham_rgb, restore_sham_rgb)):
            forward_change = raster.astype(np.int16) - source_rgb.astype(np.int16)
            reverse_change = reverse.astype(np.int16) - low_rgb.astype(np.int16)
            if not np.array_equal(forward_change, -reverse_change):
                raise ValueError("Reciprocal pixel perturbations failed exact sign reversal")

        evidence = {"sham_roi_xyxy": sham, "candidate_count": len(options),
                    "target_full_rms": target_rms, "sham_full_rms": sham_full,
                    "target_strength": 1.0, "sham_strength": alpha,
                    "target_rms": target_rms, "sham_rms": sham_rms, "relative_rms_gap": gap,
                    "center_distance_px": distance, "changed_pixels": changes[:2],
                    "restore_changed_pixels": changes[2:], "restore_target_rms": target_rms,
                    "restore_sham_rms": sham_rms, "restore_relative_rms_gap": gap,
                    "target_exactly_copies_low_inside_support": True, "sham_preserves_target_exactly": True}
        return tuple(Image.fromarray(raster) for raster in
                     (target_rgb, sham_rgb, restore_target_rgb, restore_sham_rgb)), evidence
    return None, {"failure": "no_rms_matched_annotation_free_sham", "candidate_count": len(options),
                  "target_rms": target_rms, "largest_common_rms": options[0][0]}


def physical_box(word, frame, offset, extent):
    w, h = word[2] - word[0], word[3] - word[1]
    x_shift, y_shift = w * offset[0], h * offset[1]
    dx, dy = w * (extent[0] - 1) / 2, h * (extent[1] - 1) / 2
    return (max(0, word[0] - dx + x_shift), max(0, word[1] - dy + y_shift),
            min(frame[0], word[2] + dx + x_shift), min(frame[1], word[3] + dy + y_shift))


def inspect_layout(item, raw, context, target_annotation, annotations, offset, extent):
    frame = raw.size
    word = previous.box_from_xywh(target_annotation["bbox"])
    source_box = physical_box(word, frame, offset, extent)
    geometry = item["crop_status"]
    source_size = (source_box[2] - source_box[0], source_box[3] - source_box[1])
    scale = previous.SIDE / max(source_size)
    fit = tuple(max(1, round(side * scale)) for side in source_size)
    origin = tuple((previous.SIDE - content) // 2 for content in fit)
    bounds = (*origin, origin[0] + fit[0], origin[1] + fit[1])
    projected = previous.project_box(word, source_box, fit, origin)
    short_side = min(projected[2] - projected[0], projected[3] - projected[1])
    target = previous.clip_box(previous.integer_box(projected), bounds)
    evidence = {"target_roi_xyxy": target, "target_bbox_projected_xyxy": projected,
                "crop_offset_word_wh": offset, "physical_extent_word_wh": extent,
                "target_short_side_px": short_side, "content_bounds_xyxy": bounds}
    if short_side < MIN_PROJECTED_SIDE:
        return None, {**evidence, "failure": "target_projection_below_min"}

    protected, projected_words = previous.protected_mask(annotations, source_box, fit, origin, bounds)
    if any(row["id"] != target_annotation["id"] and previous.intersection_area(target, row["protected_roi_xyxy"])
           for row in projected_words):
        return None, {**evidence, "failure": "target_touches_other_word"}
    evidence["projected_protected_words"] = projected_words
    context_box = tuple(value * geometry["context_fit_wh"][i % 2] / frame[i % 2]
                        + geometry["context_origin_xy"][i % 2] for i, value in enumerate(source_box))
    source_crop = previous.paste_crop(raw, fit, origin, source_box)
    low_crop = previous.paste_crop(context, fit, origin, context_box)
    edited, notes = apply_actual_difference(source_crop, low_crop, target, protected, bounds)
    evidence.update(notes)
    if edited is None:
        return None, evidence
    spec = {**item, "historical_crop_status": geometry, "stroke_filter": evidence,
            "crop_normalized_xyxy": [value / frame[i % 2] for i, value in enumerate(source_box)],
            "crop_status": {**geometry, "source_box": source_box, "context_box": context_box,
                            "crop_fit_wh": fit, "crop_origin_xy": origin, "crop_rgb_differs": True}}
    return (spec, (low_crop, source_crop, *edited)), evidence


def inspect_candidate(item, source, ocr, dependencies, shapes):
    item = deepcopy(item)
    if item["source_box_review"]["decision"] != "accept":
        return None, {"failure": "frozen_blind_review_not_accepted", "layouts": []}
    item["raw"] = frozen_spec(item["raw"], source, dependencies)
    for arm in item["arms"].values():
        arm["views"] = [frozen_spec(view, source, dependencies) for view in arm["views"]]
    raw = previous.read_rgb(item["raw"])
    expected_context = item["arms"]["context_sourcecrop"]["views"][0]
    if expected_context != item["arms"]["context_lowcrop"]["views"][0]:
        raise ValueError(f"Low and original source contexts differ for {item['id']}")
    context = previous.read_rgb(expected_context)
    coco_id = str(item["coco_id"])
    metadata = ocr["imgs"][coco_id]
    target_annotation = ocr["anns"][str(item["ocr_annotation_id"])]
    annotation_ids = ocr["imgToAnns"][coco_id]
    # The physical staging tool recomputes bbox width and height from polygon
    # endpoints, while the annotation ZIP stores rounded decimal dimensions.
    same_box = all(isclose(left, right, abs_tol=1e-6, rel_tol=0)
                   for left, right in zip(target_annotation["bbox"], item["ocr_bbox_xywh"], strict=True))
    if (raw.size != (metadata["width"], metadata["height"])
            or str(target_annotation["id"]) not in {str(value) for value in annotation_ids}
            or not same_box or target_annotation["mask"] != item["ocr_mask"]):
        raise ValueError(f"Pinned COCO-Text target does not replay for {item['id']}")
    annotations = [ocr["anns"][str(key)] for key in annotation_ids]
    variants = [inspect_layout(item, raw, context, target_annotation, annotations, offset, extent)
                for extent in shapes for offset in LAYOUTS]
    valid = [pair for pair in variants if pair[0] is not None]
    layouts = [note for _, note in variants]
    if valid:
        prepared, note = min(valid, key=lambda pair: (-min(pair[1]["target_rms"], pair[1]["sham_rms"]),
                                                       pair[1]["center_distance_px"]))
        return prepared, {**note, "layouts": layouts}
    failures = Counter(note["failure"] for note in layouts)
    return None, {"failure": failures.most_common(1)[0][0], "layouts": layouts}


def materialize(output, item, images):
    item = previous.materialize(output, item, images[:4])
    base = item["arms"]["context_lowcrop"]
    directory = output / "images" / item["id"]
    for arm, image in zip(RESTORE_ARMS, images[4:], strict=True):
        path = directory / f"{arm}.png"
        image.save(path)
        view = {**base["views"][1], "path": str(path), "role": arm,
                "sha256": sha(path), "rgb_sha256": previous.rgb_sha(image)}
        previous.read_rgb(view)
        item["arms"][arm] = {**base, "views": [base["views"][0], view]}
    return item


def prepare(source, output, *, is_development, per_band, shapes):
    if output.exists():
        raise FileExistsError(f"Preserving existing raster evaluation {output}")
    source_freeze = verify_freeze(source.parent)
    ocr_digest = sha(ANNOTATIONS)
    if ocr_digest != ANNOTATION_SHA:
        raise ValueError("The COCO-Text publisher metadata differs from the pinned version")
    with ZipFile(ANNOTATIONS) as archive, archive.open("cocotext.v2.json") as annotation_file:
        ocr = json.load(annotation_file)
    source_data = read(source)
    if not is_development and (source == SEEN
                              or source_data.get("outcome_exposure") != "previously_unanswered_in_project"
                              or source_data.get("roster_enrollment") != STUDY):
        raise ValueError("Independent input must be attested as previously unanswered by the staging freeze")
    if source_data["source_kind"] != SOURCE_KIND:
        raise ValueError("This preparation is restricted to ST-VQA COCO-Text train parents")
    dependencies = {Path(row["path"]): row.get("sha256") for row in read(source.parent / "freeze.json")["files"]}
    if dependencies.get(source) != sha(source):
        raise ValueError("The named source manifest is not part of its history freeze")
    rows = source_data["items"]
    if len(rows) != len({row["parent"] for row in rows}) or len(rows) != len({row["id"] for row in rows}):
        raise ValueError("Input must contain at most one question per unique parent")

    staged, attempts, valid_counts, chosen_counts = [], [], Counter(), Counter()
    for item in rows:
        band = item["height_band"]
        if band not in BANDS:
            continue
        variant, evidence = inspect_candidate(item, source, ocr, dependencies, shapes)
        eligible = variant is not None
        valid_counts[band] += eligible
        selected = eligible and chosen_counts[band] < per_band
        if selected:
            chosen_counts[band] += 1
            staged.append(variant)
        attempts.append({"id": item["id"], "parent": item["parent"], "height_band": band,
                         "eligible": eligible, "selected": selected, **evidence})

    output.mkdir(parents=True)
    script = Path(copy2(__file__, output / Path(__file__).name))
    helper = Path(copy2(previous.__file__, output / Path(previous.__file__).name))
    items = [materialize(output, item, images) for item, images in staged]
    manifest = output / "manifest.json"
    report = output / "report.json"
    scope = "already_exposed_development" if is_development else "previously_unanswered_in_project"
    save(manifest, {"schema": 1, "study_kind": STUDY,
                    "source_kind": source_data["source_kind"], "uniform_baseline_unconditional": True,
                    "source_manifest_path": str(source), "source_manifest_sha256": sha(source),
                    "source_freeze_sha256": source_freeze, "outcome_exposure": scope, "items": items})
    save(report, {"candidate_parents": len(attempts), "selected_parents": len(items),
                  "candidate_counts_by_band": dict(Counter(row["height_band"] for row in attempts)),
                  "eligible_counts_by_band": dict(valid_counts), "selected_counts_by_band": dict(chosen_counts),
                  "target_parents_per_band": per_band,
                  "failures": dict(Counter(row["failure"] for row in attempts if "failure" in row)),
                  "criteria": {"layouts": LAYOUTS, "physical_crop_expansion_wh": shapes,
                               "min_target_rms": MIN_RMS, "max_relative_rms_gap": MAX_DOSE_GAP,
                               "min_target_short_side_px": MIN_PROJECTED_SIDE,
                               "target_replacement": "unblended, byte-identical to actual low inside bbox",
                               "sham_replacement": "disjoint annotation-free support, <=100% local low-source residual",
                               "reciprocal_restore": "same two supports on actual low base; signed RGB negation verified",
                               "roster_order": "source manifest ranks; first eligible up to cap per band"},
                  "new_model_requests": 0, "coco_annotation_sha256": ocr_digest, "outcome_exposure": scope,
                  "candidates": attempts})
    assets = {Path(item["raw"]["path"]) for item in items}
    assets.update(Path(view["path"]) for item in items for arm in item["arms"].values() for view in arm["views"])
    files = (script, helper, source, source.parent / "freeze.json", ANNOTATIONS, manifest, report, *sorted(assets))
    save(output / "freeze.json", {"files": [previous.pin(path) for path in files]})
    print(verify_freeze(output), report, f"selected={len(items)}/{len(attempts)}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-band", type=int, default=PER_BAND)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--geometry", choices=("strict", "wider"), default="strict")
    options = parser.parse_args()
    if options.per_band <= 0:
        parser.error("--per-band must be positive")
    if options.geometry == "wider" and not options.development:
        parser.error("Wider shapes are only enabled for already exposed development parents")
    shapes = STRICT_SHAPES if options.geometry == "strict" else WIDER_SHAPES
    prepare(options.source.resolve(strict=True), options.output.resolve(),
            is_development=options.development, per_band=options.per_band, shapes=shapes)


if __name__ == "__main__":
    main()
