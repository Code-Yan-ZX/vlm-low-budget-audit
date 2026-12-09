"""Construct matched target and off-text low-pass interventions on seen TextVQA words."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from math import ceil, floor, hypot
from pathlib import Path
from shutil import copy2

import numpy as np
from PIL import Image, ImageFilter

from scripts.rres_repair.common import ROOT as ARCHIVE
from scripts.rres_repair.common import read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
SOURCE = ROOT / "cpu_operational_confirm_20261202/manifest.json"
OUTPUT = ROOT / "cpu_stroke_filter_20261202"
OCR = ARCHIVE / "Qwen_vl/outputs/rres_field_distill/run_20261122/data/source_cache/TextOCR_0.1_train.json"
# Same pin as the TextOCR roster from which the historical controls were prepared.
OCR_SHA = "5bac8303c5999a3ddf630efde8ac9743b4461be6022b193a1075df90fbd2ce0c"
LOCAL = ("context_lowcrop", "context_sourcecrop", "stroke_blur", "sham_blur")
SIDE = 112
FILL = (128, 128, 128)
EXPANSION = 2.5
PARENTS = 24
MIN_PROJECTED_SIDE = 8
MIN_RMS = 2.0
MIN_TARGET_RETAINED = 0.5
MAX_DOSE_GAP = 0.10
RANK_SALT = "rres-stroke-filter-20261202/development/"


def rgb_sha(image):
    return sha256(image.tobytes()).hexdigest()


def pin(path):
    return {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}


def resolve_asset(spec, root):
    path = (root / spec["path"]).resolve(strict=True)
    if not path.is_relative_to(root) or sha(path) != spec["sha256"]:
        raise ValueError(f"Historical image identity differs at {path}")
    return {**spec, "path": str(path)}


def read_rgb(spec):
    with Image.open(spec["path"]) as image:
        rgb = image.convert("RGB")
    if list(rgb.size) != spec["wh"] or rgb_sha(rgb) != spec["rgb_sha256"]:
        raise ValueError(f"Historical RGB differs at {spec['path']}")
    return rgb


def box_from_xywh(xywh):
    x, y, w, h = xywh
    return (x, y, x + w, y + h)


def expanded_box(box, frame, offset):
    x0, y0, x1, y1 = box
    dx = (x1 - x0) * (EXPANSION - 1) / 2
    dy = (y1 - y0) * (EXPANSION - 1) / 2
    x_shift, y_shift = (x1 - x0) * offset[0], (y1 - y0) * offset[1]
    return (max(0, x0 - dx + x_shift), max(0, y0 - dy + y_shift),
            min(frame[0], x1 + dx + x_shift), min(frame[1], y1 + dy + y_shift))


def project_box(box, source_box, fit, origin):
    size = (source_box[2] - source_box[0], source_box[3] - source_box[1])
    return tuple((value - source_box[i % 2]) * fit[i % 2] / size[i % 2] + origin[i % 2]
                 for i, value in enumerate(box))


def integer_box(box, margin=0):
    x0, y0, x1, y1 = box
    return (floor(x0) - margin, floor(y0) - margin, ceil(x1) + margin, ceil(y1) + margin)


def clip_box(box, bounds):
    return (max(box[0], bounds[0]), max(box[1], bounds[1]),
            min(box[2], bounds[2]), min(box[3], bounds[3]))


def raster_values(array, box):
    x0, y0, x1, y1 = box
    return array[y0:y1, x0:x1]


def paste_crop(image, fit, origin, box):
    crop = Image.new("RGB", (SIDE, SIDE), FILL)
    crop.paste(image.resize(fit, Image.Resampling.BICUBIC, box=box), origin)
    return crop


def protected_mask(rows, source_box, fit, origin, bounds):
    mask = np.zeros((SIDE, SIDE), dtype=np.uint8)
    projected = []
    for annotation in rows:
        box = project_box(box_from_xywh(annotation["bbox"]), source_box, fit, origin)
        clipped = clip_box(integer_box(box, margin=1), bounds)
        if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
            raster_values(mask, clipped)[:] = 1
            projected.append({"id": annotation["id"], "protected_roi_xyxy": clipped})
    return mask, projected


def candidate_boxes(options, target, bounds):
    w, h = target[2] - target[0], target[3] - target[1]
    integral = np.pad(options.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    forbidden = integral[h:, w:] + integral[:-h, :-w] - integral[h:, :-w] - integral[:-h, w:]
    for y in range(bounds[1], bounds[3] - h + 1):
        for x in range(bounds[0], bounds[2] - w + 1):
            if forbidden[y, x] == 0:
                yield (x, y, x + w, y + h)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def inward_feather(width, height):
    x = np.minimum(np.arange(width) + 1, np.arange(width, 0, -1))
    y = np.minimum(np.arange(height) + 1, np.arange(height, 0, -1))
    return np.minimum(1, np.minimum(x[None, :], y[:, None]) / 2)[..., None]


def match_strength(residual, desired):
    full = rms(np.rint(residual))
    if full <= desired:
        return 1.0, full
    left, right = 0.0, 1.0
    best = (abs(full - desired), 1.0, full)
    for _ in range(17):
        middle = (left + right) / 2
        actual = rms(np.rint(middle * residual))
        if (trial := (abs(actual - desired), middle, actual)) < best:
            best = trial
        if actual < desired:
            left = middle
        else:
            right = middle
    return best[1], best[2]


def blur_variant(rgb, box, residual, strength):
    result = rgb.copy()
    old = raster_values(rgb, box).astype(np.int16)
    change = np.rint(residual * strength).astype(np.int16)
    altered = old + change
    if altered.min() < 0 or altered.max() > 255:
        raise ValueError("A bounded convex low-pass update overflowed")
    raster_values(result, box)[:] = altered
    return result


def target_and_sham(source, target, protected, bounds, sigma):
    rgb = np.asarray(source)
    # Apply the filter only to the resampled photograph. The surrounding letterbox
    # is an input-layout artifact, so it must not bleed into either edited region.
    delta = np.zeros(rgb.shape, dtype=np.int16)
    blurred = source.crop(bounds).filter(ImageFilter.GaussianBlur(radius=sigma))
    raster_values(delta, bounds)[:] = np.asarray(blurred).astype(np.int16) - raster_values(rgb, bounds)
    w, h = target[2] - target[0], target[3] - target[1]
    feather = inward_feather(w, h)
    target_signal = raster_values(delta, target) * feather
    target_full = rms(np.rint(target_signal))
    if target_full < MIN_RMS:
        return None, {"failure": "target_rms_below_min", "target_full_rms": target_full}

    candidates = []
    for box in candidate_boxes(protected, target, bounds):
        signal = raster_values(delta, box) * feather
        full = rms(np.rint(signal))
        distance = hypot(box[0] - target[0], box[1] - target[1])
        candidates.append((min(target_full, full), distance, box, full))
    if not candidates:
        return None, {"failure": "no_footprint_clear_of_annotations", "target_full_rms": target_full}
    candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    for desired, distance, sham, sham_full in candidates:
        if desired < max(MIN_RMS, MIN_TARGET_RETAINED * target_full):
            break
        sham_signal = raster_values(delta, sham) * feather
        target_strength, target_rms = match_strength(target_signal, desired)
        sham_strength, sham_rms = match_strength(sham_signal, desired)
        gap = abs(target_rms - sham_rms) / max(target_rms, sham_rms)
        if (target_strength < MIN_TARGET_RETAINED or target_rms < MIN_RMS or sham_rms < MIN_RMS
                or gap > MAX_DOSE_GAP):
            continue
        variants = (blur_variant(rgb, target, target_signal, target_strength),
                    blur_variant(rgb, sham, sham_signal, sham_strength))
        evidence = {"sham_roi_xyxy": sham, "candidate_count": len(candidates),
                    "target_full_rms": target_full, "sham_full_rms": sham_full,
                    "target_strength": target_strength, "sham_strength": sham_strength,
                    "target_rms": target_rms, "sham_rms": sham_rms, "relative_rms_gap": gap,
                    "center_distance_px": distance}
        return variants, evidence
    return None, {"failure": "no_rms_matched_annotation_free_sham", "candidate_count": len(candidates),
                  "target_full_rms": target_full, "max_common_rms": candidates[0][0]}


def inspect_candidate(old, source_root, ocr, offsets):
    item = deepcopy(old)
    item["raw"] = resolve_asset(item["raw"], source_root)
    for arm in item["arms"].values():
        arm["views"] = [resolve_asset(view, source_root) for view in arm["views"]]
    raw = read_rgb(item["raw"])
    context_spec = item["arms"]["context_sourcecrop"]["views"][0]
    if context_spec != item["arms"]["context_lowcrop"]["views"][0]:
        raise ValueError(f"Archived local context differs at {item['id']}")
    context = read_rgb(context_spec)
    parent = item["source_image_id"]
    frame_meta = ocr["imgs"][parent]
    if raw.size != (frame_meta["width"], frame_meta["height"]):
        raise ValueError(f"TextOCR frame differs at {parent}")
    annotation = ocr["anns"][item["ocr_annotation_id"]]
    if annotation["bbox"] != item["ocr_bbox_xywh"] or annotation["points"] != item["ocr_polygon_xy"]:
        raise ValueError(f"TextOCR target geometry differs at {item['id']}")
    annotations = [ocr["anns"][key] for key in ocr["imgToAnns"][parent]]
    attempts = [inspect_layout(item, raw, context, annotation, annotations, offset) for offset in offsets]
    eligible = [pair for pair in attempts if pair[0] is not None]
    if eligible:
        result, info = min(eligible, key=lambda pair: (-pair[1]["target_rms"], pair[1]["center_distance_px"]))
        return result, {**info, "layouts": [note for _, note in attempts]}
    failure = Counter(info["failure"] for _, info in attempts).most_common(1)[0][0]
    return None, {"failure": failure, "layouts": [note for _, note in attempts]}


def inspect_layout(item, raw, context, annotation, annotations, offset):
    geometry = item["crop_status"]
    frame = raw.size
    word = box_from_xywh(annotation["bbox"])
    source_box = expanded_box(word, frame, offset)
    w, h = source_box[2] - source_box[0], source_box[3] - source_box[1]
    scale = SIDE / max(w, h)
    fit = (max(1, round(w * scale)), max(1, round(h * scale)))
    origin = tuple((SIDE - size) // 2 for size in fit)
    bounds = (*origin, origin[0] + fit[0], origin[1] + fit[1])
    target_float = project_box(word, source_box, fit, origin)
    extent = (target_float[2] - target_float[0], target_float[3] - target_float[1])
    sigma = max(1.0, min(extent) / 8)
    target = clip_box(integer_box(target_float), bounds)
    base = {"target_roi_xyxy": target, "target_bbox_projected_xyxy": target_float, "crop_offset_word_wh": offset,
            "sigma_receiver_px": sigma, "target_short_side_px": min(extent), "content_bounds_xyxy": bounds}
    if min(extent) < MIN_PROJECTED_SIDE:
        return None, {**base, "failure": "target_projection_below_min"}
    protected, projected = protected_mask(annotations, source_box, fit, origin, bounds)
    neighbors = [row for row in projected if row["id"] != annotation["id"]]
    if any(intersection_area(target, row["protected_roi_xyxy"]) > 0 for row in neighbors):
        return None, {**base, "failure": "target_touches_other_word"}

    low_box = tuple(value * geometry["context_fit_wh"][i % 2] / frame[i % 2]
                    + geometry["context_origin_xy"][i % 2] for i, value in enumerate(source_box))
    source = paste_crop(raw, fit, origin, source_box)
    low = paste_crop(context, fit, origin, low_box)
    if rgb_sha(low) == rgb_sha(source):
        return None, {**base, "failure": "same_source_and_low_rasters"}
    variants, evidence = target_and_sham(source, target, protected, bounds, sigma)
    result = {**base, **evidence, "projected_protected_words": projected}
    if variants is None:
        return None, result

    for variant, support in zip(variants, (target, evidence["sham_roi_xyxy"]), strict=True):
        change = np.any(variant != np.asarray(source), axis=2)
        count = int(change.sum())
        if count == 0 or count != int(raster_values(change, support).sum()):
            raise ValueError(f"Blur leaked outside its registered support at {item['id']}")
        result.setdefault("changed_pixels", []).append(count)
    item = {**item, "crop_normalized_xyxy": [value / frame[i % 2] for i, value in enumerate(source_box)],
            "historical_crop_status": geometry, "stroke_filter": result,
            "crop_status": {**geometry, "source_box": source_box, "context_box": low_box,
                            "crop_fit_wh": fit, "crop_origin_xy": origin, "crop_rgb_differs": True}}
    images = (low, source, *(Image.fromarray(array) for array in variants))
    return (item, images), result


def intersection_area(box, other):
    return (max(0, min(box[2], other[2]) - max(box[0], other[0]))
            * max(0, min(box[3], other[3]) - max(box[1], other[1])))


def materialize(output, item, images):
    directory = output / "images" / item["id"]
    directory.mkdir(parents=True)
    base = item["arms"]["context_sourcecrop"]
    specifications = {}
    for arm, image in zip(LOCAL, images, strict=True):
        path = directory / f"{arm}.png"
        image.save(path)
        view = {**base["views"][1], "path": str(path), "role": arm,
                "sha256": sha(path), "rgb_sha256": rgb_sha(image)}
        if rgb_sha(read_rgb(view)) != view["rgb_sha256"]:
            raise ValueError(f"Saved crop RGB differs at {item['id']}/{arm}")
        specifications[arm] = {**base, "views": [base["views"][0], view]}
    item["arms"].update(specifications)
    local_k = {item["arms"][arm]["actual_visual_k"] for arm in LOCAL}
    if len(local_k) != 1 or not 0 <= item["arms"]["native"]["actual_visual_k"] - min(local_k) <= 3:
        raise ValueError(f"Local arms violate the registered visual budget for {item['id']}")
    return item


def prepare(source, output, layout):
    source_freeze = verify_freeze(source.parent)
    ocr_sha = sha(OCR)
    if ocr_sha != OCR_SHA:
        raise ValueError("Pinned TextOCR annotation hash changed")
    ocr = read(OCR)
    items = read(source)["items"]
    if len(items) != 160 or len({row["parent"] for row in items}) != len(items):
        raise ValueError("Expected the 160 independently enrolled historical parents")
    candidates = [row for row in items if row["glyph_height_native"] < 12]
    if len(candidates) != 36 or any(row["source_box_review"]["decision"] != "accept" for row in candidates):
        raise ValueError("Expected all 36 blind-reviewed h<12 development candidates")
    ranks = {row["id"]: sha256((RANK_SALT + row["parent"]).encode()).hexdigest() for row in candidates}
    offsets = ((0.0, 0.0),)
    if layout == "shifted":
        offsets += ((-0.5, 0.0), (0.5, 0.0), (0.0, -0.5), (0.0, 0.5))
    attempted, staged = [], []
    for row in sorted(candidates, key=lambda item: ranks[item["id"]]):
        ready, info = inspect_candidate(row, source.parent, ocr, offsets)
        selected = ready is not None and len(staged) < PARENTS
        attempted.append({"id": row["id"], "parent": row["parent"], "height_band": row["height_band"],
                          "rank_sha256": ranks[row["id"]], "selected": selected, **info})
        if selected:
            staged.append(ready)
    output.mkdir(parents=True, exist_ok=False)
    script = Path(copy2(__file__, output / Path(__file__).name))
    rows = [materialize(output, item, images) for item, images in staged]
    manifest = output / "manifest.json"
    save(manifest, {"schema": 1, "study_kind": "textvqa_stroke_filter_20261202",
                    "source_manifest_path": str(source), "source_manifest_sha256": sha(source),
                    "source_freeze_sha256": source_freeze, "outcome_exposure": "already_exposed_development",
                    "items": rows})
    report = output / "report.json"
    save(report, {"candidate_parents": len(candidates), "requested_parents": PARENTS, "selected_parents": len(rows),
                  "eligible_parents": sum("failure" not in row for row in attempted),
                  "failures": dict(Counter(row["failure"] for row in attempted if "failure" in row)),
                  "criteria": {"physical_crop_expansion": EXPANSION, "minimum_projected_side_px": MIN_PROJECTED_SIDE,
                               "crop_offsets_word_wh": offsets,
                               "sigma_rule": "max(1.0, projected target shorter side / 8) receiver pixels",
                               "feather": "same translated integer rectangle, 2-pixel inward attenuation",
                               "filter_domain": "photo content with edge extension; excludes RGB128 letterbox",
                               "min_receiver_rms_gray_levels": MIN_RMS, "min_target_alpha": MIN_TARGET_RETAINED,
                               "max_relative_rms_gap": MAX_DOSE_GAP, "rank_salt": RANK_SALT},
                  "historical_qa_read": False, "new_model_requests": 0, "textocr_sha256": ocr_sha,
                  "neighborhood_scope": "sham footprint is outside all TextOCR annotations, with a one-pixel margin",
                  "candidates": attempted})
    assets = {Path(item["raw"]["path"]) for item in rows}
    assets.update(Path(view["path"]) for item in rows for arm in item["arms"].values() for view in arm["views"])
    files = (script, source, source.parent / "freeze.json", OCR, manifest, report, *sorted(assets))
    save(output / "freeze.json", {"files": [pin(path) for path in files]})
    print(verify_freeze(output), report, f"selected={len(rows)}/{len(candidates)}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--layout", choices=("centered", "shifted"), default="centered")
    args = parser.parse_args()
    prepare(args.source.resolve(strict=True), args.output.resolve(), args.layout)


if __name__ == "__main__":
    main()
