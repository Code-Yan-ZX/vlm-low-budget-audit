"""Conservative blank-border removal and matched native Qwen resolutions."""

from __future__ import annotations

from collections.abc import Callable
import math

import numpy as np
from PIL import Image

from scripts.rres_repair.common import MAX_PIXELS, MIN_PIXELS


FACTOR = 28
TOKEN_AREA = FACTOR**2
WHITE_MIN = 243
WHITE_SPREAD = 10
MAX_SCAN_PIXELS = 8_388_608
MAX_NATIVE_ASPECT = 200
ACTIONS = ("rres20", "uniform106", "uniform85", "trim106", "trim85")


def detect_blank_border(rgb: Image.Image) -> dict:
    """Retain the padded bounding box of every nonblank pixel in source RGB."""
    if rgb.mode != "RGB":
        raise ValueError("Blank trim requires the same RGB conversion as the native image loader")
    w, h = rgb.size
    if w < 1 or h < 1:
        raise ValueError("Empty source image")
    pad_x, pad_y = (w + 49) // 50, (h + 49) // 50
    full = [0, 0, w, h]
    out = {
        "source_wh": [w, h], "bbox": full, "content_bbox": None, "candidate_bbox": None,
        "detected": False, "removed_fraction": 0.0, "potential_removed_fraction": 0.0,
        "padding_xy": [pad_x, pad_y], "scanned_pixels": 0,
    }
    if w * h > MAX_SCAN_PIXELS:
        return out | {"reason": "scan_limit"}

    r, g, b = np.asarray(rgb).transpose(2, 0, 1)
    minimum = np.minimum(np.minimum(r, g), b)
    maximum = np.maximum(np.maximum(r, g), b)
    nonblank = (minimum < WHITE_MIN) | ((maximum - minimum) > WHITE_SPREAD)
    rows = np.flatnonzero(nonblank.any(axis=1))
    out["scanned_pixels"] = w * h
    if not rows.size:
        return out | {"reason": "all_blank"}
    columns = np.flatnonzero(nonblank.any(axis=0))

    x0, y0, x1, y1 = int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1
    out["content_bbox"] = [x0, y0, x1, y1]
    a, b, c, d = max(0, x0 - pad_x), max(0, y0 - pad_y), min(w, x1 + pad_x), min(h, y1 + pad_y)
    crop_w, crop_h = c - a, d - b
    cropped_away = w * h - crop_w * crop_h
    out["candidate_bbox"] = [a, b, c, d]
    out["potential_removed_fraction"] = cropped_away / (w * h)
    if 100 * cropped_away < 12 * w * h:
        return out | {"reason": "insufficient_blank_area"}
    if max(crop_w, crop_h) > MAX_NATIVE_ASPECT * min(crop_w, crop_h):
        return out | {"reason": "unsupported_crop_aspect"}
    return out | {"bbox": out["candidate_bbox"], "detected": True, "reason": "trimable",
                  "removed_fraction": out["potential_removed_fraction"]}


def _geometry(resize: Callable, box: list[int], requested: int) -> dict | None:
    x0, y0, x1, y1 = box
    pixels = requested * TOKEN_AREA
    h, w = resize(y1 - y0, x1 - x0, factor=FACTOR, min_pixels=pixels, max_pixels=pixels)
    if min(w, h) < FACTOR or w % FACTOR or h % FACTOR or max(w, h) > MAX_NATIVE_ASPECT * min(w, h):
        return None
    return {"pixels": pixels, "requested_k": requested, "wh": [w, h], "actual_k": w * h // TOKEN_AREA,
            "bbox": box, "trim_applied": False, "match_delta_k": 0, "fallback_reason": None}


def _match_crop(resize: Callable, crop_box: list[int], reference: dict) -> tuple[dict, dict]:
    # Input min/max refers to the requested budget. Match the realized grid,
    # whose count varies with aspect and rounding even at an identical request.
    ref_k = reference["actual_k"]
    tolerance = max(4, (3 * ref_k) // 100)
    baseline = reference["requested_k"]
    radius = max(32, math.ceil(0.15 * ref_k))
    best = None
    for distance in range(radius + 1):
        for requested in ((baseline,) if distance == 0 else (baseline - distance, baseline + distance)):
            if requested < 1:
                continue
            trial = _geometry(resize, crop_box, requested)
            if trial is None:
                continue
            deviation = trial["actual_k"] - ref_k
            rank = (abs(deviation), deviation > 0, distance, requested)
            if best is None or rank < best[0]:
                best = rank, trial, deviation
            if deviation == 0:
                break
        if best and best[0][0] == 0:
            break

    match = {"reference_k": ref_k, "tolerance_k": tolerance, "search_radius_k": radius}
    if best is not None:
        _, trial, deviation = best
        match |= {"closest_k": trial["actual_k"], "closest_requested_k": trial["requested_k"],
                  "closest_delta_k": deviation}
        if abs(deviation) <= tolerance:
            return trial | {"trim_applied": True, "match_delta_k": deviation}, match
    reason = "no_matched_native_grid" if best is not None else "no_legal_crop_grid"
    return reference | {"fallback_reason": reason}, match


def plan_geometry(smart_resize: Callable, rgb: Image.Image, *, detection: dict | None = None) -> dict:
    """Plan native full-frame references, conditionally matched crops, and a policy."""
    detected = detect_blank_border(rgb) if detection is None else detection
    w, h = rgb.size
    if rgb.mode != "RGB" or detected["source_wh"] != [w, h]:
        raise ValueError("Blank-border geometry does not belong to this RGB resource")
    base_h, base_w = smart_resize(h, w, factor=FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    full_count = base_h * base_w // TOKEN_AREA
    rres_count = (full_count + 4) // 5
    requests = {"rres20": rres_count, "uniform106": math.ceil(1.06 * rres_count),
                "uniform85": math.ceil(0.85 * rres_count)}
    full = [0, 0, w, h]
    actions = {arm: _geometry(smart_resize, full, k) for arm, k in requests.items()}
    if any(plan is None for plan in actions.values()):
        raise ValueError("A required uncropped action has no legal native grid")

    matches = {}
    for arm, ref in (("trim106", "uniform106"), ("trim85", "uniform85")):
        reference = actions[ref]
        if detected["detected"]:
            actions[arm], matches[arm] = _match_crop(smart_resize, detected["bbox"], reference)
        else:
            actions[arm] = reference | {"fallback_reason": detected["reason"]}
            matches[arm] = None

    trim = actions["trim85"]
    uniform = actions["uniform106"]
    x0, y0, x1, y1 = trim["bbox"]
    sampling = [min(1.0, actual / source) for actual, source in zip(trim["wh"], (x1 - x0, y1 - y0))]
    baseline = [min(1.0, actual / source) for actual, source in zip(uniform["wh"], (w, h))]
    ratios = [after / before for after, before in zip(sampling, baseline)]
    eligible = trim["trim_applied"] and trim["actual_k"] < uniform["actual_k"] and min(ratios) >= 0.98
    return {"trim": detected, "actions": actions, "matches": matches,
            "adaptive_action": "trim85" if eligible else "uniform106", "adaptive_eligible": eligible,
            "sampling_ratio_xy": ratios, "trim85_sampling_xy": sampling, "uniform106_sampling_xy": baseline}
