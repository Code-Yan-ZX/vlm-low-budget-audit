"""Separate carrier/surface coverage from automatic question-and-image localization."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter
import math
import re

import numpy as np
from PIL import Image

from scripts.rres_auto_roi import locator
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import operational_support_probe as support

RUN = support.ROOT / "cpu_operational_carrier_surface_20261202"
# Visual upper-bound supports specified on the already exposed originals.
# Each row has carrier, surface, same-size wrong-surface origin, wrong-carrier origin.
KNOWN = {
    24358: ((.130, .310, .553, .750), (.315, .451, .486, .598), (.160, .576), (.732, .451)),
    26232: ((.080, .145, .960, .755), (.320, .600, .780, .725), (.320, .220), (.025, .800)),
    24941: ((.397, .550, .582, .700), (.410, .556, .575, .619), (.410, .634), (.092, .628)),
    14614: ((.337, .078, .475, .816), (.342, .380, .472, .562), (.342, .600), (.120, .290)),
    12248: ((.190, .360, .680, .890), (.442, .595, .661, .807), (.208, .455), (.000, .135)),
    11894: ((.036, .407, .513, .913), (.102, .530, .405, .700), (.102, .720), (.643, .500)),
    18735: ((.642, .076, .849, .463), (.651, .320, .840, .446), (.651, .100), (.805, .025)),
    21183: ((.852, .322, 1.00, .850), (.858, .473, 1.00, .652), (.858, .668), (.377, .448)),
    16679: ((.001, .002, .502, .999), (.020, .821, .481, .995), (.020, .112), (.520, .821)),
    28635: ((.130, .330, .359, .554), (.216, .358, .355, .523), (.132, .339), (.596, .500)),
}
REQUIREMENTS = {"reachable_repairs": 6, "selected_repairs": 5, "max_median_ms": 55}


def section(box, start, end):
    x, y, right, bottom = box
    height = bottom - y
    return (x, y + start * height, right, y + end * height)


def proportions(box, wh):
    return tuple(min(1., max(0., value / wh[i % 2])) for i, value in enumerate(box))


def to_px(box, wh):
    return tuple(round(value * wh[i % 2]) for i, value in enumerate(box))


def same_size(box, point, wh):
    left, top = to_px(point, wh)
    width, height = box[2] - box[0], box[3] - box[1]
    left, top = min(left, wh[0] - width), min(top, wh[1] - height)
    return left, top, left + width, top + height


def component_boxes(cv, mask):
    _, _, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    return [(int(x), int(y), int(w), int(h), int(n)) for x, y, w, h, n in stats[1:]]


def structural_window(cv, image, question):
    """Return a support based on screen geometry, seams, color, or bottle shape."""
    question = question.lower()
    if re.search(r"\b(tv|television|monitor)\b", question):
        feature = "screen_bezel"
    elif "poster" in question and "bottom" in question and re.search(r"\b(left|right)\b", question):
        feature = "poster_footer"
    elif "yellow" in question and "arm" in question:
        feature = "yellow_boom"
    elif "wine" in question and "label" in question:
        feature = "bottle_label"
    else:
        return None, "unsupported_question"
    probe = image.copy()
    probe.thumbnail((320, 320), Image.Resampling.BILINEAR)
    raster = np.asarray(probe)
    h, w = raster.shape[:2]
    gray = cv.cvtColor(raster, cv.COLOR_RGB2GRAY)
    options = []
    if feature == "screen_bezel":
        edges = cv.Canny(cv.GaussianBlur(gray, (5, 5), 0), 35, 105)
        contours, _ = cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            shape = cv.approxPolyDP(contour, .025 * cv.arcLength(contour, True), True)
            x, y, dx, dy = cv.boundingRect(shape)
            size = dx * dy / (w * h)
            solidity = cv.contourArea(shape) / (dx * dy)
            if len(shape) == 4 and cv.isContourConvex(shape) and .025 <= size <= .62 and solidity >= .64:
                a, b, c, d = proportions((x + .16 * dx, y + .96 * dy, x + .84 * dx, y + 1.23 * dy), (w, h))
                options.append((size * solidity, (a, b, c, d)))
    elif feature == "poster_footer":
        dx = np.mean(np.abs(np.diff(raster.astype(np.float32), axis=1)), axis=(0, 2))
        lo, hi = int(.32 * w), int(.68 * w)
        split = lo + int(np.argmax(dx[lo:hi]))
        if dx[split] >= 12:
            left, right = (.0, (split + 1) / w) if re.search(r"\bleft\b", question) else ((split + 1) / w, 1.)
            options.append((float(dx[split]), (left, .82, right, 1.)))
    elif feature == "yellow_boom":
        hsv = cv.cvtColor(raster, cv.COLOR_RGB2HSV)
        mask = cv.inRange(hsv, np.array([18, 90, 90]), np.array([43, 255, 255]))
        closed = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        for x, y, dx, dy, n in component_boxes(cv, closed):
            if dx >= .07 * w and dy >= .045 * h and n >= .0015 * w * h and y + dy / 2 < .8 * h:
                box = proportions((x - .06 * dx, y - .06 * dy, x + 1.06 * dx, y + 1.06 * dy), (w, h))
                options.append((n * (1.2 - (y + dy / 2) / h), box))
    elif feature == "bottle_label":
        mask = np.where(gray < 62, 255, 0).astype(np.uint8)
        closed = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((max(3, round(.21 * h)), 3), np.uint8))
        for x, y, dx, dy, n in component_boxes(cv, closed):
            if dy >= .30 * h and .045 * w <= dx <= .27 * w and dy / dx >= 1.6:
                box = proportions((x, y, x + dx, y + dy), (w, h))
                options.append((dy * n / max(dx, 1), section(box, .39, .70)))
    return (max(options)[1], feature) if options else (None, "unsupported_image_structure")


def redacted_inputs(out):
    manifest = read(support.MANIFEST)
    old = read(support.QUALITY)
    if sha(support.MANIFEST) != support.MANIFEST_SHA or old["audit"]["manifest_sha256"] != support.MANIFEST_SHA:
        raise ValueError("Exposed manifest or scores are out of sync")
    repairs = {row["id"] for row in old["quality"]["rows"]
               if row["consensus"]["context_sourcecrop"] > row["consensus"]["question_uniform118"]}
    if repairs != {f"TextVQA_TRAIN_{key}" for key in KNOWN}:
        raise ValueError("The exposed ten-case roster changed")
    rows = []
    for row in manifest["items"]:
        arms = row["arms"]
        rows.append({"id": row["id"], "question": row["question"], "raw": row["raw"],
                     "development_repair": row["id"] in repairs,
                     "native_k": arms["native"]["actual_visual_k"],
                     "two_image_k": arms["context_sourcecrop"]["actual_visual_k"],
                     "two_image_grid_thw": arms["context_sourcecrop"]["grid_thw"]})
    save(out, {"schema": 1, "population": "exposed development panel",
               "source_sha256": support.MANIFEST_SHA, "items": rows})


def trace(detector, image, coords, hints):
    wh = image.size
    if not (0 <= coords[0] < coords[2] <= wh[0] and 0 <= coords[1] < coords[3] <= wh[1]):
        raise ValueError(f"Invalid detector support: {coords}/{wh}")
    view = image.crop(coords)
    if max(view.size) < locator.THUMBNAIL_EDGE:
        factor = locator.THUMBNAIL_EDGE / max(view.size)
        view = view.resize(tuple(max(1, round(side * factor)) for side in view.size), Image.Resampling.BICUBIC)
    ranked, chosen, reason, margin, thumb_wh = support.proposal_trace(detector, view, hints)
    return {"source_window_xyxy": coords, "thumbnail_wh": thumb_wh, "reason": reason, "margin": margin,
            "candidates": [support.mapped_roi(row["roi"], coords, wh) for row in ranked],
            "chosen": support.mapped_roi(chosen, coords, wh) if chosen is not None else None, "detector_calls": 1}


def predict(inputs, output):
    source = read(inputs)
    detector = locator.Locator()
    rows = []
    for row in source["items"]:
        started = perf_counter()
        with Image.open(support.MANIFEST.parent / row["raw"]["path"]) as original:
            image = original.convert("RGB")
        decode_ms = 1000 * (perf_counter() - started)
        wh = image.size
        if list(wh) != row["raw"]["wh"]:
            raise ValueError(f"Frozen source size changed: {row['id']}")
        hints = locator.question_hints(row["question"])
        local_hints = {**hints, "x": None, "y": None}
        started = perf_counter()
        full = trace(detector, image, (0, 0, *wh), hints)
        full["wall_ms"] = decode_ms + 1000 * (perf_counter() - started)
        started = perf_counter()
        window, feature = structural_window(detector.cv2, image, row["question"])
        if window is None:
            structural = {"detector_calls": 0, "candidates": [], "chosen": None, "reason": feature}
        else:
            structural = trace(detector, image, to_px(window, wh), local_hints)
        structural.update({"feature": feature, "wall_ms": decode_ms + 1000 * (perf_counter() - started)})
        arms = {"full": full, "structure": structural}
        effective = "structure" if window is not None else "full"
        arms["structure_or_full"] = {**arms[effective], "uses": effective}
        if window is None:
            arms["structure_or_full"]["wall_ms"] += structural["wall_ms"] - decode_ms
        if row["development_repair"]:
            case = int(row["id"].rsplit("_", 1)[1])
            carrier, surface, wrong_surface, wrong_carrier = KNOWN[case]
            surface_px = to_px(surface, wh)
            windows = {"known_carrier": to_px(carrier, wh), "known_surface": surface_px,
                       "wrong_surface": same_size(surface_px, wrong_surface, wh),
                       "wrong_carrier": same_size(surface_px, wrong_carrier, wh)}
            cx0, cy0, cx1, cy1 = windows["known_carrier"]
            for name in ("known_surface", "wrong_surface"):
                x0, y0, x1, y1 = windows[name]
                if not (cx0 <= x0 < x1 <= cx1 and cy0 <= y0 < y1 <= cy1):
                    raise ValueError(f"Surface has left its hand-set carrier: {row['id']}/{name}")
            for arm, coords in windows.items():
                started = perf_counter()
                arms[arm] = trace(detector, image, coords, local_hints)
                arms[arm]["wall_ms"] = decode_ms + 1000 * (perf_counter() - started)
            if len({tuple(arms[key]["thumbnail_wh"]) for key in ("known_surface", "wrong_surface", "wrong_carrier")}) != 1:
                raise ValueError("Matched surface supports have different detector grids")
        rows.append({"id": row["id"], "image_wh": wh, "native_k": row["native_k"],
                     "two_image_k": row["two_image_k"], "two_image_grid_thw": row["two_image_grid_thw"], "arms": arms})
    save(output, {"schema": 1, "input_sha256": sha(inputs), "detector": detector.metadata, "items": rows})


def score(predictions, freeze, output):
    frozen = verify_freeze(freeze)
    manifest = {row["id"]: row for row in read(support.MANIFEST)["items"]}
    packets = read(predictions)
    records = []
    for row in packets["items"]:
        gold = manifest[row["id"]]["bbox_normalized_xyxy"]
        wh = row["image_wh"]
        if row["two_image_k"] > row["native_k"] or row["two_image_grid_thw"][1] != [1, 8, 8]:
            raise ValueError("Projected Qwen receiving budget changed")
        arms = {}
        for arm, data in row["arms"].items():
            trace = [support.assess(roi, gold, wh) for roi in data["candidates"]]
            chosen = support.assess(data["chosen"], gold, wh) if data["chosen"] is not None else None
            arms[arm] = {"proposed": any(candidate["usable"] for candidate in trace), "selected": chosen,
                         "detector_calls": data["detector_calls"], "reason": data["reason"],
                         "wall_ms": data["wall_ms"], "fallback": "native" if chosen is None else None}
        records.append({"id": row["id"], "repair_panel": "known_surface" in arms, "arms": arms})
    groups = {}
    for group, records_subset in (("all_exposed", records), ("historical_oracle_repairs", [row for row in records if row["repair_panel"]])):
        summary = {}
        for name in records_subset[0]["arms"].keys() & set.intersection(*(set(row["arms"]) for row in records_subset)):
            selected = [row["arms"][name] for row in records_subset]
            latency = [item["wall_ms"] for item in selected]
            active = [item["wall_ms"] for item in selected if item["detector_calls"]]
            summary[name] = {"parents": len(selected), "reachable": sum(item["proposed"] for item in selected),
                             "usable_chosen": sum(bool(item["selected"] and item["selected"]["usable"]) for item in selected),
                             "activated": len(active), "selected_crop": sum(item["selected"] is not None for item in selected),
                             "median_ms": float(np.median(latency)), "p95_ms": float(np.quantile(latency, .95)),
                             "active_median_ms": float(np.median(active)) if active else None,
                             "reasons": dict(Counter(item["reason"] for item in selected))}
        groups[group] = summary
    gate = {}
    for name, row in groups["historical_oracle_repairs"].items():
        gate[name] = (row["reachable"] >= REQUIREMENTS["reachable_repairs"] and
                      row["usable_chosen"] >= REQUIREMENTS["selected_repairs"] and
                      row["median_ms"] < REQUIREMENTS["max_median_ms"])
    save(output, {"schema": 1, "prediction_freeze_sha256": frozen, "predictions_sha256": sha(predictions),
                  "target_source_sha256": support.MANIFEST_SHA, "thresholds": REQUIREMENTS,
                  "summary": groups, "passes": gate, "items": records,
                  "notes": {"known_surface": "Hand-specified exposed support; wrong-carrier controls match physical area but in some images use a foil region without a second object of the same class.",
                            "automatic": "Structure rules were formulated after viewing exposed cases. Runtime input is only original question and image. Structure-or-full is a coverage diagnostic; no answer generation.",
                            "latency": "Local open/RGB decode, support/resize, detector and proposal selection on shared CPU.",
                            "budget": "Frozen whole context + one 112 pixel ROI if selected, native R-res otherwise."}})
    print(groups, gate, output, flush=True)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "predict_inputs.json"
    predictions = out / "predictions.json"
    redacted_inputs(inputs)
    predict(inputs, predictions)
    files = (inputs, predictions, Path(__file__).resolve())
    save(out / "freeze.json", {"schema": 1, "files": [
        {"path": str(p), "size": p.stat().st_size, "sha256": sha(p)} for p in files]})
    score(predictions, out, out / "report.json")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RUN)
    run(parser.parse_args().out_dir.resolve())
