"""Compare spatially smooth and fine components of the paired source RGB difference."""

import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np
from PIL import Image

from scripts.rres_natural_readout.pixel_probe import (
    HEIGHT, MAX_WIDTH, PADDING, RECOGNIZER_SHA, crop_coordinates, exact, load_recognizer, paired, transcribe,
)
from scripts.rres_repair.common import read, save, sha


SIGMA = 1.0
RADIUS = 4
DOSE_TOLERANCE = .01
ARMS = ("same_pixels", "source", "smooth", "fine", "smooth_matched", "fine_matched")


def lowpass(residual):
    coordinates = np.arange(-RADIUS, RADIUS + 1, dtype=np.float32)
    weights = np.exp(-.5 * (coordinates / SIGMA) ** 2)
    weights /= weights.sum()
    current = residual
    for axis in (0, 1):
        padding = [(0, 0)] * 3
        padding[axis] = (RADIUS, RADIUS)
        padded = np.pad(current, padding, mode="symmetric")
        filtered = np.zeros_like(current)
        for offset, weight in enumerate(weights):
            view = [slice(None)] * 3
            view[axis] = slice(offset, offset + current.shape[axis])
            filtered += weight * padded[tuple(view)]
        current = filtered
    return current


def rms(values):
    return float(np.sqrt(np.mean(np.square(values), dtype=np.float64)))


def composite(base, residual, scale):
    return np.clip(np.rint(base + scale * residual), 0, 255).astype(np.uint8)


def relative_mismatch(values):
    return (max(values) - min(values)) / max(values) if max(values) else 0.0


def matched_composites(base, parts):
    raw = [rms(residual) for residual in parts]
    target = min(raw)
    initial = [target / residual_rms if residual_rms else 0.0 for residual_rms in raw]
    scales = initial.copy()
    crops = [composite(base, part, scale) for part, scale in zip(parts, scales, strict=True)]
    first_effective = [rms(crop.astype(np.float32) - base) for crop in crops]
    effective = first_effective.copy()
    if relative_mismatch(effective) > DOSE_TOLERANCE:
        high = int(np.argmax(effective))
        destination = min(effective)
        lower, upper = 0.0, scales[high]
        # Realized crop RMS is monotone for a fixed direction as scale increases.
        best = (crops[high], scales[high], effective[high])
        if destination < abs(best[2] - destination):
            best = (base.astype(np.uint8), 0.0, 0.0)
        for _ in range(14):
            scale = (lower + upper) / 2
            candidate = composite(base, parts[high], scale)
            dose = rms(candidate.astype(np.float32) - base)
            if abs(dose - destination) < abs(best[2] - destination):
                best = (candidate, scale, dose)
            if max(best[2], destination) and relative_mismatch([best[2], destination]) <= DOSE_TOLERANCE:
                break
            if dose < destination:
                lower = scale
            else:
                upper = scale
        crops[high], scales[high], effective[high] = best
    return crops, {"raw_component_rms": dict(zip(("smooth", "fine"), raw, strict=True)),
                    "min_raw_rms": target, "raw_min_scales": initial, "raw_min_effective_rms": first_effective,
                    "final_scales": scales, "final_effective_rms": effective,
                    "raw_min_relative_mismatch": relative_mismatch(first_effective),
                    "final_relative_mismatch": relative_mismatch(effective),
                    "matched_nonzero": min(effective) > 0 and relative_mismatch(effective) <= DOSE_TOLERANCE}


def raster(manifest, view):
    path = manifest.parent / view["path"]
    if sha(path) != view["sha256"]:
        raise ValueError(f"Frozen RGB file changed: {path}")
    with Image.open(path) as image:
        if image.mode != "RGB" or list(image.size) != view["wh"]:
            raise ValueError(f"Expected materialized RGB: {path}")
        return np.array(image)


def summarize(rows):
    values = {arm: [row["views"][arm]["exact"] for row in rows] for arm in ARMS}
    cofixes = [i for i in range(len(rows)) if values["source"][i] and not values["same_pixels"][i]]
    pairs = [(arm, "same_pixels") for arm in ARMS[1:]]
    pairs.extend((arm, "source") for arm in ARMS[2:])
    pairs.extend([("fine", "smooth"), ("fine_matched", "smooth_matched")])
    mismatch = np.array([row["dose"]["final_relative_mismatch"] for row in rows])
    initial = np.array([row["dose"]["raw_min_relative_mismatch"] for row in rows])
    matched = [i for i, row in enumerate(rows) if row["dose"]["matched_nonzero"]]
    sensitivity = (paired([values["fine_matched"][i] for i in matched], [values["smooth_matched"][i] for i in matched])
                   if matched else None)
    return {"n": len(rows), "correct": {k: sum(v) for k, v in values.items()},
            "contrasts": {f"{a}_minus_{b}": paired(values[a], values[b]) for a, b in pairs},
            "source_repairs": len(cofixes), "source_repairs_retained": {arm: sum(values[arm][i] for i in cofixes)
                                                                      for arm in ARMS[2:]},
            "both_unmatched_parts_correct_on_source_repairs": sum(values["smooth"][i] and values["fine"][i]
                                                                  for i in cofixes),
            "neither_unmatched_part_correct_on_source_repairs": sum(not (values["smooth"][i] or values["fine"][i])
                                                                    for i in cofixes),
            "dose": {"nonzero_matched": len(matched), "max_final_mismatch": float(mismatch.max()),
                     "median_final_mismatch": float(np.median(mismatch)), "median_raw_min_mismatch": float(np.median(initial)),
                     "raw_min_over_tolerance": int(np.sum(initial > DOSE_TOLERANCE)),
                     "final_over_tolerance": int(np.sum(mismatch > DOSE_TOLERANCE)),
                     "nonzero_matched_fine_minus_smooth": sensitivity}}


def run(manifest, previous, output):
    started = time.perf_counter()
    if output.exists():
        raise FileExistsError(f"Preserving the prior CPU diagnostic: {output}")
    items = read(manifest)["items"]
    reference = read(previous)
    old = {row["id"]: row for row in reference["rows"]}
    if (reference["manifest_sha256"] != sha(manifest) or reference["recognizer_sha256"] != RECOGNIZER_SHA
            or {item["id"] for item in items} != set(old) or len(items) != 128 or len(old) != len(items)
            or len({item["parent"] for item in items}) != len(items)
            or Counter(item["stratum"] for item in items) != {"small": 96, "guard": 32}):
        raise ValueError("Exposed OCR control roster or recognizer changed")
    recognizer = load_recognizer()
    input_name = recognizer.get_inputs()[0].name
    alphabet = [""] + recognizer.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    rows = []
    for item in items:
        uid = item["id"]
        b, c = (raster(manifest, item["views"][arm]) for arm in ARMS[:2])
        b_grid, c_grid = (item["views"][arm]["grid"] for arm in ARMS[:2])
        box = crop_coordinates(item, "same_pixels")
        if b.shape != c.shape or b_grid != c_grid or box != crop_coordinates(item, "source"):
            raise ValueError(f"Sources do not share the specified full grid and fixed crop: {uid}")
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Empty annotated crop: {uid}")
        scope = np.s_[y0:y1, x0:x1, :]
        delta = c.astype(np.float32) - b
        smooth = lowpass(delta)
        # Filtering acts on the full raster. Both pointwise composites are formed only
        # on the final shared crop, which is equivalent to cropping their full versions.
        parts = (smooth[scope], delta[scope] - smooth[scope])
        base = b[scope].astype(np.float32)
        if not np.array_equal(composite(base, parts[0] + parts[1], 1.0), c[scope]):
            raise ValueError(f"Filtered components failed to reconstruct C exactly: {uid}")
        full_parts = [composite(base, part, 1.0) for part in parts]
        matched_parts, dose = matched_composites(base, parts)
        crops = (b[scope], c[scope], *full_parts, *matched_parts)
        expected = exact(item["gold"])
        answers = {}
        views = {}
        for arm, crop in zip(ARMS, crops, strict=True):
            key = crop.tobytes()
            if key not in answers:
                answers[key] = (arm, transcribe(recognizer, input_name, alphabet, Image.fromarray(crop)))
            call_source, answer = answers[key]
            views[arm] = {"answer": answer, "exact": exact(answer) == expected,
                          "crop_xyxy": list(box), "first_identical_crop_arm": call_source,
                          "effective_rms_vs_b": rms(crop.astype(np.float32) - base)}
            if arm in ARMS[:2]:
                before = old[uid]["views"][arm]
                if {name: views[arm][name] for name in ("answer", "exact", "crop_xyxy")} != before:
                    raise ValueError(f"Baseline exact replay changed: {uid}/{arm}")
        rows.append({"id": uid, "parent": item["parent"], "stratum": item["stratum"],
                     "glyph_height_native": item["glyph_height_native"], "grid_thw": b_grid,
                     "dose": dose, "views": views})
    summary = {group: summarize([row for row in rows if group == "all" or row["stratum"] == group])
               for group in ("all", "small", "guard")}
    save(output, {"definition": "B at stock +18 grid, D=C-B, smooth=L=Gaussian(D), fine=H=D-L, "
                                "round to nearest even and clip once per pointwise composition.",
                  "hypotheses": {"fine": "fine residual carries recoverable edge and stroke structure that smooth alone misses",
                                 "smooth": "smooth residual changes contrast or registration sufficiently to drive recovery",
                                 "joint": "both components can contribute or depend on their combination"},
                  "evidence_scope": "Known TextOCR region on the same exposed 128-photo panel. PP-OCRv4 CPU transcribes the "
                                    "frozen crop and never sees the question or target. These are not Qwen QA or deployable input results.",
                  "protocol": {"sigma_high_grid_pixels": SIGMA, "Gaussian_radius": RADIUS, "boundary": "symmetric reflection",
                               "color_domain": "float32 RGB in native 8-bit intensity units, no channel smoothing",
                               "rms_matching": "Start with the smaller raw component RMS in the shared crop. If rounding or "
                                               "clipping yields unequal dose, shrink the stronger component further by fixed bisection. "
                                               "All rows count in the primary and matched-arm comparisons.",
                               "relative_rms_tolerance": DOSE_TOLERANCE, "roi_padding_height_fraction": PADDING,
                               "ocr_height": HEIGHT, "ocr_max_width": MAX_WIDTH},
                  "manifest_sha256": sha(manifest), "cpu_pixel_probe_sha256": sha(previous),
                  "script_sha256": sha(__file__), "recognizer_sha256": RECOGNIZER_SHA,
                  "baselines_exact_replay": True, "elapsed_seconds": time.perf_counter() - started,
                  "summary": summary, "rows": rows})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.manifest.resolve(), args.previous.resolve(), args.output.resolve()), flush=True)
