"""Test phase-folded and pixel-registered RGB transport at the native grid."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import time

import numpy as np
from PIL import Image

from scripts.rres_natural_readout.pixel_probe import RECOGNIZER_SHA, crop_coordinates, exact, load_recognizer, paired, transcribe
from scripts.rres_natural_readout.source_residual_probe import composite, matched_composites, raster, rms
from scripts.rres_repair.common import read, save, sha


PATCH = 14
ARMS = ("native", "fold", "registered", "fold_matched", "registered_matched")


def resize_axis(values, count, axis):
    """Integrate each uniform destination footprint using exact integer interval edges."""
    source_count = values.shape[axis]
    left = np.arange(count, dtype=np.int64) * source_count
    right = left + source_count
    first = left // count
    last = (right - 1) // count
    result_shape = list(values.shape)
    result_shape[axis] = count
    weight_shape = [1] * values.ndim
    weight_shape[axis] = count
    result = np.zeros(result_shape, dtype=np.float32)
    total = np.zeros(count, dtype=np.int64)
    for j in range(int((last - first).max()) + 1):
        cell = np.minimum(first + j, source_count - 1)
        begin = cell * count
        # Trailing absent neighbors must not repeat the clipped last source index.
        overlap = np.where(first + j <= last,
                           np.maximum(0, np.minimum(right, begin + count) - np.maximum(left, begin)), 0)
        total += overlap
        weight = (overlap / source_count).astype(np.float32).reshape(weight_shape)
        result += np.take(values, cell, axis=axis) * weight
    if np.any(total != source_count):
        raise RuntimeError("Destination footprints did not receive unit mass")
    return result


def transport(residual, shape, *, fold):
    height, width, channels = shape
    if (channels != 3 or residual.shape[-1] != 3 or any(d % PATCH for d in (*shape[:2], *residual.shape[:2]))
            or height > residual.shape[0] or width > residual.shape[1]):
        raise ValueError("Expected exact high/native RGB patch geometries")
    if not fold:
        return resize_axis(resize_axis(residual, height, 0), width, 1)
    high_h, high_w = residual.shape[:2]
    slots = residual.reshape(high_h // PATCH, PATCH, high_w // PATCH, PATCH, channels)
    rows = resize_axis(slots, height // PATCH, 0)
    return resize_axis(rows, width // PATCH, 2).reshape(shape)


def applied_stats(base, residual, crop):
    rounded = np.rint(base + residual)
    clipping = (rounded < 0) | (rounded > 255)
    realized = np.clip(rounded, 0, 255) - base
    return {"raw_full_rms": rms(residual), "effective_full_rms": rms(realized),
            "full_clipped_fraction": float(np.mean(clipping)), "crop_clipped_fraction": float(np.mean(clipping[crop]))}


def group_summary(rows):
    vectors = {arm: [row["views"][arm]["exact"] for row in rows] for arm in ARMS}
    pairs = ([(arm, "native") for arm in ARMS[1:]]
             + [("registered", "fold"), ("registered_matched", "fold_matched")])
    matched = [row for row in rows if row["dose"]["matched_nonzero"]]
    median_fields = ("crop_effective_rms", "crop_clipped_fraction", "raw_full_rms", "effective_full_rms", "full_clipped_fraction")
    return {"n": len(rows), "correct": {arm: sum(values) for arm, values in vectors.items()},
            "contrasts": {f"{a}_minus_{b}": paired(vectors[a], vectors[b]) for a, b in pairs},
            "median_numerics": {arm: {key: float(np.median([row["views"][arm][key] for row in rows]))
                                      for key in median_fields if key in rows[0]["views"][arm]} for arm in ARMS[1:]},
            "dose": {"within_tolerance": len(matched),
                     "max_relative_mismatch": max(row["dose"]["final_relative_mismatch"] for row in rows),
                     "median_relative_mismatch": float(np.median([row["dose"]["final_relative_mismatch"] for row in rows])),
                     "median_scales_fold_registered": np.median([row["dose"]["final_scales"] for row in rows], axis=0).tolist(),
                     "within_tolerance_registered_minus_fold": paired(
                         [row["views"]["registered_matched"]["exact"] for row in matched],
                         [row["views"]["fold_matched"]["exact"] for row in matched]) if matched else None}}


def run(manifest, previous, output):
    started = time.perf_counter()
    if output.exists():
        raise FileExistsError(f"Use a new independent output: {output}")
    items = read(manifest)["items"]
    old = read(previous)
    prior = {row["id"]: row["views"]["native"] for row in old["rows"]}
    if (old["manifest_sha256"] != sha(manifest) or old["recognizer_sha256"] != RECOGNIZER_SHA
            or {item["id"] for item in items} != prior.keys() or len(items) != 128 or len(prior) != 128
            or len({item["parent"] for item in items}) != 128
            or Counter(item["stratum"] for item in items) != {"small": 96, "guard": 32}):
        raise ValueError("Frozen OCR baseline, roster or recognizer changed")
    recognizer = load_recognizer()
    input_name = recognizer.get_inputs()[0].name
    alphabet = [""] + recognizer.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    rows = []
    for item in items:
        uid = item["id"]
        view = item["views"]
        a, b, c = (raster(manifest, view[arm]) for arm in ("native", "same_pixels", "source"))
        if b.shape != c.shape or view["same_pixels"]["grid"] != view["source"]["grid"]:
            raise ValueError(f"The two high-grid sources differ in shape: {uid}")
        if any(raster_image.shape[:2] != tuple(axis * PATCH for axis in view[arm]["grid"][1:])
               for raster_image, arm in ((a, "native"), (b, "same_pixels"), (c, "source"))):
            raise ValueError(f"Patch grid and RGB raster disagree: {uid}")
        box = crop_coordinates(item, "native")
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Empty fixed native crop: {uid}")
        crop = np.s_[y0:y1, x0:x1, :]
        base = a.astype(np.float32)
        residual = c.astype(np.float32) - b
        full = [transport(residual, a.shape, fold=fold) for fold in (True, False)]
        parts = [array[crop] for array in full]
        applied = {arm: applied_stats(base, value, crop) for arm, value in zip(ARMS[1:3], full, strict=True)}
        matched, dose = matched_composites(base[crop], parts)
        dose["raw_component_rms"] = dict(zip(("fold", "registered"), dose["raw_component_rms"].values(), strict=True))
        crops = [a[crop], *(composite(base[crop], residual, 1.0) for residual in parts), *matched]
        used_parts = [(part, 1.0) for part in parts] + list(zip(parts, dose["final_scales"], strict=True))
        cache, outputs = {}, {}
        for arm, ready, part in zip(ARMS, crops, [None, *used_parts], strict=True):
            payload = ready.tobytes()
            if payload not in cache:
                cache[payload] = transcribe(recognizer, input_name, alphabet, Image.fromarray(ready))
            answer = cache[payload]
            outputs[arm] = {"answer": answer, "exact": exact(answer) == exact(item["gold"]), "crop_xyxy": list(box)}
            if part is not None:
                residual_crop, scale = part
                rounded = np.rint(base[crop] + scale * residual_crop)
                outputs[arm].update(applied.get(arm, {}), crop_effective_rms=rms(ready.astype(np.float32) - base[crop]),
                                    crop_clipped_fraction=float(np.mean((rounded < 0) | (rounded > 255))))
        if outputs["native"] != prior[uid]:
            raise ValueError(f"Exact stock A OCR replay changed: {uid}")
        rows.append({"id": uid, "parent": item["parent"], "stratum": item["stratum"], "dose": dose, "views": outputs})
    summary = {group: group_summary([row for row in rows if group == "all" or row["stratum"] == group])
               for group in ("all", "small", "guard")}
    save(output, {"scope": "Independent PP-OCRv4 on the annotated native-grid crop, existing exposed natural parents. "
                           "No Qwen run or automatic localization.",
                  "fold": "Normalized source-footprint overlap on physical patch grids, preserving 14x14 pixel slots.",
                  "registered": "Normalized source-footprint overlap directly on physical pixel grids.",
                  "input": "Materialized native A and same high-grid signed D=C−B in 8-bit RGB units; one clipping and rounding.",
                  "phase_caveat": "RGB-folding and transporting a linear shared patch projection commute in exact real "
                                  "arithmetic before clipping, pixel quantization, projection rounding and BF16 injection.",
                  "matching": "Native annotated crop RMS target is the minimum raw dose across arms followed by shrinking "
                              "the larger realized dose if rounding or clipping leaves a discrepancy over 1 percent.",
                  "original_A_exact_replay": True, "manifest_sha256": sha(manifest), "prior_ocr_sha256": sha(previous),
                  "recognizer_sha256": RECOGNIZER_SHA, "implementation_sha256": sha(__file__),
                  "elapsed_seconds": time.perf_counter() - started, "summary": summary, "rows": rows})
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.manifest.resolve(), args.previous.resolve(), args.output.resolve())
    print({group: record["correct"] for group, record in result.items()}, flush=True)
