"""Test cue-directed OCR detector support on the exposed 56-parent panel."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from scripts.rres_auto_roi import locator
from scripts.rres_natural_readout import data as pilot
from scripts.rres_repair.common import read, save, sha

ROOT = pilot.ROOT / "Qwen_vl/outputs/rres_roi_readout"
MANIFEST = ROOT / "cpu_operational_oracle_20261202/manifest.json"
QUALITY = ROOT / "operational_oracle_20261202_v2/analysis/report.json"
OUTPUT = ROOT / "cpu_operational_support_20261202/report.json"
MANIFEST_SHA = "86659ff2bc188e1c2b8c9a78c6ef246e4c8408c19286f6fece73fb386b67a02a"
WINDOW_FRACTION = .60
COVERAGE_MIN = .95
CROP_HEIGHT_MIN = 12
ARMS = ("full", "directed", "mirror")


def support(wh, hints, mirror=False):
    intervals = []
    for size, anchor in zip(wh, (hints["x"], hints["y"]), strict=True):
        if anchor is None or anchor == .5:
            intervals.append((0, size))
            continue
        extent = max(1, round(WINDOW_FRACTION * size))
        leading = (anchor < .5) != mirror
        intervals.append((0, extent) if leading else (size - extent, size))
    (left, right), (top, bottom) = intervals
    return (left, top, right, bottom)


def mapped_roi(roi, box, wh):
    left, top, right, bottom = box
    width, height = wh
    return [(left + roi[0] * (right - left)) / width, (top + roi[1] * (bottom - top)) / height,
            (left + roi[2] * (right - left)) / width, (top + roi[3] * (bottom - top)) / height]


def proposal_trace(detector, image, ranking_hints):
    thumbnail = locator._thumbnail(image, detector.cv2)
    height, width = thumbnail.shape[:2]
    rgb_to_bgr = thumbnail[..., ::-1].astype(np.float32) / 255
    normalized = (rgb_to_bgr - locator._MEAN) / locator._STD
    tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
    scores, = detector.session.run(None, {detector.input_name: tensor})
    if scores.shape != (1, 1, height, width) or not np.isfinite(scores).all():
        raise ValueError("The detector probability raster changed")
    spans = locator._components(scores[0, 0], detector.cv2)
    ranked = locator._candidate_scores(spans, (width, height), ranking_hints)
    top, reason, margin = locator._decide(ranked)
    return ranked, top, reason, margin, [width, height]


def assess(roi, gold, wh):
    x, y, right, bottom = roi
    gx, gy, gright, gbottom = gold
    common = max(0, min(right, gright) - max(x, gx)) * max(0, min(bottom, gbottom) - max(y, gy))
    coverage = common / ((gright - gx) * (gbottom - gy))
    crop_span = max((right - x) * wh[0], (bottom - y) * wh[1])
    output_height = (gbottom - gy) * wh[1] * 112 / crop_span
    return {"coverage": coverage, "projected_height_px": output_height,
            "usable": coverage >= COVERAGE_MIN and output_height >= CROP_HEIGHT_MIN}


def run_arm(detector, row, manifest, arm, hints, directional):
    if not hints["text_readout"] or (arm != "full" and not directional):
        return {"detector_calls": 0, "route": "native", "reason": "no_eligible_cue", "candidate_count": 0,
                "any_usable": False, "selected_usable": False, "elapsed_ms": None}
    start = perf_counter()
    with Image.open(manifest.parent / row["raw"]["path"]) as original:
        image = original.convert("RGB")
    if list(image.size) != row["raw"]["wh"]:
        raise ValueError(f"Frozen source image size changed: {row['id']}")
    width, height = image.size
    window = (0, 0, width, height)
    ranking_hints = hints
    if arm != "full":
        window = support(image.size, hints, mirror=arm == "mirror")
        ranking_hints = {**hints, "x": None, "y": None}
        image = image.crop(window)
    ranked, selected, reason, margin, thumbnail_wh = proposal_trace(detector, image, ranking_hints)
    proposals = [mapped_roi(item["roi"], window, (width, height)) for item in ranked]
    selected_roi = mapped_roi(selected, window, (width, height)) if selected is not None else None
    elapsed = 1000 * (perf_counter() - start)
    gold = row["bbox_normalized_xyxy"]
    receipts = [assess(roi, gold, (width, height)) for roi in proposals]
    chosen = assess(selected_roi, gold, (width, height)) if selected_roi is not None else None
    return {"detector_calls": 1, "route": "native" if selected_roi is None else "crop_source",
            "reason": reason, "margin": margin, "elapsed_ms": elapsed, "source_window_xyxy": window,
            "thumbnail_wh": thumbnail_wh, "candidate_count": len(proposals),
            "usable_indices": [index for index, item in enumerate(receipts) if item["usable"]],
            "any_usable": any(item["usable"] for item in receipts), "selected_roi": selected_roi,
            "selected_geometry": chosen, "selected_usable": bool(chosen and chosen["usable"])}


def counts(rows, key):
    calls = [row["arms"][key] for row in rows]
    times = [row["elapsed_ms"] for row in calls if row["elapsed_ms"] is not None]
    return {"parents": len(rows), "detector_calls": sum(row["detector_calls"] for row in calls),
            "eligible_proposed": sum(row["any_usable"] for row in calls),
            "selected": sum(row["route"] == "crop_source" for row in calls),
            "usable_selected": sum(row["selected_usable"] for row in calls),
            "reasons": dict(Counter(row["reason"] for row in calls)),
            "median_ms": float(np.median(times)) if times else None,
            "p95_ms": float(np.quantile(times, .95)) if times else None}


def run(manifest, quality_path, output):
    if output.exists():
        raise FileExistsError(f"Preserving prior report: {output}")
    if sha(manifest) != MANIFEST_SHA:
        raise ValueError("This probe only admits the frozen exposed development panel")
    items = read(manifest)["items"]
    report = read(quality_path)
    if report["audit"]["manifest_sha256"] != MANIFEST_SHA:
        raise ValueError("Historical quality reference has another panel identity")
    quality = {row["id"]: row["consensus"] for row in report["quality"]["rows"]}
    if set(quality) != {row["id"] for row in items} or len(items) != 56:
        raise ValueError("Historical oracle and exposed geometry IDs do not cross")
    rows = []
    detector = locator.Locator()
    for item in items:
        hints = locator.question_hints(item["question"])
        directional = any(hints[key] is not None and hints[key] != .5 for key in ("x", "y"))
        arms = {arm: run_arm(detector, item, manifest, arm, hints, directional) for arm in ARMS}
        # A no-cue fallback to an unmodified full-detector proposal is diagnostic only.
        arms["directed_or_full"] = arms["directed"] if directional else arms["full"]
        arms["mirror_or_full"] = arms["mirror"] if directional else arms["full"]
        rows.append({"id": item["id"], "height_band": item["height_band"], "directional": directional,
                     "x_hint": hints["x"], "y_hint": hints["y"], "arms": arms})
    repairs = [row for row in rows if quality[row["id"]]["context_sourcecrop"]
               > quality[row["id"]]["question_uniform118"]]
    if len(repairs) != 10:
        raise ValueError("Historical oracle repair count changed")
    groups = {"all": rows, "explicit_cue": [row for row in rows if row["directional"]],
              "historical_oracle_repairs": repairs}
    keys = (*ARMS, "directed_or_full", "mirror_or_full")
    summary = {label: {arm: counts(group, arm) for arm in keys} for label, group in groups.items()}
    requirements = {"minimum_reachable_repairs": 6, "minimum_selected_repairs": 5, "max_median_detector_ms": 55}
    repair_stats = summary["historical_oracle_repairs"]["directed"]
    wall = summary["all"]["directed"]["median_ms"]
    passed = (repair_stats["eligible_proposed"] >= 6 and repair_stats["usable_selected"] >= 5
              and wall is not None and wall < 55)
    save(output, {"schema": 1, "study_kind": "exposed_directional_support_cpu_probe",
                  "source_manifest_sha256": MANIFEST_SHA, "historical_quality_sha256": sha(quality_path),
                  "generator_sha256": sha(Path(__file__)), "locator": detector.metadata,
                  "geometry": {"cued_axis_extent_fraction": WINDOW_FRACTION, "uncued_axes": "full",
                               "same_area_mirror": True, "min_target_coverage": COVERAGE_MIN,
                               "min_target_projected_height_px": CROP_HEIGHT_MIN, "crop_pixels": [112, 112]},
                  "median_wall_scope": "raw local file, RGB decode, crop, detector, component ranking and source reprojection",
                  "selection": "image and original explicit direction only; annotations and oracle scores are evaluation only",
                  "fallback": "native R-res for no explicit cue or detector abstention",
                  "requirements": requirements, "directed_gate_passed": passed, "summary": summary, "rows": rows})
    print(output, summary, passed, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--quality", type=Path, default=QUALITY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.manifest.resolve(), args.quality.resolve(), args.output.resolve())
