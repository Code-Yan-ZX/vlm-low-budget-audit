"""Audit natural equal-dose positions and prepare exact reciprocal target controls."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2
from statistics import median

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_dose_feasibility as natural_cells
from scripts.rres_roi_readout import source_lowfail_residual_prepare as reciprocal
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
SOURCE = ROOT / "cpu_source_lowfail_infovqa_budget96_positions_20261202_v2"
OUT = ROOT / "cpu_source_lowfail_infovqa_budget96_residual_20261202"
SSE_TOLERANCES = (0.0, 0.05, 0.10, 0.20)
CHANGED_FRACTION_TOLERANCE = 0.10
PATCH = reciprocal.PATCH


def translated_boxes(box, bounds, *, preserve_phase):
    x0, y0, x1, y1 = box
    left, top, right, bottom = bounds
    width, height = x1 - x0, y1 - y0
    stride = PATCH if preserve_phase else 1
    patch_counts = ((x0 % PATCH + width + PATCH - 1) // PATCH,
                    (y0 % PATCH + height + PATCH - 1) // PATCH)
    for y in range(top + (y0 - top) % stride, bottom - height + 1, stride):
        for x in range(left + (x0 - left) % stride, right - width + 1, stride):
            moved_patch_counts = ((x % PATCH + width + PATCH - 1) // PATCH,
                                  (y % PATCH + height + PATCH - 1) // PATCH)
            if patch_counts == moved_patch_counts:
                yield (x, y, x + width, y + height)


def overlaps(box, protected):
    return any(intersection_area(box, region) for region in protected)


def box_sum(array, box):
    x0, y0, x1, y1 = box
    return int(array[y0:y1, x0:x1].sum())


def best_subpatch(target, bounds, closure, protected, squared, changed):
    x0, y0, x1, y1 = target
    entire_sse = box_sum(squared, target)
    best = {str(tolerance): None for tolerance in SSE_TOLERANCES}
    total_positions = 0
    if entire_sse == 0:
        return best, total_positions
    for py in range(y0 // PATCH * PATCH, y1, PATCH):
        for px in range(x0 // PATCH * PATCH, x1, PATCH):
            box = (max(px, x0), max(py, y0), min(px + PATCH, x1), min(py + PATCH, y1))
            if min(box[2] - box[0], box[3] - box[1]) < 4 or overlaps(box, protected):
                continue
            target_sse, target_changes = box_sum(squared, box), box_sum(changed, box)
            if not target_sse:
                continue
            for other in translated_boxes(box, bounds, preserve_phase=True):
                if overlaps(other, [closure, *protected]):
                    continue
                total_positions += 1
                exterior_sse, exterior_changes = box_sum(squared, other), box_sum(changed, other)
                relative_changes = abs(exterior_changes - target_changes) / target_changes
                if relative_changes > CHANGED_FRACTION_TOLERANCE:
                    continue
                relative_sse = abs(exterior_sse - target_sse) / target_sse
                rank = (-target_sse, relative_sse, relative_changes, box, other)
                candidate = {"target_box_xyxy": box, "exterior_box_xyxy": other,
                             "target_sse": target_sse, "exterior_sse": exterior_sse,
                             "target_changed_pixels": target_changes, "exterior_changed_pixels": exterior_changes,
                             "relative_sse_error": relative_sse, "relative_changed_pixel_error": relative_changes,
                             "share_of_tight_target_sse": target_sse / entire_sse}
                for tolerance in SSE_TOLERANCES:
                    key = str(tolerance)
                    if relative_sse <= tolerance and (best[key] is None or rank < best[key][0]):
                        best[key] = (rank, candidate)
    return {key: value[1] if value is not None else None for key, value in best.items()}, total_positions


def natural_screen(item, source, bindings):
    low, high = (reciprocal.open_crop(item["arms"][arm]["views"][1], source, bindings)
                 for arm in (reciprocal.LOW, reciprocal.SOURCE))
    delta = high - low
    squared = np.square(delta, dtype=np.int64).sum(axis=2)
    changed = np.any(delta, axis=2)
    layout = item["layout"]
    target = layout["target_xyxy"]
    bounds = layout["content_bounds_xyxy"]
    closure = item["stroke_ring_grid"]["effective_closure_roi_xyxy"]["merge"]
    protected = [item["protected_roi_xyxy"] for item in layout["projected_neighbors"]]
    full_tight_counts = {key: sum(not overlaps(box, [closure, *protected]) for box in
                                  translated_boxes(target, bounds, preserve_phase=phase))
                         for key, phase in (("exact_patch_phase", True), ("equal_patch_count", False))}
    best, position_count = best_subpatch(target, bounds, closure, protected, squared, changed)
    return {"id": item["id"], "height_band": item["height_band"],
            "historical_fingerprint_scan_known": item["historical_fingerprint_scan_known"],
            "natural_full_closure_screen": natural_cells.evaluate(item),
            "natural_full_tight_rectangle_translations": full_tight_counts,
            "natural_subpatch_translations_considered": position_count,
            "natural_subpatch_best_by_relative_sse_tolerance": best}


def summarize_natural(rows):
    qualified = [row["natural_full_closure_screen"] for row in rows
                 if not row["natural_full_closure_screen"]["target_closure_touches_annotated_neighbor"]]
    summary = {"full_closure": {}, "full_tight_rectangle": {}, "subpatch": {}}
    for key in ("best_equal_area", "best_equal_area_connected"):
        candidates = [row[key] for row in qualified if row[key] is not None]
        summary["full_closure"][key] = {"geometrically_available": len(candidates), **{
            str(tolerance): sum(item["relative_error"] <= tolerance for item in candidates)
            for tolerance in SSE_TOLERANCES}}
    for key in ("exact_patch_phase", "equal_patch_count"):
        summary["full_tight_rectangle"][key] = sum(
            row["natural_full_tight_rectangle_translations"][key] > 0 for row in rows)
    for tolerance in SSE_TOLERANCES:
        key = str(tolerance)
        shares = [row["natural_subpatch_best_by_relative_sse_tolerance"][key]["share_of_tight_target_sse"]
                  for row in rows if row["natural_subpatch_best_by_relative_sse_tolerance"][key] is not None]
        summary["subpatch"][key] = {"matched": len(shares), "maximum_target_sse_share": max(shares, default=None),
                                    "at_least_quarter_tight_target_sse": sum(share >= 0.25 for share in shares)}
    return summary


def prepare(source, out):
    source_pin = verify_freeze(source)
    source_manifest = source / "manifest.json"
    data = read(source_manifest)
    bindings = {Path(entry["path"]).resolve(): entry for entry in read(source / "freeze.json")["files"]}
    items = data["items"]
    if (source_manifest not in bindings or data["source_kind"] != "InfographicVQA_TRAIN"
            or data["vlm_requests"] != 0 or data["training"] is not False or not items
            or len(items) != len({row["parent"] for row in items})
            or not all(row["stroke_ring_grid"]["physics_qualified"] for row in items)):
        raise ValueError("Expected the frozen, physically qualified InfographicVQA panel")
    out.mkdir(parents=True, exist_ok=False)
    ranges, paths, prepared = [], [], []
    for item in items:
        row = natural_screen(item, source, bindings)
        staged, written = reciprocal.stage(item, source, bindings, out)
        prepared.append(staged)
        ranges.append({**row, "reciprocal": staged["residual_spatial_control"]})
        paths.extend(written)
    shares = [row["reciprocal"]["relocated_energy_share"] for row in ranges
              if row["reciprocal"]["relocated_energy_share"] is not None]
    exposure = Counter("known_automated_fingerprinting" if row["historical_fingerprint_scan_known"]
                       else "no_registered_automated_fingerprinting" for row in items)
    manifest, report = (out / name for name in ("manifest.json", "report.json"))
    lineage = {"study_kind": "infovqa_source_lowfail_budget96_reciprocal_residual_20261202",
               "original_panel_sha256": sha(source_manifest), "original_panel_freeze_sha256": source_pin,
               "known_exposure_counts": exposure, "training": False, "vlm_requests": 0}
    settings = {"receiving_canvas_side_px": 112, "native_patch_side_px": PATCH,
                "natural_relative_sse_tolerances": SSE_TOLERANCES,
                "natural_subpatch_relative_changed_pixel_tolerance": CHANGED_FRACTION_TOLERANCE,
                "synthetic_minimum_chebyshev_move_px": reciprocal.MOVE_MIN,
                "synthetic_maximum_recipient_low_rgb_difference": reciprocal.LOW_RGB_MAX}
    save(manifest, {**lineage, "settings": settings, "arms": reciprocal.ARMS, "items": prepared})
    save(report, {**lineage, "settings": settings, "parents": len(items), "new_local_rasters": len(paths),
                  "zero_tight_target_residual": len(items) - len(shares),
                  "median_relocated_rgb_sse_share": median(shares) if shares else None,
                  "min_relocated_rgb_sse_share": min(shares, default=None),
                  "relocated_share_ge_0.75": sum(share >= 0.75 for share in shares),
                  "natural_unscaled_source_minus_low": summarize_natural(ranges),
                  "paired_requests": "On the entire frozen panel, run the four reciprocal arms with cached, "
                  "same-runtime low/source anchors after spot replay. Analyze restore and remove separately, "
                  "keeping the whole denominator. Report per-case true minus permuted on both directions.",
                  "causal_scope": "The natural screen uses unscaled pixel replacement and preserves ROI area. "
                  "Synthetic controls exactly preserve signed RGB triplet multisets per receiving patch, "
                  "dose, changed-pixel count, and the two anchor backgrounds, without clipping. Permutation "
                  "changes within-patch placement, residual structure, and raster statistics beyond that "
                  "multiset. It need not create natural ink or valid texture. This control cannot identify "
                  "an effect of target versus exterior location or equate scrambling with natural replacement.",
                  "items": ranges})
    snapshots = [Path(copy2(module, out / Path(module).name)) for module in (
        __file__, reciprocal.__file__, natural_cells.__file__)]
    pins = {path: bind(path) for path in [manifest, report, source_manifest, source / "freeze.json", *snapshots, *paths]}
    for item in items:
        for arm in (reciprocal.LOW, reciprocal.SOURCE):
            for view in item["arms"][arm]["views"]:
                path = Path(view["path"]).resolve(strict=True)
                pins[path] = bindings[path]
    save(out / "freeze.json", {"files": [pins[path] for path in sorted(pins)]})
    print(f"Prepared {len(items)} parents and {len(paths)} reciprocal rasters, freeze {verify_freeze(out)}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    prepare(args.source.resolve(strict=True), args.out.resolve())
