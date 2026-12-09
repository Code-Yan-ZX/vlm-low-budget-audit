"""Compare centered, displaced and mean ROI digit readout on saved synthetic features."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.rres_natural_readout.digit_transfer import DIGITS, FIELDS, STAGES, unit
from scripts.rres_repair.common import read, save, sha


POOLINGS = ("mean_roi", "glyph_center", "off_center")


def positions(record, data, field, grid):
    _, patch_h, patch_w = grid
    height, width = patch_h // 2, patch_w // 2
    indices = data[f"native__indices__{field}"].tolist()
    expected = record["roi_ownership"]["native"][field]["row_major_indices"]
    if indices != expected or len(indices) != len(set(indices)) or any(not 0 <= i < height * width for i in indices):
        raise ValueError(f"Physical ROI indices disagree: {record['id']}/{field}")
    x, y = record["synthetic"]["glyph_centers_normalized_xy"][field]
    col, row = int(x * width), int(y * height)
    if not (0 <= x < 1 and 0 <= y < 1 and row * width + col in indices):
        raise ValueError(f"Glyph center is outside saved ROI: {record['id']}/{field}")
    centered = row * width + col
    edit_boxes = [witness["bbox_xyxy"] for witness in record["edit_audit"][field]["native"]]

    def intersects_edit(index):
        cell_y, cell_x = divmod(index, width)
        return any(x0 < 28 * (cell_x + 1) and x1 > 28 * cell_x
                   and y0 < 28 * (cell_y + 1) and y1 > 28 * cell_y
                   for x0, y0, x1, y1 in edit_boxes)

    def distance(index):
        cell_y, cell_x = divmod(index, width)
        return (cell_x + .5 - x * width) ** 2 + (cell_y + .5 - y * height) ** 2

    controls = [index for index in indices if index != centered and not intersects_edit(index)]
    if not controls or not intersects_edit(centered):
        raise ValueError(f"No centered edit or clean displaced-cell match: {record['id']}/{field}")
    displaced = min(controls, key=lambda index: (distance(index), index))
    return indices, centered, displaced


def load(run):
    manifest = run / "data/manifest.json"
    paths = [manifest]
    result = []
    for item in read(manifest)["families"]:
        path = run / "features" / f"{item['id']}.npz"
        paths.append(path)
        vectors = {stage: {arm: {} for arm in POOLINGS} for stage in STAGES}
        receipts = {}
        with np.load(path, allow_pickle=False) as data:
            grid = data["native__grid_thw"].tolist()
            if grid != item["views"]["native"]["grid"] or grid[0] != 1 or any(n % 2 for n in grid[1:]):
                raise ValueError(f"Native grid changed: {item['id']}")
            for field in FIELDS:
                indices, center, off_center = positions(item, data, field, grid)
                receipts[field] = {"grid_thw": grid, "roi_indices": indices, "glyph_center": center,
                                   "off_center": off_center}
                for stage in STAGES:
                    for variant in item["variants"]:
                        region = np.asarray(data[f"native__{variant}__{stage}__{field}"], dtype=np.float64)
                        if region.ndim != 2 or region.shape[0] != len(indices):
                            raise ValueError(f"Saved feature rows disagree: {item['id']}/{stage}/{field}")
                        vectors[stage]["mean_roi"][variant, field] = unit(region.mean(axis=0))
                        vectors[stage]["glyph_center"][variant, field] = unit(region[indices.index(center)])
                        vectors[stage]["off_center"][variant, field] = unit(region[indices.index(off_center)])
        result.append((item, vectors, receipts))
    return result, paths


def predict(support, queries):
    rows = []
    for item, vectors, _ in queries:
        font = item["synthetic"]["font"]
        height = item["synthetic"]["nominal_native_glyph_height_px"]
        sources = [(other, features) for other, features, _ in support
                   if other["id"] != item["id"] and other["synthetic"]["font"] != font]
        for stage in STAGES:
            for arm in POOLINGS:
                by_digit = defaultdict(list)
                for other, other_vectors in sources:
                    local = defaultdict(list)
                    for (variant, field), value in other_vectors[stage][arm].items():
                        local[other["variants"][variant][field]].append(value)
                    for digit, values in local.items():
                        by_digit[digit].append(unit(np.mean(values, axis=0)))
                supported = [digit for digit in DIGITS if by_digit[digit]]
                prototypes = np.stack([unit(np.mean(by_digit[digit], axis=0)) for digit in supported])
                for (variant, field), value in vectors[stage][arm].items():
                    gold = item["variants"][variant][field]
                    prediction = supported[int(np.argmax(prototypes @ value))]
                    rows.append({"id": item["id"], "height": height, "stage": stage, "pooling": arm,
                                 "variant": variant, "field": field, "gold": gold, "prediction": prediction,
                                 "gold_supported": gold in supported})
    return rows


def scores(rows):
    return {(row["id"], row["variant"], row["field"]): int(row["gold"] == row["prediction"]) for row in rows}


def contrast(left, right):
    lhs, rhs = scores(left), scores(right)
    if lhs.keys() != rhs.keys():
        raise ValueError("Paired pools did not score the same query set")
    per_parent = defaultdict(list)
    for key in lhs:
        per_parent[key[0]].append(lhs[key] - rhs[key])
    shifts = np.array([np.mean(values) for values in per_parent.values()])
    draws = np.random.default_rng(20261202).choice(shifts, (20_000, len(shifts)), replace=True).mean(axis=1)
    return {"difference_pp": float(100 * shifts.mean()), "descriptive_95_parent_interval_pp":
            (100 * np.quantile(draws, [.025, .975])).tolist(),
            "gains": sum(lhs[key] > rhs[key] for key in lhs), "losses": sum(lhs[key] < rhs[key] for key in lhs)}


def run(standard, hard, previous, output):
    if output.exists():
        raise FileExistsError(f"Preserving prior results: {output}")
    support, support_paths = load(standard)
    queries, query_paths = load(hard)
    support_ids = {item["id"] for item, _, _ in support}
    query_ids = {item["id"] for item, _, _ in queries}
    if len(support_ids) != len(support) or len(query_ids) != len(queries) or (len(support), len(queries)) != (24, 12):
        raise ValueError("Expected unique IDs on the fixed 24/12 panels")
    if support_ids & query_ids:
        raise ValueError("Support and query are not parent-disjoint")
    if {item["synthetic"]["unchanging_background_rgb_sha256"] for item, _, _ in support} & {
            item["synthetic"]["unchanging_background_rgb_sha256"] for item, _, _ in queries}:
        raise ValueError("Support and query share a background")
    rows = predict(support, queries)
    old_rows = read(previous)["rows"]
    mean_rows = [{key: value for key, value in row.items() if key != "pooling"}
                 for row in rows if row["pooling"] == "mean_roi"]
    row_order = lambda row: (row["id"], row["stage"], row["variant"], row["field"])
    if sorted(mean_rows, key=row_order) != sorted(old_rows, key=row_order):
        raise ValueError("Mean ROI replay disagrees with earlier prototype predictions")
    summary = {}
    for stage in STAGES:
        pools = {arm: [row for row in rows if row["stage"] == stage and row["pooling"] == arm] for arm in POOLINGS}
        summary[stage] = {
            arm: {"correct": sum(scores(local).values()), "total": len(local),
                  "gold_supported": sum(r["gold_supported"] for r in local),
                  "prediction_counts": dict(Counter(r["prediction"] for r in local)),
                  "correct_by_height": {str(h): sum(r["gold"] == r["prediction"] for r in local if r["height"] == h)
                                        for h in (2, 3, 4, 5)}} for arm, local in pools.items()}
        summary[stage]["center_minus_mean"] = contrast(pools["glyph_center"], pools["mean_roi"])
        summary[stage]["center_minus_off_center"] = contrast(pools["glyph_center"], pools["off_center"])
    save(output, {"definition": "Same fixed cosine prototype classifier as earlier mean-ROI check, with no fitted "
                                "weights. Pool support and query using the same arm. Known glyph center uses the "
                                "containing cell; matched-count off-center uses the closest cell in the same ROI "
                                "outside the visible edit bounding box, ties by row-major index.",
                  "evidence_scope": "Both synthetic panels are project-exposed; no natural or deployable inference claim.",
                  "mean_reference_exact_replay": True, "support_parents": len(support), "query_parents": len(queries),
                  "source_files_sha256": {str(path): sha(path) for path in [*support_paths, *query_paths, previous]},
                  "implementation_sha256": sha(__file__), "summary": summary, "rows": rows,
                  "physical_cells": {item["id"]: receipt for item, _, receipt in [*support, *queries]}})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard", type=Path, required=True)
    parser.add_argument("--hard", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.standard.resolve(), args.hard.resolve(), args.previous.resolve(), args.output.resolve()), flush=True)
