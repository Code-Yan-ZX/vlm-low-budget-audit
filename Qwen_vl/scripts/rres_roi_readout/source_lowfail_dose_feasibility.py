"""Find exact-area outside-cell dose controls without reading model outcomes."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind


SIDE = 28
CELLS = [(x, y, x + SIDE, y + SIDE) for y in range(0, 112, SIDE) for x in range(0, 112, SIDE)]
LOW, SOURCE = "context_lowcrop", "context_sourcecrop"


def open_crop(item, arm):
    with Image.open(item["arms"][arm]["views"][1]["path"]) as image:
        return np.asarray(image).astype(np.int32)


def connected(cells):
    covered = {cells[0]}
    remaining = set(cells[1:])
    while remaining:
        touches = {index for index in remaining if any(
            abs(index // 4 - other // 4) + abs(index % 4 - other % 4) == 1 for other in covered)}
        if not touches:
            return False
        covered.update(touches)
        remaining.difference_update(touches)
    return True


def evaluate(item):
    layout = item["layout"]
    content = layout["content_bounds_xyxy"]
    closure = lattice_closure(layout["expanded_target_xyxy"], SIDE)
    protected = [ob["protected_roi_xyxy"] for ob in layout["projected_neighbors"]]
    energy = np.square(open_crop(item, SOURCE) - open_crop(item, LOW)).sum(axis=2)
    areas = [intersection_area(box, content) for box in CELLS]
    dosages = [int(energy[y:y1, x:x1].sum()) for x, y, x1, y1 in CELLS]
    target = [index for index, cell in enumerate(CELLS) if intersection_area(cell, closure)]
    candidate = [index for index, cell in enumerate(CELLS) if index not in target and areas[index]
                 and dosages[index] and all(not intersection_area(cell, word) for word in protected)]
    target_area = sum(areas[index] for index in target)
    target_dose = sum(dosages[index] for index in target)
    best, best_connected = None, None
    if target_dose:
        for selection in combinations(candidate, len(target)):
            if sum(areas[index] for index in selection) != target_area:
                continue
            dose = sum(dosages[index] for index in selection)
            record = (abs(dose - target_dose), selection, dose)
            if best is None or record < best:
                best = record
            if (best_connected is None or record < best_connected) and connected(selection):
                best_connected = record
    row = {"id": item["id"], "height_band": item["height_band"], "target_cells": target,
           "target_content_pixels": target_area, "target_source_low_rgb_squared_difference": target_dose,
           "total_source_low_rgb_squared_difference": int(energy.sum()), "unprotected_exterior_cells": candidate,
           "target_closure_touches_annotated_neighbor": any(intersection_area(closure, word) for word in protected)}
    for key, optimum in (("best_equal_area", best), ("best_equal_area_connected", best_connected)):
        row[key] = None if optimum is None else {"cells": optimum[1], "dose": optimum[2], "relative_error": optimum[0] / target_dose}
    return row


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--intake", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    intake, out = args.intake.resolve(strict=True), args.out.resolve()
    intake_pin = verify_freeze(intake)
    manifest = intake / "private_index.json"
    data = read(manifest)
    if data["vlm_requests"] != 0:
        raise ValueError("Feasibility inputs must have been archived before model requests")
    rows = [evaluate(item) for item in data["items"]]
    counts = {}
    for rows_in_band in (rows, *([row for row in rows if row["height_band"] == band]
                                  for band in sorted({row["height_band"] for row in rows}))):
        label = "all" if rows_in_band is rows else rows_in_band[0]["height_band"]
        counts[label] = {"parents": len(rows_in_band),
                         "closure_cell_counts": dict(Counter(len(row["target_cells"]) for row in rows_in_band)),
                         "target_closure_clear_of_annotated_neighbors": sum(not row["target_closure_touches_annotated_neighbor"] for row in rows_in_band)}
        for key in ("best_equal_area", "best_equal_area_connected"):
            eligible = [row[key] for row in rows_in_band if row[key] is not None
                        and not row["target_closure_touches_annotated_neighbor"]]
            counts[label][key] = {"n": len(eligible), **{f"within_{int(tolerance * 100)}pct": sum(
                specimen["relative_error"] <= tolerance for specimen in eligible) for tolerance in (0.05, 0.1, 0.2)}}
    out.mkdir(parents=True, exist_ok=False)
    report = out / "report.json"
    save(report, {"scope": "physical intake only, before joining any blind decision or model outcome", "training": False,
                  "inference_requests": 0, "intake_freeze_sha256": intake_pin, "source_manifest_sha256": sha(manifest),
                  "assay": "Full native 28px closure vs equally many exterior cells with equal nonpadding area; actual unscaled S-L RGB squared differences",
                  "counts": counts, "rows": rows})
    save(out / "freeze.json", {"files": [bind(path) for path in (report, intake / "freeze.json", manifest, Path(__file__).resolve())]})
    print(verify_freeze(out), counts, flush=True)


if __name__ == "__main__":
    main()
