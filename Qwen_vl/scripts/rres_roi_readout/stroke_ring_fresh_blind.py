"""Merge blind referent receipts and freeze pilot strata before any VLM QA."""

from collections import Counter
from pathlib import Path
from shutil import copy2

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import stroke_ring_fresh_intake as intake
from scripts.rres_roi_readout import stroke_ring_grid_prepare as grid


OUTPUT = intake.OUTPUT.with_name("cpu_stroke_ring_fresh_blind_20261202")
REVIEW = intake.OUTPUT / "review"
SHEET_ASSIGNMENT = {"root": range(1, 8), "raster": range(8, 14)}
PRIMARY_GROUPS = ("source_only", "both")


def check_shard(reviewer, stimuli):
    sheets = {f"sheets/sheet_{index:03d}.jpg" for index in SHEET_ASSIGNMENT[reviewer]}
    expected = {row["blind_id"] for row in stimuli if row["sheet"] in sheets}
    path = OUTPUT / f"{reviewer}.json"
    decisions = intake.TOOLS.load_decisions(path, REVIEW)
    if set(decisions) != expected or any(row["reviewer"] != reviewer for row in decisions.values()):
        raise ValueError(f"Expected the complete assigned blind-review coverage from {reviewer}")
    return decisions


def summary(rows):
    return {band: {"review": Counter(row["blind_referent"]["decision"] for row in rows if row["height_band"] == band),
                   "tight_admissible": Counter(row["ocr_groups"]["tight"] for row in rows
                                              if row["height_band"] == band and row["input_admissible"]),
                   "guard4_admissible": Counter(row["ocr_groups"]["guard4"] for row in rows
                                               if row["height_band"] == band and row["input_admissible"]),
                   "merge_comparable_tight": Counter(row["ocr_groups"]["tight"] for row in rows
                                                     if row["height_band"] == band and row["input_admissible"]
                                                     and row["merge_geometry"]["witness_geometry_pass"])}
            for band in intake.WINDOWS}


def merge_geometry(row):
    layout = row["layout"]
    closure = grid.lattice_closure(layout["expanded_target_xyxy"], 28)
    geometry = intake.GEOMETRY
    effective = geometry.clip_box(closure, layout["content_bounds_xyxy"])
    protected = [word for word in layout["projected_neighbors"]
                 if geometry.intersection_area(effective, word["protected_roi_xyxy"])]
    low, source = (np.asarray(geometry.read_rgb(row["arms"][arm]["views"][1]))
                   for arm in (intake.fresh.ARM_LOW, intake.fresh.ARM_SOURCE))
    delta = np.any(low != source, axis=2)
    inside = int(geometry.raster_values(delta, effective).sum())
    outside = int(delta.sum()) - inside
    return {"cell_side_px": 28, "closure_roi_xyxy": closure, "effective_closure_roi_xyxy": effective,
            "changed_pixels_inside": inside, "changed_pixels_outside": outside,
            "overlapping_protected_words": protected,
            "witness_geometry_pass": inside > 0 and outside > 0 and not protected}


def merge():
    pilot_pin = verify_freeze(intake.OUTPUT)
    review_pin = verify_freeze(REVIEW)
    stimuli_path = REVIEW / "stimuli.json"
    stimuli = read(stimuli_path)["items"]
    combined = {}
    for reviewer in SHEET_ASSIGNMENT:
        decisions = check_shard(reviewer, stimuli)
        if decisions.keys() & combined.keys():
            raise ValueError("Independent reviewer assignments overlap")
        combined.update(decisions)
    if set(combined) != {row["blind_id"] for row in stimuli}:
        raise ValueError("Expected one independent blind referent verdict per review stimulus")
    index_path = intake.OUTPUT / "private_index.json"
    ordered = read(index_path)["items"]
    if len(ordered) != len(combined) or {row["blind_id"] for row in ordered} != set(combined):
        raise ValueError("Pilot private identity and frozen review allocation differ")
    intake.STAGE.verify_intake(intake.OUTPUT)
    publisher = intake.fresh.METADATA
    metadata = {row["id"]: row for row in read(publisher)["items"]}
    merged, cohort = OUTPUT / "merged_review.json", OUTPUT / "pilot_strata.json"
    if any(path.exists() for path in (merged, cohort, OUTPUT / "freeze.json")):
        raise FileExistsError("Preserving the first registered blind review and pilot strata")
    save(merged, {"stimuli_sha256": sha(stimuli_path), "review_freeze_sha256": review_pin,
                  "review_method": "Independent original-photo and outlined word referent judgment without OCR or VLM outputs",
                  "items": [combined[row["blind_id"]] for row in stimuli]})
    rows = []
    for row in ordered:
        decision = combined[row["blind_id"]]
        source = metadata[row["id"]]
        if source["parent"] != row["parent"] or source["gold"] != row["gold"] or not source["original_answer_aliases"]:
            raise ValueError(f"Private pilot row no longer matches exact publisher reference metadata: {row['id']}")
        admissible = decision["decision"] == "accept" and row["ring_has_changed_pixels_in_all_three_regions"]
        rows.append({**row, "blind_referent": decision, "input_admissible": admissible,
                     "merge_geometry": merge_geometry(row),
                     "answers": source["answers"], "original_answer_aliases": source["original_answer_aliases"],
                     "eligible_for_primary_stratum": admissible and row["ocr_groups"]["tight"] in PRIMARY_GROUPS})
    save(cohort, {"pilot_freeze_sha256": pilot_pin, "blind_receipt_sha256": sha(merged),
                  "scope": "Pilot feasibility and prospective strata. A subsequent intervention protocol must specify arms and authorized execution.",
                  "order": "height band and original reserve rank from the frozen intake",
                  "physical_rule": "Accepted blind source referent and actual RGB difference in each of core, 4-pixel annulus and far region",
                  "witness_merge_geometry": "28-pixel closure of r4, actual change in both parts and zero overlap with another protected word",
                  "primary_groups": PRIMARY_GROUPS, "primary_group_assignment": "tight PP-OCRv4 exact agreement",
                  "secondary_group_assignment": "four-pixel guard PP-OCRv4, report sensitivity without changing primary groups",
                  "counts_by_band": summary(rows), "items": rows, "vlm_requests": 0})
    snapshot = Path(copy2(__file__, OUTPUT / Path(__file__).name))
    paths = [snapshot, merged, cohort, stimuli_path, index_path, publisher, intake.OUTPUT / "intake_freeze.json",
             intake.OUTPUT / "freeze.json", REVIEW / "freeze.json", Path(grid.__file__),
             *(OUTPUT / f"{reviewer}.json" for reviewer in SHEET_ASSIGNMENT)]
    save(OUTPUT / "freeze.json", {"files": [intake.TOOLS.entry(path) for path in paths]})
    print("blind pilot strata frozen", verify_freeze(OUTPUT), summary(rows), flush=True)


if __name__ == "__main__":
    merge()
