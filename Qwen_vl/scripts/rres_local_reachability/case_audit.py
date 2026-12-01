"""Describe completed historical local-action gains, harms and geometry consistency."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_keep_where.runner import BASELINE, BOXES, THUMBNAIL
from scripts.rres_keep_where.selector import _APPEARANCE, _CHARACTERS, _COLOR, _QUANTITY, _RELATION, _YES_NO
from scripts.rres_repair.common import ROOT, read, save, sha

from .diagnostic import ACTION_RUN, DEFAULT as PRIOR, EPS, completed_db, history_row


DEFAULT = ROOT / "Qwen_vl/outputs/rres_local_reachability/case_audit_cpu_20261127"
ARMS = tuple(BOXES)
CORNERS = ARMS[:4]
KEYWORDS = {"quantity": _QUANTITY, "appearance": _APPEARANCE, "relation": _RELATION,
            "characters": _CHARACTERS, "yes_no": _YES_NO, "color": _COLOR}


def source_cells():
    """Partition the full normalized raster by all recorded rectangle boundaries."""
    xedges = sorted({edge for box in BOXES.values() for edge in box[::2]})
    yedges = sorted({edge for box in BOXES.values() for edge in box[1::2]})
    cells = []
    for x0, x1 in zip(xedges, xedges[1:]):
        for y0, y1 in zip(yedges, yedges[1:]):
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            inside = tuple(arm for arm, box in BOXES.items() if box[0] < x < box[2] and box[1] < y < box[3])
            cells.append({"box": [x0, y0, x1, y1], "area": (x1 - x0) * (y1 - y0), "inside": inside})
    if not np.isclose(sum(cell["area"] for cell in cells), 1.):
        raise ValueError("The source-cell partition does not cover the full image")
    return cells


def separation(scores, cells):
    return [i for i, cell in enumerate(cells)
            if 0 < len(cell["inside"]) < len(ARMS)
            and min(scores[arm] for arm in cell["inside"]) > EPS + max(scores[arm] for arm in ARMS
                                                                     if arm not in cell["inside"])]


def geometry(score, cells):
    sections = separation(score, cells)
    reference = [separation(dict(zip(CORNERS, vals, strict=True)) | {"center": score["center"]}, cells)
                 for vals in sorted(set(permutations([score[arm] for arm in CORNERS])))]
    base_areas = [sum(cells[idx]["area"] for idx in match) for match in reference]
    return {"strictly_separating_source_cells": sections, "source_area": sum(cells[idx]["area"] for idx in sections),
            "corner_permutation_observations": len(reference),
            "corner_permutation_probability": float(np.mean([bool(match) for match in reference])),
            "corner_permutation_expected_area": float(np.mean(base_areas))}


def inspect_rows(cells):
    source = read(PRIOR / "action_rows.json")
    if len(source) != 256 or len({row["id"] for row in source}) != 256:
        raise ValueError("Expected the completed historical 256-parent response cube")
    manifest = {item["id"]: item for item in read(ACTION_RUN / "data/manifest.json")["items"]}
    rows = []
    with completed_db(ACTION_RUN, "inference_complete") as (db, _):
        for known in source:
            uid, baseline = known["id"], known["strong_score"]
            item = manifest[uid]
            source_path = Path(item["image_path"])
            with Image.open(source_path) as input_image:
                if (item["role"] != "test" or sha(source_path) != item["image_sha256"]
                        or list(input_image.size) != item["source_wh"]):
                    raise ValueError(f"Historical source identity differs: {uid}")
            strong_id, strong = history_row(db, "heldout_qa", uid, BASELINE)
            thumb_id, thumb = history_row(db, "oracle_qa", uid, THUMBNAIL)
            local = {arm: history_row(db, "oracle_qa", uid, arm) for arm in ARMS}
            if (strong["prompt"] != thumb["prompt"] or any(row["prompt"] != strong["prompt"] for _, row in local.values())
                    or any(row["actual_keep_tokens"] > strong["actual_keep_tokens"] for _, row in local.values())):
                raise ValueError(f"The archived actions differ in prompt or exceed strong K: {uid}")
            hints = question_hints(item["question"])
            keyword = [name for name, regex in KEYWORDS.items() if regex.search(item["question"].lower())]
            questions = "no_readout" if strong["action"] == "rres20" else hints["field"]
            if hints["text_readout"] != (strong["action"] == "uniform118"):
                raise ValueError(f"Stored strong action disagrees with frozen question cues: {uid}")
            scores = known["local_scores"]
            helps = [arm for arm in ARMS if scores[arm] > baseline + EPS]
            hurts = [arm for arm in ARMS if scores[arm] < baseline - EPS]
            chosen_by_rank = max(ARMS, key=known["local_model_predictions_vs_thumbnail"].__getitem__)
            rows.append({"id": uid, "parent": item["parent"], "question": item["question"],
                         "cue_type": questions, "cue_keywords_nonexclusive": keyword,
                         "explicit_position_cue": hints["x"] is not None or hints["y"] is not None,
                         "source_wh": item["source_wh"], "source_sha256": item["image_sha256"],
                         "source_aspect": item["source_wh"][0] / item["source_wh"][1],
                         "source_pixels": int(np.prod(item["source_wh"])),
                         "strong_action": strong["action"], "strong_score": baseline,
                         "strong_tokens": strong["actual_keep_tokens"], "strong_record_id": strong_id,
                         "strong_prediction": strong["text"], "thumbnail_score": known["thumbnail_score"],
                         "thumbnail_record_id": thumb_id, "thumbnail_prediction": thumb["text"],
                         "strong_and_thumbnail_answer_tokens_identical": strong["output_token_ids"] == thumb["output_token_ids"],
                         "strong_generated_tokens": strong["generated_tokens"], "strong_truncated": strong["truncated"],
                         "thumbnail_truncated": thumb["truncated"], "gain_arms": helps, "harm_arms": hurts,
                         "rank_only_arm": chosen_by_rank,
                         "locked_predicted_deltas_vs_thumbnail": known["local_model_predictions_vs_thumbnail"],
                         "live_old_selector_action": known["deployed_action"],
                         "per_action": {arm: {"score": scores[arm], "text": row["text"], "record_id": record,
                                               "visual_k": row["actual_keep_tokens"]}
                                        for arm, (record, row) in local.items()},
                         "geometry": geometry(scores, cells)})
    if (len({row["parent"] for row in rows}) != 256
            or sum(bool(row["gain_arms"]) for row in rows) != 28
            or sum(bool(row["harm_arms"]) for row in rows) != 95):
        raise ValueError("Historical outcome counts no longer match the completed archive")
    return rows


def q10_50_90(values):
    return np.quantile(values, (.1, .5, .9)).tolist()


def summarize(rows):
    def use_arms(field):
        by_parent = [set(row[field]) for row in rows if row[field]]
        return {"counts_by_arm": dict(Counter(name for subset in by_parent for name in subset)),
                "n_by_number_of_arms": dict(Counter(len(subset) for subset in by_parent)),
                "center_and_corner": sum("center" in subset and len(subset) > 1 for subset in by_parent),
                "diagonally_opposite_corners": sum({"nw", "se"} <= subset or {"ne", "sw"} <= subset
                                                  for subset in by_parent)}

    return {"parents": len(rows), "question_cues": dict(Counter(row["cue_type"] for row in rows)),
            "explicit_position": sum(row["explicit_position_cue"] for row in rows),
            "nonexclusive_cues": dict(Counter(cue for row in rows for cue in row["cue_keywords_nonexclusive"])),
            "source_aspect_p10_p50_p90": q10_50_90([row["source_aspect"] for row in rows]),
            "source_pixels_p10_p50_p90": q10_50_90([row["source_pixels"] for row in rows]),
            "strong_k_p10_p50_p90": q10_50_90([row["strong_tokens"] for row in rows]),
            "maximum_prediction_p10_p50_p90": q10_50_90([max(row["locked_predicted_deltas_vs_thumbnail"].values()) for row in rows]),
            "maximum_prediction_positive": sum(max(row["locked_predicted_deltas_vs_thumbnail"].values()) > 0 for row in rows),
            "strong_zero_partial_full": [sum(row["strong_score"] <= EPS for row in rows),
                                         sum(EPS < row["strong_score"] < 1 - EPS for row in rows),
                                         sum(row["strong_score"] >= 1 - EPS for row in rows)],
            "exact_strong_thumbnail_answer_ids": sum(row["strong_and_thumbnail_answer_tokens_identical"] for row in rows),
            "exact_strong_thumbnail_on_raised": sum(row["strong_and_thumbnail_answer_tokens_identical"]
                                                   and row["strong_action"] == "uniform118" for row in rows),
            "strong_raised": sum(row["strong_action"] == "uniform118" for row in rows),
            "old_thumbnail_better": sum(row["thumbnail_score"] > row["strong_score"] + EPS for row in rows),
            "old_thumbnail_worse": sum(row["thumbnail_score"] < row["strong_score"] - EPS for row in rows),
            "strong_truncated": sum(row["strong_truncated"] for row in rows),
            "thumbnail_truncated": sum(row["thumbnail_truncated"] for row in rows),
            "gain_geometry": use_arms("gain_arms"), "harm_geometry": use_arms("harm_arms"),
            "n_strict_geometry_separation": sum(bool(row["geometry"]["strictly_separating_source_cells"]) for row in rows),
            "n_expected_strict_separation_under_corner_permutation": sum(row["geometry"]["corner_permutation_probability"]
                                                                       for row in rows),
            "mean_compatible_source_area": float(np.mean([row["geometry"]["source_area"] for row in rows])),
            "mean_permuted_compatible_source_area": float(np.mean([row["geometry"]["corner_permutation_expected_area"] for row in rows]))}


def run(output):
    cells = source_cells()
    rows = inspect_rows(cells)
    gain = lambda row: bool(row["gain_arms"])
    harm = lambda row: bool(row["harm_arms"])
    groups = {"all": rows, "any_gain": [row for row in rows if gain(row)], "any_harm": [row for row in rows if harm(row)],
              "gain_only": [row for row in rows if gain(row) and not harm(row)],
              "harm_only": [row for row in rows if harm(row) and not gain(row)],
              "gain_and_harm": [row for row in rows if gain(row) and harm(row)],
              "neither": [row for row in rows if not gain(row) and not harm(row)]}
    question_denominators = defaultdict(Counter)
    for row in rows:
        question_denominators[row["cue_type"]].update(
            total=1, eligible_gain=row["strong_score"] < 1-EPS, eligible_harm=row["strong_score"] > EPS,
            has_gain=gain(row), has_harm=harm(row))
    summary = {"scope": "completed exposed Keep-Where action diagnostic, no new fit or request",
               "method_sha256": sha(__file__), "sources_sha256": {str(path): sha(path) for path in (
                   PRIOR / "action_rows.json", ACTION_RUN / "freeze.json", ACTION_RUN / "requests.sqlite",
                   ACTION_RUN / "data/manifest.json")},
               "question_cue_at_risk_denominators": {kind: dict(values) for kind, values in question_denominators.items()},
               "groups": {group: summarize(members) for group, members in groups.items()},
               "read_active_confirmation": False, "gpu_requests": 0}
    output.mkdir(parents=True, exist_ok=False)
    save(output / "summary.json", summary)
    save(output / "rows.json", rows)
    save(output / "source_cells.json", cells)
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    result = run(parser.parse_args().output.resolve())
    print(json.dumps({key: result["groups"][key]["parents"] for key in result["groups"]}, indent=2))
