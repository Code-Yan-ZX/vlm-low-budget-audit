"""Screen fixed OCR-span sampling geometry using completed same-K action replies."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from qwen_vl_utils.vision_process import to_rgb

from scripts.rres_auto_roi import locator
from scripts.rres_auto_roi.analyze import overlap
from scripts.rres_auto_roi.data import OCR, PINS, question_candidate
from scripts.rres_foveated_canvas.warp import plan
from scripts.rres_keep_where.runner import BASELINE, BOXES, GAIN, ORACLE_COUNT, ORACLE_SALT, ordered
from scripts.rres_keep_where.selector import THUMBNAIL_EDGE
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import ROOT, read, save, sha

from .diagnostic import ACTION_RUN, completed_db, json_lines


RUN = ROOT / "Qwen_vl/outputs/rres_local_reachability/ocr_geometry_cpu_20261127"
EPS = 1e-9


def axis_scale(lo, hi, edges, destination, original, strong):
    slopes = [(d1 - d0) / (s1 - s0)
              for s0, s1, d0, d1 in zip(edges, edges[1:], destination, destination[1:])
              if min(hi, s1) - max(lo, s0) > EPS]
    if not slopes:
        raise ValueError("A tight detected box was outside the registered warp")
    return min(min(slopes), original) / min(strong, original), len(slopes) > 1


def geometry_receipt(box, source_wh, native_wh, strong_wh, arm):
    warp = plan(BOXES[arm], native_wh, gain=GAIN)
    per_axis = []
    for index, axis in enumerate(("x", "y")):
        pieces = warp["axes"][axis]
        per_axis.append(axis_scale(box[index], box[index + 2], pieces["source_edges"], pieces["destination_edges"],
                                   source_wh[index], strong_wh[index]))
    return {"scale_xy": [gain for gain, _ in per_axis], "cross_boundary_xy": [cross for _, cross in per_axis],
            "conservative_gain": min(gain for gain, _ in per_axis)}


def plans_for_box(box, sizes):
    alternatives = {arm: geometry_receipt(box, *sizes, arm) for arm in BOXES}
    best = max(alternatives, key=lambda arm: alternatives[arm]["conservative_gain"])
    chosen = best if alternatives[best]["conservative_gain"] > 1. + EPS else BASELINE
    return chosen, alternatives


def image_wh(geometry):
    _, h, w = geometry["grid"]
    return w * 14, h * 14


def select(item, detector):
    started = perf_counter()
    hints = locator.question_hints(item["question"])
    row = {"id": item["id"], "selected_arm": BASELINE, "reflected_arm": BASELINE, "detector_used": False}
    if not hints["text_readout"]:
        return row | {"reason": "question_no_readout_cue", "front_ms": 1000 * (perf_counter() - started)}
    with Image.open(item["image_path"]) as raster:
        source = to_rgb(raster)
    frac = min(1., THUMBNAIL_EDGE / max(source.size))
    preview = tuple(max(32, round(side * frac / 32) * 32) for side in source.size)
    small = np.asarray(source.resize(preview, Image.Resampling.BOX), dtype=np.float32) / 255.
    tensor = np.ascontiguousarray(((small[..., ::-1] - locator._MEAN) / locator._STD).transpose(2, 0, 1)[None])
    probability, = detector.session.run(None, {detector.input_name: tensor})
    if probability.shape != (1, 1, preview[1], preview[0]) or not np.isfinite(probability).all():
        raise ValueError(f"Unexpected frozen detector response: {probability.shape}")
    ranked = locator._candidate_scores(locator._components(probability[0, 0], detector.cv2), preview, hints)
    box, reason, margin = locator._decide(ranked)
    row.update(detector_used=True, detector_reason=reason, detector_margin=margin)
    if box is not None:
        px = ranked[0]["pixel_box"]
        tight = [value / side for value, side in zip(px, preview * 2, strict=True)]
        reflected = [1 - tight[2], 1 - tight[3], 1 - tight[0], 1 - tight[1]]
        sizes = source.size, image_wh(item["geometry"]["rres20"]), image_wh(item["geometry"]["uniform118"])
        row["selected_arm"], row["candidate_geometry"] = plans_for_box(tight, sizes)
        row["reflected_arm"], _ = plans_for_box(reflected, sizes)
        row.update(tight=tight, detection_score=ranked[0]["score"],
                   reason="qualified_geometry" if row["selected_arm"] != BASELINE else "no_whole_field_gain")
    else:
        row["reason"] = reason
    return row | {"front_ms": 1000 * (perf_counter() - started)}


def decisions(manifest):
    panels = {"dev": [item for item in manifest["items"] if item["role"] == "dev"],
              "oracle": [item for item in manifest["items"] if item["role"] == "test"]}
    eligible = {item["id"]: item for item in panels["oracle"]}
    panels["oracle"] = [eligible[uid] for uid in ordered(eligible, ORACLE_SALT)[:ORACLE_COUNT]]
    if [len(rows) for rows in panels.values()] != [160, 256]:
        raise ValueError("Historical dev and oracle rosters changed")
    detector = locator.Locator()
    rows = {scope: [select(item, detector) for item in items] for scope, items in panels.items()}
    return panels, rows


def source_scores():
    with completed_db(ACTION_RUN, "inference_complete") as (db, _):
        minimum = db.execute("SELECT MIN(record_id) FROM records WHERE kind='oracle_qa'").fetchone()[0]
        maximum = db.execute("SELECT MAX(record_id) FROM records WHERE kind='heldout_qa'").fetchone()[0]
        if minimum <= maximum:
            raise ValueError("Expected only previously completed post-deploy oracle actions")
    results = defaultdict(dict)
    for row in json_lines(ACTION_RUN / "analysis/scores.jsonl"):
        if row["kind"] in ("dev_qa", "oracle_qa", "heldout_qa"):
            results[row["kind"], row["id"]][row["arm"]] = row
    return results


def add_outcomes(scope, decisions, items, scores, annotated_box):
    outcome = {"dev": ("dev_qa", "dev_qa"), "oracle": ("oracle_qa", "heldout_qa")}
    local_kind, ref_kind = outcome[scope]
    refs, selected, mirror = [], [], []
    witnesses = []
    for row, item in zip(decisions, items, strict=True):
        uid = row["id"]
        ref = scores[ref_kind, uid][BASELINE]
        locals_ = {arm: scores[local_kind, uid][arm] for arm in BOXES}
        if any(local["visual_tokens"] > ref["visual_tokens"] for local in locals_.values()):
            raise ValueError(f"A historical matched local candidate used more tokens: {uid}")
        cand = locals_.get(row["selected_arm"], ref)
        placebo = locals_.get(row["reflected_arm"], ref)
        refs.append(ref["score"])
        selected.append(cand["score"])
        mirror.append(placebo["score"])
        row.update(strong_score=ref["score"], selected_score=cand["score"], reflected_score=placebo["score"],
                   strong_tokens=ref["visual_tokens"], selected_tokens=cand["visual_tokens"],
                   strong_record_id=ref["record_id"], selected_record_id=cand["record_id"],
                   some_local_gain=any(x["score"] > ref["score"] + EPS for x in locals_.values()))
        observed = annotated_box.get(uid)
        if observed is not None:
            row["after_lock_annotation"] = observed
            target = observed["known_roi"]
            row["detection_target_fraction"] = overlap(row.get("tight"), target)["target_fraction"]
            if row["selected_arm"] != BASELINE:
                dims = (item["source_wh"], image_wh(item["geometry"]["rres20"]), image_wh(item["geometry"]["uniform118"]))
                row["target_geometry_after_lock"] = geometry_receipt(target, *dims, row["selected_arm"])
        if "target_geometry_after_lock" in row and (row["detection_target_fraction"] < .5 or any(
                row["target_geometry_after_lock"]["cross_boundary_xy"])):
            witnesses.append({"id": uid, "question": item["question"], "selected_arm": row["selected_arm"],
                              "expected_literal": observed["gold_text"], "strong_answer": ref["prediction"],
                              "chosen_answer": cand["prediction"], "target_fraction": row["detection_target_fraction"],
                              "target_cross_boundary_xy": row["target_geometry_after_lock"]["cross_boundary_xy"],
                              "target_gain": row["target_geometry_after_lock"]["conservative_gain"]})
    return paired(selected, refs), paired(mirror, refs), paired(selected, mirror), witnesses


def target_annotations(panels):
    if sha(OCR) != PINS[OCR]:
        raise ValueError("Historical TextOCR annotation bytes differ")
    ocr = read(OCR)
    paths = {scope: ACTION_RUN / "data" / name for scope, name in (
        ("dev", "fit_dev_targets_private.json"), ("oracle", "test_targets_private.json"))}
    output = {}
    for scope, items in panels.items():
        targets = read(paths[scope])["targets"]
        found, reasons = {}, Counter()
        for item in items:
            uid, parent = item["id"], item["source_image_id"]
            if parent not in ocr["imgToAnns"]:
                reasons["no_textocr_annotation"] += 1
                continue
            image = ocr["imgs"][parent]
            dims = [image["width"], image["height"]]
            if dims != item["source_wh"]:
                reasons["inconsistent_source_dimensions"] += 1
                continue
            anns = [ocr["anns"][i] for i in ocr["imgToAnns"][parent]]
            matched = question_candidate(item | targets[uid], anns, dims, reasons)
            if matched is not None:
                found[uid] = {key: matched[key] for key in ("gold_text", "known_roi", "ocr_annotation_id")}
        output[scope] = found, dict(reasons)
    return output


def summarize(scope, rows, items, scores, annotated):
    known, reject = annotated
    quality, reflected, against_reflection, witnesses = add_outcomes(scope, rows, items, scores, known)
    active = [row for row in rows if row["selected_arm"] != BASELINE]
    attempted = [row["front_ms"] for row in rows if row["detector_used"]]
    annotated_active = [row for row in active if "target_geometry_after_lock" in row]
    return {"n": len(rows), "reasons": dict(Counter(row["reason"] for row in rows)), "active": len(active),
            "true_action_opportunities": sum(row["some_local_gain"] for row in rows),
            "opportunities_activated": sum(row["some_local_gain"] for row in active),
            "true_vs_strong": quality, "reflected_vs_strong": reflected, "true_vs_reflection": against_reflection,
            "reflected_active": sum(row["reflected_arm"] != BASELINE for row in rows),
            "both_active_same_arm": sum(row["selected_arm"] == row["reflected_arm"] for row in active),
            "cpu_front_readout_ms": {"n": len(attempted), "mean": float(np.mean(attempted)),
                                      "p50": float(np.median(attempted)), "p95": float(np.quantile(attempted, .95))},
            "independent_textocr_target_count": len(known), "annotation_exclusions": reject,
            "annotated_activated": len(annotated_active),
            "active_detection_covers_under_half_target": sum(row["detection_target_fraction"] < .5 for row in annotated_active),
            "active_true_target_crosses_a_band": sum(any(row["target_geometry_after_lock"]["cross_boundary_xy"])
                                                       for row in annotated_active), "failure_witnesses": witnesses}


def run(output):
    locked = read(output / "protocol_lock.json")
    if (locked["source_sha256"] != sha(__file__) or locked["detector_sha256"] != locator.MODEL_SHA256
            or (output / "decisions.json").exists() or (output / "summary.json").exists()):
        raise ValueError("Protocol changed or fixed selection has already run")
    panels, selected = decisions(read(ACTION_RUN / "data/manifest.json"))
    save(output / "decisions.json", selected)
    selected_hash = sha(output / "decisions.json")
    scores = source_scores()
    annotations = target_annotations(panels)
    summary = {scope: summarize(scope, rows, panels[scope], scores, annotations[scope]) for scope, rows in selected.items()}
    summary |= {"preflight_selection_sha256": selected_hash, "source_sha256": sha(__file__),
                "new_gpu_calls": 0, "active_confirmation_accessed": False,
                "pose": "fixed detector, tight physical field gain, reflected spatial diagnostic, no fit or threshold search",
                "source_hashes": {str(path): sha(path) for path in (ACTION_RUN / "freeze.json", OCR,
                                                                     ACTION_RUN / "analysis/scores.jsonl")}}
    save(output / "summary.json", summary)
    save(output / "rows.json", selected)
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN)
    result = run(parser.parse_args().output.resolve())
    print(json.dumps({key: result[key] for key in ("dev", "oracle")}, indent=2, ensure_ascii=False), flush=True)
