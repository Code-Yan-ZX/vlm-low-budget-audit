"""Diagnose the stock locator on the frozen 160-parent TextVQA confirmation panel."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

import locator
from scripts.rres_repair.common import read, save, sha, status, verify_freeze
from scripts.rres_roi_readout.operational_locator_cc import reach


MANIFEST_SHA = "224594c0dd6a6289786d635742b5d5d9d91f998270338f22cb76e74c18de7674"
HISTORICAL_SHA = "57d5c059c230a0ea8e577811b4b4803397c0f57b054a856797d66883efd3a840"
THRESHOLDS = {"full_at_8px": (.99, 8), "coverage95_at_12px": (.95, 12)}
EDGES = (384, 640)
LOW, SOURCE = "context_lowcrop", "context_sourcecrop"


def detector_trace(detector, image, hints, edge):
    started = perf_counter()
    if edge == locator.THUMBNAIL_EDGE:
        preview = locator._thumbnail(image, detector.cv2)
    else:
        shrink = min(1., edge / max(image.size))
        size = tuple(max(32, round(n * shrink / 32) * 32) for n in image.size)
        preview = detector.cv2.resize(np.asarray(image), size, interpolation=detector.cv2.INTER_AREA)
    height, width = preview.shape[:2]
    bgr = preview[..., ::-1].astype(np.float32) / 255.
    tensor = np.ascontiguousarray(((bgr - locator._MEAN) / locator._STD).transpose(2, 0, 1)[None])
    scores = detector.session.run(None, {detector.input_name: tensor})[0]
    if scores.shape != (1, 1, height, width) or not np.isfinite(scores).all():
        raise ValueError(f"Unexpected detector score array: {scores.shape}")
    spans = locator._components(scores[0, 0], detector.cv2)
    ranked = locator._candidate_scores(spans, (width, height), hints)
    selected, reason, margin = locator._decide(ranked)
    return {"preview_wh": [width, height], "filtered_components": len(spans), "ranked": ranked,
            "selected_with_gate_bypassed": selected, "reason_with_gate_bypassed": reason, "margin": margin,
            "detector_and_rank_ms": (perf_counter() - started) * 1000}


def predict(input_rows, detector):
    rows = []
    for entry in input_rows:
        start = perf_counter()
        payload = entry["path"].read_bytes()
        with Image.open(BytesIO(payload)) as opened:
            image = opened.convert("RGB")
        decode_ms = 1000 * (perf_counter() - start)
        if (hashlib.sha256(payload).hexdigest() != entry["sha256"] or list(image.size) != entry["wh"]
                or hashlib.sha256(image.tobytes()).hexdigest() != entry["rgb_sha256"]):
            raise ValueError(f"Frozen original raster changed: {entry['id']}")
        stock = detector.locate(image, entry["question"])
        hints = locator.question_hints(entry["question"])
        traces = {str(edge): detector_trace(detector, image, hints, edge) for edge in EDGES}
        trace = traces[str(locator.THUMBNAIL_EDGE)]
        if hints["text_readout"]:
            if (trace["ranked"][:5] != stock["candidates"] or len(trace["ranked"]) != stock["candidate_count"]
                    or trace["selected_with_gate_bypassed"] != stock["roi"] or trace["preview_wh"] != stock["thumbnail_wh"]
                    or trace["reason_with_gate_bypassed"] != stock["reason"] or trace["margin"] != stock["margin"]):
                raise ValueError(f"Instrumented locator does not exactly replay stock: {entry['id']}")
        elif stock["reason"] != "question_no_text_cue" or stock["detector_calls"] or stock["roi"] is not None:
            raise ValueError(f"Stock locator no-text gate changed: {entry['id']}")
        rows.append({"id": entry["id"], "image_wh": list(image.size), "decode_ms": decode_ms,
                     "stock": stock, "trace_by_edge": traces})
    return rows


def audit_selection(trace, target, wh, gate, coverage_threshold, min_height):
    measurements = [reach(entry["roi"], target, wh) for entry in trace["ranked"]]
    covered = [rank for rank, (coverage, _) in enumerate(measurements, 1) if coverage >= coverage_threshold]
    usable = [rank for rank, (coverage, px) in enumerate(measurements, 1)
              if coverage >= coverage_threshold and px >= min_height]
    selected = trace["selected_with_gate_bypassed"] if gate else None
    selection_coverage, selection_px = reach(selected, target, wh)
    accepted = selected is not None and bool(usable) and usable[0] == 1
    if not covered:
        stage = "no_spatially_covering_candidate"
    elif not usable:
        stage = "covering_candidate_too_wide"
    elif not gate:
        stage = "question_gate"
    elif usable[0] != 1:
        stage = "usable_candidate_below_top1"
    elif selected is None:
        stage = "usable_top1_rejected"
    else:
        stage = "selected_usable"
    return {"stage": stage, "first_cover_rank": covered[0] if covered else None,
            "first_usable_rank": usable[0] if usable else None, "pool_covers": bool(covered),
            "pool_usable": bool(usable), "top8_usable": bool(usable and usable[0] <= 8),
            "top1_usable": bool(usable and usable[0] == 1), "selected_usable": accepted,
            "selected_emitted": selected is not None, "selected_coverage": selection_coverage,
            "selected_projected_px": selection_px, "selected_reason": trace["reason_with_gate_bypassed"] if gate
            else "question_no_text_cue", "top1_would_be_usable_without_question_gate": bool(usable and usable[0] == 1),
            "max_pool_coverage": max((p[0] for p in measurements), default=0.),
            "max_projected_px_among_covering": max((measurements[rank - 1][1] for rank in covered), default=0.)}


def summarize(rows):
    output = {}
    counters = ("pool_covers", "pool_usable", "top8_usable", "top1_usable", "selected_usable", "selected_emitted")
    timing = lambda samples: {"median": float(np.median(samples)), "p95": float(np.quantile(samples, .95))}
    for name, group in (("all160", rows), ("positive15", [row for row in rows if row["historical_gain"] > 0]),
                        ("nonpositive145", [row for row in rows if row["historical_gain"] <= 0])):
        summary = {"n": len(group), "question_gate_passes": sum(row["question_gate"] for row in group),
                   "stock_decode_and_locator_ms": timing([row["stock_decode_and_locator_ms"] for row in group]),
                   "by_edge": {}}
        for edge in map(str, EDGES):
            by_edge = {"decode_detector_and_rank_ms": timing([row["measurements"][edge]["decode_detector_and_rank_ms"]
                                                               for row in group])}
            for key in THRESHOLDS:
                measured = [row["measurements"][edge][key] for row in group]
                by_edge[key] = {metric: sum(r[metric] for r in measured) for metric in counters}
                by_edge[key].update(gated_pool_usable=sum(row["question_gate"] and r["pool_usable"]
                                                          for row, r in zip(group, measured, strict=True)),
                                    stages=dict(Counter(row["stage"] for row in measured)))
            summary["by_edge"][edge] = by_edge
        output[name] = summary
    return output


def run(manifest, historical, out):
    if sha(manifest) != MANIFEST_SHA:
        raise ValueError("Expected the frozen independent TextVQA 160-parent evaluation manifest")
    roster = read(manifest)["items"]
    if len(roster) != 160 or any(len({it[key] for it in roster}) != 160 for key in ("id", "parent")):
        raise ValueError("Expected one question per each of the fixed 160 parents")
    inputs = [{**row["raw"], "id": row["id"], "question": row["question"],
               "path": manifest.parent / row["raw"]["path"]} for row in roster]
    status(out, "proposing", n_input=160)
    engine = locator.Locator()
    predictions = predict(inputs, engine)
    prediction_file = out / "locator_predictions.json"
    save(prediction_file, {"manifest_sha256": MANIFEST_SHA, "locator": engine.metadata, "rows": predictions,
                           "detector_does_not_receive_gold_boxes_or_scores": True})
    snapshot = list((out / "runtime").glob("*"))
    proposal_frozen = out / "proposal_freeze.json"
    proposal_files = [prediction_file, manifest, *snapshot, Path(engine.metadata["model_path"])]
    save(proposal_frozen, {"files": [{"path": str(path), "sha256": sha(path)} for path in proposal_files]})

    if sha(historical) != HISTORICAL_SHA:
        raise ValueError("Expected the historical paired-confirmation report used to identify the 15 gains")
    historical_panel = read(historical)
    ledger = historical.parent.parent / "requests.jsonl"
    if historical_panel["audit"]["manifest_sha256"] != MANIFEST_SHA or sha(ledger) != historical_panel["audit"]["ledger_sha256"]:
        raise ValueError("Historical report does not bind the frozen parent roster and model responses")
    outcomes = {r["id"]: r for r in historical_panel["quality"]["rows"]}
    if set(outcomes) != {r["id"] for r in roster}:
        raise ValueError("Historical outcomes do not cover all 160 frozen parents")

    scored = []
    for item, prediction in zip(roster, predictions, strict=True):
        uid = item["id"]
        score = outcomes[uid]["consensus"]
        if prediction["id"] != uid or outcomes[uid]["parent"] != item["parent"]:
            raise ValueError("Frozen question identity changed")
        context, crop = item["arms"][SOURCE]["views"]
        if crop["wh"] != [112, 112] or item["arms"][SOURCE]["actual_visual_k"] != item["arms"][LOW]["actual_visual_k"]:
            raise ValueError(f"Original confirmation crop budget changed: {uid}")
        target, wh = item["bbox_normalized_xyxy"], prediction["image_wh"]
        gate = prediction["stock"]["hints"]["text_readout"]
        metrics = {edge: {**{name: audit_selection(trace, target, wh, gate, *threshold)
                             for name, threshold in THRESHOLDS.items()},
                          "decode_detector_and_rank_ms": trace["detector_and_rank_ms"] + prediction["decode_ms"]}
                   for edge, trace in prediction["trace_by_edge"].items()}
        a, b = reach(item["crop_normalized_xyxy"], target, wh)
        scored.append({"id": uid, "parent": item["parent"], "question": item["question"], "gold": item["gold"],
                       "historical_gain": score[SOURCE] - score[LOW], "historical_scores": {SOURCE: score[SOURCE], LOW: score[LOW]},
                       "historical_answers": {arm: outcomes[uid]["answers"][arm] for arm in (LOW, SOURCE)},
                       "target_bbox": target, "image_wh": wh, "historical_context_wh": context["wh"],
                       "historical_visual_k": item["arms"][SOURCE]["actual_visual_k"], "question_gate": gate,
                       "historical_crop_geometry": {"coverage": a, "projected_px": b}, "measurements": metrics,
                       "stock_decode_and_locator_ms": prediction["stock"]["elapsed_ms"] + prediction["decode_ms"]})
    if sum(row["historical_gain"] > 0 for row in scored) != 15:
        raise ValueError("The registered historical positive subgroup must contain exactly 15 gains")
    report = out / "report.json"
    save(report, {"status": "complete", "scope": "outcome-exposed development CPU geometry, no new QA",
                  "threads": engine.metadata["cpu_threads"], "training": False, "gpu_requests": 0,
                  "thresholds": THRESHOLDS, "proposal_freeze_sha256": sha(proposal_frozen),
                  "original_report_sha256": HISTORICAL_SHA, "summary": summarize(scored), "rows": scored})
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)}
                                          for path in [*proposal_files, proposal_frozen, historical, ledger, report]]})
    status(out, "complete", parents=160, positives=15, freeze_sha256=verify_freeze(out))
    print(report, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("historical", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.manifest.resolve(strict=True), args.historical.resolve(strict=True), args.output.resolve(strict=True))
