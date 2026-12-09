"""Evaluate a text-first connected-ROI locator without author-box inputs."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import math
from pathlib import Path
import re
from shutil import copy2
from statistics import median
from time import perf_counter
import unicodedata

from PIL import Image
import numpy as np

from scripts.rres_auto_roi import locator
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import tatdqa_native_connected_fields as connected
from scripts.rres_roi_readout import tatdqa_native_cue_band as band
from scripts.rres_roi_readout import tatdqa_native_cue_geometry as geometry
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin


ROOT = geometry.ROOT
RUN = ROOT / "tatdqa_native_connected_fields_qwen3_20261203"
OUT = ROOT / "cpu_tatdqa_connected_raw_locator_20261203"
RUN_SHA = "1adfdd6b1205c8274aac068bb07fb8e58bc5b030b1181d4fb42a03590c9649c1"
ENDPOINTS = ("context70", "raw_edge960")
MAX_SPANS, LOCAL_K = 128, 14
STOPS = set("what is was were are the for from how of on an a by to in as at and or with did does total amount".split())
NUMBER = re.compile(r"^[$£€]?\s*\(?[-+−]?\s*\d(?:[\d,. ]*\d)?\)?%?$")
YEAR = re.compile(r"^(?:19|20)\d{2}$")
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
ABBREV = re.compile(r"\b(?:[a-z]\.){2,}")


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def tokens(text):
    return WORDS.findall(ABBREV.sub(lambda match: match[0].replace(".", ""), normalize(text)))


def meaningful(text):
    return [term for term in tokens(text) if term not in STOPS and any(c.isalpha() for c in term)]


def contains(tokens_all, wanted):
    count = len(wanted)
    return bool(count and any(tokens_all[start:start + count] == wanted for start in range(len(tokens_all) - count + 1)))


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def bounding(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def detector_image(raw, renderer, endpoint):
    if endpoint == "context70":
        canvas = (224, 320)
    else:
        scale = min(1., 960 / max(raw.size))
        canvas = tuple(max(32, int(round(side * scale / 32)) * 32) for side in raw.size)
    fit = renderer.fitted_size(*raw.size, canvas)
    image, origin = renderer.canvas(raw, canvas, fit)
    return image, fit, origin


def components(detector, image, raw, fit, origin):
    h, w = image.height, image.width
    rgb = np.asarray(image)
    bgr = rgb[..., ::-1].astype(np.float32) / 255.
    tensor = np.ascontiguousarray(((bgr - locator._MEAN) / locator._STD).transpose(2, 0, 1)[None])
    scores = detector.session.run(None, {detector.input_name: tensor})[0]
    if scores.shape != (1, 1, h, w) or not np.isfinite(scores).all():
        raise ValueError("Unexpected CPU detector map")
    probabilities = scores[0, 0]
    mask = (probabilities > locator.MAP_THRESHOLD).astype(np.uint8)
    _, regions, stats, _ = detector.cv2.connectedComponentsWithStats(mask, connectivity=8)
    weights = np.bincount(regions.ravel(), probabilities.ravel(), minlength=len(stats))
    spans = []
    for k, (x, y, span_w, span_h, area) in enumerate(stats[1:], start=1):
        score = float(weights[k] / area)
        if min(span_w, span_h) < 3 or area < 15 or score < locator.MIN_COMPONENT_SCORE or span_w * span_h > w * h * .24:
            continue
        pad = .40 * span_h
        proposed = (x - pad, y - pad, x + span_w + pad, y + span_h + pad)
        mapped = [(point - origin[i % 2]) * raw.size[i % 2] / fit[i % 2] for i, point in enumerate(proposed)]
        box = [max(0, math.floor(mapped[0])), max(0, math.floor(mapped[1])),
               min(raw.width, math.ceil(mapped[2])), min(raw.height, math.ceil(mapped[3]))]
        if box[0] < box[2] and box[1] < box[3]:
            spans.append({"bbox": box, "detector_score": score})
    return sorted(spans, key=lambda row: (-row["detector_score"], row["bbox"]))


def anchor_candidates(words, question):
    terms = meaningful(question)
    qset = set(terms)
    frequency = Counter(term for row in words for term in set(meaningful(row["text"])))
    anchors = []
    for row in words:
        phrase = meaningful(row["text"])
        overlap = set(phrase) & qset
        if not overlap:
            continue
        specificity = sum(math.log1p(len(words) / frequency[token]) for token in overlap)
        confidence = row["recognition_confidence"]
        score = specificity / math.sqrt(len(phrase)) * (0.75 + .25 * confidence)
        if contains(terms, phrase):
            score *= 1.25
        anchors.append({**row, "matched_question_terms": sorted(overlap), "anchor_score": score})
    return sorted(anchors, key=lambda row: (-row["anchor_score"], row["bbox"]))


def local_year_bonus(number, year_boxes):
    x, y = center(number["bbox"])
    h = number["bbox"][3] - number["bbox"][1]
    scores = [math.exp(-abs(x - xx) / max(h * 2, 1)) / (1 + (y - yy) / max(14 * h, 1))
              for xx, yy in year_boxes if 0 < y - yy < 28 * h and abs(x - xx) < 3 * h]
    return max(scores, default=0.)


def paired_crops(anchors, words, raw_wh, question, renderer):
    years = {token for token in tokens(question) if YEAR.match(token)}
    year_boxes = [center(w["bbox"]) for w in words if w["text"].strip() in years]
    numbers = [w for w in words if NUMBER.fullmatch(w["text"].strip()) and not YEAR.fullmatch(w["text"].strip())]
    candidates = []
    for anchor in anchors[:12]:
        ax, ay = center(anchor["bbox"])
        ah = anchor["bbox"][3] - anchor["bbox"][1]
        for number in numbers:
            nx, ny = center(number["bbox"])
            nh = number["bbox"][3] - number["bbox"][1]
            h = (ah + nh) / 2
            if nx > ax and abs(ny - ay) <= .60 * h and nx - ax >= .65 * ah:
                axis, error, distance = "row", abs(ny - ay) / h, (nx - ax) / raw_wh[0]
            elif ny > ay and abs(nx - ax) <= max(1.25 * h, .6 * (anchor["bbox"][2] - anchor["bbox"][0])):
                axis, error, distance = "column", abs(nx - ax) / h, (ny - ay) / raw_wh[1]
            else:
                continue
            box = bounding((anchor["bbox"], number["bbox"]))
            fit_canvas, fit = band.fit_canvas(renderer, box, connected.CANVASES[LOCAL_K])
            height = min(ah, nh) * fit[1] / (box[3] - box[1])
            if height < 6:
                continue
            visible_interference = sum(w is not number and intersection_area(box, w["bbox"]) > 0 for w in numbers)
            score = (anchor["anchor_score"] + .35 * number["recognition_confidence"] + .65 * local_year_bonus(number, year_boxes)
                     - .55 * error - .85 * distance - .35 * visible_interference)
            candidates.append({"anchor": anchor, "numeric": number, "axis": axis, "crop_xyxy": box, "canvas_wh": fit_canvas,
                               "fitted_wh": fit, "score": score, "recognized_competing_numbers_inside": visible_interference})
    return sorted(candidates, key=lambda row: (-row["score"], row["crop_xyxy"]))


def choose(source, endpoint, detector, reader, renderer):
    total = perf_counter()
    started = perf_counter()
    with Image.open(source["raw"]["path"]) as file:
        raw = file.convert("RGB")
    decode = perf_counter() - started
    started = perf_counter()
    image, fit, origin = detector_image(raw, renderer, endpoint)
    detected = components(detector, image, raw, fit, origin)
    detect = perf_counter() - started
    started = perf_counter()
    words = []
    for row in detected[:MAX_SPANS]:
        witness = ocr.witness.transcribe(*reader, raw.crop(row["bbox"]))
        if witness["text"].strip():
            words.append({**row, "text": witness["text"].strip(), "recognition_confidence": witness["mean_ctc_confidence"] or 0.})
    recognize = perf_counter() - started
    started = perf_counter()
    anchors = anchor_candidates(words, source["question"])
    pairs = paired_crops(anchors, words, raw.size, source["question"], renderer)
    ranking = perf_counter() - started
    return {"id": source["id"], "parent": source["parent"], "endpoint": endpoint, "detector_canvas_wh": image.size,
            "baseline_question_gate_opens": locator.question_hints(source["question"])["text_readout"],
            "detection_count": len(detected), "recognition_calls": min(MAX_SPANS, len(detected)), "observed_words": words,
            "top_anchors": anchors[:3], "crop_candidates": pairs[:3], "selected": pairs[0] if pairs else None,
            "cpu_decode_ms": 1000 * decode, "cpu_detect_ms": 1000 * detect, "cpu_recognize_ms": 1000 * recognize,
            "cpu_rank_ms": 1000 * ranking, "decode_plus_locator_ms": 1000 * (perf_counter() - total)}


def coverage(outer, inner):
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return intersection_area(outer, inner) / area if area else 0.


def exact_anchor(candidate, lines):
    return all(contains(tokens(candidate["text"]), tokens(line["text"]))
               and coverage(candidate["bbox"], line["source_xyxy"]) >= .70 for line in lines)


def evaluate(selection, targets):
    stats = []
    for row in selection:
        field, number = targets[row["id"]]
        lines = field["lexical_lines"]
        selected = row["selected"]
        top = row["top_anchors"]
        matched = [exact_anchor(anchor, lines) for anchor in top]
        values = {"id": row["id"], "parent": row["parent"], "endpoint": row["endpoint"], "has_proposal": bool(selected),
                  "top1_role_anchor_exact": bool(matched and matched[0]), "top3_role_anchor_exact": any(matched),
                  "all_expected_label_lines_detected": all(any(exact_anchor(observed, [line]) for observed in row["observed_words"])
                                                         for line in lines),
                  "selected_anchor_exact": bool(selected and exact_anchor(selected["anchor"], lines)),
                  "exact_numeric_detector_available": any(normalize(w["text"]) == normalize(number["text"])
                                                          and coverage(w["bbox"], number["source_xyxy"]) >= .70
                                                          for w in row["observed_words"]),
                  "selected_exact_number": bool(selected and normalize(selected["numeric"]["text"]) == normalize(number["text"])
                                                and coverage(selected["numeric"]["bbox"], number["source_xyxy"]) >= .70),
                  "label_min_coverage": min(coverage(selected["crop_xyxy"], line["source_xyxy"]) for line in lines) if selected else 0.,
                  "number_coverage": coverage(selected["crop_xyxy"], number["source_xyxy"]) if selected else 0.}
        values["joint_label_number_covered"] = min(values["label_min_coverage"], values["number_coverage"]) >= .95
        stats.append(values)
    return stats


def build(out):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = geometry.compat_file_digest
    if out.exists() or verify_freeze(RUN) != RUN_SHA or verify_freeze(geometry.OUT) != band.GEOMETRY_SHA:
        raise ValueError("Expected the exact connected development roster, geometry and a fresh output")
    # Strip geometry from the source roster before invoking the selector.
    preregistered = read(RUN / "manifest.json")
    raw_by_parent = {row["parent"]: row["raw"] for row in read(geometry.OUT / "report.json")["pages"]}
    public = [{"id": row["original_id"], "parent": row["parent"], "question": row["question"], "raw": raw_by_parent[row["parent"]]}
              for row in preregistered["items"] if row["image_order"] == "as_registered"]
    if len(public) != 10 or len({row["parent"] for row in public}) != 5:
        raise ValueError("All five original developers' panels must contribute both original questions")
    out.mkdir(exist_ok=False)
    raw_input = out / "question_and_pixels_only.json"
    save(raw_input, {"rows": public, "model_outcomes_read": False})
    detector = locator.Locator()
    source, reader_deps = ocr.model_files()
    reader = ocr.recognizer(source)
    renderer = frozen_renderer()
    warmup = {endpoint: choose(public[0], endpoint, detector, reader, renderer)["decode_plus_locator_ms"] for endpoint in ENDPOINTS}
    predictions = [choose(row, endpoint, detector, reader, renderer) for row in public for endpoint in ENDPOINTS]
    chosen = out / "predictions_before_annotation.json"
    save(chosen, {"scope": "Predictions and timing frozen before source geometry adjudication.", "rows": predictions})
    prediction_sha = sha(chosen)
    # Ground truth is only passed to this downstream evaluator.
    target_rows = read(geometry.OUT / "report.json")["pages"]
    targets = {}
    for page in target_rows:
        numbers = {rec["word_id"]: rec for rec in page["all_annotated_digit_guards"]}
        targets.update({f["id"]: (f, numbers[f["value_annotation_id"]]) for f in page["fields"]})
    metrics = evaluate(read(chosen)["rows"], targets)
    comparisons = {}
    for endpoint in ENDPOINTS:
        runs = [r for r in predictions if r["endpoint"] == endpoint]
        rows = [r for r in metrics if r["endpoint"] == endpoint]
        counts = {key: sum(r[key] for r in rows) for key, val in rows[0].items() if type(val) is bool}
        comparisons[endpoint] = {"counts_out_of_ten_original_questions": counts,
                                 "mean_ocr_calls_per_request": sum(r["recognition_calls"] for r in runs) / len(runs),
                                 "request_cpu_ms_median": {key: median(row[key] for row in runs) for key in runs[0] if key.endswith("_ms")},
                                 "request_cpu_ms_min_max": [min(r["decode_plus_locator_ms"] for r in runs),
                                                           max(r["decode_plus_locator_ms"] for r in runs)]}
    report = out / "report.json"
    save(report, {"scope": "Untrained query/geometry heuristics applied to 5 exposed TAT-DQA initial connected parents and 10 originals.",
                  "detector": detector.metadata, "ocr_cap": MAX_SPANS, "crop_visual_k": LOCAL_K,
                  "input_prediction_sha256_before_target_matching": prediction_sha,
                  "only_selector_inputs": "Raw page RGB and the original question. Author annotation identities are only evaluated downstream.",
                  "cpu_warmup_ms": warmup, "results": comparisons, "rows": metrics,
                  "limitation": "CPU timings exclude ONNX session setup, model inference and QA result scoring. "
                                "The selector proposes a single crop for the asked role, not the prior two-role oracle. "
                                "Tight OCR takes pixels from the original page even when detection uses the 70-token context. "
                                "Single crop geometry and coverage cannot establish deployment QA accuracy."})
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    paths = {snapshot, raw_input, chosen, report, Path(locator.__file__), Path(locator.MODEL_PATH), RENDERER, RUN / "freeze.json",
             RUN / "manifest.json", geometry.OUT / "freeze.json", geometry.OUT / "report.json", *reader_deps}
    paths.update(Path(row["raw"]["path"]) for row in public)
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths)]})
    print(comparisons, verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    build(cli.parse_args().out.resolve())
