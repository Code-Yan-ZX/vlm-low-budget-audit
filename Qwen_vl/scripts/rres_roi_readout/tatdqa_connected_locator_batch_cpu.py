"""Measure identical-width PP-OCR batching and a lexical ranking alternative."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import ceil, sqrt
from pathlib import Path
from shutil import copy2
from statistics import median
from time import perf_counter

from PIL import Image
import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_connected_locator_cpu as baseline
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = baseline.ROOT
OUT = ROOT / "cpu_tatdqa_connected_locator_width_batch_20261203"
PRIOR = baseline.OUT
PRIOR_SHA = "c424d60ac953ce6cb44362f149ddafc93ea9c5c43ca6b36ad68c5da4756e5f7c"
BATCH = 8
ENDPOINT = "raw_edge960"


def prepare(image):
    witness = baseline.ocr.witness
    width = min(witness.WIDTH_MAX, max(1, ceil(witness.HEIGHT * image.width / image.height)))
    resized = np.asarray(image.resize((width, witness.HEIGHT), Image.Resampling.BILINEAR), dtype=np.float32)
    tensor = np.zeros((3, witness.HEIGHT, ceil(width / 32) * 32), dtype=np.float32)
    tensor[:, :, :width] = resized[..., ::-1].transpose(2, 0, 1) / 127.5 - 1
    return tensor


def recognize(tensors, reader, batch):
    session, alphabet, name = reader
    groups = defaultdict(list)
    if batch:
        for i, tensor in enumerate(tensors):
            groups[tensor.shape[-1]].append(i)
    else:
        for i in range(len(tensors)):
            groups[i].append(i)
    outputs = [None] * len(tensors)
    count = 0
    start = perf_counter()
    for positions in groups.values():
        for lo in range(0, len(positions), BATCH):
            indices = positions[lo:lo + BATCH]
            packed = np.stack([tensors[i] for i in indices]) if batch else tensors[indices[0]][None]
            values = session.run(None, {name: packed})[0]
            if values.ndim != 3 or values.shape[0] != len(indices) or values.shape[-1] != len(alphabet) or not np.isfinite(values).all():
                raise ValueError("Invalid batched CTC dimensions or probabilities")
            for idx, probabilities in zip(indices, values, strict=True):
                codes = probabilities.argmax(-1)
                keep = (codes != 0) & np.r_[True, codes[1:] != codes[:-1]]
                text = "".join(alphabet[code] for code in codes[keep]).strip()
                scores = probabilities.max(-1)[keep]
                outputs[idx] = {"glyph_ids": codes[keep].tolist(), "text": text,
                                "confidence": float(scores.mean()) if len(scores) else 0.}
            count += 1
    return outputs, 1000 * (perf_counter() - start), count


def one_page(page, old, questions, detector, reader, renderer, reverse):
    begin = perf_counter()
    with Image.open(page["raw"]["path"]) as file:
        raw = file.convert("RGB")
    decode_ms = 1000 * (perf_counter() - begin)
    start = perf_counter()
    raster, fit, origin = baseline.detector_image(raw, renderer, ENDPOINT)
    detected = baseline.components(detector, raster, raw, fit, origin)
    detect_ms = 1000 * (perf_counter() - start)
    spans = detected[:baseline.MAX_SPANS]
    start = perf_counter()
    tensors = [prepare(raw.crop(row["bbox"])) for row in spans]
    packs_ms = 1000 * (perf_counter() - start)
    modes = (True, False) if reverse else (False, True)
    timed = {mode: recognize(tensors, reader, mode) for mode in modes}
    serial, serial_ms, serial_calls = timed[False]
    batch, batch_ms, batch_calls = timed[True]
    matching = [a["text"] == b["text"] and a["glyph_ids"] == b["glyph_ids"] for a, b in zip(serial, batch, strict=True)]
    drift = [abs(a["confidence"] - b["confidence"]) for a, b in zip(serial, batch, strict=True)]

    def words(readings):
        return [{**span, "text": row["text"], "recognition_confidence": row["confidence"]}
                for span, row in zip(spans, readings, strict=True) if row["text"]]

    restored, optimized = words(serial), words(batch)
    if len(detected) != old["detection_count"] or restored != old["observed_words"]:
        raise ValueError("The raw OCR replay changed the prior frozen 960-edge observations")
    decisions = {}
    for item in questions:
        variants = []
        for observations in (restored, optimized):
            anchors = baseline.anchor_candidates(observations, item["question"])
            candidates = baseline.paired_crops(anchors, observations, raw.size, item["question"], renderer)
            variants.append(([(row["bbox"], row["text"]) for row in anchors[:3]],
                             [(row["crop_xyxy"], row["anchor"]["text"], row["numeric"]["text"], row["axis"])
                              for row in candidates[:3]]))
        decisions[item["id"]] = {"top_anchors_equal": variants[0][0] == variants[1][0],
                                  "top_crops_equal": variants[0][1] == variants[1][1]}
    return {"parent": page["parent"], "detector_density": ENDPOINT, "bbox_count": len(spans), "matching_ctc_rows": sum(matching),
            "all_glyph_ids_and_text_equal": all(matching), "max_confidence_delta": max(drift),
            "confidence_values_bitwise_equal": sum(delta == 0. for delta in drift), "ranking_replay": decisions,
            "width_groups": dict(sorted(Counter(tensor.shape[-1] for tensor in tensors).items())),
            "cpu_decode_ms": decode_ms, "cpu_detect_ms": detect_ms, "cpu_shared_patch_preparation_ms": packs_ms,
            "serial_session_and_ctc_ms": serial_ms, "batched_session_and_ctc_ms": batch_ms,
            "serial_recognize_total_ms": packs_ms + serial_ms, "batched_recognize_total_ms": packs_ms + batch_ms,
            "serial_including_decode_detect_ms": decode_ms + detect_ms + packs_ms + serial_ms,
            "batched_including_decode_detect_ms": decode_ms + detect_ms + packs_ms + batch_ms,
            "serial_session_calls": serial_calls, "grouped_session_calls": batch_calls,
            "order": ["batch" if mode else "serial" for mode in modes]}


def longest(query, observed):
    return max((j - i for i in range(len(observed)) for j in range(i + 1, len(observed) + 1)
                if baseline.contains(query, observed[i:j])), default=0)


def grams(words):
    value = " ".join(words)
    return {value[i:i+3] for i in range(len(value) - 2)}


def overlap_rank(observations, question):
    query = baseline.meaningful(question)
    prior = {tuple(row["bbox"]): row for row in baseline.anchor_candidates(observations, question)}
    windows = [grams(query[i:j]) for i in range(len(query)) for j in range(i + 1, min(i + 5, len(query)) + 1)]
    updated = []
    for row in observations:
        words = baseline.meaningful(row["text"])
        contiguous = longest(query, words)
        anchor = prior.get(tuple(row["bbox"]))
        if not words or anchor is None:
            continue
        actual = grams(words)
        ngram = max((len(actual & offered) / len(actual | offered) for offered in windows if actual | offered), default=0.)
        score = (1.55 * contiguous + 1.60 * ngram + .40 * anchor["anchor_score"]) / sqrt(max(1., len(words) / 3))
        updated.append({**anchor, "anchor_score": score, "longest_contiguous_content_terms": contiguous, "char_trigram_iou": ngram})
    return sorted(updated, key=lambda row: (-row["anchor_score"], row["bbox"]))


def alternative(originals, questions, renderer):
    revised = []
    for row in originals:
        query = questions[row["id"]]
        observations = row["observed_words"]
        anchors = overlap_rank(observations, query["question"])
        pairs = baseline.paired_crops(anchors, observations, query["raw"]["wh"], query["question"], renderer)
        revised.append({**row, "top_anchors": anchors[:3], "crop_candidates": pairs[:3], "selected": pairs[0] if pairs else None})
    return revised


def stage(out):
    if out.exists() or verify_freeze(PRIOR) != PRIOR_SHA:
        raise ValueError("Expected the previous frozen locator run and a separate destination")
    questions = {item["id"]: item for item in read(PRIOR / "question_and_pixels_only.json")["rows"]}
    original = [row for row in read(PRIOR / "predictions_before_annotation.json")["rows"] if row["endpoint"] == ENDPOINT]
    first = {}
    by_parent = defaultdict(list)
    for row in original:
        first.setdefault(row["parent"], row)
        by_parent[row["parent"]].append(questions[row["id"]])
        if first[row["parent"]]["observed_words"] != row["observed_words"]:
            raise ValueError("Raw OCR is not question-independent")
    if len(questions) != 10 or len(first) != 5:
        raise ValueError("The five-parent development panel changed")
    out.mkdir(exist_ok=False)
    renderer = baseline.frozen_renderer()
    ranked = out / "alternate_ranking_before_evaluation.json"
    save(ranked, {"rows": alternative(original, questions, renderer), "model_outcomes_read": False})
    model, deps = baseline.ocr.model_files()
    reader = baseline.ocr.recognizer(model)
    session, alphabet, input_name = reader
    probes = []
    for width in (32, 128, 512):
        for n in (1, 2, BATCH):
            sample = session.run(None, {input_name: np.zeros((n, 3, 48, width), dtype=np.float32)})[0]
            if sample.shape != (n, width // 8, len(alphabet)):
                raise ValueError("Expected exactly compatible batch/time axes")
            probes.append({"batch": n, "width": width, "output_shape": list(sample.shape)})
    detector = baseline.locator.Locator()
    records = [one_page(questions[item["id"]], item, by_parent[parent], detector, reader, renderer, bool(i % 2))
               for i, (parent, item) in enumerate(first.items())]
    fields = {}
    for page in read(baseline.geometry.OUT / "report.json")["pages"]:
        numbers = {word["word_id"]: word for word in page["all_annotated_digit_guards"]}
        fields.update({row["id"]: (row, numbers[row["value_annotation_id"]]) for row in page["fields"]})
    original_scores = baseline.evaluate(original, fields)
    alternative_scores = baseline.evaluate(read(ranked)["rows"], fields)
    comparisons = {name: {key: sum(row[key] for row in rows) for key, val in rows[0].items() if type(val) is bool}
                   for name, rows in (("frozen_overlap", original_scores), ("contiguous_plus_trigrams", alternative_scores))}
    proof = out / "report.json"
    save(proof, {"scope": "Existing 960-edge TAT-DQA locator detector and fixed OCR crops, five exposed pages and ten questions.",
                 "input_inference_shape": session.get_inputs()[0].shape, "dynamic_batch_probes": probes,
                 "function_preserving": all(row["all_glyph_ids_and_text_equal"] for row in records),
                 "max_mean_ctc_confidence_delta": max(row["max_confidence_delta"] for row in records),
                 "ms_component_medians": {key: median(row[key] for row in records) for key in records[0] if key.endswith("_ms")},
                 "session_calls": {mode: sum(row[key] for row in records) for mode, key in
                                   (("serial", "serial_session_calls"), ("batched", "grouped_session_calls"))},
                 "old_and_new_ranking": comparisons, "ranking_evaluation": {"frozen_overlap": original_scores,
                                                                            "contiguous_plus_trigrams": alternative_scores},
                 "alternative_ranking_frozen_sha256": sha(ranked), "pages": records,
                 "measurement_limit": "One paired execution per page in alternating CPU order after warmup, same detected boxes and shape-exact "
                                        "width groups. Page read, detector and shared tensor production counted once per request for either mode. "
                                        "Small development comparison, no VLM or deployment quality inference."})
    snap = Path(copy2(__file__, out / Path(__file__).name))
    paths = {proof, snap, ranked, PRIOR / "freeze.json", *deps, *[Path(q["raw"]["path"]) for q in questions.values()]}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths)]})
    print(read(proof)["ms_component_medians"], comparisons, verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    stage(cli.parse_args().out.resolve())
