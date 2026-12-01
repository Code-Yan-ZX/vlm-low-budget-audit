"""Check whether one recognized crop reaches a stored stock decoding decision."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
from time import perf_counter
from urllib.request import urlopen

import numpy as np
from PIL import Image
from qwen_vl_utils.vision_process import to_rgb
from tokenizers import Tokenizer

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_auto_roi.locator import (
    MODEL_SHA256 as DETECTOR_SHA, ORT_ROOT, Locator, _MEAN, _STD, _candidate_scores,
    _components, _decide, _pinned_module, question_hints,
)
from scripts.rres_repair.common import MODEL, ROOT, read, save, sha


SOURCE = ROOT / "Qwen_vl/outputs/rres_conditional_decode/run_20261127"
DEFAULT = ROOT / "Qwen_vl/outputs/rres_ocr_lexical_probe/cpu_20261127"
RECOGNIZER_URL = ("https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/"
                  "onnx/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile.onnx")
RECOGNIZER_SHA = "e8770c967605983d1570cdf5352041dfb68fa0c21664f49f47b155abd3e0e318"
SETTINGS = {"preview_edge": 192, "crop_height": 48, "crop_width_cap": 160, "crop_width_min": 16,
            "max_transcript_chars": 20, "mean_ctc_confidence_min": .90, "min_ctc_confidence_min": .70,
            "stock_margin_max_exclusive": .75, "stock_top_k": 2, "stock_prefix_max_steps": 4}


def load_recognizer():
    with urlopen(RECOGNIZER_URL, timeout=20) as asset:
        model = asset.read(20 * 1024 * 1024)
    if sha256(model).hexdigest() != RECOGNIZER_SHA:
        raise ValueError("Unexpected public OCR recognizer bytes")
    ort = _pinned_module("onnxruntime", ORT_ROOT, "1.22.0")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])


def front_end(item, detector, recognizer):
    started = perf_counter()
    with Image.open(item["image_path"]) as source:
        image = to_rgb(source)
    fraction = min(1., SETTINGS["preview_edge"] / max(image.size))
    preview = tuple(max(32, round(side * fraction / 32) * 32) for side in image.size)
    thumb = np.asarray(image.resize(preview, Image.Resampling.BOX), dtype=np.float32) / 255.
    tensor = np.ascontiguousarray(((thumb[..., ::-1] - _MEAN) / _STD).transpose(2, 0, 1)[None])
    probability = detector.session.run(None, {detector.input_name: tensor})[0][0, 0]
    ranked = _candidate_scores(_components(probability, detector.cv2), preview, question_hints(item["question"]))
    localized, reason, margin = _decide(ranked)
    out = {"single_box": localized is not None, "detector_reason": reason, "detector_margin": margin,
           "preview_wh": list(preview), "recognizer_called": False, "high_confidence": False}
    if localized is not None:
        x0, y0, x1, y1 = ranked[0]["pixel_box"]
        line_height = y1 - y0
        preview_crop = (x0 - .16 * line_height, y0 - .23 * line_height,
                        x1 + .16 * line_height, y1 + .23 * line_height)
        coords = [max(0, min(target, round(value * target / old)))
                  for value, target, old in zip(preview_crop, image.size * 2, preview * 2)]
        crop = np.array(image.crop(coords), dtype=np.uint8)
        height, width = crop.shape[:2]
        target_height = SETTINGS["crop_height"]
        target_width = ceil(target_height * width / height)
        out.update(crop_box=coords, resized_width=target_width)
        if SETTINGS["crop_width_min"] <= target_width <= SETTINGS["crop_width_cap"]:
            padded_width = ceil(target_width / 32) * 32
            tensor = np.zeros((1, 3, target_height, padded_width), dtype=np.float32)
            crop = detector.cv2.resize(crop[..., ::-1], (target_width, target_height))
            tensor[0, :, :, :target_width] = crop.transpose(2, 0, 1) / 127.5 - 1
            input_name = recognizer.get_inputs()[0].name
            ctc = recognizer.run(None, {input_name: tensor})[0][0]
            out["recognizer_called"] = True
            chars = [""] + recognizer.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
            if ctc.shape[-1] != len(chars) or not np.isfinite(ctc).all():
                raise ValueError("OCR scores or vocabulary do not match pinned CTC model")
            codes = ctc.argmax(-1)
            nonblank = (codes != 0) & np.r_[True, codes[1:] != codes[:-1]]
            if np.any(nonblank):
                conf = ctc.max(-1)[nonblank]
                word = "".join(chars[code] for code in codes[nonblank]).strip()
                out.update(transcript=word, mean_ctc_confidence=float(conf.mean()),
                           min_ctc_confidence=float(conf.min()), high_confidence=bool(
                               1 <= len(word) <= SETTINGS["max_transcript_chars"]
                               and conf.mean() >= SETTINGS["mean_ctc_confidence_min"]
                               and conf.min() >= SETTINGS["min_ctc_confidence_min"]
                               and re.fullmatch(r"[a-zA-Z0-9 \-.,:/&]+", word)))
    out["cpu_frontend_ms"] = 1000 * (perf_counter() - started)
    return out


def reachable(record, text, tokenizer):
    variants = {tuple(tokenizer.encode(rendered, add_special_tokens=False).ids)
                for word in (text, text.lower()) for rendered in (word, " " + word)}
    prefix = record["native"]["output_token_ids"]
    for step in record["native_steps"][:SETTINGS["stock_prefix_max_steps"]]:
        position, (_, runner_up) = step["position"], step["top2_ids"]
        gap = step["logits"][0] - step["logits"][1]
        if 0 < gap < SETTINGS["stock_margin_max_exclusive"] and any(
                len(seq) > position and tuple(prefix[:position]) == seq[:position] and seq[position] == runner_up
                for seq in variants):
            return {"position": position, "gap": gap, "ocr_alternate_token": runner_up}
    return None


def run(output):
    paths = {name: SOURCE / name for name in ("data/manifest.json", "data/targets_private.json",
                                               "requests.jsonl", "freeze.json")}
    items = {item["id"]: item for item in read(paths["data/manifest.json"])["items"]}
    targets = read(paths["data/targets_private.json"])["targets"]
    with paths["requests.jsonl"].open(encoding="utf-8") as stream:
        records = {row["id"]: row for row in map(json.loads, stream) if row["kind"] == "probe"}
    if set(items) != set(records) or set(items) != set(targets) or len(items) != 128:
        raise ValueError("Exposed token-diagnostic source roster changed")
    detector, recognizer = Locator(), load_recognizer()
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    metric = official_metrics()
    rows, counts = [], Counter()
    for uid, item in items.items():
        record = records[uid]
        answer, votes = record["native"]["text"], targets[uid]
        stock_score = metric.score("TextVQA_VAL", answer, votes)["raw_score"]
        counts["stock_zero"] += stock_score == 0
        frontend = front_end(item, detector, recognizer)
        row = {"id": uid, "parent": item["parent"], "question": item["question"],
               "stock_answer": answer, "stock_score": stock_score, **frontend}
        for key in ("single_box", "recognizer_called", "high_confidence"):
            counts[key] += frontend[key]
        if frontend["high_confidence"]:
            text = frontend["transcript"]
            ocr_score = metric.score("TextVQA_VAL", text, votes)["raw_score"]
            row.update(ocr_direct_score=ocr_score, reachable=reachable(record, text, tokenizer))
            counts["ocr_direct_better"] += ocr_score > stock_score
            counts["ocr_direct_worse"] += ocr_score < stock_score
            counts["ocr_direct_recovers_zero"] += stock_score == 0 and ocr_score > stock_score
            counts["historical_first_change_reachable"] += row["reachable"] is not None
        rows.append(row)
    clock = np.array([row["cpu_frontend_ms"] for row in rows])
    summary = {"rows": len(rows), "counts": dict(counts), "method_sha256": sha(__file__),
               "recognizer_sha256": RECOGNIZER_SHA, "recognizer_source": RECOGNIZER_URL,
               "detector_sha256": DETECTOR_SHA, "settings": SETTINGS,
               "cpu_frontend_ms": {"p50": float(np.median(clock)), "p95": float(np.quantile(clock, .95)),
                                   "mean": float(clock.mean())},
               "source_files": {str(path): sha(path) for path in paths.values()},
               "tokenizer_sha256": sha(MODEL / "tokenizer.json"), "source_panel": "historically exposed 128 readout parents",
               "natural_candidate_generations": 0}
    output.mkdir(parents=True, exist_ok=False)
    save(output / "rows.json", rows)
    save(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    print(json.dumps(run(parser.parse_args().output.resolve()), ensure_ascii=False, indent=2))
