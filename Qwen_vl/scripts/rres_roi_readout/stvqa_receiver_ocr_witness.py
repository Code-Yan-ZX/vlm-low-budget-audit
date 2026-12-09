"""Freeze label-free English PP-OCRv4 disagreement groups for ST-VQA."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import ceil
from pathlib import Path
from shutil import copy2
import unicodedata

import numpy as np
import PIL
from PIL import Image

from scripts.rres_auto_roi.locator import ORT_ROOT, _pinned_module
from scripts.rres_repair.common import read, save, sha, verify_freeze


STUDY = "stvqa_receiver_confirm_20261202"
URL = ("https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/"
       "onnx/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile.onnx")
MODEL_SHA = "e8770c967605983d1570cdf5352041dfb68fa0c21664f49f47b155abd3e0e318"
MEAN_MIN, CHARACTER_MIN = .90, .70
HEIGHT, WIDTH_MAX = 48, 512
ARMS = {"low_112": "context_lowcrop", "src_112": "context_sourcecrop"}
GRAY = 128
HISTORICAL = Path(__file__).resolve().parents[1] / "rres_ocr_lexical_probe/diagnostic.py"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def bind(path):
    return {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)}


def opening(artifact_root, view, fit, origin):
    path = (artifact_root / view["path"]).resolve(strict=True)
    if not path.is_relative_to(artifact_root) or sha(path) != view["sha256"]:
        raise ValueError(f"Frozen crop file differs: {path}")
    with Image.open(path) as image:
        if (image.format != "PNG" or image.mode != "RGB" or image.size != (112, 112)
                or sha256(image.tobytes()).hexdigest() != view["rgb_sha256"]):
            raise ValueError(f"Frozen crop raster bytes differ: {path}")
        x, y = origin
        w, h = fit
        if not (0 <= x < x + w <= 112 and 0 <= y < y + h <= 112):
            raise ValueError(f"Declared crop fit is invalid: {path}")
        border = np.ones((112, 112), dtype=bool)
        border[y:y + h, x:x + w] = False
        if not np.all(np.asarray(image)[border] == GRAY):
            raise ValueError(f"Unexpected content outside the declared letterbox: {path}")
        return image.crop((x, y, x + w, y + h)), path


def transcribe(session, alphabet, input_name, image):
    width = min(WIDTH_MAX, max(1, ceil(HEIGHT * image.width / image.height)))
    resized = np.asarray(image.resize((width, HEIGHT), Image.Resampling.BILINEAR), dtype=np.float32)
    tensor = np.zeros((1, 3, HEIGHT, ceil(width / 32) * 32), dtype=np.float32)
    tensor[0, :, :, :width] = resized[..., ::-1].transpose(2, 0, 1) / 127.5 - 1
    values = session.run(None, {input_name: tensor})[0][0]
    if values.ndim != 2 or values.shape[1] != len(alphabet) or not np.isfinite(values).all():
        raise ValueError("Pinned recognizer produced invalid CTC values")
    codes = values.argmax(-1)
    kept = (codes != 0) & np.r_[True, codes[1:] != codes[:-1]]
    text = "".join(alphabet[code] for code in codes[kept]).strip()
    scores = values.max(-1)[kept]
    return {"text": text, "normalized_text": normalize(text),
            "mean_ctc_confidence": float(scores.mean()) if len(scores) else None,
            "min_ctc_confidence": float(scores.min()) if len(scores) else None,
            "ctc_retained_count": int(kept.sum()), "input_tensor_sha256": sha256(tensor.tobytes()).hexdigest()}


def selected(source, low):
    return (any(char.isalnum() for char in source["normalized_text"])
            and source["mean_ctc_confidence"] is not None and source["mean_ctc_confidence"] >= MEAN_MIN
            and source["min_ctc_confidence"] >= CHARACTER_MIN
            and source["normalized_text"] != low["normalized_text"])


def run(manifest, model, output):
    if sha(model) != MODEL_SHA:
        raise ValueError("The recognizer differs from the historically pinned PP-OCRv4 model")
    data = read(manifest)
    if (data["roster_enrollment"] != STUDY or data["outcome_exposure"] != "previously_unanswered_in_project"
            or not len(data["items"]) == len({item["id"] for item in data["items"]}) == 64):
        raise ValueError("Expected the independently enrolled 64-parent ST-VQA preparation")
    data_freeze = verify_freeze(manifest.parent)
    output.mkdir(parents=True, exist_ok=False)
    script = output / Path(__file__).name
    asset = output / "en_PP-OCRv4_rec_mobile.onnx"
    copy2(Path(__file__), script)
    copy2(model, asset)
    protocol = output / "protocol.json"
    save(protocol, {"study": STUDY, "source_manifest_sha256": sha(manifest), "source_freeze_sha256": data_freeze,
                    "recognizer_url": URL, "recognizer_sha256": MODEL_SHA, "prediction_script_sha256": sha(script),
                    "historic_lexical_threshold_source_sha256": sha(HISTORICAL),
                    "group_rule": "Source normalized text contains at least one alphanumeric character, source mean CTC >=0.90 "
                                  "and min >=0.70, and source normalized text differs from low.",
                    "normalization": "NFKC, casefold, collapse whitespace, preserve punctuation",
                    "visible_input": "Only low/source 112px audit crop content after stripping the same registered RGB128 letterbox.",
                    "preprocessing": {"height": HEIGHT, "width_cap": WIDTH_MAX, "resampler": "Bilinear",
                                      "channels": "BGR", "padding_width_multiple": 32},
                    "reference_answers_read_for_prediction": False, "qwen_outcomes_accessed": False, "gpu_requests": 0})
    ort = _pinned_module("onnxruntime", ORT_ROOT, "1.22.0")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(asset), sess_options=options, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("The witness must use only ORT CPU")
    alphabet = [""] + session.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    input_name = session.get_inputs()[0].name
    rows = []
    crop_files = []
    for item in data["items"]:
        geometry = item["crop_status"]
        views = {}
        for arm, label in ARMS.items():
            registered = item["arms"][label]["views"][1]
            image, path = opening(manifest.parent, registered, geometry["crop_fit_wh"], geometry["crop_origin_xy"])
            crop_files.append(path)
            views[arm] = {**transcribe(session, alphabet, input_name, image),
                          "raster_rgb_sha256": registered["rgb_sha256"], "png_sha256": registered["sha256"]}
        rows.append({"id": item["id"], "parent": item["parent"], "height_band": item["height_band"],
                     "ocr_disagreement_group": selected(views["src_112"], views["low_112"]),
                     "views": views})
    predicted = output / "predictions.json"
    save(predicted, {"protocol_sha256": sha(protocol), "manifest_sha256": sha(manifest), "recognizer_sha256": sha(asset),
                     "source_freeze_sha256": data_freeze, "recognizer_requests": 2 * len(rows),
                     "parents": len(rows), "provider": session.get_providers(), "versions":
                     {"pillow": PIL.__version__, "numpy": np.__version__, "onnxruntime": ort.__version__},
                     "model_outcomes_accessed": False, "reference_answers_used": False, "rows": rows})
    files = (protocol, predicted, script, asset, HISTORICAL, manifest, manifest.parent / "freeze.json", *crop_files)
    save(output / "freeze.json", {"files": [bind(path) for path in files]})
    frozen = verify_freeze(output)
    counts = Counter(row["height_band"] for row in rows if row["ocr_disagreement_group"])
    summary = {"parents": len(rows), "flagged": counts.total(), "unflagged": len(rows) - counts.total(),
               "flagged_by_height_band": {band: counts[band] for band in sorted({row["height_band"] for row in rows})},
               "scope": "frozen label-free known-ROI reading prediction only", "freeze_sha256": frozen,
               "predictions_sha256": sha(predicted), "gpu_requests": 0}
    save(output / "report.json", summary)
    print(summary, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("manifest", "model", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    run(args.manifest.resolve(strict=True), args.model.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
