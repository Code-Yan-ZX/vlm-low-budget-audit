"""Transcribe fixed TextOCR regions independently of Qwen's generation."""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.rres_auto_roi.analyze import exact
from scripts.rres_ocr_lexical_probe.diagnostic import RECOGNIZER_SHA, RECOGNIZER_URL, load_recognizer
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha


ARMS = ("native", "same_pixels", "source")
HEIGHT, MAX_WIDTH = 48, 512
PADDING = .12


def crop_coordinates(item, arm):
    x0, y0, x1, y1 = item["bbox_native"]
    native_w, native_h = item["views"]["native"]["wh"]
    width, height = item["views"][arm]["wh"]
    p = PADDING * (y1 - y0)
    return (max(0, math.floor((x0 - p) * width / native_w)),
            max(0, math.floor((y0 - p) * height / native_h)),
            min(width, math.ceil((x1 + p) * width / native_w)),
            min(height, math.ceil((y1 + p) * height / native_h)))


def transcribe(recognizer, input_name, alphabet, image):
    width = min(MAX_WIDTH, max(1, math.ceil(HEIGHT * image.width / image.height)))
    resized = np.asarray(image.resize((width, HEIGHT), Image.Resampling.BILINEAR), dtype=np.float32)
    tensor = np.zeros((1, 3, HEIGHT, math.ceil(width / 32) * 32), dtype=np.float32)
    tensor[0, :, :, :width] = resized[..., ::-1].transpose(2, 0, 1) / 127.5 - 1
    values = recognizer.run(None, {input_name: tensor})[0][0]
    if values.ndim != 2 or values.shape[1] != len(alphabet) or not np.isfinite(values).all():
        raise ValueError("Pinned OCR CTC output does not agree with the alphabet")
    codes = values.argmax(axis=-1)
    kept = (codes != 0) & np.r_[True, codes[1:] != codes[:-1]]
    return "".join(alphabet[code] for code in codes[kept]).strip()


def run(manifest, output):
    if output.exists():
        raise FileExistsError(f"Preserving the prior CPU witness: {output}")
    items = read(manifest)["items"]
    recognizer = load_recognizer()
    input_name = recognizer.get_inputs()[0].name
    alphabet = [""] + recognizer.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    rows = []
    for item in items:
        record = {"id": item["id"], "parent": item["parent"], "stratum": item["stratum"],
                  "glyph_height_native": item["glyph_height_native"], "views": {}}
        for arm in ARMS:
            view = item["views"][arm]
            path = manifest.parent / view["path"]
            if sha(path) != view["sha256"]:
                raise ValueError(f"Raster changed: {path}")
            box = crop_coordinates(item, arm)
            with Image.open(path) as image:
                crop = image.crop(box)
                if min(crop.size) == 0:
                    raise ValueError(f"Empty annotated crop: {item['id']} {arm}")
                answer = transcribe(recognizer, input_name, alphabet, crop)
            record["views"][arm] = {"crop_xyxy": box, "answer": answer,
                                     "exact": exact(answer) == exact(item["gold"])}
        rows.append(record)
    summary = {}
    for group in ("all", "small", "guard"):
        arm_values = {arm: [row["views"][arm]["exact"] for row in rows
                            if group == "all" or row["stratum"] == group] for arm in ARMS}
        summary[group] = {"n": len(arm_values["native"]),
                          "correct": {arm: sum(value) for arm, value in arm_values.items()},
                          "same_minus_native": paired(arm_values["same_pixels"], arm_values["native"]),
                          "source_minus_same": paired(arm_values["source"], arm_values["same_pixels"])}
    save(output, {"manifest_sha256": sha(manifest), "probe_sha256": sha(__file__),
                  "recognizer_sha256": RECOGNIZER_SHA, "recognizer_url": RECOGNIZER_URL,
                  "crop_recipe": {"padding_relative_to_native_box_height": PADDING,
                                  "ocr_height": HEIGHT, "max_width": MAX_WIDTH, "interpolation": "bilinear"},
                  "notes": "PP-OCRv4 CPU, known annotation regions; no question or reference text input",
                  "summary": summary, "rows": rows})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.manifest.resolve(), args.output.resolve()), flush=True)
