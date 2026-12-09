"""Read matching HierText ROI content with the pinned PP-OCRv4 CPU recognizer."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.rres_natural_readout.pixel_probe import load_recognizer, transcribe, RECOGNIZER_SHA, RECOGNIZER_URL
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha


ARMS = ("low16", "source16", "low64", "source64")
CONTRASTS = (("source16", "low16"), ("source64", "low64"))
SIDE = {16: 112, 64: 224}


def normalized(value):
    return value.strip().casefold()


def content_image(manifest, item, arm, background):
    view = item["views"][arm]
    k = int(arm.removeprefix("source").removeprefix("low"))
    bounds = item["letterbox"][str(k)]
    w, h = bounds["content_wh"]
    x, y = bounds["offset_xy"]
    side = SIDE[k]
    if (bounds["canvas"] != side or type(w) is not int or type(h) is not int or type(x) is not int or type(y) is not int
            or not (0 <= x < x + w <= side and 0 <= y < y + h <= side)
            or view["wh"] != [side, side] or view["grid"] != [1, side // 14, side // 14]
            or view["requested_pixels"] != side**2):
        raise ValueError(f"Frozen letterbox geometry differs for {item['id']}/{arm}")
    path = (manifest.parent / view["path"]).resolve(strict=True)
    if not path.is_relative_to(manifest.parent) or sha(path) != view["sha256"]:
        raise ValueError(f"Frozen crop bytes differ for {item['id']}/{arm}")
    with Image.open(path) as image:
        if (image.mode != "RGB" or list(image.size) != view["wh"]
                or sha256(image.tobytes()).hexdigest() != view["rgb_sha256"]):
            raise ValueError(f"Frozen crop RGB differs for {item['id']}/{arm}")
        exterior = np.ones((side, side), dtype=bool)
        exterior[y:y+h, x:x+w] = False
        if not np.all(np.asarray(image)[exterior] == background):
            raise ValueError(f"Pixels beyond the declared content are not the fixed padding for {item['id']}/{arm}")
        return image.crop((x, y, x + w, y + h))


def summarize(rows):
    vectors = {arm: np.array([row["views"][arm]["exact"] for row in rows], dtype=float) for arm in ARMS}
    result = {"parents": len(rows), "exact": {arm: int(values.sum()) for arm, values in vectors.items()},
              "case_sensitive": {arm: sum(row["views"][arm]["case_sensitive"] for row in rows) for arm in ARMS},
              "empty": {arm: sum(not row["views"][arm]["transcript"].strip() for row in rows) for arm in ARMS},
              "contrasts": {}}
    for left, right in CONTRASTS:
        a, b = (vectors[arm] for arm in (left, right))
        delta = a - b
        gain, harm = int(np.sum(delta > 0)), int(np.sum(delta < 0))
        result["contrasts"][f"{left}_minus_{right}"] = {**paired(a, b), "repairs": gain, "harms": harm, "net": gain - harm}
    result["contrasts"]["source_effect_64_minus_16"] = paired(vectors["source64"] - vectors["low64"],
                                                              vectors["source16"] - vectors["low16"])
    return result


def run(manifest, output, fixtures=False):
    if output.exists():
        raise FileExistsError(f"Preserving existing OCR receipt: {output}")
    data = read(manifest)
    items = data["fixtures" if fixtures else "items"]
    n = len(items)
    if (data["dataset"] != "HierText validation" or not data["selection_frozen_before_model"] or n < 1
            or len({item["id"] for item in items}) != n or len({item["parent"] for item in items}) != n):
        raise ValueError("Expected all distinct frozen HierText parents")
    background = np.asarray(data["geometry"]["letterbox_rgb"])
    if background.shape != (3,) or not np.all(background == background[0]):
        raise ValueError("Expected the declared fixed gray letterbox")
    recognizer = load_recognizer()
    input_name = recognizer.get_inputs()[0].name
    alphabet = [""] + recognizer.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    rows = []
    for item in items:
        # Recognition receives the frozen content rectangle only, without labels or prompts.
        reads = {arm: transcribe(recognizer, input_name, alphabet, content_image(manifest, item, arm, background)) for arm in ARMS}
        gold = item["word"]
        rows.append({"id": item["id"], "parent": item["parent"], "word": gold, "stratum": item["stratum"],
                     "native_height": item["native_height"], "views": {arm: {"transcript": text,
                         "exact": normalized(text) == normalized(gold), "case_sensitive": text.strip() == gold.strip(),
                         "raster_rgb_sha256": item["views"][arm]["rgb_sha256"]} for arm, text in reads.items()}})
    strata = sorted({row["stratum"] for row in rows})
    result = {"scope": "Technical fixture check" if fixtures else "Descriptive independent fixed-crop OCR on the full formal panel",
              "manifest_sha256": sha(manifest), "script_sha256": sha(__file__), "reader_sha256": RECOGNIZER_SHA,
              "reader_url": RECOGNIZER_URL, "gold_in_ocr_input": False, "selected_or_excluded_using_ocr": False,
              "normalization": "Strip outer whitespace and compare the entire OCR string after casefolding.",
              "content_geometry": "Remove the known, verified gray margin using the frozen integer content rectangle before transcription.",
              "overall": summarize(rows), "by_stratum": {group: summarize([row for row in rows if row["stratum"] == group])
                                                             for group in strata}, "rows": rows}
    save(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixtures", action="store_true")
    args = parser.parse_args()
    result = run(args.manifest.resolve(strict=True), args.output.resolve(), args.fixtures)
    print(result["overall"]["parents"], result["overall"]["exact"], flush=True)


if __name__ == "__main__":
    main()
