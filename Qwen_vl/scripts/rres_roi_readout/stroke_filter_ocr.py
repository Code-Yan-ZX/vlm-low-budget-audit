"""Read the fixed stroke-filter crop panel with frozen CPU PP-OCRv4."""

from argparse import ArgumentParser
from hashlib import sha256
from math import ceil, floor, isclose
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, __version__ as pillow_version

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import stvqa_receiver_ocr_witness as witness
from scripts.rres_roi_readout.low_crop_stability_replay import recognizer


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
READER = ROOT / "cpu_stvqa_receiver_ocr_witness_20261202"
CROP_ARMS = LOW, SOURCE, TARGET, SHAM = ("context_lowcrop", "context_sourcecrop", "stroke_blur", "sham_blur")
REGIONS = ("tight_target", "full_fit")
MIN_OCR_LOSS_PARENTS = 4
MAX_RMS_GAP = 0.10


def open_crop(view, root):
    path = (root / view["path"]).resolve(strict=True)
    if sha(path) != view["sha256"]:
        raise ValueError(f"Frozen PNG hash differs: {path}")
    with Image.open(path) as image:
        if (image.format, image.mode, image.size) != ("PNG", "RGB", (112, 112)):
            raise ValueError(f"Expected exact 112 x 112 RGB receiver PNG: {path}")
        if sha256(image.tobytes()).hexdigest() != view["rgb_sha256"]:
            raise ValueError(f"Frozen RGB hash differs: {path}")
        return image.copy(), path


def boxes(item):
    x, y = item["crop_status"]["crop_origin_xy"]
    w, h = item["crop_status"]["crop_fit_wh"]
    fit = (x, y, x + w, y + h)
    l, t, r, b = item["stroke_filter"]["target_bbox_projected_xyxy"]
    tight = (floor(l), floor(t), ceil(r), ceil(b))
    if not (0 <= x <= tight[0] < tight[2] <= x + w <= 112
            and 0 <= y <= tight[1] < tight[3] <= y + h <= 112):
        raise ValueError(f"Projected target escapes the real crop content: {item['id']}")
    return dict(zip(REGIONS, (tight, fit)))


def verify_dose(item, rasters):
    receipt = item["stroke_filter"]
    shapes, doses, counts = [], [], []
    clean = rasters[SOURCE].astype(np.int16)
    for arm, roi_key, reported_key in ((TARGET, "target_roi_xyxy", "target_rms"), (SHAM, "sham_roi_xyxy", "sham_rms")):
        x0, y0, x1, y1 = receipt[roi_key]
        if not (0 <= x0 < x1 <= 112 and 0 <= y0 < y1 <= 112):
            raise ValueError(f"Invalid edit support at {item['id']}/{arm}")
        delta = rasters[arm].astype(np.int16) - clean
        inside = delta[y0:y1, x0:x1]
        changed = int(np.count_nonzero(np.any(delta, axis=2)))
        rms = float(np.sqrt(np.mean(np.square(inside, dtype=np.float64))))
        if (changed == 0 or changed != np.count_nonzero(np.any(inside, axis=2))
                or not isclose(rms, receipt[reported_key], abs_tol=1e-12)):
            raise ValueError(f"Actual pixel support or dose differs from the receipt at {item['id']}/{arm}")
        shapes.append(inside.shape)
        doses.append(rms)
        counts.append(changed)
    gap = abs(doses[0] - doses[1]) / max(doses)
    if (shapes[0] != shapes[1] or counts != receipt["changed_pixels"] or gap > MAX_RMS_GAP
            or not isclose(gap, receipt["relative_rms_gap"], abs_tol=1e-12)):
        raise ValueError(f"Actual target and sham edits differ in shape or dose at {item['id']}")
    return {"target_rms": doses[0], "sham_rms": doses[1], "relative_rms_gap": gap, "changed_pixels": counts}


def predict(items, prep, ocr, files):
    rows = []
    for item in items:
        regions = boxes(item)
        x0, y0, x1, y1 = regions["full_fit"]
        padding = np.ones((112, 112), dtype=bool)
        padding[y0:y1, x0:x1] = False
        views = {}
        tight_rgb = {}
        rasters = {}
        for arm in CROP_ARMS:
            view = item["arms"][arm]["views"][1]
            image, path = open_crop(view, prep)
            files.add(path)
            rasters[arm] = np.asarray(image)
            if np.any(rasters[arm][padding] != witness.GRAY):
                raise ValueError(f"Expected the registered neutral RGB128 letterbox at {item['id']}/{arm}")
            crops = {name: image.crop(box) for name, box in regions.items()}
            tight_rgb[arm] = sha256(crops["tight_target"].tobytes()).hexdigest()
            views[arm] = {"receiver_rgb_sha256": view["rgb_sha256"], "png_sha256": view["sha256"],
                          **{name: witness.transcribe(*ocr, crop) for name, crop in crops.items()}}
        if tight_rgb[SOURCE] != tight_rgb[SHAM] or tight_rgb[SOURCE] == tight_rgb[TARGET]:
            raise ValueError(f"Sham must preserve tight target RGB and target filter must change it: {item['id']}")
        rows.append({"id": item["id"], "parent": item["parent"], "regions_xyxy": regions, "views": views,
                     "tight_rgb_sha256": tight_rgb, "measured_edit_dose": verify_dose(item, rasters)})
    return rows


def score(items, predictions):
    rows = []
    for item, prediction in zip(items, predictions, strict=True):
        if (item["id"], item["parent"]) != (prediction["id"], prediction["parent"]):
            raise ValueError("OCR and gold roster disagree")
        gold = witness.normalize(item["gold"])
        if not any(char.isalnum() for char in gold):
            raise ValueError(f"No normalized alphanumeric target: {item['id']}")
        exact = {region: {arm: gold == prediction["views"][arm][region]["normalized_text"] for arm in CROP_ARMS}
                 for region in REGIONS}
        loss = {region: values[SOURCE] and values[SHAM] and not values[TARGET] for region, values in exact.items()}
        if exact["tight_target"][SOURCE] != exact["tight_target"][SHAM]:
            raise ValueError(f"Identical tight target produced different OCR: {item['id']}")
        rows.append({"id": item["id"], "parent": item["parent"], "reference": item["gold"],
                     "exact": exact, "clean_and_sham_correct_target_wrong": loss})
    measures = {region: {"exact_by_arm": {arm: sum(row["exact"][region][arm] for row in rows) for arm in CROP_ARMS},
                         "clean_and_sham_correct_target_wrong": sum(row["clean_and_sham_correct_target_wrong"][region]
                                                                    for row in rows)} for region in REGIONS}
    count = measures["tight_target"]["clean_and_sham_correct_target_wrong"]
    dose_summary = {key: [min(row["measured_edit_dose"][key] for row in predictions),
                          max(row["measured_edit_dose"][key] for row in predictions)]
                    for key in ("target_rms", "sham_rms", "relative_rms_gap")}
    return {"parents": len(rows), "measures": measures, "rows": rows, "dose_ranges": dose_summary,
            "min_ocr_loss_parents": MIN_OCR_LOSS_PARENTS, "ocr_adequate": count >= MIN_OCR_LOSS_PARENTS}


def run(prep, output):
    if output.exists():
        raise FileExistsError(f"Preserving {output}")
    manifest = prep / "manifest.json"
    data = read(manifest)
    items = data["items"]
    if not items:
        raise ValueError(f"No eligible parents in the frozen raster panel: {prep}")
    if len({row["id"] for row in items}) != len(items) or len({row["parent"] for row in items}) != len(items):
        raise ValueError("Expected one unique TextVQA question per parent")
    prep_digest = verify_freeze(prep)
    model = READER / "en_PP-OCRv4_rec_mobile.onnx"
    reader_protocol = READER / "protocol.json"
    witness_source = Path(witness.__file__).resolve()
    if sha(model) != witness.MODEL_SHA or read(reader_protocol)["prediction_script_sha256"] != sha(witness_source):
        raise ValueError("PP-OCRv4 model or decoder differs from the pinned prior reader")
    session = recognizer(model)
    files = {manifest, prep / "freeze.json", model, reader_protocol, witness_source,
             Path(__file__).with_name("low_crop_stability_replay.py").resolve()}
    rows = predict(items, prep, session, files)
    with TemporaryDirectory(dir=output.parent, prefix=".stroke-filter-ocr-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        copy2(__file__, bundle / Path(__file__).name)
        predictions = bundle / "predictions.json"
        save(predictions, {"scope": "Fixed TextVQA crop inputs, before reading model outcome ledger",
                           "prep_manifest_sha256": sha(manifest), "prep_freeze_sha256": prep_digest,
                           "recognizer_sha256": sha(model), "pillow_version": pillow_version,
                           "numpy_version": np.__version__, "provider": session[0].get_providers(),
                           "arms": list(CROP_ARMS), "regions": list(REGIONS),
                           "normalization": "NFKC, casefold, collapse whitespace, preserve punctuation",
                           "recognizer_requests": len(rows) * len(CROP_ARMS) * len(REGIONS),
                           "gpu_requests": 0, "rows": rows})
        result = {"scope": "Manipulation verification with known TextOCR word, no VLM answer accessed",
                  "prediction_sha256": sha(predictions), **score(items, rows)}
        save(bundle / "report.json", result)
        binds = [{**witness.bind(path), "path": str(output / path.name)} for path in sorted(bundle.iterdir())]
        save(bundle / "freeze.json", {"files": binds + [witness.bind(path) for path in sorted(files)]})
        bundle.rename(output)
    print({"freeze_sha256": verify_freeze(output), "parents": result["parents"],
           "measures": result["measures"], "ocr_adequate": result["ocr_adequate"]}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--ocr-dir", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.prep_dir.resolve(strict=True), arguments.ocr_dir.resolve())
