"""Freeze independent CPU transcriptions and band contrast for the actual-transfer panel."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np
from PIL import __version__ as pillow_version

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import stroke_band_replay as band
from scripts.rres_roi_readout import stroke_filter_ocr as prior
from scripts.rres_roi_readout import stvqa_receiver_ocr_witness as witness
from scripts.rres_roi_readout.low_crop_stability_replay import recognizer
from scripts.rres_roi_readout.stroke_filter_ocr import LOW, SHAM, SOURCE, TARGET


REGIONS = prior.REGIONS
RESTORE, SHAM_RESTORE = "stroke_restore", "sham_restore"
CROPS = (*prior.CROP_ARMS, RESTORE, SHAM_RESTORE)


def exact_reciprocal(item, rasters):
    receipt = item["stroke_filter"]
    forward, reverse = [], []
    for removed, recovered in ((TARGET, RESTORE), (SHAM, SHAM_RESTORE)):
        forward.append(rasters[removed].astype(np.int16) - rasters[SOURCE])
        reverse.append(rasters[recovered].astype(np.int16) - rasters[LOW])
    if any(not np.array_equal(before, -after) for before, after in zip(forward, reverse, strict=True)):
        raise ValueError(f"Reciprocal delta differs in actual RGB at {item['id']}")
    a = prior.verify_dose(item, rasters)
    reverse_item = {**item, "stroke_filter": {**receipt, **{name: receipt[f"restore_{name}"] for name in (
        "target_rms", "sham_rms", "relative_rms_gap", "changed_pixels",
    )}}}
    b = prior.verify_dose(reverse_item, {SOURCE: rasters[LOW], TARGET: rasters[RESTORE], SHAM: rasters[SHAM_RESTORE]})
    x0, y0, x1, y1 = receipt["target_roi_xyxy"]
    x2, y2, x3, y3 = receipt["sham_roi_xyxy"]
    if min(x1, x3) > max(x0, x2) and min(y1, y3) > max(y0, y2):
        raise ValueError(f"Target and sham supports overlap at {item['id']}")
    for left, right in ((TARGET, LOW), (RESTORE, SOURCE), (SHAM, SOURCE), (SHAM_RESTORE, LOW)):
        if not np.array_equal(rasters[left][y0:y1, x0:x1], rasters[right][y0:y1, x0:x1]):
            raise ValueError(f"Actual source is not exactly copied or protected at {item['id']}/{left}")
    return {"forward": a, "reverse": b}


def predict(items, prep, session, files):
    rows = []
    for item in items:
        windows = prior.boxes(item)
        x0, y0, x1, y1 = windows["full_fit"]
        padding = np.ones((112, 112), dtype=bool)
        padding[y0:y1, x0:x1] = False
        views, rasters, tight = {}, {}, {}
        for arm in CROPS:
            view = item["arms"][arm]["views"][1]
            image, path = prior.open_crop(view, prep)
            files.add(path)
            rasters[arm] = np.asarray(image)
            if np.any(rasters[arm][padding] != witness.GRAY):
                raise ValueError(f"Wrong RGB128 letterbox at {item['id']}/{arm}")
            windows_rgb = {key: image.crop(box) for key, box in windows.items()}
            tight[arm] = sha256(windows_rgb["tight_target"].tobytes()).hexdigest()
            views[arm] = {"receiver_rgb_sha256": view["rgb_sha256"], "png_sha256": view["sha256"],
                          **{key: witness.transcribe(*session, crop) for key, crop in windows_rgb.items()}}
        dose = exact_reciprocal(item, rasters)
        word = np.asarray(item["ocr_mask"], dtype=np.float64).reshape(-1, 2).tolist()
        prediction_input = {**item, "ocr_polygon_xy": word}
        fit = tuple(item["crop_status"]["crop_fit_wh"])
        band_signal = band.measure(prediction_input, prep) if np.count_nonzero(band.target_mask(prediction_input, fit)) >= 8 else None
        rows.append({"id": item["id"], "parent": item["parent"], "height_band": item["height_band"],
                     "regions_xyxy": windows, "views": views, "tight_rgb_sha256": tight, "dose": dose,
                     "band_feature": band_signal})
    return rows


def score(items, extracted):
    rows = []
    for item, observed in zip(items, extracted, strict=True):
        if (item["id"], item["parent"]) != (observed["id"], observed["parent"]):
            raise ValueError("OCR input roster and gold roster disagree")
        gold = witness.normalize(item["gold"])
        if not any(char.isalnum() for char in gold):
            raise ValueError(f"No alphanumeric target at {item['id']}")
        exact = {region: {arm: observed["views"][arm][region]["normalized_text"] == gold for arm in CROPS}
                 for region in REGIONS}
        rows.append({"id": item["id"], "parent": item["parent"], "reference": item["gold"], "exact": exact,
                     "band_feature": observed["band_feature"],
                     "low_mean_ctc": observed["views"][LOW]["tight_target"]["mean_ctc_confidence"]})
    measures = {}
    for region in REGIONS:
        values = [row["exact"][region] for row in rows]
        measures[region] = {"exact_by_arm": {arm: sum(v[arm] for v in values) for arm in CROPS},
                            "forward_witness": sum(v[SOURCE] and v[SHAM] and not v[TARGET] for v in values),
                            "reverse_witness": sum(not v[LOW] and not v[SHAM_RESTORE] and v[RESTORE] for v in values)}
    return {"parents": len(rows), "measures": measures, "rows": rows,
            "maximum_actual_rms_gap": max(row["dose"]["forward"]["relative_rms_gap"] for row in extracted)}


def run(prep, output):
    if output.exists():
        raise FileExistsError(f"Preserving {output}")
    manifest = prep / "manifest.json"
    items = read(manifest)["items"]
    if not items or len({row["id"] for row in items}) != len(items) or len({row["parent"] for row in items}) != len(items):
        raise ValueError("Expected a nonempty panel with one question per parent")
    prep_digest = verify_freeze(prep)
    model = prior.READER / "en_PP-OCRv4_rec_mobile.onnx"
    protocol = prior.READER / "protocol.json"
    if sha(model) != witness.MODEL_SHA or read(protocol)["prediction_script_sha256"] != sha(Path(witness.__file__)):
        raise ValueError("The PP-OCRv4 recognizer or decoder changed")
    session = recognizer(model)
    files = {manifest, prep / "freeze.json", model, protocol, Path(witness.__file__), Path(prior.__file__), Path(band.__file__),
             Path(__file__).with_name("low_crop_stability_replay.py")}
    extracted = predict(items, prep, session, files)
    with TemporaryDirectory(dir=output.parent, prefix=".stroke-actual-ocr-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        copy2(__file__, bundle / Path(__file__).name)
        prediction = bundle / "predictions.json"
        save(prediction, {"prep_manifest_sha256": sha(manifest), "prep_freeze_sha256": prep_digest,
                          "provider": session[0].get_providers(), "recognizer_sha256": sha(model),
                          "versions": {"pillow": pillow_version, "numpy": np.__version__}, "scope": "Before model outcomes",
                          "arms": list(CROPS), "regions": list(REGIONS), "gpu_requests": 0,
                          "ocr_requests": len(items) * len(REGIONS) * len(CROPS), "rows": extracted})
        report = {"prediction_sha256": sha(prediction), **score(items, extracted)}
        save(bundle / "report.json", report)
        local = [{**witness.bind(path), "path": str(output / path.name)} for path in sorted(bundle.iterdir())]
        save(bundle / "freeze.json", {"files": local + [witness.bind(path) for path in sorted(files)]})
        bundle.rename(output)
    print({"freeze_sha256": verify_freeze(output), "parents": report["parents"], "measures": report["measures"]}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--ocr-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.prep_dir.resolve(strict=True), args.ocr_dir.resolve())
