"""Measure restored target-band contrast on frozen, previously answered TextVQA."""

from argparse import ArgumentParser
from math import ceil, floor, pi, sqrt
from pathlib import Path
from shutil import copy2

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageDraw

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.low_crop_confidence_replay import allocation


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
REFERENCE = ROOT / "cpu_low_crop_confidence_replay_20261202"
COHORTS = {"TextVQA": ("cpu_operational_confirm_20261202", "cpu_stroke_band_replay_20261202", 160),
           "ST-VQA": ("cpu_stvqa_receiver_confirm_20261202", "cpu_stroke_band_stvqa_replay_20261202", 64)}
FINER_SIGMA = 0.6
HALF_GAIN_SIGMA = sqrt(2 * np.log(2)) / pi
ARMS = ("context_lowcrop", "context_sourcecrop")


def gaussian(image, sigma):
    radius = ceil(3 * sigma)
    points = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (points / sigma) ** 2)
    kernel /= kernel.sum()
    for axis in (0, 1):
        extended = np.moveaxis(image, axis, -1)
        extended = np.pad(extended, ((0, 0), (radius, radius)), mode="edge")
        image = np.moveaxis(np.einsum("...i,i->...", sliding_window_view(extended, len(kernel), axis=-1), kernel),
                            -1, axis)
    return image


def target_mask(item, fit):
    origin_x, origin_y, right, bottom = item["crop_status"]["source_box"]
    scale_x, scale_y = fit[0] / (right - origin_x), fit[1] / (bottom - origin_y)
    word = Image.new("1", fit)
    coords = np.asarray(item["ocr_polygon_xy"], dtype=float).reshape(-1, 2)
    ImageDraw.Draw(word).polygon([((x - origin_x) * scale_x, (y - origin_y) * scale_y) for x, y in coords], fill=1)
    return np.asarray(word, dtype=bool)


def measure(item, source):
    geo = item["crop_status"]
    fit = tuple(geo["crop_fit_wh"])
    x, y = geo["crop_origin_xy"]
    x1, y1, x2, y2 = geo["context_box"]
    receiver_per_context = sqrt((fit[0] / (x2 - x1)) * (fit[1] / (y2 - y1)))
    coarse_sigma = HALF_GAIN_SIGMA * receiver_per_context
    keep = target_mask(item, fit)
    if int(keep.sum()) < 8:
        raise ValueError(f"Target polygon has too little rendered support at {item['id']}")
    energy, contrasts = [], []
    for arm in ARMS:
        view = item["arms"][arm]["views"][1]
        with Image.open(source / view["path"]) as image:
            content = np.asarray(image.crop((x, y, x + fit[0], y + fit[1])).convert("L"), dtype=np.float64)
        detail = gaussian(content, FINER_SIGMA) - gaussian(content, max(coarse_sigma, FINER_SIGMA))
        energy.append(float(np.sqrt(np.mean(detail[keep] ** 2))))
        contrasts.append(float(np.percentile(content[keep], 95) - np.percentile(content[keep], 5)))
    return {"id": item["id"], "parent": item["parent"], "height": item["glyph_height_native"],
            "target_pixels": int(keep.sum()), "low_half_gain_sigma_receiver": coarse_sigma,
            "low_band_rms": energy[0], "source_band_rms": energy[1], "source_90pct_contrast": contrasts[1],
            "source_minus_low_band_contrast": (energy[1] - energy[0]) / max(contrasts[1], 10)}


def summary(rows):
    quota = floor(len(rows) / 4)
    keys = {"band_contrast": lambda row: -row["source_minus_low_band_contrast"],
            "native_height": lambda row: row["height"],
            "low_confidence": lambda row: -1.0 if row["low_mean_ctc"] is None else row["low_mean_ctc"]}
    chosen = {name: sorted(rows, key=lambda row: (rank(row), row["id"]))[:quota] for name, rank in keys.items()}
    return {"parents": len(rows), "quota": quota,
            **{name: allocation(rows, {row["id"] for row in selected}) for name, selected in chosen.items()}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=COHORTS, default="TextVQA")
    cohort = parser.parse_args().cohort
    source_name, output_name, expected = COHORTS[cohort]
    source, output = ROOT / source_name, ROOT / output_name
    input_freeze = verify_freeze(source)
    output.mkdir(exist_ok=False)
    code = output / Path(__file__).name
    copy2(__file__, code)
    forecast = output / "features.json"
    items = read(source / "manifest.json")["items"]
    if len(items) != expected or len({item["parent"] for item in items}) != expected:
        raise ValueError(f"Expected {expected} frozen {cohort} parent photos")
    features = [measure(item, source) for item in items]
    save(forecast, {"source_freeze_sha256": input_freeze, "scope": "Features from both pixel sources, known word, no QA read",
                    "rows": features})
    reference_freeze = verify_freeze(REFERENCE)
    scores = {row["id"]: row for row in read(REFERENCE / "report.json")["datasets"][cohort]["rows"]}
    if set(scores) != {row["id"] for row in features}:
        raise ValueError("Feature and score question rosters differ")
    joined = [dict(row, low_mean_ctc=scores[row["id"]]["low_mean_ctc"],
                   source_minus_low=scores[row["id"]]["source_minus_low"]) for row in features]
    report = output / "report.json"
    save(report, {"scope": "Closed development replay; structure of an available source, not a low-only acquisition rule",
                  "reference_freeze_sha256": reference_freeze, "all": summary(joined),
                  "native_height_under_12": summary([row for row in joined if row["height"] < 12]), "rows": joined})
    files = (code, forecast, report, source / "freeze.json", REFERENCE / "freeze.json", Path(__file__).with_name("low_crop_confidence_replay.py"))
    save(output / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in files]})
    print(verify_freeze(output), report)


if __name__ == "__main__":
    main()
