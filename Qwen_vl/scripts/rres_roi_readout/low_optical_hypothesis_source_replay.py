"""Fit two frozen low OCR hypotheses to the same native pixels, then replay source allocation."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import product
from math import ceil
from pathlib import Path
from shutil import copy2
from statistics import median
import string
from time import perf_counter

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import low_ctc_margin_source_replay as ctc
from scripts.rres_roi_readout import low_gap_rebound_replay as allocations
from scripts.rres_roi_readout import sampling_phase_replay as geometry
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = geometry.ROOT
OUT = ROOT / "cpu_low_optical_hypothesis_source_replay_20261203"
CTC_PIN = "82e59cfc9e9681a36812493712a30b45a6101b6e10be121bf1d10a7f3493aba2"
FONT_ROOT = Path("/usr/share/fonts/truetype")
FONTS = tuple(
    FONT_ROOT / name
    for name in (
        "dejavu/DejaVuSans.ttf",
        "dejavu/DejaVuSans-Bold.ttf",
        "liberation2/LiberationSerif-Regular.ttf",
        "liberation2/LiberationMono-Regular.ttf",
    )
)
PHASES = ((0, 0), (0.35, 0), (-0.35, 0), (0, 0.35), (0, -0.35))
SCALES = (0.82, 1.0)
FONT_SIZE = 48
ALNUM = set(string.ascii_letters + string.digits)
PRINTABLE = ALNUM | set(string.punctuation + " ")
RAW_COST = ROOT / "cpu_source_acquisition_cost_20261203/report.json"


def recognized_pair(row):
    a, b = (
        [tuple(str(text)) for text, _ in row["first_two"]]
        if len(row["first_two"]) == 2
        else ((), ())
    )
    if len(a) != len(b) or not 1 <= len(a) <= 24 or set((*a, *b)) - PRINTABLE:
        return None
    changes = [index for index, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    if len(changes) != 1 or a[changes[0]] not in ALNUM or b[changes[0]] not in ALNUM:
        return None
    return "".join(a), "".join(b)


@lru_cache(maxsize=len(FONTS))
def font(path):
    return ImageFont.truetype(str(path), FONT_SIZE)


def render_pair(a, b, face):
    steps = [
        max(face.getlength(x), face.getlength(y)) for x, y in zip(a, b, strict=True)
    ]
    ink = [face.getbbox(c, anchor="ls") for c in a + b if c != " "]
    if not ink:
        raise ValueError("Both OCR hypotheses must contain an ASCII printable glyph")
    y0, y1 = min(box[1] for box in ink), max(box[3] for box in ink)
    width, height = ceil(sum(steps)) + 8, y1 - y0 + 8
    rendered = []
    for text in (a, b):
        raster = Image.new("L", (width, height))
        draw = ImageDraw.Draw(raster)
        position = 4.0
        for char, step in zip(text, steps, strict=True):
            draw.text((position, 4 - y0), char, font=face, fill=255, anchor="ls")
            position += step
        rendered.append(raster)
    return rendered


def native_word(source_folder, item):
    low = item["arms"]["context_lowcrop"]["views"][0]
    if low != item["arms"]["context_sourcecrop"]["views"][0]:
        raise ValueError(
            "The paired source and cached-low arms must share the original native context"
        )
    image = geometry.open_view(source_folder, low)
    status = item["crop_status"]
    src, ctx = [
        np.asarray(status[key], dtype=float) for key in ("source_box", "context_box")
    ]
    vertices = np.asarray(item["ocr_polygon_xy"], dtype=float).reshape(-1, 2)
    poly = ctx[:2] + (vertices - src[:2]) * (ctx[2:] - ctx[:2]) / (src[2:] - src[:2])
    start = np.maximum(0, np.floor(poly.min(axis=0)).astype(int) - 1)
    stop = np.minimum(image.size, np.ceil(poly.max(axis=0)).astype(int) + 2)
    if len(poly) < 4 or min(stop - start) < 3 or any((stop - start) > (192, 80)):
        return None, source_folder / low["path"]
    luma = np.asarray(image.crop((*start, *stop)).convert("L"), dtype=np.float64) / 255
    return (luma, poly - start), source_folder / low["path"]


def axes(poly):
    edges = np.roll(poly, -1, axis=0) - poly
    norm = np.linalg.norm(edges, axis=1)
    unit = edges[norm > 0] / norm[norm > 0, None]
    if not len(unit):
        return None
    ordered = unit[np.argsort(-np.abs(unit[:, 0]))[:2]]
    ordered = ordered * np.sign(ordered[:, 0, None])
    axis = ordered.mean(axis=0)
    if np.linalg.norm(axis) == 0:
        return None
    axis /= np.linalg.norm(axis)
    if axis[0] < np.cos(np.pi / 6):
        return None
    basis = np.asarray((axis, (-axis[1], axis[0])))
    coords = poly @ basis.T
    low, high = coords.min(axis=0), coords.max(axis=0)
    span = high - low
    if min(span) < 1.5:
        return None
    return basis, (high + low) / 2, span


def forward(word_pair, size, basis, center, span):
    factor = np.asarray(word_pair[0].size) / span
    # Map the 2x output grid via a single shared affine warp for both hypotheses,
    # then apply the stock bicubic filter to the observed native grid.
    matrix = np.column_stack(
        (factor[:, None] * basis / 2, factor * (span / 2 - center))
    )
    high_arrays, low_arrays = [], []
    for glyph in word_pair:
        high = glyph.transform(
            tuple(2 * size),
            Image.Transform.AFFINE,
            matrix.ravel(),
            Image.Resampling.BICUBIC,
            fillcolor=0,
        )
        low = high.resize(tuple(size), Image.Resampling.BICUBIC)
        high_arrays.append(np.asarray(high, dtype=np.float64) / 255)
        low_arrays.append(np.asarray(low, dtype=np.float64).ravel() / 255)
    return np.stack(low_arrays), high_arrays


def fit(luma, poly, hypotheses):
    theta = axes(poly)
    if theta is None:
        return {"unavailable_reason": "unsupported_word_orientation_or_size"}
    basis, origin, span = theta
    size = np.asarray(luma.shape[::-1])
    yy, xx = np.mgrid[: luma.shape[0], : luma.shape[1]]
    plane = np.column_stack(
        (np.ones(luma.size), (xx / size[0]).ravel(), (yy / size[1]).ravel())
    )
    q, _ = np.linalg.qr(plane)
    pixels = luma.ravel()
    y = pixels - q @ (q.T @ pixels)
    dynamic = max(float(np.ptp(np.quantile(pixels, [0.10, 0.90]))), 24 / 255)
    plane_rmse = np.sqrt(np.mean(y**2))
    if plane_rmse < 4 / 255:
        return {"unavailable_reason": "no_visible_foreground_contrast"}
    a, b = hypotheses
    lexical_forms = [(a, b), (a.upper(), b.upper())]
    if lexical_forms[0] == lexical_forms[1]:
        lexical_forms.pop()
    best = None
    examined = 0
    for face, text in product(FONTS, lexical_forms):
        # Uppercasing is a shared style. Do not allow it to collapse the disputed character.
        if text[0] == text[1]:
            continue
        pair = render_pair(*text, font(face))
        for scale, phase in product(SCALES, PHASES):
            prediction, high = forward(pair, size, basis, origin + phase, span * scale)
            examined += 1
            yhat = prediction - (prediction @ q) @ q.T
            denom = (yhat**2).sum()
            if denom < 1e-8:
                continue
            opacity_to_luma = float(
                np.clip(np.dot(yhat.sum(axis=0), y) / denom, -1.0, 1.0)
            )
            # One contrast and one background plane jointly fit both candidate images.
            intercept = q @ (q.T @ (pixels - opacity_to_luma * prediction.mean(axis=0)))
            res = pixels[None, :] - intercept - opacity_to_luma * prediction
            errors = np.sqrt(np.mean(res**2, axis=1))
            if best is None or max(errors) < best[0]:
                a2, b2 = high
                delta = np.abs(a2 - b2)
                dy, dx = np.nonzero(delta >= 4 / 255)
                if not len(dx):
                    continue
                left, right = dx.min() // 2, dx.max() // 2 + 1
                top, bottom = dy.min() // 2, dy.max() // 2 + 1
                region = np.s_[top * 2 : bottom * 2, left * 2 : right * 2]
                lo_a, lo_b = prediction.reshape(2, *luma.shape)
                low_delta = (lo_a - lo_b)[top:bottom, left:right]
                separations = [
                    abs(opacity_to_luma)
                    * np.sqrt(np.mean(r) ** 2 + np.var(r))
                    / dynamic
                    for r in (low_delta, (a2 - b2)[region])
                ]
                best = (
                    max(errors),
                    {
                        "low_fit_errors_per_dynamic_range": (errors / dynamic).tolist(),
                        "background_only_rmse_per_dynamic_range": float(
                            plane_rmse / dynamic
                        ),
                        "alpha_luma_contrast": opacity_to_luma,
                        "delta_low_high": separations,
                        "chosen_common_font": face.name,
                        "chosen_shared_case": text,
                        "shared_scale": scale,
                        "shared_phase_native_xy": phase,
                    },
                )
    if best is None:
        return {
            "unavailable_reason": "no_two_valid_shared_renderings",
            "render_pairs_examined": examined,
        }
    worst, result = best
    low, high = result["delta_low_high"]
    error_a, error_b = result["low_fit_errors_per_dynamic_range"]
    support = (
        max(error_a, error_b) <= 0.50
        and worst <= 0.95 * plane_rmse
        and abs(result["alpha_luma_contrast"]) >= 0.10 * dynamic
    )
    score = max(0.0, high - low) * np.exp(
        -abs(error_a - error_b) / max(0.04, min(error_a, error_b))
    )
    return {
        **result,
        "render_pairs_examined": examined,
        "fit_quality_passed": bool(support),
        "score": float(score) if support else None,
    }


def forecast(out):
    if verify_freeze(ctc.OUT) != CTC_PIN:
        raise ValueError("Original frozen low-only CTC inputs changed")
    font_pins = [pin(path) for path in FONTS]
    out.mkdir(exist_ok=False)
    source_receipt = read(ctc.OUT / "forecast.json")["datasets"]
    datasets, deps = {}, {ctc.OUT / "forecast.json", ctc.OUT / "freeze.json"}
    for dataset, (prepared, _, expected) in ctc.stable.COHORTS.items():
        directory = ROOT / prepared
        manifest = directory / "manifest.json"
        by_id = {row["id"]: row for row in source_receipt[dataset]}
        items = read(manifest)["items"]
        if len(items) != expected or {row["id"] for row in items} != by_id.keys():
            raise ValueError("The optical replay changed the original matched panel")
        deps.update({manifest, directory / "freeze.json"})
        records = []
        for item in items:
            started = perf_counter()
            receipt = by_id[item["id"]]
            if (
                receipt["parent"] != item["parent"]
                or receipt["height"] != item["glyph_height_native"]
            ):
                raise ValueError(
                    "Frozen parent identity changed between OCR and native-pixel input"
                )
            hypotheses = recognized_pair(receipt)
            timing = None
            feature = {
                "unavailable_reason": "not_an_aligned_single_ascii_alphanumeric_alternative"
            }
            if hypotheses is not None:
                pixels, path = native_word(directory, item)
                deps.add(path)
                if pixels is None:
                    feature = {"unavailable_reason": "unsupported_native_crop"}
                else:
                    fit_start = perf_counter()
                    feature = fit(*pixels, hypotheses)
                    timing = 1000 * (perf_counter() - fit_start)
            records.append(
                {
                    **receipt,
                    "one_alnum_substitution": hypotheses is not None,
                    "inverse_fit": feature,
                    "feature_ms_including_frozen_png_unpack_and_verification": 1000
                    * (perf_counter() - started),
                    "feature_fit_only_ms_after_low_crop_in_memory": timing,
                }
            )
        datasets[dataset] = records
        print(
            dataset,
            "single-substitution",
            sum(row["one_alnum_substitution"] for row in records),
            "fit-qualified",
            sum(row["inverse_fit"].get("score") is not None for row in records),
            flush=True,
        )
    path = out / "forecast.json"
    save(
        path,
        {
            "scope": "Previously answered TextVQA160 and ST-VQA64. Only the saved native low contexts and "
            "two frozen normalized low OCR hypotheses supplied optical prediction. No source, "
            "outcome, or held-out image reads. Native contrast is simulated at 2x, not measured.",
            "rule": "Require a same-length one-ASCII-alnum substitution. Choose one low-only common font, "
            "case, phase and scale by minimizing the worse fit, with shared affine geometry, contrast "
            "and background plane. Score simulated 2x minus native separability times an ambiguity "
            "penalty. Prefer qualified fits, then original margin. Compare both CTC and the "
            "same-eligible-subset-only allocation.",
            "fit_gate": {
                "worse_rmse_over_predicted_dynamic_range_max": 0.5,
                "worse_rmse_over_background_plane_rmse_max": 0.95,
                "min_contrast_relative_dynamic_range": 0.1,
            },
            "synthetic_library_fonts": font_pins,
            "shared_phases_native_xy": PHASES,
            "shared_scales": SCALES,
            "software_versions": {"pillow": PIL.__version__, "numpy": np.__version__},
            "known_parent_sample": datasets,
            "source_images_opened": 0,
            "gpu_requests": 0,
            "holdout_opened": False,
            "outcomes_read_for_forecast": False,
        },
    )
    code = Path(copy2(__file__, out / Path(__file__).name))
    deps.update((path, code, *FONTS))
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(deps)]})
    print(verify_freeze(out), flush=True)


def policy(row, name):
    value = row["inverse_fit"].get("score")
    if name == "inverse":
        return (value is None, -value if value is not None else 0.0, *ctc.risk(row))
    if name == "substitution_coverage_only":
        return (not row["one_alnum_substitution"], *ctc.risk(row))
    if name == "margin":
        return ctc.risk(row)
    return allocations.rank_key(row, name)


def replay_cost(rows, selection, timings, name):
    need_ocr = name != "height"
    need_beam = name in ("margin", "substitution_coverage_only", "inverse")
    increments, selector = [], []
    n = len(rows)
    for row in rows:
        cost = timings[row["id"]]
        picked = row["id"] in selection
        raw, cache = [
            median(t["total_ns"] for t in cost["timings"][arm]) / 1e6
            for arm in ("load_raw", "cached_low")
        ]
        added = (raw - cache) if picked else 0.0
        optical = row["feature_fit_only_ms_after_low_crop_in_memory"] or 0.0
        beam = row["extra_margin_ms"] if need_beam else 0.0
        ocr = row["original_ocr_ms"] if need_ocr else 0.0
        selector.append(
            (
                ocr + beam + (optical if name == "inverse" else 0.0),
                beam + (optical if name == "inverse" else 0.0),
            )
        )
        increments.append(added)
    return {
        "selected_source_bytes": sum(
            timings[id]["raw_encoded_bytes"] for id in selection
        ),
        "source_increment_mean_ms_per_panel_parent": sum(increments) / n,
        "mean_selector_ms_from_no_ocr_or_beam": sum(a for a, _ in selector) / n,
        "mean_selector_ms_if_original_ocr_already_available": sum(
            b for _, b in selector
        )
        / n,
        "all_source_increment_mean_ms": sum(
            median(t["total_ns"] for t in timings[r["id"]]["timings"]["load_raw"])
            - median(t["total_ns"] for t in timings[r["id"]]["timings"]["cached_low"])
            for r in rows
        )
        / (1e6 * n),
    }


def score(out):
    frozen = verify_freeze(out)
    if sha(Path(__file__)) != sha(out / Path(__file__).name):
        raise ValueError("Keep source and rule frozen before reading matched outcomes")
    old_path = allocations.OUT / "report.json"
    metadata = read(old_path)["datasets"]
    cost_by_dataset = read(RAW_COST)["results"]
    results = {}
    methods = (
        "inverse",
        "substitution_coverage_only",
        "margin",
        "height",
        "ocr_confidence",
    )
    for name, input_rows in read(out / "forecast.json")["known_parent_sample"].items():
        old = {row["id"]: row for row in metadata[name]["rows"]}
        timings = {row["id"]: row for row in cost_by_dataset[name]["rows"]}
        if {r["id"] for r in input_rows} != old.keys() or timings.keys() != old.keys():
            raise ValueError(
                "Prior paired outcomes, source timing, and low optical roster differ"
            )
        for row in input_rows:
            if any(
                row[key] != old[row["id"]][key]
                for key in ("parent", "height", "band", "low_mean_ctc")
            ):
                raise ValueError("Prior source contrast or annotation identity changed")
        rows = [{**old[row["id"]], **row} for row in input_rows]
        groups, band_quota = allocations.quota_slices(rows, True)
        summaries = {}
        for method in methods:
            selected = {
                row["id"]
                for band, members in groups.items()
                for row in sorted(members, key=lambda row: policy(row, method))[
                    : band_quota[band]
                ]
            }
            summaries[method] = {
                **allocations.baseline.allocation(rows, selected),
                "selected_ids": sorted(selected),
                "difficulty_conditioned": allocations.conditional_audit(rows, selected),
                "costs": replay_cost(rows, selected, timings, method),
            }
        own = summaries["inverse"]["gain_pp_over_all_low"]
        fit_times = [
            row["feature_fit_only_ms_after_low_crop_in_memory"]
            for row in rows
            if row["feature_fit_only_ms_after_low_crop_in_memory"] is not None
        ]
        results[name] = {
            "n": len(rows),
            "quotas_by_height_band": dict(band_quota),
            "routes": summaries,
            "inverse_delta_pp": {
                method: own - summaries[method]["gain_pp_over_all_low"]
                for method in methods
                if method != "inverse"
            },
            "fit_reason_tallies": dict(
                Counter(
                    "positive_score"
                    if (row["inverse_fit"].get("score") or 0) > 0
                    else "zero_score"
                    if row["inverse_fit"].get("score") == 0
                    else row["inverse_fit"].get("unavailable_reason", "disfavored_fit")
                    for row in rows
                )
            ),
            "candidate_only_fit_ms_median_p95": np.quantile(
                fit_times, [0.5, 0.95]
            ).tolist()
            if fit_times
            else None,
        }
    passes = all(
        all(v > 0 for v in row["inverse_delta_pp"].values()) for row in results.values()
    )
    directory = out / "scoring"
    directory.mkdir(exist_ok=False)
    report = directory / "report.json"
    save(
        report,
        {
            "forecast_freeze": frozen,
            "results": results,
            "passed_cross_domain_policy_gate": passes,
            "holdout_opened": False,
            "gpu_requests": 0,
            "cost_scope": "CPU in-memory fitting plus measured warm-cache per-parent source arm incremental timing. "
            "The fitted optical route is charged on every eligible request whether selected or not. "
            "Original OCR, CTC beam and known position acquisition are separate from the fit.",
        },
    )
    save(
        directory / "freeze.json",
        {"files": [pin(p) for p in (report, out / "freeze.json", old_path, RAW_COST)]},
    )
    print(
        verify_freeze(directory),
        {key: value["inverse_delta_pp"] for key, value in results.items()},
        flush=True,
    )


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, default=OUT)
    stage = args.add_mutually_exclusive_group(required=True)
    stage.add_argument("--forecast", action="store_true")
    stage.add_argument("--score", action="store_true")
    cfg = args.parse_args()
    (forecast if cfg.forecast else score)(cfg.out.resolve())


if __name__ == "__main__":
    main()
