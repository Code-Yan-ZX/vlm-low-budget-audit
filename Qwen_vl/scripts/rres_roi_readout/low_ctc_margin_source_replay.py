"""Predict source-crop benefit from the two leading full transcriptions of a low crop."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from pathlib import Path
from shutil import copy2
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import low_crop_stability_replay as stable
from scripts.rres_roi_readout import low_gap_rebound_replay as allocation
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = stable.ROOT / "cpu_low_ctc_margin_source_replay_20261203"
WIDTH = 12
SYMBOLS = 5


def ctc_paths(probabilities, width=WIDTH, symbols=SYMBOLS):
    """Accumulate blank-ending and nonblank-ending CTC prefix paths separately."""
    beam = {(): (1.0, 0.0)}
    for step in probabilities:
        choices = np.argsort(-step, kind="stable")[:symbols]
        choices = [int(code) for code in choices if code != 0 and step[code] > 0]
        next_beam = defaultdict(lambda: [0.0, 0.0])
        for prefix, (blank, nonblank) in beam.items():
            total = blank + nonblank
            next_beam[prefix][0] += total * step[0]
            for code in choices:
                mass = step[code]
                if prefix and prefix[-1] == code:
                    next_beam[prefix][1] += nonblank * mass
                    next_beam[prefix + (code,)][1] += blank * mass
                else:
                    next_beam[prefix + (code,)][1] += total * mass
        beam = dict(
            sorted(next_beam.items(), key=lambda pair: (-sum(pair[1]), pair[0]))[:width]
        )
    return {prefix: sum(states) for prefix, states in beam.items() if sum(states) > 0}


def check_repeat_and_blank_paths():
    test = np.array([[0.3, 0.5, 0.2], [0.2, 0.6, 0.2], [0.4, 0.2, 0.4]])
    counts = defaultdict(float)
    for path in product(range(3), repeat=len(test)):
        text = tuple(
            code
            for index, code in enumerate(path)
            if code and (not index or code != path[index - 1])
        )
        counts[text] += np.prod(test[np.arange(len(test)), path])
    observed = ctc_paths(test, width=100, symbols=3)
    if observed.keys() != counts.keys() or any(
        not np.isclose(value, observed[text]) for text, value in counts.items()
    ):
        raise ValueError("Prefix replay incorrectly merges repeated glyphs or blanks")


def low_receipt(ocr, image):
    session, alphabet, key = ocr
    captures = []

    def capture(outputs, inputs):
        result = session.run(outputs, inputs)
        captures.append(result[0][0])
        return result

    start = perf_counter()
    original = stable.witness.transcribe(
        SimpleNamespace(run=capture), alphabet, key, image
    )
    after_ocr = perf_counter()
    (probabilities,) = captures
    if probabilities.min() < 0 or not np.allclose(
        probabilities.sum(axis=1, dtype=np.float64), 1, atol=1e-4
    ):
        raise ValueError(
            "The pinned recognizer is expected to return CTC probabilities"
        )
    readings = defaultdict(float)
    for codes, mass in ctc_paths(probabilities).items():
        text = stable.witness.normalize("".join(alphabet[code] for code in codes))
        readings[text] += mass
    top = sorted(readings.items(), key=lambda pair: (-pair[1], pair[0]))[:2]
    best, lead = top[0]
    # A per-character log ratio makes the decision less sensitive to word length.
    reading_margin = (
        float((np.log(lead) - np.log(top[1][1])) / len(best))
        if any(char.isalnum() for char in best) and len(top) == 2
        else None
    )
    return original, {
        "first_two": [[text, float(p)] for text, p in top],
        "has_readable_hypothesis": any(char.isalnum() for char in best),
        "log_margin_per_character": reading_margin,
        "original_ocr_ms": 1000 * (after_ocr - start),
        "extra_margin_ms": 1000 * (perf_counter() - after_ocr),
    }


def forecast(out):
    check_repeat_and_blank_paths()
    out.mkdir(exist_ok=False)
    model = stable.READER / "en_PP-OCRv4_rec_mobile.onnx"
    if sha(model) != stable.witness.MODEL_SHA:
        raise ValueError("The established low-crop recognizer changed")
    ocr = stable.recognizer(model)
    paths = {model, Path(stable.witness.__file__), Path(stable.__file__)}
    data = {}
    for dataset, (prepared, earlier, n) in stable.COHORTS.items():
        root = stable.ROOT / prepared
        manifest, saved = (
            root / "manifest.json",
            stable.ROOT / earlier / "predictions.json",
        )
        paths.update(
            (manifest, saved, root / "freeze.json", saved.parent / "freeze.json")
        )
        seen = {row["id"]: row for row in read(saved)["rows"]}
        rows = []
        items = read(manifest)["items"]
        if (
            len(items) != n
            or len(seen) != n
            or len({row["parent"] for row in items}) != n
        ):
            raise ValueError(f"The fixed development cohort changed: {dataset}")
        for item in items:
            previous = seen[item["id"]]
            low = item["arms"][stable.witness.ARMS["low_112"]]["views"][1]
            crop = item["crop_status"]
            if (
                low["role"] != "roi_from_context"
                or previous["parent"] != item["parent"]
            ):
                raise ValueError("Only the registered low crop may enter this forecast")
            image, path = stable.witness.opening(
                root, low, crop["crop_fit_wh"], crop["crop_origin_xy"]
            )
            paths.add(path)
            replay, signal = low_receipt(ocr, image)
            replay.update(raster_rgb_sha256=low["rgb_sha256"], png_sha256=low["sha256"])
            if replay != previous["views"]["low_112"]:
                raise ValueError(f"Saved low-crop OCR failed replay: {item['id']}")
            rows.append(
                {
                    "id": item["id"],
                    "parent": item["parent"],
                    "band": item["height_band"],
                    "height": item["glyph_height_native"],
                    "low_mean_ctc": replay["mean_ctc_confidence"],
                    **signal,
                }
            )
        data[dataset] = rows
    path = out / "forecast.json"
    save(
        path,
        {
            "scope": "Previously answered development pages; forecasts use only registered low RGB and geometry.",
            "rule": "Empty beam lead first, then smallest top-two normalized string log mass gap per lead character. "
            "Use original low single-path confidence then ID as tie breakers. Singleton beams have infinite gap.",
            "ctc_beam_width": WIDTH,
            "symbols_per_step_including_possible_blank": SYMBOLS,
            "conditional_quota_fraction": 0.25,
            "gpu_requests": 0,
            "outcomes_read_for_forecast": False,
            "datasets": data,
        },
    )
    paths.update((path, Path(copy2(__file__, out / Path(__file__).name))))
    save(out / "freeze.json", {"files": [pin(p) for p in sorted(paths)]})
    print(verify_freeze(out), flush=True)


def risk(row):
    margin = row["log_margin_per_character"]
    return (
        row["has_readable_hypothesis"],
        margin if margin is not None else float("inf"),
        stable.baseline.confidence(row),
        row["id"],
    )


def score(out):
    frozen = verify_freeze(out)
    if sha(Path(__file__)) != sha(out / Path(__file__).name):
        raise ValueError("Use the scorer frozen before reading these outcomes")
    prior = read(allocation.OUT / "report.json")["datasets"]
    results = {}
    for dataset, forecast_rows in read(out / "forecast.json")["datasets"].items():
        old = prior[dataset]
        inputs = {row["id"]: row for row in old["rows"]}
        if inputs.keys() != {row["id"] for row in forecast_rows}:
            raise ValueError(
                "The replay must keep exactly the existing paired outcomes"
            )
        rows = []
        for row in forecast_rows:
            former = inputs[row["id"]]
            if any(
                row[key] != former[key]
                for key in ("parent", "height", "band", "low_mean_ctc")
            ):
                raise ValueError("The replay must preserve crops, parents, and strata")
            rows.append({**former, **row})
        groups, quota = allocation.quota_slices(rows, True)
        selected = {
            row["id"]
            for band, group in groups.items()
            for row in sorted(group, key=risk)[: quota[band]]
        }
        measured = stable.baseline.allocation(rows, selected)
        references = old["same_band_quota"]["policies"]
        deltas = {
            name: measured["gain_pp_over_all_low"] - value["gain_pp_over_all_low"]
            for name, value in references.items()
        }
        results[dataset] = {
            "n": len(rows),
            "quota": dict(quota),
            "margin": measured,
            "deltas_pp": deltas,
            "conditional": allocation.conditional_audit(rows, selected),
            "median_ocr_ms": float(np.median([row["original_ocr_ms"] for row in rows])),
            "median_additional_margin_ms": float(
                np.median([row["extra_margin_ms"] for row in rows])
            ),
            "selected": sorted(selected),
        }
    expanded = all(
        all(
            result["deltas_pp"][baseline] > 0
            for baseline in ("height", "ocr_confidence")
        )
        for result in results.values()
    )
    report = out / "scoring"
    report.mkdir(exist_ok=False)
    path = report / "report.json"
    prior_path = allocation.OUT / "report.json"
    save(
        path,
        {
            "forecast_freeze": frozen,
            "holdout_opened": False,
            "passed_cross_domain_expansion_gate": expanded,
            "results": results,
        },
    )
    save(
        report / "freeze.json",
        {"files": [pin(p) for p in (path, out / "freeze.json", prior_path)]},
    )
    print(verify_freeze(report), expanded, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("forecast", "score"))
    parser.add_argument("--out", type=Path, default=OUT)
    options = parser.parse_args()
    (forecast if options.mode == "forecast" else score)(options.out.resolve())
