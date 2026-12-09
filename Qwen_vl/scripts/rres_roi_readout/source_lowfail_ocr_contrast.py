"""Freeze and score a continuous OCR contrast selected on previous cohorts."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.low_crop_stability_replay import distance
from scripts.rres_roi_readout import source_lowfail_ocr_forecast as previous


ALTERNATIVE = "source_low_contrast"
TIGHT = "tight_low_ocr_confidence"
BASELINES = (*previous.POLICIES, TIGHT)
RULE = {
    "hypothesis": "The smallest source-to-low OCR string difference across two margins adds information "
                  "to the confidence gap between the weaker source read and stronger low read.",
    "feature": "min(source tight confidence, source expanded confidence) minus max(low tight confidence, "
               "low expanded confidence) plus the smaller of the two normalized Levenshtein distances "
               "for source vs low on each corresponding target margin. Confidence is mean retained CTC "
               "probability with absent/blank mapped to zero. Terms have unit weights.",
    "order": "Descending fixed feature, ascending actual low context glyph height, then parent SHA-256.",
    "tight_control": "Ascending low tight-crop mean CTC confidence with missing confidence set to zero, "
                     "ascending actual low context glyph height, then parent SHA-256.",
    "selection_history": "Selected from exploratory retrospective feature comparisons on previously answered "
                         "97 low-budget and 123 location-eligible higher-budget ST-VQA parents. The "
                         "original threshold-based forecast remains a separate registered comparison.",
    "unit": "One annotated physical target per parent. Reuse fixed PP-OCRv4 measurements on both pixel "
             "sources. No VLM outputs, questions, annotation strings, or answer references used for prediction.",
    "primary": "Paired net ANLS pp at the same 25% quota. Check whether the contrast exceeds both low-only OCR "
               "confidence baselines and both height baselines, with the same parent reranking bootstrap.",
    "interpretation": "Offline known-box stratification with both source and low pixels, no source-access "
                      "latency or deployable allocation claim.",
}


def components(row):
    margins = ("tight", "expanded")
    low = [row["views"][previous.LOW][margin] for margin in margins]
    source = [row["views"][previous.SOURCE][margin] for margin in margins]
    confidence = lambda crop: crop["mean_ctc_confidence"] or 0.0
    gap = min(map(confidence, source)) - max(map(confidence, low))
    edit = min(float(distance(s["normalized_text"], l["normalized_text"])) for s, l in zip(source, low, strict=True))
    return {"confidence_gap": gap, "min_relative_edit_distance": edit,
            ALTERNATIVE: gap + edit, TIGHT: confidence(low[0])}


def ranks(rows):
    base = previous.rank_tables(rows)
    ties = [sha256(row["parent"].encode()).hexdigest() for row in rows]
    for key, sign in ((ALTERNATIVE, -1), (TIGHT, 1)):
        base[key] = np.array(sorted(range(len(rows)), key=lambda i: (
            sign * rows[i][key], rows[i]["low_context_glyph_height"], ties[i])))
    return base


def protocol(output):
    with TemporaryDirectory(dir=output.parent, prefix=".ocr-contrast-protocol-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        copy2(__file__, bundle / Path(__file__).name)
        save(bundle / "protocol.json", RULE)
        return previous.bound(bundle, output, [Path(previous.__file__).resolve(),
                                               Path(distance.__code__.co_filename).resolve()])


def forecast(prediction_path, protocol_dir, output):
    protocol_freeze = verify_freeze(protocol_dir)
    if read(protocol_dir / "protocol.json") != RULE or sha(__file__) != sha(protocol_dir / Path(__file__).name):
        raise ValueError("Contrast protocol or implementation changed")
    base = read(prediction_path)
    base_freeze = verify_freeze(prediction_path.parent)
    if base["model_outcomes_read"] or base["references_used"]:
        raise ValueError("Expected outcome-blind fixed OCR measurements")
    rows = [dict(row, **components(row)) for row in base["rows"]]
    quota = len(rows) // previous.QUOTA_DENOMINATOR
    selections = {key: [rows[i]["id"] for i in order[:quota]] for key, order in ranks(rows).items()}
    if {key: selections[key] for key in previous.POLICIES} != base["selections"]:
        raise ValueError("Original policy selections failed byte-for-byte replay")
    with TemporaryDirectory(dir=output.parent, prefix=".ocr-contrast-forecast-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        save(bundle / "predictions.json", {**base, "ocr_requests": 0, "reused_ocr_requests": base["ocr_requests"],
                                         "old_forecast_freeze_sha256": base_freeze,
                                         "contrast_protocol_freeze_sha256": protocol_freeze,
                                         "selections": selections, "rows": rows})
        return previous.bound(bundle, output, [prediction_path, prediction_path.parent / "freeze.json",
                                               protocol_dir / "freeze.json"])


def score_panel(rows):
    n = len(rows)
    quota = n // previous.QUOTA_DENOMINATOR
    if not quota:
        return {"parents": n, "quota": quota, "interpretation": "too_few_parents"}
    delta = np.array([row["delta_anls"] for row in rows])
    weights = np.random.default_rng(previous.BOOTSTRAP_SEED).multinomial(
        n, np.full(n, 1 / n), size=previous.BOOTSTRAP_DRAWS)
    summaries, bootstrap = {}, {}
    for key, order in ranks(rows).items():
        w = weights[:, order]
        before = np.cumsum(w, axis=1) - w
        chosen = np.minimum(w, np.maximum(0, quota - before))
        bootstrap[key] = chosen @ delta[order] * 100 / n
        summaries[key] = previous.metrics(rows, order[:quota], n)
    gain = "gain_anls_pp_over_full_cohort"
    comparisons = {key: {"delta_anls_pp": summaries[ALTERNATIVE][gain] - summaries[key][gain],
                         "parent_bootstrap_95": np.percentile(
                             bootstrap[ALTERNATIVE] - bootstrap[key], [2.5, 97.5]).tolist()} for key in BASELINES}
    overall = previous.metrics(rows, range(n), n)
    credible = overall["low_wrong"] >= 12 and overall["exact_rescue"] >= 6
    superiority = bool(credible and all(comparisons[key]["parent_bootstrap_95"][0] > 0
                                       for key in (*previous.POLICIES[1:], TIGHT)))
    return {"parents": n, "quota": quota, "policies": summaries, "comparisons": comparisons, "all_source": overall,
            "adequate_low_failure_and_recovery_counts": credible, "superiority_over_low_only_baselines": superiority}


def score(prediction_path, assessed_path, output):
    predictions_freeze = verify_freeze(prediction_path.parent)
    assessed_freeze = verify_freeze(assessed_path.parent)
    predictions = read(prediction_path)
    assessed = read(assessed_path)
    if (predictions["old_forecast_freeze_sha256"] != assessed["prediction_freeze_sha256"]
            or predictions["phase"] != assessed["phase"]):
        raise ValueError("Expected completed original scoring of the exact same registered cohort")
    truth = {row["id"]: row for row in assessed["rows"]}
    if len(truth) != len(assessed["rows"]) or set(truth) != {row["id"] for row in predictions["rows"]}:
        raise ValueError("Outcome and prediction rosters differ")
    rows = [dict(row, **{key: truth[row["id"]][key] for key in ("low_wrong", "exact_rescue", "exact_harm", "delta_anls")})
            for row in predictions["rows"]]
    result = score_panel(rows)
    if any(row["historical_fingerprint_scan_known"] is True for row in rows):
        result["no_recorded_fingerprint_scan"] = score_panel([row for row in rows
                                                            if row["historical_fingerprint_scan_known"] is False])
    with TemporaryDirectory(dir=output.parent, prefix=".ocr-contrast-score-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        copy2(__file__, bundle / Path(__file__).name)
        save(bundle / "report.json", {"phase": predictions["phase"], "predictions_freeze_sha256": predictions_freeze,
                                      "original_score_freeze_sha256": assessed_freeze, **result, "rows": rows})
        return previous.bound(bundle, output, [prediction_path, prediction_path.parent / "freeze.json",
                                               assessed_path, assessed_path.parent / "freeze.json"])


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("protocol").add_argument("output", type=Path)
    for command in ("forecast", "score"):
        operation = sub.add_parser(command)
        operation.add_argument("predictions", type=Path)
        operation.add_argument("dependency", type=Path)
        operation.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Preserving existing evidence: {output}")
    if args.command == "protocol":
        result = protocol(output)
    else:
        operation = forecast if args.command == "forecast" else score
        result = operation(args.predictions.resolve(strict=True), args.dependency.resolve(strict=True), output)
    print(result, flush=True)


if __name__ == "__main__":
    main()
