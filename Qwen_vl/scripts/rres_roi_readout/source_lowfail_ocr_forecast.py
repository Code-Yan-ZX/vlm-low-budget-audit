"""Freeze a known-box source/low OCR forecast, then score paired frozen QA."""

from argparse import ArgumentParser
from hashlib import sha256
from math import isfinite
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np
from PIL import __version__ as pillow_version

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import stvqa_receiver_ocr_witness as witness
from scripts.rres_roi_readout.low_crop_stability_replay import distance, recognizer
from scripts.rres_roi_readout.stroke_filter_ocr import READER, open_crop


LOW, SOURCE = "context_lowcrop", "context_sourcecrop"
MARGIN = 2
QUOTA_DENOMINATOR = 4
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 10000, 20261202
POLICIES = ("source_disagreement", "low_context_glyph_height", "native_glyph_height", "low_ocr_confidence")
PROTOCOL = {
    "hypothesis": "A confident source transcription that is stable under tight-box expansion and absent "
                  "from both low transcriptions marks more source-sampling benefit than glyph height.",
    "input": "Known physical word box and corresponding 112px pad-matched low/source local receiver PNGs. "
             "The prediction receives no target string, question, reference answer, or VLM output.",
    "normalization": "PP-OCRv4 decoder NFKC / casefold / whitespace collapse / punctuation preservation",
    "target_crop_margin_px": MARGIN,
    "source_mean_ctc_min": witness.MEAN_MIN,
    "source_min_ctc_min": witness.CHARACTER_MIN,
    "threshold_origin": "Inherited PP-OCRv4 disagreement rule; no threshold fitting",
    "signal": "The tight and expanded source readings agree, include an alphanumeric character, and meet "
              "both confidence thresholds in both views. Both low readings differ from the consensus.",
    "ranking": "Signal first, then descending conservative distance (minimum normalized edit distance "
               "to either low reading). Fall back to ascending actual low context glyph height; parent "
               "SHA-256 breaks ties. Baselines rank by ascending actual low context height, native R-res "
               "glyph height and mean low full-fit CTC confidence with missing confidence first.",
    "scope": "Conditional on annotated location and access to both pixel sources. Allocation is offline "
             "paired QA replay at an equal number of source-arm selections, with no read-cost or deployment claim.",
    "quota_fraction": f"1/{QUOTA_DENOMINATOR}, rounded down within each frozen cohort",
    "primary": "Paired net ANLS of selecting the source rather than low arm, per full cohort. "
               "Compare source_disagreement against all baseline policies at identical quota.",
    "secondary": "Exact recoveries and harms, flagged-vs-unflagged source effects and rescue prevalence, "
                 "full-source and random-quota reference, plus no-known-fingerprint stratum when supplied.",
    "bootstrap": "Parent bootstrap with reranking and the same quota in each draw.",
    "bootstrap_draws": BOOTSTRAP_DRAWS,
    "bootstrap_seed": BOOTSTRAP_SEED,
    "decision": "Support predictive transfer when the full cohort has >=12 low exact failures and >=6 source "
                "exact rescues, the flagged and unflagged groups have >=8 parents each, flagged ANLS delta "
                "exceeds unflagged, and paired 95% lower bounds against all three quota baselines exceed zero. "
                "Weak target coverage is inconclusive; preserve all point estimates and intervals.",
}


def model_files():
    asset = READER / "en_PP-OCRv4_rec_mobile.onnx"
    prior = READER / "protocol.json"
    decoder = Path(witness.__file__).resolve()
    if sha(asset) != witness.MODEL_SHA or sha(decoder) != read(prior)["prediction_script_sha256"]:
        raise ValueError("Pinned OCR model or CTC decoder differs from the previous protocol")
    dependencies = [asset, prior, decoder, Path(open_crop.__code__.co_filename).resolve(),
                    Path(recognizer.__code__.co_filename).resolve()]
    return asset, dependencies


def bound(bundle, output, dependencies):
    local = [{**witness.bind(path), "path": str(output / path.name)} for path in sorted(bundle.iterdir())]
    save(bundle / "freeze.json", {"files": local + [witness.bind(path) for path in sorted(set(dependencies))]})
    bundle.rename(output)
    return verify_freeze(output)


def write_protocol(output):
    _, inputs = model_files()
    with TemporaryDirectory(dir=output.parent, prefix=".source-ocr-protocol-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        save(bundle / "protocol.json", PROTOCOL)
        copy2(__file__, bundle / Path(__file__).name)
        return bound(bundle, output, inputs)


def quality_geometric(item):
    layout = item["layout"]
    fit = tuple(layout["content_bounds_xyxy"])
    tight = tuple(layout["target_xyxy"])
    x0, y0, x1, y1 = fit
    l, t, r, b = tight
    if not (0 <= x0 <= l < r <= x1 <= 112 and 0 <= y0 <= t < b <= y1 <= 112):
        raise ValueError(f"Target box outside real crop: {item['id']}")
    expanded = (max(x0, l - MARGIN), max(y0, t - MARGIN), min(x1, r + MARGIN), min(y1, b + MARGIN))
    return {"tight": tight, "expanded": expanded, "full_fit": fit}


def context_height(item):
    for key in ("glyph_height_context", "budget96_glyph_height_context"):
        if key in item:
            return float(item[key])
    return item["ocr_bbox_xywh"][3] * item["context_fit_wh"][1] / item["source_wh"][1]


def stable_source(views):
    tight, expanded = (views[SOURCE][key] for key in ("tight", "expanded"))
    candidate = tight["normalized_text"]
    stable = (any(char.isalnum() for char in candidate) and candidate == expanded["normalized_text"]
              and all(row["mean_ctc_confidence"] is not None and row["mean_ctc_confidence"] >= witness.MEAN_MIN
                      and row["min_ctc_confidence"] >= witness.CHARACTER_MIN for row in (tight, expanded)))
    if not stable:
        return False, 0.0
    low_distances = [distance(candidate, views[LOW][key]["normalized_text"]) for key in ("tight", "expanded")]
    conservative = min(low_distances)
    return conservative > 0, float(conservative)


def predict_item(item, root, ocr):
    boxes = quality_geometric(item)
    views, paths = {}, []
    for arm in (LOW, SOURCE):
        first, crop = item["arms"][arm]["views"]
        other = SOURCE if arm == LOW else LOW
        if first != item["arms"][other]["views"][0] or crop["grid"] != [1, 8, 8]:
            raise ValueError(f"Local arms differ in context or local grid at {item['id']}")
        image, path = open_crop(crop, root)
        paths.append(path)
        requested = ("tight", "expanded", "full_fit") if arm == LOW else ("tight", "expanded")
        views[arm] = {key: witness.transcribe(*ocr, image.crop(boxes[key])) for key in requested}
        views[arm]["input_rgb_sha256"] = crop["rgb_sha256"]
    flag, strength = stable_source(views)
    geometry = (context_height(item), float(item.get("budget96_glyph_height_native", item["glyph_height_native"])))
    if any(not isfinite(value) or value <= 0 for value in geometry):
        raise ValueError(f"Invalid glyph heights for {item['id']}")
    return ({"id": item["id"], "parent": item["parent"], "target_rois_xyxy": boxes,
             "source_disagreement_flag": flag, "conservative_disagreement": strength,
             "low_context_glyph_height": geometry[0], "native_glyph_height": geometry[1],
             "low_ocr_confidence": views[LOW]["full_fit"]["mean_ctc_confidence"],
             "historical_fingerprint_scan_known": item.get("historical_fingerprint_scan_known"),
             "views": views}, paths)


def rank_tables(rows):
    candidate = lambda x: (not x["source_disagreement_flag"], -x["conservative_disagreement"],
                           x["low_context_glyph_height"])
    low_conf = lambda x: -1.0 if x["low_ocr_confidence"] is None else x["low_ocr_confidence"]
    keys = {POLICIES[0]: candidate, POLICIES[1]: lambda x: x[POLICIES[1]],
            POLICIES[2]: lambda x: x[POLICIES[2]], POLICIES[3]: low_conf}
    ties = [sha256(row["parent"].encode()).hexdigest() for row in rows]
    return {name: np.array(sorted(range(len(rows)), key=lambda i: (key(rows[i]), ties[i]))) for name, key in keys.items()}


def forecast(manifest, protocol_dir, output, phase):
    protocol_freeze = verify_freeze(protocol_dir)
    protocol_source = protocol_dir / "protocol.json"
    if read(protocol_source) != PROTOCOL or sha(__file__) != sha(protocol_dir / Path(__file__).name):
        raise ValueError("Forecast implementation differs from the frozen protocol")
    source_freeze = verify_freeze(manifest.parent)
    payload = read(manifest)
    if payload["training"] is not False or payload["vlm_requests"] != 0:
        raise ValueError("Expected a frozen CPU raster-preparation manifest")
    items = [item for item in payload["items"] if item["stroke_ring_grid"]["physics_qualified"]]
    if len(items) < QUOTA_DENOMINATOR or any(len({row[k] for row in items}) != len(items) for k in ("id", "parent")):
        raise ValueError("Expected at least four distinct physically qualified parents")
    asset, dependencies = model_files()
    dependencies.extend((manifest, manifest.parent / "freeze.json", protocol_source, protocol_dir / "freeze.json"))
    ocr = recognizer(asset)
    rows = []
    for item in items:
        prediction, paths = predict_item(item, manifest.parent, ocr)
        dependencies.extend(paths)
        rows.append(prediction)
    with TemporaryDirectory(dir=output.parent, prefix=".source-ocr-forecast-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        quota = len(rows) // QUOTA_DENOMINATOR
        rankings = rank_tables(rows)
        result = {"phase": phase, "protocol_freeze_sha256": protocol_freeze,
                  "source_freeze_sha256": source_freeze, "source_manifest_sha256": sha(manifest),
                  "model_outcomes_read": False, "references_used": False, "training": False,
                  "provider": ocr[0].get_providers(), "ocr_requests": 5 * len(rows), "gpu_requests": 0,
                  "versions": {"numpy": np.__version__, "pillow": pillow_version, "onnxruntime": "1.22.0"},
                  "parents": len(rows), "quota": quota,
                  "flagged": sum(row["source_disagreement_flag"] for row in rows),
                  "selections": {key: [rows[i]["id"] for i in order[:quota]] for key, order in rankings.items()},
                  "rows": rows}
        save(bundle / "predictions.json", result)
        digest = bound(bundle, output, dependencies)
    print({key: result[key] for key in ("phase", "parents", "quota", "flagged", "ocr_requests")}, digest, flush=True)


def outcome(quality, forecasted):
    if quality["parent"] != forecasted["parent"] or quality["visual_k"][LOW] != quality["visual_k"][SOURCE]:
        raise ValueError(f"Outcome arms violate identity or budget at {forecasted['id']}")
    low, source = [quality["normalized_exact"][arm] for arm in (LOW, SOURCE)]
    anls = quality["anls"][SOURCE] - quality["anls"][LOW]
    return {"low_wrong": not low, "exact_rescue": not low and source, "exact_harm": low and not source,
            "delta_anls": anls, "opposite_outcomes": low != source}


def metrics(rows, chosen, n):
    return {"parents": len(chosen), "gain_anls_pp_over_full_cohort": 100 * sum(rows[i]["delta_anls"] for i in chosen) / n,
            "mean_anls_delta_pp": 100 * sum(rows[i]["delta_anls"] for i in chosen) / len(chosen) if len(chosen) else None,
            **{key: sum(rows[i][key] for i in chosen) for key in ("low_wrong", "exact_rescue", "exact_harm")}}


def score_panel(rows):
    n = len(rows)
    q = n // QUOTA_DENOMINATOR
    if not q:
        return {"parents": n, "inference": "too_few_parents"}
    rankings = rank_tables(rows)
    delta = np.array([x["delta_anls"] for x in rows])
    allocations = {k: metrics(rows, order[:q], n) for k, order in rankings.items()}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP_DRAWS)
    replications = {}
    for name, order in rankings.items():
        sorted_weights = weights[:, order]
        cumulative = np.cumsum(sorted_weights, axis=1)
        chosen = np.minimum(sorted_weights, np.maximum(0, q - cumulative + sorted_weights))
        replications[name] = chosen @ delta[order] * 100 / n
    candidate = allocations[POLICIES[0]]["gain_anls_pp_over_full_cohort"]
    differences = {key: {"anls_pp": candidate - allocations[key]["gain_anls_pp_over_full_cohort"],
                         "parent_bootstrap_95": np.percentile(replications[POLICIES[0]] - replications[key],
                                                               [2.5, 97.5]).tolist()} for key in POLICIES[1:]}
    flag = np.array([x["source_disagreement_flag"] for x in rows])
    flags = {"flagged": metrics(rows, np.flatnonzero(flag), n),
             "unflagged": metrics(rows, np.flatnonzero(~flag), n)}
    full = metrics(rows, range(n), n)
    sufficient = full["low_wrong"] >= 12 and full["exact_rescue"] >= 6 and min(flag.sum(), (~flag).sum()) >= 8
    promoted = bool(sufficient and flags["flagged"]["mean_anls_delta_pp"] > flags["unflagged"]["mean_anls_delta_pp"]
                    and all(value["parent_bootstrap_95"][0] > 0 for value in differences.values()))
    return {"parents": n, "quota": q, "flag_groups": flags, "policies": allocations, "all_source": full,
            "random_quota_expected_anls_pp": full["gain_anls_pp_over_full_cohort"] * q / n,
            "paired_policy_differences": differences, "adequate_case_and_flag_counts": bool(sufficient),
            "predictive_transfer_gate": promoted}


def score(predictions, run, output):
    pred_freeze = verify_freeze(predictions.parent)
    forecasts = read(predictions)
    report = run / "analysis" / "report.json"
    analysis = read(report)
    audit = analysis["audit"]
    run_freeze = verify_freeze(run)
    ledger = run / "requests.jsonl"
    state = read(run / "status.json")
    if (state["stage"] != "complete" or audit["run_freeze_sha256"] != run_freeze
            or audit["ledger_sha256"] != sha(ledger) or audit["manifest_sha256"] != forecasts["source_manifest_sha256"]):
        raise ValueError("QA ledger or acknowledged raster manifest differs from the forecast inputs")
    roster = {row["id"]: row for row in analysis["rows"]}
    supplied = forecasts["rows"]
    if len(roster) != len(analysis["rows"]) or set(roster) != {row["id"] for row in supplied}:
        raise ValueError("QA outcomes and frozen predictions cover different rosters")
    rows = [dict(row, **outcome(roster[row["id"]], row)) for row in supplied]
    data = score_panel(rows)
    if any(row["historical_fingerprint_scan_known"] is True for row in rows):
        data["no_recorded_fingerprint_scan"] = score_panel([row for row in rows
                                                           if row["historical_fingerprint_scan_known"] is False])
    with TemporaryDirectory(dir=output.parent, prefix=".source-ocr-score-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        save(bundle / "report.json", {"phase": forecasts["phase"], "prediction_freeze_sha256": pred_freeze,
                                      "qa_report_sha256": sha(report), "qa_run_freeze_sha256": run_freeze,
                                      **data, "rows": rows})
        copy2(__file__, bundle / Path(__file__).name)
        files = [report, ledger, run / "status.json", run / "freeze.json", predictions, predictions.parent / "freeze.json"]
        digest = bound(bundle, output, files)
    print(data, digest, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser("protocol")
    freeze_parser.add_argument("output", type=Path)
    prediction_parser = commands.add_parser("forecast")
    prediction_parser.add_argument("manifest", type=Path)
    prediction_parser.add_argument("protocol_dir", type=Path)
    prediction_parser.add_argument("output", type=Path)
    prediction_parser.add_argument("--phase", choices=("retrospective_development", "prospective_external"), required=True)
    score_parser = commands.add_parser("score")
    score_parser.add_argument("predictions", type=Path)
    score_parser.add_argument("run", type=Path)
    score_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Preserving existing evidence: {output}")
    if args.command == "protocol":
        print(write_protocol(output), flush=True)
    elif args.command == "forecast":
        forecast(args.manifest.resolve(strict=True), args.protocol_dir.resolve(strict=True), output, args.phase)
    else:
        score(args.predictions.resolve(strict=True), args.run.resolve(strict=True), output)


if __name__ == "__main__":
    main()
