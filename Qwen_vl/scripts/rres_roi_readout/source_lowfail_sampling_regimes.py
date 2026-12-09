"""Reconcile fixed projected-glyph regimes against archived paired QA."""

from argparse import ArgumentParser
from collections import Counter
from math import isclose
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_ocr_forecast as forecast
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.stvqa_transfer_report import anls


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
CONFIG = {
    "InfographicVQA": ("cpu_source_lowfail_infovqa_budget96_positions_20261202_v2", "source_lowfail_infovqa_budget96_20261202", ""),
    "ST-VQA": ("cpu_source_lowfail_budget96_positions_20261202", "source_lowfail_budget96_20261202", "budget96_"),
}
LOW, SOURCE = forecast.LOW, forecast.SOURCE
INSIDE, OUTSIDE = "source_inside_merge_closure", "source_outside_merge_closure"
ARMS = (LOW, SOURCE, INSIDE, OUTSIDE)
EDGE, UPPER, SCALE = 4, 10, 2
GROUPS = ("below_4_px", "strict_geometry", "above_10_px", "insufficient_source_scale")


def projected_geometry(item, prefix):
    stored_h = item[prefix + "glyph_height_context"]
    stored_s = item[prefix + "raw_to_context_scale_xy"][1]
    raw_height, fit_height = item["source_wh"][1], item["context_fit_wh"][1]
    raw_text_height = item["ocr_bbox_xywh"][3]
    height, scale = raw_text_height * fit_height / raw_height, raw_height / fit_height
    if not isclose(stored_h, height, rel_tol=1e-12) or not isclose(stored_s, scale, rel_tol=1e-12):
        raise ValueError(f"CPU rendered context differs from the pinned projection at {item['id']}")
    reasons = {"below_4_px": height < EDGE, "above_10_px": height > UPPER, "insufficient_source_scale": scale < SCALE}
    strict = not any(reasons.values())
    if "strict_geometry_flag" in item and item["strict_geometry_flag"] is not strict:
        raise ValueError(f"Recomputed glyph and scale bands differ from original window at {item['id']}")
    group = next((key for key, value in reasons.items() if value), "strict_geometry")
    return {"context_height_px": height, "raw_box_height_px": raw_text_height, "source_to_context_scale_y": scale,
            "regime": group, "reason_flags": reasons}


def metric_row(item, answered, prefix):
    variants, flags = {}, {}
    aliases = answered["reference_aliases"]
    exact_refs = set(map(normalized_vote, aliases))
    for arm, guess in answered["predictions"].items():
        n = normalized_vote(guess)
        optional_period = n.endswith(".") and not n.endswith("..") and n[:-1] in exact_refs
        raw_score = anls(guess, aliases)
        if raw_score != answered["anls"][arm] or (n in exact_refs) != answered["normalized_exact"][arm]:
            raise ValueError(f"Official paired outcome does not replay at {item['id']}/{arm}")
        variants[arm] = {"anls": 1.0 if optional_period else raw_score,
                         "exact": optional_period or answered["normalized_exact"][arm]}
        flags[arm] = optional_period and not answered["normalized_exact"][arm]
    if len({answered["visual_k"][arm] for arm in ARMS}) != 1:
        raise ValueError(f"Local arms differ in actual total visual tokens at {item['id']}")
    return {**projected_geometry(item, prefix), "id": item["id"], "parent": item["parent"],
            "question": answered["question"], "references": aliases, "answers": answered["predictions"],
            "anls": answered["anls"], "exact": answered["normalized_exact"], "visual_k": answered["visual_k"],
            "period_sensitivity": variants, "optional_terminal_period_only": flags,
            "historical_fingerprint_scan_known": item.get("historical_fingerprint_scan_known")}


def load_panel(name):
    prep_name, run_name, prefix = CONFIG[name]
    prep, run = ROOT / prep_name, ROOT / run_name
    manifest, ledger, report, state = prep / "manifest.json", run / "requests.jsonl", run / "analysis/report.json", run / "status.json"
    prep_pin, run_pin = verify_freeze(prep), verify_freeze(run)
    answers = read(report)
    audit = answers["audit"]
    if (read(state)["stage"] != "complete" or audit["run_freeze_sha256"] != run_pin
            or audit["source_freeze_sha256"] != prep_pin or audit["manifest_sha256"] != sha(manifest)
            or audit["ledger_sha256"] != sha(ledger)):
        raise ValueError(f"Geometry or QA references are incomplete/incomparable for {name}")
    items = [item for item in read(manifest)["items"] if item["stroke_ring_grid"]["physics_qualified"]]
    indexed = {row["id"]: row for row in answers["rows"]}
    if (len(indexed) != len(answers["rows"]) or len(items) != len(indexed)
            or len({item["parent"] for item in items}) != len(items)
            or {item["id"]: item["parent"] for item in items} != {uid: row["parent"] for uid, row in indexed.items()}):
        raise ValueError(f"Geometry and paired QA parents differ for {name}")
    dependencies = [prep / "freeze.json", run / "freeze.json", manifest, report, state, ledger]
    return [metric_row(item, indexed[item["id"]], prefix) for item in items], dependencies


def mean_ci(values, rng):
    return rng.choice(values, size=(forecast.BOOTSTRAP_DRAWS, len(values))).mean(axis=1)


def numeric_range(rows, key):
    observed = np.array([row[key] for row in rows])
    return np.percentile(observed, [0, 50, 100]).tolist()


def summary(rows):
    if not rows:
        return {"parents": 0}
    scores = {arm: np.array([row["anls"][arm] for row in rows]) for arm in ARMS}
    exact = {arm: np.array([row["exact"][arm] for row in rows]) for arm in ARMS}
    sensitivity = {arm: np.array([row["period_sensitivity"][arm]["exact"] for row in rows]) for arm in ARMS}
    rng = np.random.default_rng(forecast.BOOTSTRAP_SEED)
    gains = {arm: scores[arm] - scores[LOW] for arm in ARMS[1:]}
    return {"parents": len(rows),
            "context_height_min_median_max_px": numeric_range(rows, "context_height_px"),
            "raw_box_height_min_median_max_px": numeric_range(rows, "raw_box_height_px"),
            "source_to_context_scale_y_min_median_max": numeric_range(rows, "source_to_context_scale_y"),
            "geometry_reason_counts": dict(Counter(reason for row in rows for reason, value in row["reason_flags"].items() if value)),
            "anls_pct": {key: 100 * float(value.mean()) for key, value in scores.items()},
            "delta_anls_vs_low_pp": {arm: {"mean": 100 * float(gain.mean()),
                                            "parent_bootstrap_95": (100 * np.percentile(mean_ci(gain, rng), [2.5, 97.5])).tolist(),
                                            "improve": int(np.sum(gain > 0)), "degrade": int(np.sum(gain < 0))}
                                     for arm, gain in gains.items()},
            "exact_low_failures": int((~exact[LOW]).sum()),
            "exact_rescues_from_low": {arm: int((~exact[LOW] & exact[arm]).sum()) for arm in ARMS[1:]},
            "exact_low_correct_harms": {arm: int((exact[LOW] & ~exact[arm]).sum()) for arm in ARMS[1:]},
            "period_sensitivity_low_failures": int((~sensitivity[LOW]).sum()),
            "period_sensitivity_rescues_from_low": {arm: int((~sensitivity[LOW] & sensitivity[arm]).sum()) for arm in ARMS[1:]},
            "period_sensitivity_low_correct_harms": {arm: int((sensitivity[LOW] & ~sensitivity[arm]).sum()) for arm in ARMS[1:]},
            "period_sensitivity_delta_anls_vs_low_pp": {arm: 100 * float(np.mean([
                row["period_sensitivity"][arm]["anls"] - row["period_sensitivity"][LOW]["anls"] for row in rows]))
                                                       for arm in ARMS[1:]}}


def full_report(info, stvqa):
    panels = {"InfographicVQA": info, "ST-VQA": stvqa}
    result = {}
    for name, rows in panels.items():
        slices = {key: [row for row in rows if row["regime"] == key] for key in GROUPS}
        low = [row["anls"][SOURCE] - row["anls"][LOW] for row in slices["below_4_px"]]
        high = [row["anls"][SOURCE] - row["anls"][LOW] for row in slices["strict_geometry"]]
        contrast = None
        if min(len(low), len(high)):
            rng = np.random.default_rng(forecast.BOOTSTRAP_SEED)
            boot = mean_ci(low, rng) - mean_ci(high, rng)
            contrast = {"delta_anls_pp": 100 * (float(np.mean(low)) - float(np.mean(high))),
                        "between_band_parent_bootstrap_95_pp": (100 * np.percentile(boot, [2.5, 97.5])).tolist()}
        result[name] = {"all": summary(rows), "regimes": {key: summary(group) for key, group in slices.items()},
                        "below_4_minus_strict_delta": contrast, "rows": rows}
    height_range = numeric_range(stvqa, "context_height_px")
    scale_range = numeric_range(stvqa, "source_to_context_scale_y")
    shared_height = [x for x in info if height_range[0] <= x["context_height_px"] <= height_range[-1]]
    shared_both = [x for x in shared_height if scale_range[0] <= x["source_to_context_scale_y"] <= scale_range[-1]]
    return {"scope": "Outcome-informed descriptive read of previously frozen bands. Parent bootstraps do not make "
                     "height or stratum a randomized treatment. No threshold was selected here.",
            "bands": {"below_4_px": "context box height <4", "strict_geometry": "height 4–10 inclusive and y scale >=2",
                      "above_10_px": "height >10", "insufficient_source_scale": "4–10 inclusive and y scale <2"},
            "units": "Projected official OCR box height on actual shared low-context raster, before local upsampling. "
                     "Raw source to actual context letterbox content scaling along y.",
            "presentation_period_sensitivity": "Secondary exact and ANLS sensitivity only. Ignore one final period "
                                                "only where removing it yields an already accepted normalized alias. "
                                                "Internal punctuation and percentages unchanged.",
            "cohorts": result, "InfographicVQA_on_observed_STVQA_support":
            {"height_only": {"results": summary(shared_height), "ids": [row["id"] for row in shared_height]},
             "height_and_scale": {"results": summary(shared_both), "ids": [row["id"] for row in shared_both]}}}


def run(output):
    (info, info_files), (stvqa, stvqa_files) = map(load_panel, CONFIG)
    if {x["parent"] for x in info} & {x["parent"] for x in stvqa}:
        raise ValueError("Expected independent data sources")
    report = full_report(info, stvqa)
    with TemporaryDirectory(dir=output.parent, prefix=".sampling-regimes-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        save(bundle / "report.json", report)
        copy2(__file__, bundle / Path(__file__).name)
        deps = [*info_files, *stvqa_files, Path(forecast.__file__).resolve(), Path(anls.__code__.co_filename).resolve(),
                Path(normalized_vote.__code__.co_filename).resolve()]
        return forecast.bound(bundle, output, deps)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Preserving existing evidence: {args.output}")
    print(run(args.output.resolve()), flush=True)
