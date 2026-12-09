"""Score the frozen small-text OCR forecast against the complete receiver ledger."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
WITNESS = ROOT / "cpu_stvqa_receiver_ocr_witness_20261202"
RUN = ROOT / "stvqa_receiver_confirm_20261202"
WITNESS_SHA = "8f25afc23e175a024826dd747aded0f99fad1f2cc33f1a70e04e091d14383824"
PRIMARY_BANDS = ("h00_06", "h06_09", "h09_12")
RESAMPLES = 20_000
SEED = 20261202


def register(witness, run):
    if verify_freeze(witness) != WITNESS_SHA:
        raise ValueError("Expected the earlier frozen answer-blind OCR witness")
    state = read(run / "status.json")
    if state["counts"]["qa"] != 0:
        raise ValueError("The auxiliary analysis rule must precede the first formal QA")
    plan = witness / "analysis_plan.json"
    if plan.exists():
        raise FileExistsError(f"Preserving {plan}")
    save(plan, {"witness_freeze_sha256": WITNESS_SHA, "run_freeze_sha256": verify_freeze(run),
                "implementation_sha256": sha(Path(__file__)), "run_counts_at_registration": state["counts"],
                "metric": "published ANLS with inclusive 0.5 endpoint",
                "analysis": "equal-height-band-weighted flag minus nonflag difference in src_112 minus low_112",
                "primary_bands": PRIMARY_BANDS, "sensitivity_bands": PRIMARY_BANDS[:2],
                "smallest_cell_excluded_in_sensitivity": "only one flagged parent in h09_12",
                "bootstrap": "paired parent differences resampled independently within band and OCR flag",
                "resamples": RESAMPLES, "seed": SEED, "scope": "prospective auxiliary, conditional on human word box"})
    print(f"Registered outcome-blind OCR auxiliary {sha(plan)}", flush=True)


def estimate(by_cell, bands):
    rng = np.random.default_rng(SEED)
    effects, samples = {}, {}
    for flag in (True, False):
        values = [np.asarray(by_cell[band, flag]) for band in bands]
        effects[flag] = 100 * float(np.mean([cell.mean() for cell in values]))
        draws = [rng.choice(cell, (RESAMPLES, len(cell)), replace=True).mean(axis=1) for cell in values]
        samples[flag] = 100 * np.mean(draws, axis=0)
    return {"delta_pp": effects[True] - effects[False], "flagged_effect_pp": effects[True],
            "unflagged_effect_pp": effects[False],
            "ci95_pp": np.quantile(samples[True] - samples[False], [.025, .975]).tolist(),
            "bands": bands, "n_flagged": sum(len(by_cell[band, True]) for band in bands),
            "n_unflagged": sum(len(by_cell[band, False]) for band in bands)}


def analyze(witness, run):
    plan_path = witness / "analysis_plan.json"
    plan = read(plan_path)
    if (plan["implementation_sha256"] != sha(Path(__file__)) or plan["witness_freeze_sha256"] != verify_freeze(witness)
            or plan["run_freeze_sha256"] != verify_freeze(run) or plan["run_counts_at_registration"]["qa"] != 0):
        raise ValueError("Frozen run or prospectively registered OCR analysis changed")
    report_path = run / "analysis/report.json"
    output = run / "analysis/ocr_witness_validation.json"
    if output.exists():
        raise FileExistsError(f"Preserving {output}")
    result, forecasts = read(report_path), read(witness / "predictions.json")
    if result["audit"]["manifest_sha256"] != forecasts["manifest_sha256"]:
        raise ValueError("OCR forecast and Qwen scores must bind the same blind parent roster")
    rows = {row["id"]: row for row in result["quality"]["rows"]}
    predictions = {row["id"]: row for row in forecasts["rows"]}
    if len(rows) != 64 or rows.keys() != predictions.keys():
        raise ValueError("The two ledgers must cover exactly the same 64 image parents")
    by_cell = {(band, flag): [] for band in PRIMARY_BANDS for flag in (True, False)}
    for uid, row in rows.items():
        pred = predictions[uid]
        band, flag = pred["height_band"], pred["ocr_disagreement_group"]
        if band != row["height_band"] or pred["parent"] != row["parent"] or type(flag) is not bool:
            raise ValueError(f"Forecast and QA parent mismatch at {uid}")
        if band in PRIMARY_BANDS:
            by_cell[band, flag].append(row["anls"]["src_112"] - row["anls"]["low_112"])
    data = {"model_report_sha256": sha(report_path), "analysis_plan_sha256": sha(plan_path),
            "forecast_sha256": sha(witness / "predictions.json"), "sensitivity_excludes_singleton_band": True,
            "primary": estimate(by_cell, PRIMARY_BANDS), "sensitivity": estimate(by_cell, PRIMARY_BANDS[:2]),
            "cells": {f"{band}/{flag}": {"n": len(values), "effect_pp": 100 * float(np.mean(values))}
                      for (band, flag), values in by_cell.items()},
            "scope": "Secondary paired cohort analysis; no labels in OCR forecast; known box; three small height bands."}
    save(output, data)
    print(data["primary"], data["sensitivity"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "analyze"))
    parser.add_argument("--witness", type=Path, default=WITNESS)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    (register if args.mode == "register" else analyze)(args.witness.resolve(), args.run_dir.resolve())
