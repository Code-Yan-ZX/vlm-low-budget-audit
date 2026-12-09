"""Check whether the prospective OCR flag groups differ inside frozen geometry bands."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import fisher_exact

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_ocr_forecast as forecast


def summarize(rows):
    flagged, unflagged = [[row for row in rows if row["source_disagreement_flag"] is flag] for flag in (True, False)]
    n = len(rows)
    groups = {name: forecast.metrics(group, range(len(group)), n)
              for name, group in (("flagged", flagged), ("unflagged", unflagged))}
    if not flagged or not unflagged:
        return {"parents": n, "groups": groups}
    a, b = [np.array([100 * row["delta_anls"] for row in group]) for group in (flagged, unflagged)]
    rng = np.random.default_rng(forecast.BOOTSTRAP_SEED)
    draws = forecast.BOOTSTRAP_DRAWS
    contrasts = (rng.choice(a, size=(draws, len(a))).mean(axis=1)
                 - rng.choice(b, size=(draws, len(b))).mean(axis=1))
    p_values = {}
    for total in ("parents", "low_wrong"):
        table = [[g["exact_rescue"], g[total] - g["exact_rescue"]] for g in groups.values()]
        p_values[total] = float(fisher_exact(table).pvalue) if all(sum(row) for row in table) else None
    return {"parents": n, "groups": groups, "flagged_minus_unflagged_mean_anls_pp": float(a.mean() - b.mean()),
            "within_group_parent_bootstrap_95_pp": np.percentile(contrasts, [2.5, 97.5]).tolist(),
            "exact_rescue_two_sided_fisher_p": p_values}


def run(score, qa_path, output):
    score_freeze = verify_freeze(score.parent)
    data = read(score)
    if data["qa_report_sha256"] != sha(qa_path):
        raise ValueError("OCR and geometry audit use different QA reports")
    qa_rows = read(qa_path)["rows"]
    bands = {row["id"]: row["height_band"] for row in qa_rows}
    rows = data["rows"]
    if len(bands) != len(qa_rows) or set(bands) != {row["id"] for row in rows}:
        raise ValueError("QA geometry and OCR flags differ in enrolled parents")
    strata = {"all": rows, "no_recorded_fingerprint_scan":
              [row for row in rows if row["historical_fingerprint_scan_known"] is False]}
    strata.update({band: [row for row in rows if bands[row["id"]] == band] for band in sorted(set(bands.values()))})
    report = {
        "scope": "Post-outcome explanatory analysis of the already frozen flag and geometry strata. "
                 "Subgroup uncertainty is descriptive; small within-band cells limit attribution.",
        "original_score_freeze_sha256": score_freeze,
        "geometry_band_counts": dict(Counter(bands.values())),
        "results": {label: summarize(subset) for label, subset in strata.items()},
    }
    with TemporaryDirectory(dir=output.parent, prefix=".ocr-flag-geometry-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        save(bundle / "report.json", report)
        copy2(__file__, bundle / Path(__file__).name)
        return forecast.bound(bundle, output, [score, score.parent / "freeze.json", qa_path,
                                               Path(forecast.__file__).resolve()])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("quality", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Preserving existing evidence: {args.output}")
    print(run(args.score.resolve(strict=True), args.quality.resolve(strict=True), args.output.resolve()), flush=True)
