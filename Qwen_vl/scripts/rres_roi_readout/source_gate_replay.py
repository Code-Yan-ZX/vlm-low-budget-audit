"""Estimate source-confirmation cohort yield from completed, exposed runs."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind


OPTIONAL_GUARDS = ("native", "question_uniform118", "uniform118")
SMALL = {"h00_06", "h06_09", "h09_12"}
RUNS = (
    ("operational_confirm_20261202", "literal", "context_lowcrop", "context_sourcecrop"),
    ("stvqa_receiver_confirm_20261202", "normalized_exact", "low_112", "src_112"),
    ("stroke_actual_transfer_final_replay_20261202", "normalized_exact", "context_lowcrop", "context_sourcecrop"),
    ("stroke_ring_fresh_pilot_20261202", "normalized_exact", "context_lowcrop", "context_sourcecrop"),
)


def counts(rows, metric, low, source):
    result = Counter(dict.fromkeys(("parents", "lowcrop_wrong", "source_exact_repair", "source_exact_harm"), 0))
    for row in rows:
        scores = row[metric]
        if type(scores[low]) is not bool or type(scores[source]) is not bool:
            raise ValueError(f"Expected boolean exactness at {row['id']}")
        result["parents"] += 1
        result["lowcrop_wrong"] += not scores[low]
        result["source_exact_repair"] += not scores[low] and scores[source]
        result["source_exact_harm"] += scores[low] and not scores[source]
        guards = [arm for arm in OPTIONAL_GUARDS if arm in scores]
        if guards:
            if len(guards) != 2 or guards[0] != "native":
                raise ValueError(f"Expected two whole-image conditions at {row['id']}")
            wrong_on_all = not (scores[low] or any(scores[arm] for arm in guards))
            result["lowcrop_and_both_whole_image_wrong"] += wrong_on_all
            result["source_exact_repair_on_all_wrong"] += wrong_on_all and scores[source]
    return dict(result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs, out = args.runs.resolve(strict=True), args.out.resolve()
    evidence, seen = [], set()
    pins = {Path(__file__).resolve()}
    for name, metric, low, source in RUNS:
        run = runs / name
        run_pin = verify_freeze(run)
        report, status = run / "analysis/report.json", run / "status.json"
        data = read(report)
        if data["training"] or read(status)["stage"] != "complete":
            raise ValueError(f"Expected completed frozen inference at {run}")
        rows = data["rows"] if "rows" in data else data["quality"]["rows"]
        parents = {row["parent"] for row in rows}
        if parents & seen or len(parents) != len(rows):
            raise ValueError(f"Parents are not independent across the archived runs at {run}")
        seen.update(parents)
        small = [row for row in rows if row["height_band"] in SMALL]
        evidence.append({"run": name, "freeze_sha256": run_pin, "source_report_sha256": sha(report),
                         "exact_metric": metric, "low_arm": low, "source_arm": source,
                         "all": counts(rows, metric, low, source), "native_word_height_under_12": counts(small, metric, low, source)})
        pins.update({report, status, run / "freeze.json"})
    out.mkdir(parents=True, exist_ok=False)
    save(out / "report.json", {"scope": "retrospective_yield_forecast_for_prospective_lowcrop_failures",
                               "no_new_model_requests": True, "all_parent_ids_disjoint": True,
                               "interpretation": "Keep panels separate across datasets and enrollment protocols.", "panels": evidence})
    pins.add(out / "report.json")
    save(out / "freeze.json", {"files": [bind(path) for path in sorted(pins)]})
    print(verify_freeze(out))


if __name__ == "__main__":
    main()
