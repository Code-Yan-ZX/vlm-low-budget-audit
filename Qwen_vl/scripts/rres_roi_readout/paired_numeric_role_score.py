"""Summarize genuine same-intervention dual roles without counting orders as pages."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2

import numpy as np
from scipy.stats import binomtest

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import pin


STUDY = "qwen3_single_digit_matched_sham_fixed_whole_page"
CONTROLS = ("anchor_low", "digit_sham")
ARM = "digit_real"


def report(run):
    run_sha = verify_freeze(run)
    status, scored = read(run / "status.json"), read(run / "analysis/report.json")
    if (status["stage"] != "complete" or scored["study_kind"] != STUDY
            or status["freeze_sha256"] != run_sha or scored["audit"]["ledger_sha256"] != sha(run / "requests.jsonl")
            or status["counts"] != scored["audit"]["counts"]):
        raise ValueError(f"The stored answers are not a complete, audited fixed-context intervention at {run}")
    groups = defaultdict(dict)
    for row in scored["rows"]:
        key = row["parent"], row["selected_original_id"], row["image_order"]
        if row["role"] in groups[key]:
            raise ValueError("Duplicate question role for one physical treatment")
        groups[key][row["role"]] = row
    units = defaultdict(list)
    repeated = defaultdict(set)
    pair_rows = []
    for (parent, selected, order), pair in sorted(groups.items()):
        own, rival = pair["own"], pair["rival"]
        complete = not any(own["truncated"].values()) and not any(rival["truncated"].values())
        a, b = own["classes"], rival["classes"]
        joint = complete and a[ARM] == "correct" and b[ARM] == "other_field" and all(
            a[arm] != "correct" and b[arm] != "other_field" for arm in CONTROLS)
        harm = complete and b["anchor_low"] == "correct" and b[ARM] == "other_field"
        if joint:
            repeated[parent, selected].add(order)
        unit = {"parent": parent, "selected_original_id": selected, "order": order, "complete": complete,
                "joint_same_input_against_both_controls": joint, "rival_previously_correct_to_other_field": harm,
                "own_classes": a, "rival_classes": b}
        pair_rows.append(unit)
        units[parent].append(unit)
    if any(len(rows) != 4 for rows in units.values()):
        raise ValueError("Every independent page must contribute two numerals and two orders")
    hits = {key for key, orders in repeated.items() if orders == {"as_registered", "reversed"}}
    hit_parents = {parent for parent, _ in hits}
    n = len(units)
    ci = binomtest(len(hit_parents), n).proportion_ci(.95, method="exact")
    qualified = [rows for rows in units.values() if all(row["complete"] for row in rows)]
    bootstrap = {}
    if qualified:
        rng = np.random.default_rng(20261203)
        draws = rng.integers(len(qualified), size=(20000, len(qualified)))
        for contrast, key, desired in (("own_correct", "own_classes", "correct"),
                                       ("rival_follows_selected", "rival_classes", "other_field")):
            bootstrap[contrast] = {}
            for control in CONTROLS:
                values = np.array([sum(int(row[key][ARM] == desired) - int(row[key][control] == desired)
                                       for row in rows) / len(rows) for rows in qualified])
                low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
                bootstrap[contrast][control] = {"paired_parent_mean_delta": float(values.mean()),
                                                "parent_resampled_interval95": [float(low), float(high)]}
    return {"run": str(run), "run_freeze_sha256": run_sha, "parents": n,
            "complete_parents": len(qualified), "pair_cases": len(pair_rows),
            "strict_joint_numerals": sorted(hits), "strict_joint_parent_count": len(hit_parents),
            "strict_joint_parent_exact_interval95": [ci.low, ci.high],
            "rival_previously_correct_to_other_field": sum(row["rival_previously_correct_to_other_field"] for row in pair_rows),
            "complete_pair_class_subsets": {key: {arm: Counter(row[key][arm] for row in pair_rows if row["complete"])
                                                  for arm in (*CONTROLS, ARM)}
                                            for key in ("own_classes", "rival_classes")},
            "parent_paired_effects": bootstrap, "per_treatment": pair_rows}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--run", required=True, action="append", type=Path)
    args = cli.parse_args()
    out = args.out.resolve()
    runs = [path.resolve(strict=True) for path in args.run]
    rows = [report(run) for run in runs]
    out.mkdir(exist_ok=False)
    result = out / "report.json"
    save(result, {"training": False, "model_requests_for_scoring": 0,
                  "strict_joint_rule": "The same numeral improves its own question versus each control and draws the"
                                       " rival question to that numeral versus each control in both orders.",
                  "interval_scope": "Independent pages; each source is reported separately.", "runs": rows})
    code = Path(copy2(__file__, out))
    files = [result, code, *(run / f for run in runs for f in ("freeze.json", "status.json", "analysis/report.json", "requests.jsonl"))]
    save(out / "freeze.json", {"files": [pin(path) for path in files]})
    print([(Path(row["run"]).name, row["strict_joint_parent_count"], row["parents"]) for row in rows],
          verify_freeze(out), flush=True)


if __name__ == "__main__":
    main()
