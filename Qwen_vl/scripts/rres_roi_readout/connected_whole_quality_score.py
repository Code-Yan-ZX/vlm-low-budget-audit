"""Score exact answers on identical original questions across requested whole-page budgets."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import connected_whole_quality_run as study
from scripts.rres_roi_readout.stroke_filter_prepare import pin


RUNS = (study.ROOT / "whole_v2", study.ROOT / "connected")
OUT = study.ROOT / "paired_score"
CONNECTED, PRIMARY = "connected98", "whole_letterbox96"
POLICIES = (*study.POLICIES, CONNECTED)


def register():
    if any((root / "requests.jsonl").exists() for root in RUNS):
        raise ValueError("Register comparisons before opening any new whole-page result")
    OUT.mkdir(exist_ok=False)
    recipe = OUT / "protocol.json"
    script = Path(copy2(__file__, OUT))
    save(recipe, {"scope": "All eight already experienced source-document parents, two original questions each",
                  "primary": [CONNECTED, PRIMARY], "other_controls": list(study.POLICIES[:-1]),
                  "methods": "An exact two-number classification under the original questions and identical literal prompt."
                             " Connected is a known-box comparison without localization. The primary whole-page canvas uses 96 actual"
                             " tokens and preserves photo aspect. Both stock area controls retain actual grid counts.",
                  "stats": "Use the same two original questions per parent. Report strict and sensitivity groups separately; describe"
                           " net repairs, harms, all-cell class counts, visual-token distribution, and 20000 parent resampling draws.",
                  "analysis_script_sha256": sha(script)})
    files = [recipe, script, *(run / "freeze.json" for run in RUNS)]
    save(OUT / "freeze.json", {"files": [pin(path) for path in files]})
    print(verify_freeze(OUT), flush=True)


def summaries(rows):
    parents = sorted({row[CONNECTED]["parent"] for row in rows})
    rng = np.random.default_rng(732904)
    draws = rng.integers(len(parents), size=(20000, len(parents)))
    statistics = {}
    for policy in study.POLICIES:
        difference = defaultdict(list)
        transition = Counter()
        for row in rows:
            pair = row[policy]["class"], row[CONNECTED]["class"]
            transition["->".join(pair)] += 1
            difference[row[CONNECTED]["parent"]].append(int(pair[1] == "correct") - int(pair[0] == "correct"))
        per_parent = {parent: sum(delta) / len(delta) for parent, delta in difference.items()}
        values = np.array([per_parent[parent] for parent in parents])
        low, high = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
        statistics[policy] = {"by_parent": per_parent, "connected_minus_whole": float(values.mean()),
                              "parent_resampled_ci95_descriptive": [float(low), float(high)], "transitions": transition}
    return {"parents": len(parents), "questions": len(rows),
            "classes": {policy: Counter(row[policy]["class"] for row in rows) for policy in POLICIES},
            "actual_visual_tokens": {policy: Counter(row[policy]["actual_visual_k"] for row in rows) for policy in POLICIES},
            "paired_connected_versus": statistics}


def score():
    definition = verify_freeze(OUT)
    target = OUT / "report.json"
    if sha(__file__) != read(OUT / "protocol.json")["analysis_script_sha256"] or target.exists():
        raise ValueError("Preserve the original frozen score")
    original = defaultdict(dict)
    audits = {}
    for root in RUNS:
        a = read(root / "analysis/report.json")
        state = read(root / "status.json")
        q = read(root / "manifest.json")["items"]
        if (state["stage"] != "complete" or a["audit"]["run_freeze_sha256"] != verify_freeze(root)
                or a["audit"]["ledger_sha256"] != sha(root / "requests.jsonl") or state["counts"] != a["audit"]["counts"]
                or [row["id"] for row in a["rows"]] != [item["id"] for item in q]):
            raise ValueError(f"The completed native QA ledger changed at {root}")
        audits[root.name] = a["audit"]
        for row, item in zip(a["rows"], q, strict=True):
            key = row["parent"], row["original_id"]
            if row["policy"] in original[key]:
                raise ValueError(f"Repeated policy at {key}")
            original[key][row["policy"]] = {**row, "question": item["question"], "prompt": item["prompt"]}
    rows = list(original.values())
    if len(rows) != 16 or any(set(row) != set(POLICIES) or len({x["prompt"] for x in row.values()}) != 1 for row in rows):
        raise ValueError("The exact same original questions must appear under all five comparison policies")
    groups = {"all_eight": rows, "strict_six": [row for row in rows if row[CONNECTED]["strict_two_numbers_only"]],
              "sensitivity_two": [row for row in rows if not row[CONNECTED]["strict_two_numbers_only"]]}
    result = {"scope": read(OUT / "protocol.json")["scope"], "score_definition_sha256": definition, "audits": audits,
              "by_group": {group: summaries(group_rows) for group, group_rows in groups.items()}, "rows": rows,
              "timing_included": False}
    save(target, result)
    lives = [root / name for root in RUNS for name in ("analysis/report.json", "requests.jsonl", "status.json")]
    save(OUT / "result_freeze.json", {"files": [pin(path) for path in (target, OUT / "freeze.json", *lives)]})
    print({group: value["classes"] for group, value in result["by_group"].items()}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--score", action="store_true")
    args = parser.parse_args()
    (register if args.register else score)()
