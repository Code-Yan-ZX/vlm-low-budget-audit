"""Pair the frozen Qwen3 and GLM native connected-field results by question and order."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUTPUT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
QWEN = OUTPUT / "tatdqa_native_connected_fields_qwen3_20261203"
GLM = OUTPUT / "tatdqa_native_connected_fields_glm_20261203"
DEST = OUTPUT / "cpu_tatdqa_connected_cross_arch_score_20261203"
KEY = ("parent", "original_id", "image_order")
ARMS = ("low", "real", "sham")
STATES = {"correct", "other_field", "other", "incomplete"}


def source(run, engine):
    verify_freeze(run)
    manifest = read(run / "manifest.json")
    report = read(run / "analysis/report.json")
    if engine == "qwen3":
        terminal = read(run / "status.json")
        ledger = run / "requests.jsonl"
        if (terminal["stage"] != "complete" or report["audit"]["counts"] != terminal["counts"]
                or report["audit"]["ledger_sha256"] != sha(ledger)):
            raise ValueError("The Qwen3 connected-field report does not bind a terminal ledger")
        runtime = [run / "status.json", ledger]
    else:
        runtime = []
        for leaf, evidence in report["shards"].items():
            roster = run / leaf
            terminal = read(roster / "status.json")
            ledger = roster / "requests.jsonl"
            if (terminal["stage"] != "complete" or evidence["counts"] != terminal["counts"]
                    or evidence["ledger_sha256"] != sha(ledger)):
                raise ValueError(f"The GLM report does not bind terminal ledger {leaf}")
            runtime.extend([roster / "status.json", ledger, roster / "freeze.json"])
    manifest_rows = {tuple(row[key] for key in KEY): row for row in manifest["items"]}
    receipts = {}
    for row in report["rows"]:
        key = tuple(row[part] for part in KEY)
        if (key in receipts or set(row["classes"]) != set(ARMS)
                or not set(row["classes"].values()) <= STATES or row["id"] != manifest_rows[key]["id"]):
            raise ValueError(f"Duplicate or inconsistent result at {key}")
        item = manifest_rows[key]
        receipts[key] = {"classes": row["classes"], "question": item["question"],
                         "gold": item["printed_number"], "rival": item["other_printed"],
                         "stratum": ("strict" if item["strict_two_numbers_only"] else "extra_number")
                         if engine == "qwen3" else item["optical_stratum"]}
    if len(manifest_rows) != 20 or receipts.keys() != manifest_rows.keys():
        raise ValueError(f"Incomplete original question roster: {run}")
    return receipts, [run / "freeze.json", run / "manifest.json", run / "analysis/report.json", *runtime]


def classify(case):
    low, real, sham = (case["classes"][arm] for arm in ARMS)
    observed = "incomplete" not in (low, real, sham)
    return {"all_arms_observed": observed,
            "low_other_field": low == "other_field",
            "both_controls_other_field": low == sham == "other_field",
            "other_field_rescue_vs_low": low == "other_field" and real == "correct",
            "other_field_rescue_vs_both_controls": observed and low == "other_field" and real == "correct"
            and sham != "correct",
            "other_field_rescue_both_controls_exact_rival": low == sham == "other_field" and real == "correct"}


def summarize(receipts):
    questions = defaultdict(list)
    cases = []
    for (parent, uid, order), case in sorted(receipts.items()):
        outcomes = classify(case)
        questions[parent, uid].append((order, outcomes))
        cases.append({"parent": parent, "original_id": uid, "order": order, **case, **outcomes})
    if any(len(orders) != 2 or len({order for order, _ in orders}) != 2 for orders in questions.values()):
        raise ValueError("A question is missing one of its declared window orders")
    endpoints = ("other_field_rescue_vs_low", "other_field_rescue_vs_both_controls",
                 "other_field_rescue_both_controls_exact_rival")
    paired = {name: [{"parent": p, "original_id": q} for (p, q), orders in sorted(questions.items())
                     if all(scores[name] for _, scores in orders)] for name in endpoints}
    return {"parents": len({key[0] for key in receipts}), "question_orders": len(cases),
            "counts_by_arm": {arm: Counter(case["classes"][arm] for case in cases) for arm in ARMS},
            "counts_of_opportunities_and_repairs": {name: sum(case[name] for case in cases)
                                                     for name in classify(cases[0])},
            "both_orders": paired,
            "both_orders_parent_counts": {name: len({row["parent"] for row in paired[name]}) for name in endpoints},
            "cases": cases}


def run(out):
    qwen, q_files = source(QWEN, "qwen3")
    glm, g_files = source(GLM, "glm")
    if qwen.keys() != glm.keys() or any(tuple(qwen[key][x] for x in ("question", "gold", "rival"))
                                        != tuple(glm[key][x] for x in ("question", "gold", "rival")) for key in qwen):
        raise ValueError("Model comparison must preserve the exact original field pair and question")
    common = {key for key in qwen if qwen[key]["stratum"] == glm[key]["stratum"] == "strict"}
    if len(common) != 12 or len({key[0] for key in common}) != 3:
        raise ValueError("Expected the three preregistered common strict parents")
    model_results = {}
    for engine, records in (("qwen3", qwen), ("glm", glm)):
        variants = sorted({row["stratum"] for row in records.values()})
        model_results[engine] = {
            "common_strict": summarize({key: records[key] for key in common}),
            "all_strata": {name: summarize({key: row for key, row in records.items() if row["stratum"] == name})
                           for name in variants}}
    out.mkdir(exist_ok=False)
    receipt = out / "report.json"
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    save(receipt, {"comparison": "Same exact original questions and numeric fields under both orders. Qwen3 and GLM have their "
                  "own frozen patch grids, so numeric pixels are fixed within each model across label arms, not assumed identical "
                  "between models. Strict parents were selected by optical qualifications before GLM responses.",
                   "n_common_strict_parents": 3, "results": model_results})
    files = {receipt, snapshot, *q_files, *g_files}
    save(out / "freeze.json", {"files": [pin(file) for file in sorted(files)]})
    print({engine: row["common_strict"]["counts_by_arm"] for engine, row in model_results.items()}, verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    run(args.out.resolve())
