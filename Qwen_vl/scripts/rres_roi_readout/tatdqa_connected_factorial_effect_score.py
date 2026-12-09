"""Compute ordinal-balanced field binding contrasts from the frozen factorial ledger."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2
from statistics import mean

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
RUN = ROOT / "tatdqa_connected_dose_factorial_qwen3_20261203"
PLAN = ROOT / "cpu_tatdqa_connected_factorial_effect_plan_20261203"
OUT = ROOT / "cpu_tatdqa_connected_factorial_effect_score_20261203"
LABELS = ("low", "real", "sham")
PRIMARY = ("rival", "target")
CLASSES = {"correct", "other_field", "other", "incomplete"}


def plan():
    verify_freeze(RUN)
    if (RUN / "analysis/report.json").exists():
        raise RuntimeError("Register contrasts before factorial results")
    PLAN.mkdir(exist_ok=False)
    protocol = PLAN / "protocol.json"
    save(protocol, {
        "primary": "Within original question and order: rival-hit(rival high) minus rival-hit(target high). "
        "Compare each low or energy-matched sham label arm with restored labels. Positive means suppression by real labels.",
        "secondary": "Exact competing value under rival-high in both label controls, replaced by gold with real labels; "
        "separately require target-high low labels to precede that path with a correct response.",
        "denominators": "Four exposed parents, eight independent original questions, 16 question-order blocks. "
        "Matched incomplete calls are not successes. Report complete-block contrasts and unresolved-outcome bounds across all blocks. "
        "Keep each order and require both order cells for both-order endpoints. A separate ordinal job checks readability. "
        "Label comparisons are summarized over all registered blocks regardless of ordinal outcome.",
        "qa_freeze_sha256": sha(RUN / "freeze.json")})
    code = Path(copy2(__file__, PLAN / Path(__file__).name))
    save(PLAN / "freeze.json", {"files": [pin(p) for p in (protocol, code, RUN / "freeze.json")]})
    print(verify_freeze(PLAN), flush=True)


def read_cells():
    verify_freeze(RUN)
    verify_freeze(PLAN)
    if sha(__file__) != sha(PLAN / Path(__file__).name):
        raise ValueError("The scorer differs from its registered source")
    terminal = read(RUN / "status.json")
    result = read(RUN / "analysis/report.json")
    stage = read(RUN / "stage.json")
    if (terminal["stage"] != "complete" or terminal["counts"] != stage["expected_counts"]
            or result["audit"]["ledger_sha256"] != sha(RUN / "requests.jsonl")
            or result["audit"]["counts"] != terminal["counts"]):
        raise ValueError("Factorial endpoints need all frozen QA and gate receipts")
    roster = {r["id"]: r for r in read(RUN / "manifest.json")["items"]}
    cells = []
    for row in result["rows"]:
        it = roster.pop(row["id"])
        parts = {}
        for arm, value in row["arms"].items():
            pos, label = arm.split("_", 1)
            target_high = it["high_fields"][int(pos.removeprefix("high"))] == it["original_id"]
            part = ("target" if target_high else "rival", label)
            if (part in parts or part != (value["high_digit_role"], value["label"])
                    or value["classification"] not in CLASSES):
                raise ValueError(f"The registered paired dose-role map changed at {it['id']}/{arm}")
            parts[part] = value["classification"]
        if set(parts) != {(role, label) for role in PRIMARY for label in LABELS}:
            raise ValueError(f"Each original question requires all six crossed arms: {it['id']}")
        if any(row[k] != it[k] for k in ("parent", "original_id", "image_order", "printed_number", "other_printed")):
            raise ValueError("Question, order, and exact competing value must match their source manifest")
        cells.append((it, parts))
    if roster or len(cells) != 16:
        raise ValueError("Missing registered paired QA blocks")
    return result["alpha"], cells


def contrasts(parts):
    outcomes = {}
    for control in ("low", "sham"):
        terms = (("rival", control, 1), ("target", control, -1), ("rival", "real", -1), ("target", "real", 1))
        base = lower = upper = 0
        for role, label, sign in terms:
            v = parts[role, label]
            base += sign if v == "other_field" else 0
            lower += sign if sign < 0 and v == "incomplete" else 0
            upper += sign if sign > 0 and v == "incomplete" else 0
        outcomes[control] = {"complete_delta": base if lower == upper == 0 else None,
                             "bounds_if_unresolved": [base + lower, base + upper]}
    return outcomes


def score():
    alpha, payload = read_cells()
    if OUT.exists():
        raise FileExistsError("Preserve the existing paired score")
    cells = []
    for item, outcomes in payload:
        restored = outcomes["rival", "low"] == outcomes["rival", "sham"] == "other_field" and outcomes["rival", "real"] == "correct"
        cells.append({"id": item["id"], "parent": item["parent"], "question": item["original_id"], "order": item["image_order"],
                      "outcomes": {f"{role}_{label}": val for (role, label), val in outcomes.items()},
                      "rival_to_gold_rescue": restored, "induced_and_repaired": restored and outcomes["target", "low"] == "correct",
                      "contrasts": contrasts(outcomes)})
    by_parent, directions = defaultdict(list), defaultdict(list)
    for cell in cells:
        by_parent[cell["parent"]].append(cell)
        directions[cell["parent"], cell["question"]].append(cell)
    if len(by_parent) != 4 or len(directions) != 8 or any(len({r["order"] for r in rows}) != 2 for rows in directions.values()):
        raise ValueError("Expected four parents, two independent directions and two orders each")
    deltas = {}
    for control in ("low", "sham"):
        estimates = [row["contrasts"][control] for row in cells]
        complete = [b["complete_delta"] for b in estimates if b["complete_delta"] is not None]
        deltas[control] = {"complete_question_orders": len(complete), "registered_question_orders": len(estimates),
                           "mean_complete": mean(complete) if complete else None,
                           "unresolved_bounds_mean": [mean(b["bounds_if_unresolved"][i] for b in estimates) for i in (0, 1)],
                           "stratified_by_parent": {parent: [r["contrasts"][control] for r in rows]
                                                    for parent, rows in by_parent.items()}}
    end_points = {}
    for key in ("rival_to_gold_rescue", "induced_and_repaired"):
        paired = [{"parent": parent, "question": question} for (parent, question), rows in directions.items()
                  if all(row[key] for row in rows)]
        end_points[key] = {"question_orders": sum(c[key] for c in cells), "both_orders": paired,
                           "both_order_parents": len({r["parent"] for r in paired})}
    OUT.mkdir(exist_ok=False)
    report = OUT / "report.json"
    save(report, {"alpha": alpha, "scope": "Four exposed TAT-DQA development pages with paired question-orders.",
                  "suppression_against": deltas, "exact_endpoints": end_points,
                  "outcomes": {arm: Counter(r["outcomes"][arm] for r in cells) for arm in cells[0]["outcomes"]}, "cells": cells})
    files = (report, PLAN / "freeze.json", RUN / "analysis/report.json", RUN / "requests.jsonl", RUN / "status.json")
    save(OUT / "freeze.json", {"files": [pin(p) for p in files]})
    print(deltas, end_points, verify_freeze(OUT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--score", action="store_true")
    args = parser.parse_args()
    (plan if args.plan else score)()
