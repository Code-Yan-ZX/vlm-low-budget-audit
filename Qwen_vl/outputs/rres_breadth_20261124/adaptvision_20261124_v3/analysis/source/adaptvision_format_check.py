"""Run a post-hoc answer-format sensitivity check without using labels to extract answers."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re

from scripts.hawk_full.analyze_full import score_prediction
from scripts.rres_repair.common import read, save

BOX = re.compile(r"\\boxed\{([^{}]+)\}")
YES_NO_QUESTION = re.compile(r"^\s*(is|are|do|does|did|was|were|can|could|will|would|has|have|had)\b", re.I)
YES_NO_PREFIX = re.compile(r"^\s*(yes|no)[,.:;]\s+", re.I)


def extract(response, question):
    boxed = BOX.findall(response)
    if len(boxed) == 1 and response.count(r"\boxed{") == 1:
        return boxed[0].strip(), "single_box"
    leading = YES_NO_PREFIX.match(response) if YES_NO_QUESTION.match(question) else None
    if leading:
        return leading[1], "yes_no_prefix"
    return response, None


def assess(run, reference):
    rows = read(run / "results.json")["records"]
    plan = {row["id"]: row for row in read(run / "panel.json")["scored"]}
    targets = read(reference / "targets_private.json")
    raw_scores = read(run / "analysis/report.json")["scores"]
    details, pooled = [], defaultdict(list)
    for row in rows:
        uid, arm = row["id"], row["arm"]
        item = plan[uid]
        value, reason = extract(row["response"], item["question"])
        dataset = "TextVQA_VAL" if item["group"] == "text_train" else item["dataset"]
        raw = raw_scores[uid][arm]
        score = score_prediction(dataset, value, targets[uid])["raw_score"] if reason else raw
        for group in (item["group"], "text_all") if item["group"].startswith("text_") else (item["group"],):
            pooled[arm, group].append((raw, score))
        if reason:
            details.append({"id": uid, "arm": arm, "rule": reason, "original_response": row["response"],
                            "extracted_response": value, "original_score": raw, "extracted_score": score})
    result = defaultdict(dict)
    for (arm, group), values in pooled.items():
        before, after = zip(*values)
        result[arm][group] = {"n": len(values), "strict_score_pct": 100 * sum(before) / len(values),
                              "extracted_score_pct": 100 * sum(after) / len(values)}
    return {"post_hoc": True, "uses_gold_for_extraction": False, "groups": dict(result), "rewrites": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    report = assess(args.run, args.reference)
    save(args.run / "analysis/format_sensitivity.json", report)
    for arm, groups in report["groups"].items():
        print(arm, {k: groups[k] for k in ("text_all", "chart_color", "chart_general")})
