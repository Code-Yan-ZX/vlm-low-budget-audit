"""Score author AdaptVision outputs and pair them to the exact shared breadth IDs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import mean, median

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import read, save

from .report import paired, qualified_rows


def unwrap_box(value):
    match = re.fullmatch(r"\\boxed\{(.*)\}", value.strip(), flags=re.DOTALL)
    return match[1].strip() if match and value.count(r"\boxed{") == 1 else value


def evaluate(run, reference):
    result = read(run / "results.json")
    plan = read(run / "panel.json")
    official = official_metrics()
    targets = read(reference / "targets_private.json")
    groups = defaultdict(list)
    for item in plan["scored"]:
        groups[item["group"]].append(item["id"])
    groups["text_all"] = groups["text_train"] + groups["text_val"]
    roster = {item["id"]: item for item in plan["scored"]}
    scores, costs = defaultdict(dict), defaultdict(list)
    if len(result["records"]) != len(roster) * len(plan["arms"]):
        raise ValueError("AdaptVision request roster differs from frozen expectation")
    for row in result["records"]:
        uid, arm = row["id"], row["arm"]
        item = roster[uid]
        if row["kind"] != "qa" or arm not in plan["arms"] or arm in scores[uid]:
            raise ValueError(f"Unexpected outcome or duplicate: {uid}/{arm}")
        dataset = item["dataset"] if item["group"] != "text_train" else "TextVQA_VAL"
        scores[uid][arm] = official.score(dataset, unwrap_box(row["response"]), targets[uid])["raw_score"]
        if not 0 < row["elapsed_ms"] or not 1 <= row["round_count"] <= 2:
            raise ValueError("Invalid end-to-end wall or author round count")
        costs[arm].append(row)
    rows, _ = qualified_rows(reference / "requests.sqlite")
    for kind, uid, arm, _, row in rows:
        if kind == "qa" and uid in roster and arm in ("rres20", "hawk20", "uniform118"):
            item = roster[uid]
            dataset = item["dataset"] if item["group"] != "text_train" else "TextVQA_VAL"
            scores[uid][arm] = official.score(dataset, row["text"], targets[uid])["raw_score"]
            costs[arm].append(row)
    summary = {}
    for arm, rows in costs.items():
        responses = Counter({
            "tool_calls": sum(row.get("tool_call_requested", False) for row in rows),
            "two_rounds": sum(row.get("round_count") == 2 for row in rows),
            "missing_answer_tag": sum("answer_tag_found" in row and not row["answer_tag_found"] for row in rows),
            "empty": sum(not (row["response"] if "response" in row else row["text"]).strip() for row in rows),
            "length_stop": sum(any(x["finish_reason"] == "length" for x in row.get("rounds", [])) for row in rows),
        })
        benchmarks = {}
        for cohort, ids in groups.items():
            benchmarks[cohort] = {ref: paired(ids, scores, arm, ref)
                                  for ref in dict.fromkeys([arm, "rres20", "adaptvision_low_no_tool",
                                                           "adaptvision_full_no_tool"])}
        summary[arm] = {
            "score": benchmarks,
            "latency_ms_mean": mean(row["elapsed_ms"] for row in rows),
            "latency_ms_median": median(row["elapsed_ms"] for row in rows),
            "generated_token_mean": mean(row["generated_tokens"] for row in rows),
            "visual_token_mean": mean(row["observed_visual_prefill_tokens"] if "observed_visual_prefill_tokens" in row
                                      else row["actual_keep_tokens"] for row in rows),
            "n": len(rows), "counts": dict(responses),
        }
    return {"groups": {group: len(ids) for group, ids in groups.items()}, "arms": summary, "scores": dict(scores)}


def render(report):
    body = ["# AdaptVision 作者流程的有界配对", "",
            "权重和裁剪流程使用作者公开版本。作者 vLLM 自然推理与 Qwen 原生 SDPA 路径使用不同底座权重、提示和生成长度。所有时延均包含实际生成与裁剪。", "",
            "| 条件 | QA | Text % | Chart 颜色 % | Chart 一般 % | Real % | 中位 ms | 平均输出 token | 两轮 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, row in report["arms"].items():
        scores = [row["score"][group][arm] for group in ("text_all", "chart_color", "chart_general", "real")]
        formatted = " | ".join(f"{x['arm_score_pct']:.2f}" if x else "—" for x in scores)
        body.append(f"| {arm} | {row['n']} | {formatted} | {row['latency_ms_median']:.1f} | "
                    f"{row['generated_token_mean']:.1f} | {row['counts']['two_rounds']} |")
    return "\n".join(body) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(args.run.resolve(), args.reference.resolve())
    output = args.run / "analysis"
    save(output / "report.json", result)
    (output / "report.md").write_text(render(result), encoding="utf-8")
    print(output / "report.md")
