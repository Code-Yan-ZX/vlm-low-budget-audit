"""Score the independent confirmation and its paired end-to-end latency."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_axis_sampling import axis
from scripts.rres_counterfactual_train.report import time_comparison
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_row_transport.worker import REPLAY_FIELDS

from .worker import (
    ARMS, AXIS_X, BASELINE, EXPECTED, EXPLICIT, GATE_ARMS, IDENTITY_FIELDS, POLICY,
    REFERENCE_SHA256, REPEATS, RUN, Panel,
)


def read_results(run, panel, digest):
    qa, timing, actual_gates = {}, {}, {}
    with closing(sqlite3.connect((run / "requests.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")
        metadata = {key: json.loads(value) for key, value in db.execute("SELECT key,value FROM metadata")}
        if metadata.get("freeze_sha256") != digest or metadata.get("method_reference_sha256") != REFERENCE_SHA256:
            raise ValueError("The results belong to a different freeze or source rule")
        observed = set()
        counts = Counter()
        attempts = dict(db.execute("SELECT status,count(*) FROM attempts GROUP BY status"))
        for rid, kind, uid, parent, dataset, arm, repeat, cap, raw in db.execute(
                "SELECT record_id,kind,id,parent,dataset,arm,repeat,cap,payload_json FROM records"):
            item, row = panel.items[uid], json.loads(raw)
            fallback, _, plan, _ = axis.policy(item)
            if arm in (POLICY, EXPLICIT) and plan is not None:
                action, geo = AXIS_X, plan["horizontal"]
                if row["view"]["plan"] != plan:
                    raise ValueError(f"Recorded active geometry differs from the frozen rule: {uid}/{kind}/{arm}")
            else:
                action = fallback if arm in (POLICY, BASELINE, EXPLICIT) else arm
                geo = item["geometry"][action]
            forced = kind != "qa"
            grid = geo["grid"]
            if (parent != item["parent"] or dataset != item["dataset"]
                    or any(row[key] != item[key] for key in ("id", "parent", "dataset", "role", "prompt"))
                    or (row["kind"], row["arm"], row["repeat"]) != (kind, arm, repeat)
                    or row["action"] != action or row["image_grid_thw"] != [grid]
                    or row["image_wh"] != [14 * grid[2], 14 * grid[1]]
                    or row["actual_keep_tokens"] != row["initial_visual_tokens"]
                    or row["actual_keep_tokens"] != geo["tokens"]
                    or row["image_slots"] != 1 or row["vision_calls"] != 1 or row["status"] != "complete"
                    or row["deadline_exceeded_on_return"] or not row["runtime_integrity"]
                    or not all(row["runtime_integrity"].values()) or row["force_length"] != forced
                    or not 0 < row["generated_tokens"] <= cap or len(row["output_token_ids"]) != row["generated_tokens"]
                    or (forced and (row["generated_tokens"] != 16 or row["resource"]["resource_competed"]))):
                raise ValueError(f"Invalid qualification receipt: {uid}/{kind}/{arm}")
            row["record_id"] = rid
            counts[kind] += 1
            observed.add((kind, uid, arm, repeat, cap))
            if kind == "qa":
                qa[uid, arm] = row
            elif kind == "timing":
                timing[uid, arm, repeat] = row
            elif kind == "gate":
                actual_gates[uid, arm] = row

    expected = {(kind, uid, arm, repeat, cap)
                for kind, roster, arms, repeats, cap in (
                    ("qa", panel.test, ARMS, 1, 2048),
                    ("timing", panel.timing, ARMS, REPEATS, 16),
                    ("gate", panel.gates, GATE_ARMS, 1, 16),
                    ("warmup", panel.timing[:1], ARMS, 1, 16),
                )
                for uid in roster for arm in arms for repeat in range(repeats)}
    if observed != expected or counts != EXPECTED:
        raise ValueError(f"Incomplete paired requests: {counts}")
    for uid in panel.gates:
        candidate, baseline = (actual_gates[uid, arm] for arm in (POLICY, BASELINE))
        comparisons = [(candidate, actual_gates[uid, EXPLICIT]),
                       (baseline, actual_gates[uid, baseline["action"]])]
        if panel.action[uid] != AXIS_X:
            comparisons.append((candidate, baseline))
        if any(left[key] != right[key] for left, right in comparisons for key in IDENTITY_FIELDS):
            raise ValueError(f"Stored identity-gate tensors or answers differ: {uid}")
    fallbacks = [(qa[uid, POLICY], qa[uid, BASELINE]) for uid in panel.test if panel.action[uid] != AXIS_X]
    fallbacks.extend((timing[uid, POLICY, rep], timing[uid, BASELINE, rep])
                     for uid in panel.timing if panel.action[uid] != AXIS_X for rep in range(REPEATS))
    if any(left[key] != right[key] for left, right in fallbacks for key in (*REPLAY_FIELDS, "rgb_sha256")):
        raise ValueError("An unactivated natural or timed request changed the strong rule")
    return qa, timing, attempts


def analyze(run):
    digest = verify_freeze(run)
    status = read(run / "status.json")
    if status["stage"] != "inference_complete" or status["counts"] != EXPECTED:
        raise ValueError("Confirmation is unfinished")
    panel = Panel(run)
    gates = read(run / "gpu_gates.json")
    if (set(gates) != set(panel.gates) or any(not row["checks"] or not all(row["checks"].values())
                                           for row in gates.values())):
        raise ValueError("The run has no complete passing GPU identity evidence")
    qa, timing, attempts = read_results(run, panel, digest)
    targets = read(run / "data/test_targets_private.json")["targets"]
    if (panel.items.keys() != targets.keys() or any(len(target["answers"]) != 10 for target in targets.values())):
        raise ValueError("Held-out ten-vote answers do not match the frozen test identities")

    metric = official_metrics()
    scores, output = {}, []
    for uid in panel.test:
        for arm in ARMS:
            row = qa[uid, arm]
            score = metric.score("TextVQA_VAL", row["text"], targets[uid])["raw_score"]
            scores[uid, arm] = score
            output.append({"id": uid, "parent": row["parent"], "arm": arm, "score": score,
                           "text": row["text"], "action": row["action"], "record_id": row["record_id"]})
    quality = paired([scores[uid, POLICY] for uid in panel.test], [scores[uid, BASELINE] for uid in panel.test])
    active = [uid for uid in panel.test if panel.action[uid] == AXIS_X]
    active_quality = paired([scores[uid, POLICY] for uid in active], [scores[uid, BASELINE] for uid in active]) if active else None
    latency = time_comparison(
        [[timing[uid, POLICY, index]["elapsed_ms"] for index in range(REPEATS)] for uid in panel.timing],
        [[timing[uid, BASELINE, index]["elapsed_ms"] for index in range(REPEATS)] for uid in panel.timing],
    )
    timing_stats = {}
    for arm in ARMS:
        rows = [timing[uid, arm, index] for uid in panel.timing for index in range(REPEATS)]
        wall = np.array([row["elapsed_ms"] for row in rows])
        timing_stats[arm] = {
            "n": len(rows), "mean_ms": float(wall.mean()), "median_ms": float(np.median(wall)),
            "p95_ms": float(np.quantile(wall, .95)),
            "first_mean_ms": float(1000 * np.mean([row["first_token_seconds"] for row in rows])),
            "mean_visual_tokens": float(np.mean([row["actual_keep_tokens"] for row in rows])),
        }
    quality_gate = quality["delta_pp"] > 0 and quality["ci95_pp"][0] > 0
    latency_gate = latency["ci95"][1] <= 1.03
    result = {
        "freeze_sha256": digest, "reference_freeze_sha256": REFERENCE_SHA256,
        "counts": EXPECTED, "attempts": attempts, "quality": quality, "active_quality": active_quality,
        "timing": timing_stats, "latency_ratio": latency,
        "actions": dict(Counter(panel.action.values())),
        "timing_actions": dict(Counter(panel.action[uid] for uid in panel.timing)),
        "gates": {"quality": quality_gate, "latency": latency_gate},
        "qualified": quality_gate and latency_gate,
        "empty": sum(not row["text"].strip() for row in qa.values()),
        "truncated": sum(row["truncated"] for row in qa.values()),
        "qa_competition": sum(row["resource"]["resource_competed"] for row in qa.values()),
    }
    dest = run / "analysis"
    save(dest / "scores.json", output)
    save(dest / "report.json", result)
    lines = ["# 整图横向采样独立确认", "", "2,048 张新父图各一道自然题，采用 TextVQA 十票共识分。",
             "64 张图各重复两次的端到端计时包含预处理和一次 Qwen 视觉编码。", "",
             "| 条件 | 得分 | 端到端均值 ms | P95 ms | 首 token 均值 ms | 视觉 token 均值 |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm, score in ((POLICY, quality["left_pct"]), (BASELINE, quality["right_pct"])):
        values = timing_stats[arm]
        lines.append(f"| {arm} | {score:.2f}% | {values['mean_ms']:.2f} | {values['p95_ms']:.2f} | "
                     f"{values['first_mean_ms']:.2f} | {values['mean_visual_tokens']:.1f} |")
    lower, upper = quality["ci95_pp"]
    faster, slower = latency["ci95"]
    lines.extend(["", f"相对题面升清 {quality['delta_pp']:+.2f}pp，95% 父图配对区间 [{lower:+.2f}, {upper:+.2f}]。"
                  f"固定长度端到端时延比 {latency['ratio']:.4f}，95% 区间 [{faster:.4f}, {slower:.4f}]。",
                  f"实际激活 {len(active)} 图，提分／掉分 {quality['gain']}／{quality['loss']}。"
                  f"预设质效门槛 **{'通过' if result['qualified'] else '未通过'}**。", "",
                  "[结构化结果](report.json) · [逐题评分](scores.json) · [原始账本](../requests.sqlite)"])
    (dest / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    result = analyze(parser.parse_args().run_dir.resolve())
    print(json.dumps({"qualified": result["qualified"], "quality": result["quality"]}), flush=True)
