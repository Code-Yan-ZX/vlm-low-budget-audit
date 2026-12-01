"""Recompute held-out TextVQA and matched deployment cost from the ledger."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha, verify_freeze


ARMS = ("rres20", "question_uniform118", "ordinary_ce", "shuffled_delta", "intervention_delta")
METRIC_SEED = 20261127


def time_comparison(candidate, baseline):
    pairs = np.array([(np.mean(left), np.mean(right)) for left, right in zip(candidate, baseline)], dtype=float)
    rng = np.random.default_rng(METRIC_SEED)
    draws = []
    for _ in range(40):
        positions = rng.integers(0, len(pairs), size=(500, len(pairs)))
        resampled = pairs[positions].mean(axis=1)
        draws.append(resampled[:, 0] / resampled[:, 1])
    return {"ratio": float(pairs[:, 0].mean() / pairs[:, 1].mean()),
            "ci95": np.quantile(np.concatenate(draws), [.025, .975]).tolist()}


def analyze(run):
    digest = verify_freeze(run)
    status = read(run / "status.json")
    if status["stage"] != "inference_complete":
        raise ValueError("Evaluation is unfinished")
    manifest = read(run / "data/manifest.json")
    items = {item["id"]: item for item in manifest["items"]}
    targets = read(run / "data/test_targets_private.json")["targets"]
    heldout = {uid: item for uid, item in items.items() if item["role"] == "test_natural"}
    if heldout.keys() != targets.keys():
        raise ValueError("Held-out target identity mismatch")
    timing_roster = manifest["timing"]
    stage = read(run / "stage.json")
    repeats = stage["timing_repeats"]
    qa, timing = {}, {}
    with closing(sqlite3.connect((run / "requests.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Corrupted SQLite ledger")
        metadata = {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM metadata")}
        if metadata.get("freeze_sha256") != digest:
            raise ValueError("Frozen execution identity mismatch")
        counts = dict(db.execute("SELECT kind,count(*) FROM records GROUP BY kind"))
        attempts = dict(db.execute("SELECT status,count(*) FROM attempts GROUP BY status"))
        for rid, kind, uid, arm, repeat, cap, body in db.execute(
            "SELECT record_id,kind,id,arm,repeat,cap,payload_json FROM records ORDER BY record_id"
        ):
            if kind not in ("qa", "timing"):
                continue
            row, item = json.loads(body), heldout[uid]
            if (arm not in ARMS or row["id"] != uid or row["parent"] != item["parent"]
                    or row["prompt"] != item["prompt"] or row["vision_calls"] != 1
                    or row["status"] != "complete" or row["deadline_exceeded_on_return"]
                    or not row["runtime_integrity"] or not all(row["runtime_integrity"].values())
                    or not 0 < row["generated_tokens"] <= cap
                    or len(row["output_token_ids"]) != row["generated_tokens"]):
                raise ValueError(f"Bad input or runtime: {uid}/{kind}/{arm}")
            if kind == "qa":
                if cap != 2048 or row["force_length"] or repeat != 0:
                    raise ValueError(f"Wrong QA decode: {uid}/{arm}")
                qa[uid, arm] = row | {"record_id": rid}
            else:
                if (cap != 16 or not row["force_length"] or row["generated_tokens"] != 16
                        or row["resource"]["resource_competed"]):
                    raise ValueError(f"Wrong timing qualification: {uid}/{arm}")
                timing[uid, arm, repeat] = row
    if (qa.keys() != {(uid, arm) for uid in heldout for arm in ARMS}
            or timing.keys() != {(uid, arm, rep) for uid in timing_roster for arm in ARMS for rep in range(repeats)}
            or counts != status["counts"]):
        raise ValueError(f"The qualified roster is incomplete: {counts}")
    metric = official_metrics()
    values = {arm: [] for arm in ARMS}
    rows = []
    for uid in heldout:
        for arm in ARMS:
            row = qa[uid, arm]
            score = metric.score("TextVQA_VAL", row["text"], targets[uid])["raw_score"]
            values[arm].append(score)
            rows.append({"id": uid, "parent": heldout[uid]["parent"], "arm": arm, "score": score,
                         "text": row["text"], "record_id": row["record_id"], "visual_tokens": row["actual_keep_tokens"]})
    primary = paired(values["intervention_delta"], values["question_uniform118"])
    arm_times = {}
    for arm in ARMS:
        records = [timing[uid, arm, rep] for uid in timing_roster for rep in range(repeats)]
        wall = np.array([row["elapsed_ms"] for row in records])
        arm_times[arm] = {"n": len(records), "mean_ms": float(wall.mean()),
                          "p95_ms": float(np.quantile(wall, .95)),
                          "first_mean_ms": float(1000*np.mean([row["first_token_seconds"] for row in records])),
                          "mean_visual_tokens": float(np.mean([row["actual_keep_tokens"] for row in records]))}
    duration = time_comparison([[timing[uid, "intervention_delta", rep]["elapsed_ms"] for rep in range(repeats)]
                                for uid in timing_roster],
                               [[timing[uid, "question_uniform118", rep]["elapsed_ms"] for rep in range(repeats)]
                                for uid in timing_roster])
    summary = {"freeze_sha256": digest, "counts": counts, "attempts": attempts,
               "n": len(heldout), "quality": {arm: 100*float(np.mean(values[arm])) for arm in ARMS},
               "vs_question_rule": primary, "vs_ordinary": paired(values["intervention_delta"],values["ordinary_ce"]),
               "vs_native": paired(values["intervention_delta"],values["rres20"]),
               "vs_shuffled": paired(values["intervention_delta"],values["shuffled_delta"]),
               "timing": arm_times, "latency_ratio_vs_question": duration,
               "qualified": primary["delta_pp"] > 0 and primary["ci95_pp"][0] > 0 and duration["ci95"][1] <= 1.03,
               "empty": sum(not row["text"].strip() for row in qa.values()),
               "truncated": sum(row["truncated"] for row in qa.values()),
               "observed_qa_competition": sum(row["resource"]["resource_competed"] for row in qa.values())}
    dest = run / "analysis"
    save(dest / "scores.json", rows)
    save(dest / "report.json", summary)
    delta, ci = primary["delta_pp"], primary["ci95_pp"]
    lines = ["# R-res 局部干预效应蒸馏", "", f"独立自然问答 {len(heldout)} 题。",
             "", "| 条件 | TextVQA 共识分 | 端到端均值 ms | 首 token 均值 ms | 视觉 token |", "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        t = arm_times[arm]
        lines.append(f"| {arm} | {summary['quality'][arm]:.2f}% | {t['mean_ms']:.2f} | {t['first_mean_ms']:.2f} | {t['mean_visual_tokens']:.1f} |")
    lines.extend(["", f"效应蒸馏相对题面升清 {delta:+.2f} 个百分点，95% 父图配对区间 [{ci[0]:+.2f}, {ci[1]:+.2f}]。",
                  f"端到端时延比 {duration['ratio']:.4f}，区间 [{duration['ci95'][0]:.4f}, {duration['ci95'][1]:.4f}]。",
                  f"质效判据 **{'通过' if summary['qualified'] else '未通过'}**。",
                  "", "[结构化结果](report.json) · [逐题分数](scores.json) · [原始账本](../requests.sqlite)"])
    (dest / "report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    result = analyze(parser.parse_args().run_dir.resolve())
    print(json.dumps({"qualified": result["qualified"], "quality": result["quality"]}), flush=True)
