"""Score natural answers and actual elapsed costs of vertical transport."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_counterfactual_train.report import time_comparison
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, verify_freeze


BASELINE = "question_uniform118"
POLICY = "context_strip"


def analyze(run):
    digest = verify_freeze(run)
    status = read(run / "status.json")
    if status["stage"] != "inference_complete":
        raise ValueError("Cannot report an unfinished run")
    manifest = read(run / "data/manifest.json")
    items = {item["id"]: item for item in manifest["items"]}
    groups = {role: [item["id"] for item in manifest["items"] if item["role"] == role] for role in ("dev", "test")}
    targets = {role: read(run / f"data/{role}_targets_private.json")["targets"] for role in groups}
    if any(set(groups[role]) != targets[role].keys() for role in groups):
        raise ValueError("Answer identity differs from the frozen rosters")
    old = read(run / "data/dev_references.json")["items"]
    rosters = read(run / "diagnostic_roster.json")
    active = rosters["active_ids"]
    qa, dev, timing, diagnostic = {}, {}, {}, {}
    with closing(sqlite3.connect((run / "requests.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Ledger integrity failure")
        metadata = {k:json.loads(v) for k,v in db.execute("SELECT key,value FROM metadata")}
        if metadata.get("freeze_sha256") != digest:
            raise ValueError("Ledger belongs to a different frozen execution")
        counts = dict(db.execute("SELECT kind,count(*) FROM records GROUP BY kind"))
        attempts = dict(db.execute("SELECT status,count(*) FROM attempts GROUP BY status"))
        for rid, kind, uid, arm, repeat, cap, body in db.execute(
            "SELECT record_id,kind,id,arm,repeat,cap,payload_json FROM records ORDER BY record_id"
        ):
            if kind not in ("qa", "dev_qa", "timing", "diagnostic_qa"):
                continue
            row, item = json.loads(body), items[uid]
            if (row["id"] != uid or row["parent"] != item["parent"] or row["prompt"] != item["prompt"]
                    or row["vision_calls"] != 1 or row["status"] != "complete"
                    or row["deadline_exceeded_on_return"] or not row["runtime_integrity"]
                    or not all(row["runtime_integrity"].values()) or not 0 < row["generated_tokens"] <= cap
                    or len(row["output_token_ids"]) != row["generated_tokens"]):
                raise ValueError(f"Invalid request: {uid}/{kind}/{arm}")
            geometry = (row["view"]["plan"]["canvas"] if row["action"] == "strip_active"
                        else item["geometry"]["uniform118" if row["action"] == "uniform118" else "rres20"])
            if row["actual_keep_tokens"] != geometry["tokens"] or row["image_grid_thw"] != [geometry["grid"]]:
                raise ValueError(f"Geometry mismatch: {uid}/{arm}")
            row["record_id"] = rid
            if kind == "timing":
                if cap != 16 or not row["force_length"] or row["resource"]["resource_competed"]:
                    raise ValueError(f"Timing did not qualify: {uid}/{arm}")
                timing[uid,arm,repeat] = row
            else:
                if cap != 2048 or row["force_length"] or repeat != 0:
                    raise ValueError(f"Natural decode mismatch: {uid}/{arm}")
                {"qa":qa, "dev_qa":dev, "diagnostic_qa":diagnostic}[kind][uid,arm] = row
    expected = {(uid, arm) for uid in groups["test"] for arm in (POLICY, BASELINE)}
    timing_expected = {(uid,arm,repeat) for uid in manifest["timing"] for arm in (POLICY, BASELINE) for repeat in range(2)}
    if (qa.keys() != expected or dev.keys() != {(uid,POLICY) for uid in groups["dev"]}
            or timing.keys() != timing_expected
            or diagnostic.keys() != {(uid,arm) for uid in active for arm in ("strip_shifted", "strip_low_pixels")}
            or counts != status["counts"]):
        raise ValueError(f"Incomplete run roster: {counts}")
    metric = official_metrics()
    scores, output = {}, []
    for role, records in (("test",qa),("dev",dev),("dev",diagnostic)):
        for (uid,arm), row in records.items():
            score = metric.score("TextVQA_VAL", row["text"], targets[role][uid])["raw_score"]
            scores[uid,arm] = score
            output.append({"id":uid,"parent":items[uid]["parent"],"role":role,"arm":arm,"score":score,
                           "text":row["text"],"action":row["action"],"record_id":row["record_id"]})
    for uid in groups["dev"]:
        scores[uid, BASELINE] = old[uid][BASELINE]["score"]
    comparisons = {}
    for role in groups:
        comparisons[role] = paired([scores[uid,POLICY] for uid in groups[role]],
                                   [scores[uid,BASELINE] for uid in groups[role]])
    diagnostic_comparisons = {}
    if active:
        for arm in ("strip_shifted", "strip_low_pixels"):
            diagnostic_comparisons[arm] = paired([scores[uid,POLICY] for uid in active],
                                                 [scores[uid,arm] for uid in active])
    latency = time_comparison([[timing[uid,POLICY,rep]["elapsed_ms"] for rep in range(2)] for uid in manifest["timing"]],
                              [[timing[uid,BASELINE,rep]["elapsed_ms"] for rep in range(2)] for uid in manifest["timing"]])
    times = {}
    for arm in (POLICY,BASELINE):
        rows = [timing[uid,arm,rep] for uid in manifest["timing"] for rep in range(2)]
        wall = np.array([row["elapsed_ms"] for row in rows])
        times[arm] = {"n":len(rows), "mean_ms":float(wall.mean()), "p95_ms":float(np.quantile(wall,.95)),
                      "first_mean_ms":float(1000*np.mean([row["first_token_seconds"] for row in rows])),
                      "mean_visual_tokens":float(np.mean([row["actual_keep_tokens"] for row in rows]))}
    quality = comparisons["test"]
    result = {"freeze_sha256":digest, "counts":counts, "attempts":attempts, "quality":comparisons,
              "diagnostic_quality":diagnostic_comparisons, "timing":times, "latency_ratio":latency,
              "actions":{role:dict(Counter((qa if role == "test" else dev)[uid,POLICY]["action"] for uid in groups[role]))
                         for role in groups},
              "qualified":quality["delta_pp"] > 0 and quality["ci95_pp"][0] > 0 and latency["ci95"][1] <= 1.03,
              "empty":sum(not row["text"].strip() for row in qa.values()),
              "truncated":sum(row["truncated"] for row in qa.values()),
              "qa_competition":sum(row["resource"]["resource_competed"] for row in qa.values())}
    dest=run / "analysis"
    save(dest/"scores.json", output)
    save(dest/"report.json", result)
    lines=["# 完整缩略图与局部细节", "", "512 张留出照片，TextVQA 十票共识分。", "",
           "| 条件 | 得分 | 端到端均值 ms | P95 ms | 首 token 均值 ms | 视觉 token |",
           "|---|---:|---:|---:|---:|---:|"]
    for arm,score in ((POLICY,quality["left_pct"]),(BASELINE,quality["right_pct"])):
        t=times[arm]
        lines.append(f"| {arm} | {score:.2f}% | {t['mean_ms']:.2f} | {t['p95_ms']:.2f} | {t['first_mean_ms']:.2f} | {t['mean_visual_tokens']:.1f} |")
    low,high=quality["ci95_pp"]
    lines.extend(["",f"相对题面升清 {quality['delta_pp']:+.2f}pp，95% 父图配对区间 [{low:+.2f}, {high:+.2f}]，提分／掉分 {quality['gain']}／{quality['loss']}。",
                  f"端到端时延比 {latency['ratio']:.4f}，区间 [{latency['ci95'][0]:.4f}, {latency['ci95'][1]:.4f}]。",
                  f"质效判定 **{'通过' if result['qualified'] else '未通过'}**。",
                  "", "[结构化结果](report.json) · [逐题结果](scores.json) · [原始账本](../requests.sqlite)"])
    (dest/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    result=analyze(parser.parse_args().run_dir.resolve())
    print(json.dumps({"qualified":result["qualified"],"quality":result["quality"]}),flush=True)
