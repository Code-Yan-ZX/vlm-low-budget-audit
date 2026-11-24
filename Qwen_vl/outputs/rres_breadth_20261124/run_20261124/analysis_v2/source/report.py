"""Score the committed natural answers and paired fixed-length timing rows."""
from __future__ import annotations

import argparse
from collections import defaultdict, Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import mean, median
import unicodedata

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import read, save

CONTRASTS = {
    "connector_dense_premerger": "connector_dense_mean",
    "connector_dense_long": "connector_sparse_long",
    "connector_native_detail": "connector_native_smooth",
    "decoder_head_ablate_target": "decoder_head_ablate_random",
    "decoder_visual_gain_target": "decoder_visual_gain_random",
    "sfpruner": "hawk20",
    "sfpruner_ridge": "sfpruner_saliency",
    "vrh_ablate_target": "vrh_ablate_random",
    "full_vrh_ablate_target": "full_vrh_ablate_random",
    "adaptvision_official": "adaptvision_low_no_tool",
}


def exact(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().strip().rstrip(".!?").split())


def qualified_rows(database):
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as conn:
        if conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")
        rows = conn.execute("SELECT kind,id,arm,repeat,payload_json FROM records").fetchall()
        failures = conn.execute("SELECT status,COUNT(*) FROM attempts GROUP BY status").fetchall()
    return [(kind, uid, arm, repeat, json.loads(payload)) for kind, uid, arm, repeat, payload in rows], dict(failures)


def paired(ids, scores, arm, reference, clusters=None):
    matched = [uid for uid in ids if arm in scores[uid] and reference in scores[uid]]
    if not matched:
        return None
    test, base = np.asarray([(scores[uid][arm], scores[uid][reference]) for uid in matched], dtype=np.float64).T
    difference = test - base
    rng = np.random.default_rng(20261124)
    if clusters is None:
        resampled = difference[rng.integers(len(matched), size=(5000, len(matched)))].mean(axis=1)
    else:
        grouped = defaultdict(list)
        for uid, value in zip(matched, difference):
            grouped[clusters[uid]].append(value)
        sums = np.asarray([sum(values) for values in grouped.values()])
        counts = np.asarray([len(values) for values in grouped.values()])
        draws = rng.integers(len(grouped), size=(5000, len(grouped)))
        resampled = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"n": len(matched), "arm_score_pct": float(100 * test.mean()),
            "reference_score_pct": float(100 * base.mean()), "delta_pp": float(100 * difference.mean()),
            "ci_pp": [float(f) for f in 100 * np.quantile(resampled, [.025, .975])],
            "improved": int((difference > 1e-10).sum()), "worsened": int((difference < -1e-10).sum())}


def score_run(run, panel_path=None, targets_path=None):
    panel = read(panel_path or run / "panel.json")
    items = {i["id"]: i for i in panel["items"]}
    targets = read(targets_path or run / "targets_private.json")
    rows, attempts = qualified_rows(run / "requests.sqlite")
    scores, timings, quality_fields = defaultdict(dict), defaultdict(dict), defaultdict(Counter)
    score = official_metrics()
    for kind, uid, arm, repeat, row in rows:
        item = items[uid]
        if kind == "timing":
            if row["generated_tokens"] != 16 or row["resource"]["resource_competed"]:
                raise ValueError("A fixed-length timing row was ineligible")
            timings[arm][uid, repeat] = row
        if kind != "qa":
            continue
        prediction = row["text"] if "text" in row else row["response"]
        target = targets[uid]
        if item["group"] == "edit":
            value = float(exact(prediction) == exact(target["exact_answer"]))
        else:
            dataset = item["dataset"] if item["group"] != "text_train" else "TextVQA_VAL"
            value = score.score(dataset, prediction, target)["raw_score"]
        scores[uid][arm] = value
        quality_fields[arm].update({
            "empty": int(not prediction.strip()), "truncated": int(row.get("truncated", False)),
            "competed": int(row.get("resource", {}).get("resource_competed", False)),
            "n": 1,
        })
    arms = sorted(set(timings) | set(quality_fields))
    groups = {"text_all": panel["groups"]["text_train"] + panel["groups"]["text_val"], **panel["groups"]}
    edit_clusters = {uid: items[uid]["family_id"] for uid in groups["edit"]}
    families = defaultdict(list)
    for uid, family in edit_clusters.items():
        families[family].append(uid)
    timing = {}
    for arm, keyed in timings.items():
        eligible = list(keyed.values())
        times = [r["complete_wall_ms"] for r in eligible]
        row = {"n": len(times), "median_ms": median(times), "mean_ms": mean(times),
               "ttft_median_ms": median(r["first_token_seconds"] * 1000 for r in eligible),
               "median_visual_tokens": median(r["actual_keep_tokens"] for r in eligible)}
        if arm != "rres20":
            common = keyed.keys() & timings.get("rres20", {}).keys()
            if common:
                row["mean_paired_add_ms"] = mean(keyed[k]["complete_wall_ms"] -
                    timings["rres20"][k]["complete_wall_ms"] for k in common)
        timing[arm] = row
    summaries = {}
    for arm in arms:
        primary_ref = "full_stock" if arm.startswith("full_vrh_") else "rres20"
        matches = {ref: {group: paired(ids, scores, arm, ref, edit_clusters if group == "edit" else None)
                         for group, ids in groups.items()}
                   for ref in dict.fromkeys([primary_ref, "uniform118", CONTRASTS.get(arm, primary_ref)]) if ref in arms}
        family_scores = [[scores[uid][arm] for uid in uids] for uids in families.values()
                         if all(arm in scores[uid] for uid in uids)]
        summaries[arm] = {"vs": matches, "qa": dict(quality_fields[arm]),
                          "edit_complete_families": len(family_scores),
                          "edit_all_correct": sum(all(x == 1 for x in vals) for vals in family_scores)}
    status = read(run / "status.json")
    report = {"expected": status.get("arms", []), "status": status["stage"],
              "interrupted_arms": status.get("interrupted_arms", {}), "gpu_gates": read(run / "gpu_gates.json"),
              "edit_bootstrap_unit": "family_id",
              "attempts": attempts, "groups": {group: len(ids) for group, ids in groups.items()},
            "summaries": summaries, "timing": timing, "scores": dict(scores)}
    return report


def render(result):
    lines = ["# R-res 广度优先诊断", "",
             "面板按父图哈希选取，各域分别计算。所有结果为探索性。定时是八个固定父图各两次。",
             "", "## 质量与时延", "",
             "| 条件 | QA 数 | Text % | Chart 颜色 % | Chart 其余 % | Real % | 字段三联 | 16 token 中位 ms | 首 token ms |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    groups = ("text_all", "chart_color", "chart_general", "real")
    for arm, info in result["summaries"].items():
        ref = "rres20" if "rres20" in info["vs"] else next(iter(info["vs"]), None)
        cols = []
        for group in groups:
            data = info["vs"].get(ref, {}).get(group)
            cols.append(f"{data['arm_score_pct']:.2f}" if data else "—")
        timing = result["timing"].get(arm)
        ms = f"{timing['median_ms']:.1f} | {timing['ttft_median_ms']:.1f}" if timing else "— | —"
        lines.append(f"| {arm} | {info['qa'].get('n', 0)} | " + " | ".join(cols) +
                     f" | {info['edit_all_correct']}/{info['edit_complete_families']} | {ms} |")
    lines.extend(["", "## 预定配对比较", "",
                  "表内为百分点差及 95% 探索性重采样区间。逐题分数和完整对照见 JSON。",
                  "", "| 实验 | 对照 | Text | Chart 颜色 |",
                  "| --- | --- | ---: | ---: |"])
    for arm, info in result["summaries"].items():
        for ref, groups in info["vs"].items():
            if arm == ref or ref not in ("rres20", "full_stock", CONTRASTS.get(arm)):
                continue
            cells = []
            for group in ("text_all", "chart_color"):
                row = groups[group]
                if row:
                    low, high = row["ci_pp"]
                    cells.append(f"{row['delta_pp']:+.2f} [{low:+.2f}, {high:+.2f}]")
                else:
                    cells.append("—")
            lines.append(f"| {arm} | {ref} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    result = score_run(run, args.panel, args.targets)
    directory = args.output_dir or run / "analysis"
    save(directory / "report.json", result)
    (directory / "report.md").write_text(render(result), encoding="utf-8")
    print(directory / "report.md")
