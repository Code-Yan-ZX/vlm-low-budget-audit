"""Recompute the paired reading experiment from the frozen roster and ledger."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import unicodedata

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import read, save, verify_freeze


PHASES = ("center_a", "patch_14", "center_b", "merge_28", "upsample")
CENTERED = ("center_a", "center_b")
EDITED_COHORT = "edited_field"


def normalize_field(value):
    text = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(text.split()).rstrip(".!?").rstrip()


def paired(left, right):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    delta = left - right
    rng = np.random.default_rng(20261127)
    draws = [delta[rng.integers(0, len(delta), size=(500, len(delta)))].mean(axis=1)
             for _ in range(40)]
    return dict(n=len(delta), left_pct=float(left.mean() * 100), right_pct=float(right.mean() * 100),
                delta_pp=float(delta.mean() * 100),
                ci95_pp=np.quantile(np.concatenate(draws) * 100, [.025, .975]).tolist(),
                gain=int((delta > 1e-9).sum()), loss=int((delta < -1e-9).sum()),
                ties=int((np.abs(delta) <= 1e-9).sum()))


def contrasts(scores):
    phase = {arm: np.array([value[arm] for value in scores], dtype=float) for arm in PHASES}
    mean_center = (phase["center_a"] + phase["center_b"]) / 2
    return {
        "center_mean_minus_patch_14": paired(mean_center, phase["patch_14"]),
        "center_a_minus_patch_14": paired(phase["center_a"], phase["patch_14"]),
        "center_b_minus_patch_14": paired(phase["center_b"], phase["patch_14"]),
        "center_b_minus_center_a": paired(phase["center_b"], phase["center_a"]),
        "center_mean_minus_merge_28": paired(mean_center, phase["merge_28"]),
        "patch_14_minus_merge_28": paired(phase["patch_14"], phase["merge_28"]),
        "upsample_minus_center_a": paired(phase["upsample"], phase["center_a"]),
    }


def read_ledger(run, digest, items, stage):
    qa, timing = {}, {}
    with closing(sqlite3.connect((run / "requests.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Ledger failed SQLite integrity check")
        meta = {key: json.loads(value) for key, value in db.execute("SELECT key,value FROM metadata")}
        if meta.get("freeze_sha256") != digest:
            raise ValueError("Ledger has a different freeze identity")
        attempts = dict(db.execute("SELECT status,count(*) FROM attempts GROUP BY status"))
        counts = dict(db.execute("SELECT kind,count(*) FROM records GROUP BY kind"))
        for record_id, kind, uid, dataset, parent, arm, repeat, cap, body in db.execute(
            "SELECT record_id,kind,id,dataset,parent,arm,repeat,cap,payload_json FROM records"
        ):
            if kind not in {"qa", "timing"}:
                continue
            item, row = items[uid], json.loads(body)
            view = item["views"][arm]
            width, height = view["wh"]
            forced = kind == "timing"
            if (dataset != item["dataset"] or parent != item["parent"] or row["id"] != uid
                    or row["dataset"] != dataset or row["parent"] != parent or row["prompt"] != item["prompt"]
                    or row["vision_calls"] != 1 or row["status"] != "complete" or row["arm"] != arm
                    or row["rgb_sha256"] != view["rgb_sha256"] or row["force_length"] != forced
                    or row["image_grid_thw"] != [[1, height // 14, width // 14]]
                    or row["actual_keep_tokens"] != height * width // 784
                    or row["pixel_values_shape"][0] != height * width // 196
                    or row["deadline_exceeded_on_return"] or not row["runtime_integrity"]
                    or not all(row["runtime_integrity"].values())
                    or len(row["output_token_ids"]) != row["generated_tokens"]
                    or not 0 < row["generated_tokens"] <= cap):
                raise ValueError(f"Unqualified runtime evidence for {kind}/{uid}/{arm}/{repeat}")
            row["record_id"] = record_id
            if forced:
                if (cap != 16 or row["generated_tokens"] != cap or row["resource"]["resource_competed"]
                        or not 0 < row["first_token_seconds"] <= row["elapsed_seconds"]):
                    raise ValueError(f"Invalid timing for {uid}/{arm}/{repeat}")
                timing[uid, arm, repeat] = row
            else:
                if cap != stage["natural_cap"] or repeat != 0:
                    raise ValueError(f"Invalid quality request for {uid}/{arm}/{repeat}")
                qa[uid, arm] = row
    if qa.keys() != {(uid, arm) for uid, item in items.items() for arm in item["views"]}:
        raise ValueError("Quality requests differ from the frozen roster")
    return qa, timing, counts, attempts


def summarize_families(items, exact, predictions, targets):
    edited, natural = defaultdict(list), []
    for item in items.values():
        if item["cohort"] == EDITED_COHORT:
            edited[item["parent"]].append(item)
        elif item["cohort"] == "natural":
            natural.append(item)
        else:
            raise ValueError(f"Unexpected cohort {item['cohort']}")

    family_scores, stability, variant_scores = [], [], []
    by_axis_and_sign = defaultdict(list)
    for parent, group in edited.items():
        group.sort(key=lambda item: item["variant"])
        if (len(group) != 2 or group[0]["question"] != group[1]["question"]
                or len({normalize_field(targets[item["id"]]) for item in group}) != 2
                or any(not set(PHASES) <= item["views"].keys() for item in group)):
            raise ValueError(f"Malformed edited field family {parent}")
        ids = [item["id"] for item in group]
        outcomes = {arm: all(exact[uid, arm] for uid in ids) for arm in PHASES}
        family_scores.append(outcomes)
        phase = group[0]["phase"]
        by_axis_and_sign[f"{phase['axis']}/{phase['sign']:+d}"].append(outcomes)
        stability.append({arm: predictions[ids[0], arm] == predictions[ids[1], arm] for arm in PHASES})
        variant_scores.extend({arm: exact[uid, arm] for arm in PHASES} for uid in ids)

    result = {"n": len(family_scores), "comparisons": contrasts(family_scores),
              "both_correct": {arm: sum(row[arm] for row in family_scores) for arm in PHASES},
              "single_version_correct": {arm: sum(row[arm] for row in variant_scores) for arm in PHASES},
              "same_answer_in_both_versions": {arm: sum(row[arm] for row in stability) for arm in PHASES},
              "primary_by_axis_and_sign": {key: contrasts(outcomes)["center_mean_minus_patch_14"]
                                           for key, outcomes in sorted(by_axis_and_sign.items())},
              "both_centers_correct": sum(all(row[arm] for arm in CENTERED) for row in family_scores)}
    return result, natural


def percent(value):
    return f"{value:+.2f}"


def comparison_lines(table):
    lines = ["| 对照 | 差值（百分点） | 父图配对 95% 区间 | 提分／掉分 |",
             "|---|---:|---:|---:|"]
    labels = {"center_mean_minus_patch_14": "两中心均值 − 14 像素内部边界",
              "center_a_minus_patch_14": "中心 A − 内部边界",
              "center_b_minus_patch_14": "中心 B − 内部边界",
              "center_b_minus_center_a": "中心 B − 中心 A",
              "center_mean_minus_merge_28": "两中心均值 − 28 像素合并边界",
              "patch_14_minus_merge_28": "内部边界 − 合并边界",
              "upsample_minus_center_a": "同像素放大 − 中心 A",
              "question_uniform118_minus_stock_native": "题面升清 − 原生 R-res",
              "center_a_minus_stock_native": "中心 A − 原生 R-res"}
    for name, result in table.items():
        lower, upper = map(percent, result["ci95_pp"])
        lines.append(f"| {labels[name]} | {percent(result['delta_pp'])} | [{lower}, {upper}] | "
                     f"{result['gain']}／{result['loss']} |")
    return lines


def render(result):
    edited = result["edited"]
    out = ["# R-res 输入网格落点与字符读出", "",
           f"{edited['n']} 个受控父图。每个父图两版只改变一个目标字符，须两版答对才计为成功。",
           "", "| 条件 | 双版均答对父图 | 单版答对 | 两版生成同一答复 |", "|---|---:|---:|---:|"]
    names = ["中心 A", "14 像素内部边界", "中心 B", "28 像素合并边界", "同像素放大"]
    for arm, title in zip(PHASES, names):
        out.append(f"| {title} | {edited['both_correct'][arm]} | {edited['single_version_correct'][arm]} | "
                   f"{edited['same_answer_in_both_versions'][arm]} |")
    out.extend(["", *comparison_lines(edited["comparisons"]), "",
                f"两个居中位置均能读对原版和编辑版的父图有 {edited['both_centers_correct']} 张。",
                f"训练资格判定为 **{'通过' if result['qualified'] else '未通过'}**。"])
    if result["natural"]:
        natural = result["natural"]
        out.extend(["", "## 独立自然问答", "",
                    f"{natural['n']} 张有字框的父图。按冻结原题和十票 TextVQA 共识评分。", "",
                    "| 条件 | TextVQA 共识分 |", "|---|---:|"])
        for arm, value in natural["score_pct"].items():
            out.append(f"| {arm} | {value:.2f}% |")
        out.extend(["", *comparison_lines(natural["comparisons"])])
    if result["timing"]:
        out.extend(["", "## 物化图像固定 16 token 计时", "",
                    "| 条件 | 条数 | 端到端均值 ms | P95 ms | 首 token 均值 ms | 平均视觉 token |",
                    "|---|---:|---:|---:|---:|---:|"])
        for arm, data in result["timing"].items():
            out.append(f"| {arm} | {data['n']} | {data['elapsed_mean_ms']:.2f} | {data['elapsed_p95_ms']:.2f} | "
                       f"{data['first_mean_ms']:.2f} | {data['mean_visual_tokens']:.1f} |")
    counts, flags = result["ledger_counts"], result["flags"]
    out.extend(["", f"账本包含 {counts.get('qa', 0)} 条自然问答与 {counts.get('timing', 0)} 条独立计时。"
                f"自然回答空答 {flags['empty']} 条、触及生成上限 {flags['truncated']} 条。",
                "每条正式请求核对实际 RGB、一次视觉编码及网格。位移还会改变绝对位置。"
                "同像素放大增加视觉预算。物化图像计时从已生成的图像开始，部署还需计入新处理成本。",
                "", "[逐条生成账本](../requests.sqlite) · [结构化统计](report.json) · [逐条评分](scores.json)"])
    return "\n".join(out) + "\n"


def analyze(run):
    digest = verify_freeze(run)
    status = read(run / "status.json")
    if status["stage"] != "inference_complete":
        raise ValueError("Cannot score an unfinished inference run")
    manifest = read(run / "data/manifest.json")
    stage = read(run / "stage.json")
    private_targets = read(run / "data/targets_private.json")["targets"]
    items = {item["id"]: item for item in manifest["items"]}
    if len(items) != len(manifest["items"]) or items.keys() != private_targets.keys():
        raise ValueError("Manifest and target identities differ")
    targets = {uid: private_targets[uid]["exact_answer" if item["cohort"] == EDITED_COHORT else "answers"]
               for uid, item in items.items()}
    qa, timing, counts, attempts = read_ledger(run, digest, items, stage)
    gpu_gates = read(run / "gpu_gates.json")
    if (set(gpu_gates) != set(manifest["gates"]) or any(not gates or not all(gates.values())
                                                       for gates in gpu_gates.values())):
        raise ValueError("Stock identity and interface gates did not all qualify")
    if counts != stage["expected_counts"] or counts != status["counts"]:
        raise ValueError(f"The ledger differs from the frozen request counts: {counts}")
    timing_keys = {(uid, arm, repeat) for uid in manifest["timing"]
                   for arm in stage["timing_arms"] if arm in items[uid]["views"]
                   for repeat in range(stage["timing_repeats"])}
    if timing.keys() != timing_keys:
        raise ValueError("Timing requests differ from the frozen roster")
    metric = official_metrics() if any(item["cohort"] == "natural" for item in items.values()) else None
    scores, predictions, flags, rows = {}, {}, Counter(), []
    for key, row in qa.items():
        uid, arm = key
        truth = targets[uid]
        predictions[key] = normalize_field(row["text"])
        scores[key] = (predictions[key] == normalize_field(truth) if items[uid]["cohort"] == EDITED_COHORT
                       else metric.score("TextVQA_VAL", row["text"], {"answers": truth})["raw_score"])
        flags["empty"] += int(not row["text"].strip())
        flags["truncated"] += int(row["truncated"])
        flags["resource_competed"] += int(row["resource"]["resource_competed"])
        rows.append({"id": uid, "arm": arm, "parent": items[uid]["parent"], "score": scores[key],
                     "text": row["text"], "target": truth, "record_id": row["record_id"],
                     "visual_tokens": row["actual_keep_tokens"]})

    edited, natural = summarize_families(items, scores, predictions, targets)
    comparisons = edited["comparisons"]
    primary = comparisons["center_mean_minus_patch_14"]
    qualified = (primary["delta_pp"] >= 5 and primary["ci95_pp"][0] > 0
                 and comparisons["center_a_minus_patch_14"]["delta_pp"] > 0
                 and comparisons["center_b_minus_patch_14"]["delta_pp"] > 0)
    natural_result = None
    if natural:
        natural_result = {"n": len(natural), "comparisons": contrasts([
            {arm: scores[item["id"], arm] for arm in PHASES} for item in natural])}
        common_arms = sorted(set.intersection(*(set(item["views"]) for item in natural)))
        natural_result["score_pct"] = {arm: float(100 * np.mean([scores[item["id"], arm] for item in natural]))
                                       for arm in common_arms}
        for arm in ("center_a", "question_uniform118"):
            if all((item["id"], arm) in scores and (item["id"], "stock_native") in scores for item in natural):
                natural_result["comparisons"][f"{arm}_minus_stock_native"] = paired(
                    [scores[item["id"], arm] for item in natural],
                    [scores[item["id"], "stock_native"] for item in natural])

    timings = {}
    for arm in stage["timing_arms"]:
        selected = [record for (_, applied, _), record in timing.items() if applied == arm]
        if selected:
            wall = 1000 * np.asarray([row["elapsed_seconds"] for row in selected])
            timings[arm] = {"n": len(selected), "elapsed_mean_ms": float(wall.mean()),
                            "elapsed_p95_ms": float(np.quantile(wall, .95)),
                            "first_mean_ms": float(1000 * np.mean([row["first_token_seconds"] for row in selected])),
                            "mean_visual_tokens": float(np.mean([row["actual_keep_tokens"] for row in selected]))}
    result = {"freeze_sha256": digest, "edited": edited, "natural": natural_result, "qualified": qualified,
              "timing": timings, "flags": dict(flags), "ledger_counts": counts, "attempts": attempts}
    destination = run / "analysis"
    save(destination / "scores.json", rows)
    save(destination / "report.json", result)
    (destination / "report.md").write_text(render(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run_dir.resolve())
    print(json.dumps({"qualified": result["qualified"], "counts": result["ledger_counts"]}), flush=True)
