"""Recompute the natural TextVQA TRAIN readout pilot from its frozen roster."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_auto_roi.analyze import exact
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha


ARMS = ("native", "same_pixels", "source")
CONTRASTS = (("same_pixels", "native"), ("source", "same_pixels"), ("source", "native"))
GATE_ARMS = ("native", "raw_native", "source", "raw_source")
INPUT_KINDS = {"qa": ARMS, "gate": GATE_ARMS}
IDENTITY_FIELDS = ("answer", "token_ids", "grid_thw", "visual_k", "vision_calls", "image_slots", "pixel_sha256",
                   "packed_pixels_sha256", "pixel_values_shape", "first_logits_sha256", "final_merger_sha256",
                   "input_ids_sha256", "runtime", "runtime_integrity")
STRATUM_COUNTS = {"small": 96, "guard": 32}
HEIGHT_BINS = ((0, 6), (6, 9), (9, 12), (12, math.inf))
EPS = 1e-9
METRICS = ("lexical_exact", "vqa_consensus")
ARM_LABELS = {"native": "原生低清", "same_pixels": "同低清像素放大", "source": "原图直升清"}


def read_roster(manifest):
    records = read(manifest)["items"]
    items = {item["id"]: item for item in records}
    if (len(records) != len(items) or len({item["parent"] for item in records}) != len(items)
            or Counter(item["stratum"] for item in records) != STRATUM_COUNTS):
        raise ValueError("Unexpected or duplicated frozen parent roster")
    for uid, item in items.items():
        if (len(item["answers"]) != 10 or not all(isinstance(vote, str) for vote in item["answers"])
                or not exact(item["gold"]) or not 0 < item["glyph_height_native"] < math.inf
                or set(item["views"]) != set(ARMS)
                or item["views"]["same_pixels"]["grid"] != item["views"]["source"]["grid"]):
            raise ValueError(f"Invalid natural pilot labels, height or paired grids: {uid}")
    return items


def read_requests(run, items, terminal, gates):
    requests, controls = {}, {}
    with (run / "requests.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            uid, arm, kind = (row[key] for key in ("id", "arm", "kind"))
            key = (uid, arm)
            if uid not in items or arm not in INPUT_KINDS.get(kind, ()):
                raise ValueError(f"Unexpected measured row: {kind}/{key}")
            item = items[uid]
            base_arm = arm.removeprefix("raw_")
            view = item["views"][base_arm]
            grid = view["grid"]
            source = item["raw"] if arm.startswith("raw_") else view
            cap = 1 if kind == "gate" else terminal["max_new_tokens"]
            if (row["parent"] != item["parent"] or row["stratum"] != item["stratum"]
                    or row["status"] != "complete" or row["vision_calls"] != 1 or row["image_slots"] != 1
                    or row["grid_thw"] != [grid] or row["visual_k"] != grid[1] * grid[2] // 4
                    or row["image_wh"] != view["wh"] or row["pixel_values_shape"][0] != grid[1] * grid[2]
                    or row["pixel_sha256"] != view["rgb_sha256"] or row["source_sha256"] != source["sha256"]
                    or not row["runtime_integrity"] or not all(row["runtime_integrity"].values())
                    or row["prefill_cache_length_before"] != 0 or not isinstance(row["answer"], str)
                    or not 0 < row["generated_tokens"] == len(row["token_ids"]) <= cap
                    or not row["first_logits_sha256"] or not row["final_merger_sha256"]
                    or len(row["first_logits_topk"]) != 10
                    or not all(math.isfinite(candidate["logit"]) for candidate in row["first_logits_topk"])
                    or (kind == "gate" and not row["packed_pixels_sha256"])):
                raise ValueError(f"Measured row differs from the frozen input or native contract: {kind}/{key}")
            target = requests if kind == "qa" else controls
            if key in target:
                raise ValueError(f"Duplicate measured row: {kind}/{key}")
            target[key] = row
    expected = {(uid, arm) for uid in items for arm in ARMS}
    if requests.keys() != expected:
        raise ValueError(f"Missing {len(expected - requests.keys())} required quality rows")
    gate_ids = {uid for uid, _ in controls}
    if (gate_ids != set(terminal["gates"]) or set(gates["comparisons"]) != gate_ids
            or Counter(items[uid]["stratum"] for uid in gate_ids) != {"small": 1, "guard": 1}
            or controls.keys() != {(uid, arm) for uid in gate_ids for arm in GATE_ARMS}):
        raise ValueError("Expected all stock/materialized identity controls for two parents")
    for uid in gate_ids:
        for arm in ("native", "source"):
            a, b = controls[uid, arm], controls[uid, f"raw_{arm}"]
            flags = gates["comparisons"][uid][arm]
            if any(a[key] != b[key] or flags[key] is not True for key in IDENTITY_FIELDS):
                raise ValueError(f"Raw/materialized identity failed: {uid}/{arm}")
    counts = {"qa": len(requests), "gate": len(controls)}
    if terminal["counts"] != counts or terminal["expected_counts"] != counts or gates["passed"] is not True:
        raise ValueError("Worker terminal counts or identity gates disagree with the ledger")
    return requests, counts


def certify_metrics(items, requests, metrics):
    results = []
    for uid, item in items.items():
        answers, scores, truncated = {}, {}, {}
        for arm in ARMS:
            rec = requests[uid, arm]
            response = rec["answer"]
            answers[arm], truncated[arm] = response, rec["truncated"]
            scores[arm] = {
                "lexical_exact": exact(response) == exact(item["gold"]),
                "vqa_consensus": metrics.score("TextVQA_VAL", response, {"answers": item["answers"]})["raw_score"],
            }
        results.append({"id": uid, "parent": item["parent"], "stratum": item["stratum"],
                        "glyph_height_native": item["glyph_height_native"], "gold": item["gold"],
                        "answers": answers, "scores": scores, "truncated": truncated,
                        "visual_k": {arm: requests[uid, arm]["visual_k"] for arm in ARMS}})
    return results


def compare(rows, metric, left, right):
    winners = [row["scores"][left][metric] for row in rows]
    baseline = [row["scores"][right][metric] for row in rows]
    comparison = paired(winners, baseline)
    comparison["strict_repairs"] = sum(a >= 1 - EPS and b <= EPS for a, b in zip(winners, baseline))
    comparison["strict_breaks"] = sum(a <= EPS and b >= 1 - EPS for a, b in zip(winners, baseline))
    comparison["strict_net"] = comparison["strict_repairs"] - comparison["strict_breaks"]
    return comparison


def partition_repairs(rows, metric):
    group = Counter()
    for row in rows:
        native, same, source = (row["scores"][arm][metric] for arm in ARMS)
        if native > EPS:
            continue
        if same >= 1 - EPS:
            group["both" if source >= 1 - EPS else "same_pixels_only"] += 1
        else:
            group["source_only" if source >= 1 - EPS else "neither"] += 1
    return {key: group[key] for key in ("same_pixels_only", "source_only", "both", "neither")}


def summarize(rows):
    summary = {"parents": len(rows)}
    for metric in METRICS:
        values = {arm: [row["scores"][arm][metric] for row in rows] for arm in ARMS}
        summary[metric] = {
            "scores": {arm: (float(np.mean(arm_values)) if rows else None)
                       for arm, arm_values in values.items()},
            "strict_repair_partition_from_native_zero": partition_repairs(rows, metric),
        }
        if rows:
            summary[metric]["contrasts"] = {f"{left}_minus_{right}": compare(rows, metric, left, right)
                                             for left, right in CONTRASTS}
    summary["empty_answers"] = {arm: sum(not row["answers"][arm].strip() for row in rows) for arm in ARMS}
    summary["truncated"] = {arm: sum(row["truncated"][arm] for row in rows) for arm in ARMS}
    return summary


def decision(small):
    out = {}
    for name, contrast in (("readout", "same_pixels_minus_native"), ("sampling", "source_minus_same_pixels")):
        result = small["lexical_exact"]["contrasts"][contrast]
        passed = result["strict_net"] >= 3 and result["strict_repairs"] >= 4
        out[name] = {"passes_pilot_gate": passed, "lexical_net": result["strict_net"],
                     "lexical_repairs": result["strict_repairs"], "lexical_breaks": result["strict_breaks"],
                     "consensus_delta_pp": small["vqa_consensus"]["contrasts"][contrast]["delta_pp"]}
    return out


def height_name(low, high):
    return f"[{low},{high})" if math.isfinite(high) else f"[{low},∞)"


def format_delta(comparison):
    low, high = comparison["ci95_pp"]
    return (f"{comparison['delta_pp']:+.2f} pp [{low:+.2f}, {high:+.2f}]，"
            f"{comparison['strict_repairs']} 修复／{comparison['strict_breaks']} 损伤")


def render(result):
    groups = {"all": "全部", "small": "小字", "guard": "保护组"}
    metrics = {"lexical_exact": "TextOCR 字面精确匹配", "vqa_consensus": "原始十票共识"}
    out = ["# 自然 TextVQA 小字读出诊断", "",
           "每张 TextVQA TRAIN 父图保留一道题。原图直升清和同低清像素放大逐图采用相同实际视觉网格。"
           "各臂均完成一次视觉编码。字面匹配使用唯一人工 TextOCR 词条，十票共识使用原始答复和固定评分。",
           "", "## 逐父图配对结果", "",
           "| 分组 | 指标 | 原生 | 同像素放大 | 原图直升 | 同像素放大 − 原生 | 原图直升 − 同像素放大 | 原图直升 − 原生 |",
           "|---|---|---:|---:|---:|---|---|---|"]
    for label, group in result["groups"].items():
        for metric in METRICS:
            row = group[metric]
            values = [f"{row['scores'][arm]:.2%}" for arm in ARMS]
            deltas = [format_delta(row["contrasts"][f"{a}_minus_{b}"]) for a, b in CONTRASTS]
            out.append(f"| {groups[label]} ({group['parents']}) | {metrics[metric]} | "
                       + " | ".join(values + deltas) + " |")
    out.extend(["", "区间为父图配对 bootstrap 的 95% 区间。十票共识严格修复和损伤使用零分与满分互转。",
                "", "## 原生零分题的修复分布", "",
                "| 分组 | 指标 | 仅同像素放大修复 | 仅原图直升修复 | 均修复 | 均未满分 |",
                "|---|---|---:|---:|---:|---:|"])
    for label, group in result["groups"].items():
        for metric in METRICS:
            partition = group[metric]["strict_repair_partition_from_native_zero"]
            out.append(f"| {groups[label]} | {metrics[metric]} | "
                       + " | ".join(str(value) for value in partition.values()) + " |")
    out.extend(["", "## 按原生实际字高", "",
                "| 估计字高（像素） | 父图数 | 原生精确／共识 | 同像素放大精确／共识 | 原图直升精确／共识 |",
                "|---|---:|---:|---:|---:|"])
    for label, group in result["glyph_height_px"].items():
        values = [f"{group['lexical_exact']['scores'][arm]:.2%}／{group['vqa_consensus']['scores'][arm]:.2%}"
                  for arm in ARMS] if group["parents"] else ["—"] * len(ARMS)
        out.append(f"| {label} | {group['parents']} | " + " | ".join(values) + " |")
    out.extend(["", "## 机制分流", ""])
    for name, label in (("readout", "同低清像素放大"), ("sampling", "原图直升相对同像素放大")):
        info = result["triage"][name]
        outcome = "达到预设继续门槛" if info["passes_pilot_gate"] else "未达到预设继续门槛"
        out.append(f"- {label}在小字组严格修复 {info['lexical_repairs']} 题，损伤 {info['lexical_breaks']} 题，"
                   f"净增 {info['lexical_net']:+d} 题，十票共识变化 {info['consensus_delta_pp']:+.2f} pp。{outcome}。")
    out.extend(["", "这组题单独衡量小字机制。原图直升与同像素放大使用不同重采样路径，"
                "该差值衡量这两种输入下的模型表现。配对区间与分流门槛仅用于本试验。",
                "", "[逐请求账本](../requests.jsonl) · [逐题分数](parents.json) · [结构化汇总](report.json)"])
    return "\n".join(out) + "\n"


def analyze(run):
    manifest = run / "data/manifest.json"
    manifest_digest = sha(manifest)
    items = read_roster(manifest)
    terminal = read(run / "status.json")
    if (terminal["stage"] != "complete" or terminal["manifest_sha256"] != manifest_digest
            or terminal["completed_parents"] != len(items) or terminal["strata"] != STRATUM_COUNTS):
        raise ValueError("Inference is incomplete or bound to a different manifest")
    requests, counts = read_requests(run, items, terminal, read(run / "gpu_gates.json"))
    metrics = official_metrics()
    rows = certify_metrics(items, requests, metrics)
    groups = {"all": summarize(rows)}
    groups.update({label: summarize([row for row in rows if row["stratum"] == label]) for label in STRATUM_COUNTS})
    heights = {height_name(low, high): summarize([row for row in rows if low <= row["glyph_height_native"] < high])
               for low, high in HEIGHT_BINS}
    result = {"ledger_counts": counts, "manifest_sha256": manifest_digest, "groups": groups,
              "glyph_height_px": heights, "triage": decision(groups["small"]),
              "official_metric_source": metrics.metadata}
    out = run / "analysis"
    save(out / "parents.json", rows)
    save(out / "report.json", result)
    (out / "report.md").write_text(render(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    result = analyze(parser.parse_args().run_dir.resolve())
    print(json.dumps({"ledger_counts": result["ledger_counts"], "triage": result["triage"]}), flush=True)
