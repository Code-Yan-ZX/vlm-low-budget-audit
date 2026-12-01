"""Score bidirectional digit swaps from the completed native Qwen ledger."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from scripts.rres_patch_alignment.report import normalize_field, paired
from scripts.rres_repair.common import read, save, verify_freeze


ARMS = ("low_clean", "high_clean", "low_target", "high_target", "high_coarse", "high_offtarget")
PATCHES = ARMS[2:]
CONTRASTS = (("high_target", "high_coarse"), ("high_target", "high_offtarget"),
             ("high_target", "low_target"), ("high_clean", "low_clean"))


def load_ledger(run, items, stage, status, freeze_digest):
    if status["stage"] != "inference_complete":
        raise ValueError("The mechanism experiment is unfinished")
    qa = {}
    with closing(sqlite3.connect((run / "requests.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")
        metadata = {key: json.loads(value) for key, value in db.execute("SELECT key,value FROM metadata")}
        if metadata["freeze_sha256"] != freeze_digest:
            raise ValueError("Ledger does not belong to the frozen execution")
        counters = dict(db.execute("SELECT kind,count(*) FROM records GROUP BY kind"))
        tries = dict(db.execute("SELECT status,count(*) FROM attempts GROUP BY status"))
        for rid, kind, uid, dataset, parent, arm, repeat, cap, body in db.execute(
            "SELECT record_id,kind,id,dataset,parent,arm,repeat,cap,payload_json FROM records ORDER BY record_id"
        ):
            item = items[uid]
            row = json.loads(body)
            if (not 0 < row["generated_tokens"] <= cap or len(row["output_token_ids"]) != row["generated_tokens"]
                    or row["status"] != "complete" or row["deadline_exceeded_on_return"]
                    or row["vision_calls"] != 1 or not row["runtime_integrity"]
                    or not all(row["runtime_integrity"].values())):
                raise ValueError(f"Request failed native integrity checks: {kind}/{uid}/{arm}")
            if kind != "qa":
                if kind not in {"gate", "cache_replay"}:
                    raise ValueError(f"Unexpected qualified request {kind}")
                continue
            view = item["views"]["center_a" if arm.startswith("low_") else "upsample"]
            width, height = view["wh"]
            if (arm not in ARMS or repeat != 0 or row["force_length"] or cap != stage["natural_cap"]
                    or dataset != item["dataset"] or parent != item["parent"] or row["id"] != uid
                    or row["dataset"] != dataset or row["parent"] != parent or row["prompt"] != item["prompt"]
                    or row["rgb_sha256"] != view["rgb_sha256"] or row["image_grid_thw"] != [[1, height//14, width//14]]
                    or row["actual_keep_tokens"] != width*height//784 or row["arm"] != arm):
                raise ValueError(f"Wrong action or input identity: {uid}/{arm}")
            qa[uid, arm] = row | {"record_id": rid}
    required = {(uid, arm) for uid in items for arm in ARMS}
    completed = {kind: count for kind, count in counters.items() if kind != "cache_replay"}
    if qa.keys() != required or counters != status["counts"] or completed != stage["expected_counts"]:
        raise ValueError(f"Missing or extra qualified requests: {counters}")
    return qa, counters, tries


def evaluate_families(families, targets, qa):
    by_cohort = defaultdict(list)
    for (cohort, parent), pair in families.items():
        if pair.keys() != {"a", "b"}:
            raise ValueError(f"Unexpected edited variants for {parent}")
        uids = pair["a"], pair["b"]
        gold = tuple(normalize_field(targets[uid]["exact_answer"]) for uid in uids)
        if len(gold[0]) != len(gold[1]) or sum(a != b for a, b in zip(*gold)) != 1:
            raise ValueError(f"Expected a single character change: {parent}")
        prediction = {arm: tuple(normalize_field(qa[uid, arm]["text"]) for uid in uids) for arm in ARMS}
        clean = {arm: prediction[arm] == gold for arm in ARMS[:2]}
        switched = {}
        for arm in PATCHES:
            level = "low_clean" if arm.startswith("low_") else "high_clean"
            directions = [answer == donor and answer != original for answer, donor, original in
                          zip(prediction[arm], reversed(gold), prediction[level])]
            switched[arm] = {"a_to_b": directions[0], "b_to_a": directions[1], "both": all(directions),
                             "strict": clean[level] and all(directions)}
        by_cohort[cohort].append({"parent": parent, "ids": uids, "target": gold, "predictions": prediction,
                                  "clean": clean, "switched": switched})
    return by_cohort


def sanity_check_transplants(qa, items, families):
    def matches_receipt(receipt, clean):
        return (receipt.get("replayed_from_record_id", receipt["record_id"]) == clean["record_id"]
                and receipt["visual_sha256"] == clean["native_visual_sha256"]
                and receipt["rgb_sha256"] == clean["rgb_sha256"])

    ratios = defaultdict(list)
    degeneracies = 0
    for (uid, arm), row in qa.items():
        item = items[uid]
        level = "low" if arm.startswith("low_") else "high"
        if arm not in PATCHES:
            if row["sent_visual_sha256"] != row["native_visual_sha256"]:
                raise ValueError(f"Clean embedding changed: {uid}/{arm}")
            continue
        pair = families[item["cohort"], item["parent"]]
        donor = pair["b" if item["variant"] == "a" else "a"]
        reference, other_reference = qa[uid, f"{level}_clean"], qa[donor, f"{level}_clean"]
        details = row["transplant"]
        region = "offtarget" if arm == "high_offtarget" else "target"
        if (row["native_visual_sha256"] != reference["native_visual_sha256"]
                or not matches_receipt(details["raw_receiver_clean"], reference)
                or not matches_receipt(details["cached_donor"], other_reference)
                or details["box_xyxy"] != item[f"token_boxes_{level}"][region]
                or details["region_desired_sha256"] != details["region_after_sha256"]
                or not (details["region_unchanged"] and details["region_replacement_exact"])
                or any(row[key] != reference[key] for key in ("input_ids_sha256", "rendered_prompt", "image_grid_thw"))):
            raise ValueError(f"Native feature or replacement provenance changed: {uid}/{arm}")
        if arm == "high_coarse":
            low_a, low_b = qa[uid, "low_clean"], qa[donor, "low_clean"]
            if (not matches_receipt(details["coarse_low_sources"]["receiver"], low_a)
                    or not matches_receipt(details["coarse_low_sources"]["donor"], low_b)):
                raise ValueError(f"Incorrect matched low-scale residual provenance: {uid}")
            degeneracies += int(details["coarse_rms_degenerate"])
        ratio = details["realized_to_high_target_rms_ratio"]
        if ratio is not None:
            ratios[arm].append(ratio)
    return {"degenerate_coarse_requests": degeneracies,
            "rms_ratios_to_high_target": {arm: {"n": len(values), "min": min(values),
                                                 "median": float(np.median(values)), "max": max(values),
                                                 "outside_2pct": sum(abs(value - 1) > .02 for value in values)}
                                          for arm, values in ratios.items()}}


def summarize(by_cohort):
    result = {}
    for cohort, families in by_cohort.items():
        strict = {arm: [family["switched"][arm]["strict"] for family in families] for arm in PATCHES}
        clean = {arm: [family["clean"][arm] for family in families] for arm in ARMS[:2]}
        values = strict | clean
        result[cohort] = {
            "families": len(families), "clean_both_correct": {arm: sum(score) for arm, score in clean.items()},
            "clean_both_scales_correct": sum(a and b for a, b in zip(*clean.values())),
            "switched": {arm: {kind: sum(family["switched"][arm][kind] for family in families)
                                for kind in ("a_to_b", "b_to_a", "both", "strict")} for arm in PATCHES},
            "comparisons": {f"{left}_minus_{right}": paired(values[left], values[right])
                            for left, right in CONTRASTS},
        }
    fresh = result["fresh"]["comparisons"]
    delta = fresh["high_target_minus_high_coarse"]
    spatial = fresh["high_target_minus_high_offtarget"]
    return result, delta["delta_pp"] >= 10 and delta["ci95_pp"][0] > 0 and spatial["ci95_pp"][0] > 0


def render(result):
    title = {"low_target": "低清目标替换", "high_target": "放大目标替换",
             "high_coarse": "放大序列中的低清差值", "high_offtarget": "放大错位替换"}
    out = ["# R-res 同像素跨尺度字符替换", "",
           f"本轮继续门槛 **{'通过' if result['qualified'] else '未通过'}**。主比较为新图上的两种同预算细网格局部替换。"]
    for cohort, label in (("fresh", "新父图"), ("prior", "已接触父图")):
        records = result["cohorts"][cohort]
        clean = records["clean_both_correct"]
        out.extend(["", f"## {label}", "",
                    f"{records['families']} 个单数字编辑对。原始双版全对数为低清 {clean['low_clean']}、放大 {clean['high_clean']}。",
                    "", "| 条件 | A→B | B→A | 双向改答 | 双向改答且干净双版都正确 |",
                    "|---|---:|---:|---:|---:|"])
        for arm, counts in records["switched"].items():
            out.append(f"| {title[arm]} | {counts['a_to_b']} | {counts['b_to_a']} | {counts['both']} | {counts['strict']} |")
        out.extend(["", "| 严格比较 | 差值（百分点） | 95% 父图配对区间 | 提分／掉分 |",
                    "|---|---:|---:|---:|"])
        for left, right in CONTRASTS:
            effect = records["comparisons"][f"{left}_minus_{right}"]
            low, high = effect["ci95_pp"]
            if left.endswith("clean"):
                description = "放大 − 低清的干净双版正确率"
            else:
                description = f"{title[left]} − {title[right]}"
            out.append(f"| {description} | {effect['delta_pp']:+.2f} | [{low:+.2f}, {high:+.2f}] | "
                       f"{effect['gain']}／{effect['loss']} |")
    out.extend(["", "替换使用同一父图另一数字版在前面请求中取得的特征。放大条件间共享高分辨率序列和位置。"
                "错位条件替换等形区域，实际特征变化量见记录。实验在重绘字段上衡量机制，部署质效需要单独比较。",
                f"共核对 {result['ledger_counts']['qa']} 条自由答复，每条一次实际视觉编码。"
                f"匹配低清差值的退化剂量为 {result['perturbation']['degenerate_coarse_requests']} 条。",
                "", "[逐次原始账本](../requests.sqlite) · [逐父图结果](families.json) · [结构化统计](report.json)"])
    return "\n".join(out) + "\n"


def analyze(run):
    digest = verify_freeze(run)
    manifest = read(run / "data/manifest.json")
    stage = read(run / "stage.json")
    targets = read(run / "data/targets_private.json")["targets"]
    items = {item["id"]: item for item in manifest["items"]}
    if len(items) != 192 or items.keys() != targets.keys():
        raise ValueError("Frozen panel and targets disagree")
    qa, counts, attempts = load_ledger(run, items, stage, read(run / "status.json"), digest)
    families = defaultdict(dict)
    for uid, item in items.items():
        versions = families[item["cohort"], item["parent"]]
        if item["variant"] in versions:
            raise ValueError(f"Duplicate family view: {uid}")
        versions[item["variant"]] = uid
    output = evaluate_families(families, targets, qa)
    if {cohort: len(family) for cohort, family in output.items()} != {"prior": 48, "fresh": 48}:
        raise ValueError("The panel does not match the preregistered cohort sizes")
    cohort_metrics, qualified = summarize(output)
    checks = read(run / "gpu_gates.json")
    if set(checks) != set(stage["gate_parents"]) or any(
        per_side.keys() != {"a", "b"} or not all(flags and all(flags.values()) for flags in per_side.values())
        for per_side in checks.values()
    ):
        raise ValueError("Visual interface identity gate did not pass")
    result = {"freeze_sha256": digest, "qualified": qualified, "cohorts": cohort_metrics,
              "ledger_counts": counts, "attempts": attempts,
              "perturbation": sanity_check_transplants(qa, items, families),
              "empty": sum(not row["text"].strip() for row in qa.values()),
              "truncated": sum(row["truncated"] for row in qa.values())}
    destination = run / "analysis"
    save(destination / "families.json", output)
    save(destination / "report.json", result)
    (destination / "report.md").write_text(render(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    report = analyze(parser.parse_args().run_dir.resolve())
    print(json.dumps({"qualified": report["qualified"], "ledger_counts": report["ledger_counts"]}), flush=True)
