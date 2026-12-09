"""Independently score source-residual projection and its matched-dose controls."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_auto_roi.analyze import exact
from scripts.rres_natural_readout.report import METRICS, STRATUM_COUNTS, compare, format_delta, read_roster
from scripts.rres_repair.common import read, save, sha


OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
REFERENCE = OUTPUTS / "rres_natural_readout" / "run_20261202"
ARMS = ("native", "aligned", "shuffle", "sharpen")
CONTROLS = ("shuffle", "sharpen")
CONTRASTS = tuple(("aligned", arm) for arm in ("native", *CONTROLS))
GATES = {"small": {"native", "zero_aligned", "aligned", "shuffle"},
         "guard": {"native", "zero_aligned", "aligned", "sharpen"}}
RMS_TOLERANCE = .01
REPLAY_FIELDS = ("answer", "token_ids", "input_ids_sha256", "grid_thw", "visual_k", "pixel_sha256",
                 "first_logits_sha256", "final_merger_sha256")
GATE_IDENTITY_FIELDS = (*REPLAY_FIELDS, "vision_calls", "image_slots", "pixel_values_shape", "runtime",
                        "runtime_integrity", "prefill_cache_length_before")


def checks_for_row(row, item, cap):
    view = item["views"]["native"]
    grid = view["grid"]
    patch = row["patch_receipt"]
    arm = row["arm"]
    operator = row["operator_receipt"]
    high = item["views"]["source"]["grid"]
    high_rows = high[1] * high[2]
    return {
        "completed": row["status"] == "complete" and isinstance(row["answer"], str),
        "frozen_parent": row["parent"] == item["parent"] and row["stratum"] == item["stratum"],
        "frozen_prompt": row["prompt"] == item["prompt"],
        "single_visual_pass": row["vision_calls"] == row["image_slots"] == patch["patch_calls"] == 1,
        "native_grid": row["grid_thw"] == [grid] and row["visual_k"] == grid[1] * grid[2] // 4,
        "native_rgb": row["pixel_sha256"] == view["rgb_sha256"] and row["source_sha256"] == view["sha256"],
        "native_cache": row["prefill_cache_length_before"] == 0 and bool(row["runtime_integrity"])
                        and all(row["runtime_integrity"].values()),
        "generation_cap": 0 < row["generated_tokens"] == len(row["token_ids"]) <= cap
                          and (row["kind"] != "gate" or row["generated_tokens"] == cap),
        "retained_trace": all(isinstance(row[key], str) and row[key] for key in
                              ("input_ids_sha256", "first_logits_sha256", "final_merger_sha256")),
        "patch_hashes": all(isinstance(patch[key], str) and patch[key] for key in ("before_sha256", "after_sha256")),
        "native_patch_shape": row["pixel_values_shape"][0] == patch["patch_shape"][0] == grid[1] * grid[2]
                              and len(patch["patch_shape"]) == 2 and patch["patch_dtype"] == "torch.bfloat16",
        "finite_patch_rms": all(isinstance(patch[key], (float, int)) and math.isfinite(patch[key]) and patch[key] >= 0
                                for key in ("requested_delta_rms", "actual_delta_rms")),
        "operator_inputs": (operator is None if arm == "native" else
                            isinstance(operator, dict) and operator["mode"] == arm.removeprefix("zero_")
                            and operator["native_grid"] == grid and operator["high_grid"] == high
                            and operator["rgb_sha256"] == {name: item["views"][name]["rgb_sha256"]
                                                            for name in ("same_pixels", "source")}
                            and operator["projection_calls"] == 1
                            and operator["projection_input_rows"] == (2 if arm == "sharpen" else 1) * high_rows),
    }


def read_requests(run, items, terminal, gate_file):
    quality, gates = {}, {}
    with (run / "requests.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            uid, arm, kind = (row[key] for key in ("id", "arm", "kind"))
            if uid not in items or kind not in ("gate", "qa"):
                raise ValueError(f"Unexpected request: {uid}/{kind}/{arm}")
            item = items[uid]
            if arm not in (ARMS if kind == "qa" else GATES[item["stratum"]]):
                raise ValueError(f"Unexpected arm: {uid}/{kind}/{arm}")
            cap = 1 if kind == "gate" else terminal["max_new_tokens"]
            bad = [name for name, passed in checks_for_row(row, item, cap).items() if not passed]
            if bad:
                raise ValueError(f"Request integrity failed: {uid}/{kind}/{arm}/{bad}")
            ledger = quality if kind == "qa" else gates
            if (uid, arm) in ledger:
                raise ValueError(f"Duplicate measured request: {uid}/{kind}/{arm}")
            ledger[uid, arm] = row
    if quality.keys() != {(uid, arm) for uid in items for arm in ARMS}:
        raise ValueError("Missing at least one frozen parent/QA arm")

    gate_ids = {uid for uid, _ in gates}
    if (gate_ids != set(terminal["gates"]) or set(gate_file["comparisons"]) != gate_ids
            or Counter(items[uid]["stratum"] for uid in gate_ids) != {"small": 1, "guard": 1}
            or gates.keys() != {(uid, a) for uid in gate_ids for a in GATES[items[uid]["stratum"]]}):
        raise ValueError("The two separate gate parents or their expected arms do not match")
    audit = {}
    for uid in sorted(gate_ids):
        stock, noop = (gates[uid, arm] for arm in ("native", "zero_aligned"))
        zero_checks = {key: stock[key] == noop[key] for key in GATE_IDENTITY_FIELDS}
        for key in ("before_sha256", "after_sha256", "patch_dtype"):
            zero_checks[key] = stock["patch_receipt"][key] == noop["patch_receipt"][key]
        zero_checks["zero_requested_and_applied"] = (noop["patch_receipt"]["requested_delta_rms"] == 0
                                                    and noop["patch_receipt"]["actual_delta_rms"] == 0)
        control_arm = next(arm for arm in CONTROLS if (uid, arm) in gates)
        active, control = (gates[uid, arm] for arm in ("aligned", control_arm))
        active_checks = {}
        for row in (active, control):
            patch = row["patch_receipt"]
            active_checks[row["arm"]] = {
                "nonzero": patch["actual_delta_rms"] > 0 and patch["changed_patch_rows"] > 0,
                "patch_changes": patch["before_sha256"] == stock["patch_receipt"]["before_sha256"] != patch["after_sha256"],
                "output_changes": stock["final_merger_sha256"] != row["final_merger_sha256"],
            }
        dose = compare_dose(control, active)
        audit[uid] = {"zero_identity": zero_checks, "active_identity": active_checks,
                      "control": control_arm, "control_rms": dose}
        receipt = gate_file["comparisons"][uid]
        if (not all(zero_checks.values()) or not all(all(values.values()) for values in active_checks.values())
                or receipt["passed"] is not True or not all(receipt["zero_identity"].values())
                or receipt["control"] != control_arm or receipt["control_to_aligned_actual_rms"] != dose["ratio"]
                or any(receipt["active"][row["arm"]] != row["patch_receipt"] for row in (active, control))):
            raise ValueError(f"Real zero/active intervention gate failed: {uid}")
    counts = {"qa": len(quality), "gate": len(gates)}
    if counts != terminal["counts"] or counts != terminal["expected_counts"] or gate_file["passed"] is not True:
        raise ValueError("Ledger counts or independent identity gates disagree with the terminal state")
    return quality, counts, audit


def read_reference(reference, items, digest):
    prior_manifest = reference / "data/manifest.json"
    prior_status = read(reference / "status.json")
    if (prior_status["stage"] != "complete" or prior_status["manifest_sha256"] != digest
            or sha(prior_manifest) != digest or prior_status["counts"].get("qa") != 3 * len(items)):
        raise ValueError("Prior complete natural inference does not match the same frozen manifest")
    requests = {}
    with (reference / "requests.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["kind"] == "qa" and row["arm"] == "native":
                uid = row["id"]
                if (uid not in items or uid in requests or row["status"] != "complete"
                        or row["parent"] != items[uid]["parent"]):
                    raise ValueError(f"Invalid prior native QA: {uid}")
                requests[uid] = row
    if requests.keys() != items.keys():
        raise ValueError("Prior native requests do not cover precisely the present parents")
    return requests


def compare_dose(control, aligned):
    candidate, target = (row["patch_receipt"]["actual_delta_rms"] for row in (control, aligned))
    ratio = candidate / target if target > 0 else None
    nominal = control["operator_receipt"]["max_nominal_row_relative_error"]
    # Two zero-dose actions contribute no meaningful matched comparison.
    return {"aligned_actual_rms": target, "control_actual_rms": candidate,
            "ratio": ratio, "max_nominal_row_relative_error": nominal,
            "nominal_patchwise_matched": 0 <= nominal <= RMS_TOLERANCE,
            "matched_nonzero": bool(ratio is not None and candidate > 0 and abs(ratio - 1) <= RMS_TOLERANCE)}


def score_requests(items, quality, reference, metrics):
    rows = []
    for uid, item in items.items():
        answers, scores, truncated, patches = {}, {}, {}, {}
        native = quality[uid, "native"]
        aligned = quality[uid, "aligned"]
        for arm in ARMS:
            row = quality[uid, arm]
            response = row["answer"]
            answers[arm], truncated[arm], patches[arm] = response, row["truncated"], row["patch_receipt"]
            scores[arm] = {"lexical_exact": exact(response) == exact(item["gold"]),
                           "vqa_consensus": metrics.score("TextVQA_VAL", response,
                                                         {"answers": item["answers"]})["raw_score"]}
        replay = {key: {"reference": reference[uid][key], "current": native[key]} for key in REPLAY_FIELDS
                  if reference[uid][key] != native[key]}
        stock = patches["native"]
        stock_unchanged = (stock["before_sha256"] == stock["after_sha256"]
                           and stock["actual_delta_rms"] == stock["requested_delta_rms"] == 0)
        patch_source_identity = all(patch["before_sha256"] == stock["before_sha256"]
                                    and patch["patch_dtype"] == stock["patch_dtype"] for patch in patches.values())
        rows.append({"id": uid, "parent": item["parent"], "stratum": item["stratum"],
                     "glyph_height_native": item["glyph_height_native"], "answers": answers, "scores": scores,
                     "truncated": truncated, "visual_k": native["visual_k"], "stock_replay_mismatches": replay,
                     "stock_projection_unchanged": stock_unchanged, "patch_source_identity": patch_source_identity,
                     "patch_receipts": patches,
                     "operator_receipts": {arm: quality[uid, arm].get("operator_receipt") for arm in ARMS},
                     "dose_matching": {arm: compare_dose(quality[uid, arm], aligned) for arm in CONTROLS}})
    return rows


def summarize(rows):
    summary = {"parents": len(rows), "truncated": {arm: sum(row["truncated"][arm] for row in rows) for arm in ARMS},
               "empty": {arm: sum(not row["answers"][arm].strip() for row in rows) for arm in ARMS}}
    for metric in METRICS:
        points = {arm: [row["scores"][arm][metric] for row in rows] for arm in ARMS}
        summary[metric] = {"scores": {arm: float(np.mean(values)) for arm, values in points.items()},
                           "contrasts": {f"{a}_minus_{b}": compare(rows, metric, a, b) for a, b in CONTRASTS}}
    doses = {}
    summary["dose"] = doses
    for arm in CONTROLS:
        receipts = [row["dose_matching"][arm] for row in rows]
        ratios = [receipt["ratio"] for receipt in receipts if receipt["ratio"] is not None]
        matched = [row for row in rows if row["dose_matching"][arm]["matched_nonzero"]]
        doses[arm] = {"matched_nonzero": len(matched), "unmatched": len(rows) - len(matched),
                      "nominal_patchwise_unmatched": sum(not receipt["nominal_patchwise_matched"] for receipt in receipts),
                      "max_nominal_row_relative_error": max(receipt["max_nominal_row_relative_error"] for receipt in receipts),
                      "ratio_min_max": [min(ratios), max(ratios)] if ratios else None,
                      "ratio_median": float(np.median(ratios)) if ratios else None,
                      "unmatched_parent_ids": [row["id"] for row in rows if not row["dose_matching"][arm]["matched_nonzero"]],
                      "matched_subset_lexical_contrast": compare(matched, "lexical_exact", "aligned", arm) if matched else None}
    return summary


def decision(groups, rows, gate_audit):
    small = groups["small"]
    lexical = small["lexical_exact"]["contrasts"]
    native = lexical["aligned_minus_native"]
    passed_native = native["strict_repairs"] >= 4 and native["strict_net"] >= 3
    passed_controls = all(lexical[f"aligned_minus_{arm}"]["strict_net"] > 0 for arm in CONTROLS)
    native_exact = all(not row["stock_replay_mismatches"] and row["stock_projection_unchanged"] for row in rows)
    same_patch_inputs = all(row["patch_source_identity"] for row in rows)
    comparable = (all(small["dose"][arm]["unmatched"] == small["dose"][arm]["nominal_patchwise_unmatched"] == 0
                      for arm in CONTROLS)
                  and all(row["control_rms"]["matched_nonzero"] and row["control_rms"]["nominal_patchwise_matched"]
                          for row in gate_audit.values()))
    if not native_exact or not same_patch_inputs:
        outcome = "hold_native_identity"
    elif not comparable:
        outcome = "hold_control_comparability"
    elif passed_native and passed_controls:
        outcome = "continue_mechanism_only"
    else:
        outcome = "stop_this_projection"
    return {"outcome": outcome, "passes_small_repair_threshold": passed_native,
            "positive_net_against_both_controls": passed_controls, "strict_native_replay_and_zero_patch": native_exact,
            "same_patch_inputs": same_patch_inputs, "small_and_gate_doses_comparable": comparable,
            "descriptive_small_lexical_ranking": sorted(ARMS, key=small["lexical_exact"]["scores"].get, reverse=True)}


def render(result):
    groups = {"all": "全部", "small": "小字", "guard": "保护组"}
    labels = {"lexical_exact": "TextOCR 字面精确匹配", "vqa_consensus": "原始十票共识"}
    lines = ["# 低视觉预算的原图 patch 投影诊断", "",
             "固定复用已接触的 128 张真实父图及原题。所有条件使用相同的原生 R-res 视觉网格及一次视觉编码。"
             "这里的质量和机制结果限于这批父图和算子。", "",
             "| 分组 | 指标 | 原生 | 对齐残差 | 空间打乱 | 低清锐化 | 对齐 − 原生 | 对齐 − 打乱 | 对齐 − 锐化 |",
             "|---|---|---:|---:|---:|---:|---|---|---|"]
    for group, report in result["groups"].items():
        for metric in METRICS:
            row = report[metric]
            values = [f"{row['scores'][name]:.2%}" for name in ARMS]
            differences = [format_delta(row["contrasts"][f"{a}_minus_{b}"]) for a, b in CONTRASTS]
            lines.append(f"| {groups[group]} ({report['parents']}) | {labels[metric]} | "
                         + " | ".join(values + differences) + " |")
    decision_labels = {"hold_native_identity": "原生重放或各臂投影输入有差异，保留逐题结果并暂缓归因。",
                       "hold_control_comparability": "对照未满足实加剂量可比性，保留逐题结果并暂缓归因。",
                       "continue_mechanism_only": "小字组达到预设机制门槛，可在新图上继续检验。",
                       "stop_this_projection": "本配置未达到预设机制门槛。"}
    lines.extend(["", "区间按父图配对重采样。共识表中的严格修复／损伤计零分与满分之间的变化。", "",
                  "## 机制判断", "", decision_labels[result["decision"]["outcome"]], ""])
    for arm, label in (("shuffle", "空间打乱"), ("sharpen", "低清锐化")):
        dose = result["groups"]["small"]["dose"][arm]
        lines.append(f"- {label}小字组 {dose['matched_nonzero']}/{result['groups']['small']['parents']} 次实加 RMS"
                     f" 与对齐残差相差不超过 {RMS_TOLERANCE:.0%}。")
    lines.extend([f"- {result['stock_replay']['n_disagree']} 道原生题与既有记录出现处理器、视觉向量、logits、"
                  "token 或文本差异。", "", "[逐请求账本](../requests.jsonl) · [逐题评分、变更及剂量](parents.json)"
                  " · [结构化汇总](report.json)"])
    return "\n".join(lines) + "\n"


def analyze(run, manifest, reference):
    digest = sha(manifest)
    items = read_roster(manifest)
    terminal = read(run / "status.json")
    if (terminal["stage"] != "complete" or terminal["manifest_sha256"] != digest
            or terminal["strata"] != STRATUM_COUNTS or terminal["completed_parents"] != len(items)):
        raise ValueError("Paired inference is incomplete or bound to a different frozen roster")
    quality, counts, audit = read_requests(run, items, terminal, read(run / "gpu_gates.json"))
    prior = read_reference(reference, items, digest)
    metrics = official_metrics()
    rows = score_requests(items, quality, prior, metrics)
    groups = {"all": summarize(rows)}
    groups.update({group: summarize([row for row in rows if row["stratum"] == group]) for group in STRATUM_COUNTS})
    replay = {row["id"]: row["stock_replay_mismatches"] for row in rows if row["stock_replay_mismatches"]}
    result = {"scope": "mechanism on exposed natural data, no deployment timing or independent confirmation",
              "ledger_counts": counts, "manifest_sha256": digest, "groups": groups,
              "gate_audit": audit, "stock_replay": {"n_disagree": len(replay), "mismatches": replay},
              "decision": decision(groups, rows, audit), "official_metric_source": metrics.metadata,
              "inputs_sha256": {str(path): sha(path) for path in (run / "requests.jsonl", run / "status.json",
                                                                  run / "gpu_gates.json", reference / "requests.jsonl")}}
    out = run / "analysis"
    save(out / "parents.json", rows)
    save(out / "report.json", result)
    (out / "report.md").write_text(render(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    reference = args.reference.resolve()
    result = analyze(args.run_dir.resolve(), (args.manifest or (reference / "data/manifest.json")).resolve(), reference)
    print(json.dumps({"ledger_counts": result["ledger_counts"], "decision": result["decision"]}), flush=True)
