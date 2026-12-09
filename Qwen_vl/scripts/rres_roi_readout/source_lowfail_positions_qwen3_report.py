"""Audit the Qwen3 four-arm ledger and score the model's own ST-VQA repairs."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from statistics import mean

from scripts.rres_repair.common import read, save, sha
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import source_lowfail_positions_report as positions
from scripts.rres_roi_readout.operational_report import load_rows, require
from scripts.rres_roi_readout.source_lowfail_report import exact
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source


LOW, SOURCE, INSIDE, OUTSIDE = ARMS = worker.ARMS


def audit(run, *, panel_loader=worker.load_panel, require_untruncated=True, layout_reference_arm=LOW):
    run_pin, stage, items, expected, window = panel_loader(run)
    status = read(run / "status.json")
    runtime = read(run / "runtime.json")
    gates = read(run / "gpu_gates.json")
    target_counts = stage["expected_counts"]
    arms = tuple(stage["arms"])
    require(status["stage"] == "complete" and status["counts"] == status["expected_counts"] == target_counts
            and status["freeze_sha256"] == run_pin and status["stage_sha256"] == sha(run / "stage.json")
            and status["study_kind"] == stage["study_kind"] and status["training"] is False
            and status["cpu_packs"] == expected["cpu_packs"] and status["preflight_gpu_requests"] == 0
            and status["completed_parents"] == status["parents"] == len(items)
            and isfinite(status["post_load_seconds"]) and 0 < status["post_load_seconds"] <= stage["post_load_seconds"],
            "Model did not complete the frozen four-arm roster")
    require(all(runtime[key] == value for key, value in expected["runtime"].items())
            and runtime["training"] is False and runtime["dtype"] == "bfloat16"
            and runtime["attn_implementation"] == "sdpa" and runtime["natural_greedy"] is True
            and runtime["max_new_tokens"] == worker.qwen3.CAP
            and runtime["deepstack_visual_indexes"] == expected["qwen3_deepstack_visual_indexes"]
            and not any(runtime["loading_info"].get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
            "Runtime does not bind the four native Qwen3 streams and intact checkpoint")
    metric = load_metric_source(run / "snapshot/metric/source.json", read(run / "freeze.json")["files"])
    ledger = run / "requests.jsonl"
    raw = load_rows(ledger)
    image_slots = stage.get("image_slots", 2)
    schedule = [("gate", uid, arm, repeat) for uid, arm in stage["gate_fixtures"] for repeat in range(2)]
    schedule.extend(("qa", uid, arm, None) for uid, arm in worker.qa_schedule(items, arms))
    require(list(raw) == schedule and len(raw) == sum(target_counts.values()),
            "Qwen3 ledger is incomplete, duplicated or reordered")
    by_id = {item["id"]: item for item in items}
    cpu = {row["id"]: row["arms"] for row in expected["rows"]}
    for kind, uid, arm, repeat in schedule:
        row, witness = raw[kind, uid, arm, repeat], cpu[uid][arm]
        require(row["parent"] == by_id[uid]["parent"] and row["vision_calls"] == 1 and row["image_slots"] == image_slots
                and all(row.get(key) == value for key, value in witness.items())
                and row["prefill_position_ids_sha256"] == witness["cpu_mrope_position_ids_sha256"]
                and row["rope_deltas_sha256"] == witness["cpu_mrope_deltas_sha256"]
                and len(row["donor_streams_sha256"]) == 4 and row["donor_streams_sha256"] == row["consumed_streams_sha256"]
                and row["deepstack_injections_sha256"] == row["consumed_streams_sha256"][1:]
                and row["prefill_cache_length_before"] == 0 and row["prefill_cache_length"] == witness["same_prompt_tokens"]
                and 0 < row["generated_tokens"] == len(row["token_ids"]) == len(row["step_logits_sha256"]) <= worker.qwen3.CAP
                and row["first_logits_sha256"] == row["step_logits_sha256"][0]
                and row["final_cache_length"] == row["prefill_cache_length"] + row["generated_tokens"] - 1
                and (row["truncated"] is False or not require_untruncated and row["generated_tokens"] == worker.qwen3.CAP)
                and isinstance(row["answer"], str),
                f"Qwen3 input, DeepStack use or complete generation differs from the frozen packet at {uid}/{arm}")
    gate_checks = {}
    for uid, arm in stage["gate_fixtures"]:
        first = raw["gate", uid, arm, 0]
        ordinal = worker.qwen3.equal_fields(first, raw["gate", uid, arm, 1], worker.REPLAY)
        main = worker.qwen3.equal_fields(first, raw["qa", uid, arm, None], worker.REPLAY)
        require(all(ordinal.values()) and all(main.values()), f"Non-exact stock repeat at {uid}/{arm}")
        gate_checks[uid] = {"arm": arm, "checks": ordinal}
    require(gates == {"passed": True, "count": target_counts["gate"], "checks": gate_checks},
            "Runtime duplicate gate disagrees with an independent replay audit")
    qa = {uid: {arm: raw["qa", uid, arm, None] for arm in arms} for uid in by_id}
    for uid, arms in qa.items():
        require(all(all(worker.qwen3.equal_fields(arms[layout_reference_arm], row, worker.qwen3.LANGUAGE_LAYOUT).values())
                    for row in arms.values()), f"The frozen matched-K requests did not share language geometry at {uid}")
    proof = {"counts": target_counts, "run_freeze_sha256": run_pin, "ledger_sha256": sha(ledger),
             "manifest_sha256": stage["manifest_sha256"], "processor_report_sha256": stage["processor_report_sha256"],
             "preparation_freeze_sha256": stage["preparation_freeze_sha256"], "runtime_seconds": status["post_load_seconds"],
             "matched_cpu_stock_packs": len(schedule), "all_four_stream_requests": len(schedule),
             "inference_gate_replays": target_counts["gate"],
             "gate_qa_comparisons": len(stage["gate_fixtures"])}
    return items, qa, window, metric, proof


def score(items, qa, window):
    rows = []
    roles = {row["id"]: row["qwen_role"] for row in window}
    for item in items:
        uid, answers = item["id"], item["answers"]
        require(bool(answers) and all(isinstance(alias, str) and alias.strip() for alias in answers),
                f"Missing ST-VQA answer references at {uid}")
        raw = qa[uid]
        predictions = {arm: raw[arm]["answer"] for arm in ARMS}
        rows.append({"id": uid, "parent": item["parent"], "height_band": item["height_band"], "qwen2_5_selection_role": roles[uid],
                     "question": item["question"], "reference_aliases": answers, "predictions": predictions,
                     "anls": {arm: anls(text, answers) for arm, text in predictions.items()},
                     "anls_strict_boundary": {arm: anls(text, answers, include_half=False) for arm, text in predictions.items()},
                     "normalized_exact": {arm: exact(text, answers) for arm, text in predictions.items()},
                     "visual_k": {arm: raw[arm]["actual_visual_k"] for arm in ARMS},
                     "truncated": {arm: raw[arm]["truncated"] for arm in ARMS}, "pixel_support": item["layout"]})
    full_repairs = [row["id"] for row in rows if not row["normalized_exact"][LOW] and row["normalized_exact"][SOURCE]]
    paths = positions.repair_paths(rows, {"eligibility": {"repair_ids_after_geometry": full_repairs}})
    paths["own_low_wrong"] = [row["id"] for row in rows if not row["normalized_exact"][LOW]]
    paths["own_outside_rescue"] = [row["id"] for row in rows if not row["normalized_exact"][LOW] and row["normalized_exact"][OUTSIDE]]
    by_arm = {arm: {"anls_pct": 100 * mean(row["anls"][arm] for row in rows),
                    "anls_strict_boundary_pct": 100 * mean(row["anls_strict_boundary"][arm] for row in rows),
                    "normalized_exact_correct": sum(row["normalized_exact"][arm] for row in rows),
                    "empty": sum(not row["predictions"][arm].strip() for row in rows),
                    "truncated": sum(row["truncated"][arm] for row in rows)} for arm in ARMS}
    replication = [row["id"] for row in rows if roles[row["id"]] == "either_suffices" and row["id"] in paths["own_outside_rescue"]]
    return rows, by_arm, paths, replication


def render(result):
    rows, arms, paths = result["rows"], result["by_arm"], result["paths"]
    lines = ["# Qwen3 同图补采位置复验", "",
             "10 张父图沿用按 Qwen2.5 结果冻结的名册。每题固定两个物理图像，局部 16 个视觉 token，"
             "整体视觉 K 与对应 Qwen2.5 输入一致。像素干预按 Qwen3 的原生 32×32 合并单元构造，冻结权重自然贪心生成。"
             f" [ST-VQA 评测协议]({result['metric']['source_url']})", "",
             "| 条件 | ANLS ×100 | 严格边界 ANLS ×100 | 归一化精确匹配 | 空答／截断 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm, row in arms.items():
        lines.append(f"| {positions.LABELS[arm]} | {row['anls_pct']:.2f} | {row['anls_strict_boundary_pct']:.2f} | "
                     f"{row['normalized_exact_correct']}/{len(rows)} | {row['empty']}／{row['truncated']} |")
    count = paths["full_source_repair_denominator"]
    lines.extend(["", f"以 Qwen3 自身答案计算，低清精确错答 {len(paths['own_low_wrong'])} 道，完整原图精确救回 {count} 道。"
                  f"只补外围精确救回 {len(paths['own_outside_rescue'])} 道，其中 {len(result['qwen2_5_exterior_cases_replicated'])} 道为已知 Qwen2.5 同图外围救回题。",
                  "", "| 完整原图救回后的四臂条件 | 题数 |", "| --- | ---: |"])
    for path, ids in paths["canonical_exact_paths"].items():
        lines.append(f"| {positions.PATH_LABELS[path]} | {len(ids)} |")
    lines.extend(["", "像素块位置作用和整体可推广比例需要来自其他父图的验证。"
                  " [逐题与归档核验](report.json) · [原始请求](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    options = parser.parse_args()
    run = options.run_dir.resolve(strict=True)
    result_path = run / "analysis/report.json"
    if result_path.exists() or result_path.with_suffix(".md").exists():
        raise FileExistsError(f"Preserving existing Qwen3 result at {result_path}")
    items, qa, window, metric, proof = audit(run)
    rows, by_arm, paths, replication = score(items, qa, window)
    result = {"scope": "ten same-photo parents selected using archived Qwen2.5 outcomes", "training": False, "metric": metric,
              "audit": proof, "by_arm": by_arm, "paths": paths, "qwen2_5_exterior_cases_replicated": replication, "rows": rows}
    save(result_path, result)
    result_path.with_suffix(".md").write_text(render(result), encoding="utf-8")
    print(f"Qwen3 complete: {len(paths['own_low_wrong'])} own low failures, "
          f"{paths['full_source_repair_denominator']} exact source repairs, {len(paths['own_outside_rescue'])} outside rescues", flush=True)


if __name__ == "__main__":
    main()
