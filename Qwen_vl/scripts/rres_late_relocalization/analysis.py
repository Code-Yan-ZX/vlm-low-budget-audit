"""Reproduce the fixed-budget intervention results from the qualified SQLite rows."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import isclose, isfinite, log, prod
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_breadth_20261124.audit import frozen_files, ledger_snapshot, tensor_is_exact
from scripts.rres_breadth_20261124.report import exact, paired
from scripts.rres_repair.common import read, save


STOCK, LATE_ZERO, LATE_TARGET, LATE_CONTROL, EARLY_TARGET, EARLY_ZERO = ARMS = (
    "rres20", "late_zero", "late_target", "late_control", "early_target", "early_zero"
)
CAPS = {"qa": 64, "timing": 16, "gate": 16, "warmup": 16}
REPEATS = 2
PAIRS = (
    (LATE_TARGET, LATE_CONTROL), (LATE_TARGET, LATE_ZERO), (LATE_TARGET, STOCK),
    (LATE_CONTROL, LATE_ZERO), (LATE_ZERO, STOCK), (EARLY_TARGET, EARLY_ZERO),
    (EARLY_TARGET, STOCK), (EARLY_ZERO, STOCK), (LATE_TARGET, EARLY_TARGET),
)
INTERFACE = (
    "image_grid_thw", "vision_rgb_sha256", "vision_rgb_size", "input_ids_sha256", "actual_keep_tokens",
    "original_prompt_tokens", "kept_prompt_tokens", "pixel_values_shape",
)
EARLY = tuple(range(7))
LATE = tuple(range(21, 28))
REQUIRED_GATES = (
    "same_prefill_interface", "same_decode_positions_and_cache_lengths",
    "same_processor_tensor", "same_vision_embeddings",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def panel_items(panel):
    items = {item["id"]: item for item in panel["items"]}
    require(len(items) == len(panel["items"]) and bool(items), "Incomplete or duplicated case roster")
    require(len({item["parent"] for item in items.values()}) == len(items),
            "The panel should contain one question per parent image")
    require({item["stratum"] for item in items.values()} == {"visible_error", "protection"},
            "Expected both visible-error and protection cases")
    for uid, item in items.items():
        with Image.open(item["rres_image"]) as opened:
            frame = opened.convert("RGB")
            size, digest = frame.size, sha256(frame.tobytes()).hexdigest()
        grid = item["image_grid_thw"]
        (frames, height, width), = grid
        require(size == (14 * width, 14 * height) and digest == item["rres_rgb_sha256"]
                and frames == 1 and height % 2 == width % 2 == 0,
                f"{uid}: audited native frame differs from the frozen RGB or grid")
        target, control = item["target_slots"], item["control_slots"]
        target_set, control_set = set(target), set(control)
        require(len(target_set) == len(control_set) == len(target) == len(control)
                and min(target_set | control_set, default=-1) >= 0
                and max(target_set | control_set, default=0) < item["visual_tokens"]
                and target_set.isdisjoint(control_set) and item["control_overlap_cells"] > 0,
                f"{uid}: target and wrong-region key sets are empty, intersect or change support size")
        historical_correct = exact(item["baseline_answer"]) == exact(item["gold_text"])
        require(bool(exact(item["gold_text"])) and historical_correct == (item["stratum"] == "protection"),
                f"{uid}: literal transcription disagrees with historical stratum")
        require(len(item["answers"]) == 10 and isinstance(item["baseline_output_token_ids"], list),
                f"{uid}: original answer votes or historical baseline tokens missing")
    return items


def audit_request(key, dataset, parent, row, item):
    kind, uid, arm, repeat, cap = key
    forced = kind != "qa"
    runtime = row["runtime"]
    grid = row["image_grid_thw"]
    expected_grid = item["image_grid_thw"]
    (_, height, width), = expected_grid
    tokens, prompt = row["generated_tokens"], row["original_prompt_tokens"]
    correct_identity = (uid, dataset, parent) == (row["id"], row["dataset"], row["parent"])
    checks = {
        "row identity": correct_identity and (dataset, parent) == (item["dataset"], item["parent"]),
        "native prompt and source": row["prompt"] == item["prompt"] and row["image_path"] == item["image_path"],
        "normal return": row["status"] == "complete" and not row["budget_interrupted"]
            and not row["deadline_exceeded_on_return"] and bool(row["runtime_integrity"])
            and all(row["runtime_integrity"].values()),
        "visual frame": row["vision_rgb_sha256"] == item["rres_rgb_sha256"] and grid == expected_grid
            and row["vision_rgb_size"] == [14 * width, 14 * height]
            and (row["min_pixels"], row["max_pixels"]) == (item["min_pixels"], item["max_pixels"]),
        "visual budget": len(grid) == 1 and grid[0][0] == 1 and prod(grid[0]) == 4 * item["visual_tokens"]
            and row["initial_visual_tokens"] == row["actual_keep_tokens"] == item["visual_tokens"]
            and row["pixel_values_shape"][0] == prod(grid[0]) and row["vision_forward_calls"] == 1,
        "native prompt budget": row["input_ids_shape"] == [1, prompt] and row["kept_prompt_tokens"] == prompt
            and isinstance(row["input_ids_sha256"], str) and len(row["input_ids_sha256"]) == 64
            and (not item.get("input_ids_sha256") or item["input_ids_sha256"] == row["input_ids_sha256"]),
        "native cache sequence": runtime["prefill_cache_length"] == prompt and runtime["cache_layers"] == 28
            and runtime["cache_sequence_length"] == prompt + tokens - 1
            and runtime["decode_forward_count"] == tokens - 1 and runtime["decode_cache_lengths_consecutive"],
        "generation cap": row["force_length"] == forced and cap == CAPS[kind] and 0 < tokens <= cap
            and tokens == len(row["output_token_ids"]) and (not forced or tokens == cap),
        "clean fixed-length requests": not forced or not row["resource"]["resource_competed"],
        "latency": isfinite(row["complete_wall_ms"]) and 0 < row["first_logits_seconds"]
            <= row["first_token_seconds"] <= row["elapsed_seconds"] <= row["complete_wall_ms"] / 1000 + 1e-9,
    }
    if kind == "gate":
        prefill = runtime["prefill"]
        raw_ids = row["raw_generated_ids"]
        checks.update({
            "gate first logits": row["first_logits_finite"] and len(row["first_logits_sha256"]) == 64,
            "gate raw ids": len(raw_ids) == prompt + tokens and raw_ids[-tokens:] == row["output_token_ids"]
                and sha256(np.asarray(raw_ids[:prompt], dtype=np.int64).tobytes()).hexdigest() == row["input_ids_sha256"],
            "gate prompt positions": tensor_is_exact(prefill["position_ids"], [3, 1, prompt])
                and tensor_is_exact(prefill["cache_position"], [prompt])
                and prefill["cache_position"]["values"] == list(range(prompt)),
            "gate decode positions": len(runtime["decode"]) == tokens - 1
                and all(tensor_is_exact(step["position_ids"], [3, 1, 1]) and
                        tensor_is_exact(step["cache_position"], [1]) and
                        step["cache_position"]["values"] == [prompt + index]
                        for index, step in enumerate(runtime["decode"])),
        })
    failures = [label for label, passed in checks.items() if not passed]
    require(not failures, f"{key}: " + ", ".join(failures))


def audit_operator(key, row, stock, item):
    kind, _, arm, _, _ = key
    if kind == "gate":
        fields = "pixel_values_sha256", "vision_embeddings_sha256"
        require(all(len(row[field]) == 64 and row[field] == stock[field] for field in fields),
                f"{key}: gate changed native pixels or vision embeddings")
    trace = row["arm_operator"]
    slots = {
        LATE_TARGET: item["target_slots"], EARLY_TARGET: item["target_slots"],
        LATE_CONTROL: item["control_slots"],
    }.get(arm, [])
    layers = () if arm == STOCK else EARLY if arm in (EARLY_TARGET, EARLY_ZERO) else LATE
    expected_bias = log(4) if slots else 0
    require(trace["layers"] == list(layers) and isclose(trace["bias"], expected_bias, abs_tol=1e-7),
            f"{key}: wrong decoder layers or regional attention gain")
    keys = {str(layer) for layer in layers}
    require(trace["prefill_calls"] == dict.fromkeys(keys, 1) and
            trace["decode_calls"] == dict.fromkeys(keys, row["generated_tokens"] - 1),
            f"{key}: intervention did not observe each registered native forward")
    if kind == "gate":
        require(trace["selected_edges_only"] is True, f"{key}: attention edge isolation was not demonstrated")
    require(trace["key_slots"] == slots, f"{key}: modified slots differ from the frozen region")


def audit_split_inputs(run, panel, items):
    inference = read(run / "inputs.json")
    forbidden = {"gold_text", "control_text", "answers", "provenance", "baseline_answer", "baseline_output_token_ids"}
    incoming = {item["id"]: item for item in inference["items"]}
    require(len(incoming) == len(inference["items"]) and incoming.keys() == items.keys(),
            "Analysis and inference inputs have different case IDs")
    for uid, item in incoming.items():
        require(not (forbidden & item.keys()) and all(value == items[uid][key] for key, value in item.items()),
                f"{uid}: inference input used a scoring label or diverged from the frozen roster")
    require({key: value for key, value in inference.items() if key != "items"}
            == {key: value for key, value in panel.items() if key != "items"},
            "Analysis and inference schedules differ")


def audit_ledger(run, panel, items):
    records, metadata, attempts, events, quick_check, exact_promotions = ledger_snapshot(run / "requests.sqlite")
    require(quick_check == [("ok",)] and exact_promotions, "SQLite integrity or qualified-attempt identity differs")
    require("freeze_sha256" in metadata, "Ledger freeze digest missing")
    freeze_errors = []
    checked = frozen_files(run / "freeze.json", metadata["freeze_sha256"], freeze_errors)
    require(not freeze_errors, "Frozen files changed: " + "; ".join(freeze_errors))
    audit_split_inputs(run, panel, items)
    timing, gates = panel["timing"], panel["gates"]
    require(tuple(panel["arms"]) == ARMS and panel["timing_repeats"] == REPEATS
            and all(panel[f"{kind}_cap" if kind != "qa" else "natural_cap"] == CAPS[kind]
                    for kind in ("qa", "timing", "gate"))
            and panel["odds_gain"] == 4,
            "Arm list, intervention strength, or generation schedule changed")
    require(len(set(timing)) == len(timing) and len(set(gates)) == len(gates) == 2
            and set(timing) <= items.keys() and set(gates) <= items.keys() and timing and gates,
            "Fixed timing or gate roster is invalid")
    roster = {"qa": items, "timing": timing, "gate": gates, "warmup": [timing[0]]}
    expected = {(kind, uid, arm, rep, CAPS[kind])
                for kind, uids in roster.items() for uid in uids for arm in ARMS
                for rep in range(REPEATS if kind == "timing" else 1)}
    observed = {key: row for key, _, _, row in records}
    require(set(observed) == expected and len(observed) == len(records),
            "Request roster mismatch: missing " + str(sorted(expected - observed.keys()))
            + ", extra " + str(sorted(observed.keys() - expected)))
    quality, times, gate_rows = {}, {}, {}
    for key, dataset, parent, row in records:
        kind, uid, arm, repeat, cap = key
        audit_request(key, dataset, parent, row, items[uid])
        stock = observed[kind, uid, STOCK, repeat, cap]
        require(all(row[field] == stock[field] for field in INTERFACE),
                f"{key}: arm changed native visual or prompt interface")
        require(row["runtime"]["rope_deltas"] == stock["runtime"]["rope_deltas"],
                f"{key}: arm changed native mRoPE delta")
        audit_operator(key, row, stock, items[uid])
        if kind == "gate":
            require(row["runtime"]["prefill"] == stock["runtime"]["prefill"] and
                    row["runtime"]["decode"] == stock["runtime"]["decode"],
                    f"{key}: arm changed observed gate position or cache shape")
            gate_rows[uid, arm] = {
                "same_first_logits_as_stock": row["first_logits_sha256"] == stock["first_logits_sha256"],
                "same_output_tokens_as_stock": row["output_token_ids"] == stock["output_token_ids"],
                "first_logits_sha256": row["first_logits_sha256"],
                "arm_operator": row["arm_operator"],
            }
        elif kind == "qa":
            quality[uid, arm] = row
        elif kind == "timing":
            times[uid, arm, repeat] = row
    gate_reports = read(run / "gpu_gates.json")
    require(set(gate_reports) == set(gates) and all(set(group) == set(ARMS) for group in gate_reports.values()),
            "Worker gate records are missing or incomplete")
    for uid, group in gate_reports.items():
        for arm, gate in group.items():
            observed_gate = gate_rows[uid, arm]
            require(all(gate[field] is True for field in REQUIRED_GATES)
                    and gate["same_first_logits_as_stock"] == observed_gate["same_first_logits_as_stock"]
                    and gate["same_fixed_16_tokens_as_stock"] == observed_gate["same_output_tokens_as_stock"]
                    and gate["operator"] == observed_gate["arm_operator"],
                    f"{uid}/{arm}: inconsistency between worker gates and qualified rows")
    counts = dict(Counter(key[0] for key in observed))
    execution_plan = read(run / "execution_plan.json")
    require(execution_plan["expected"] == counts and tuple(execution_plan["arms"]) == ARMS,
            "Qualified rows differ from the run's execution plan")
    audit = {
        "counts": counts, "attempts": attempts, "events": events,
        "frozen_files": checked, "freeze_sha256": metadata["freeze_sha256"],
        "sqlite_qualified_payload_identity": exact_promotions,
        "native_rgb_prompt_and_k_paired": True, "gate_mrope_cache_and_visual_embeddings_paired": True,
        "gate_rows": {uid: {arm: gate_rows[uid, arm] for arm in ARMS} for uid in gates},
        "gpu_gates": gate_reports,
    }
    return quality, times, audit


def score_cases(items, quality):
    scorer = official_metrics()
    rows = {}
    for uid, item in items.items():
        target = {"answers": item["answers"]}
        if item.get("source_answer_text") is not None:
            target["source_answer_text"] = item["source_answer_text"]
        pred = {arm: quality[uid, arm]["text"] for arm in ARMS}
        tokens = {arm: quality[uid, arm]["output_token_ids"] for arm in ARMS}
        literal = {arm: exact(value) == exact(item["gold_text"]) for arm, value in pred.items()}
        known_control = item.get("control_text")
        rows[uid] = {
            "id": uid, "parent": item["parent"], "stratum": item["stratum"],
            "question": item["question"], "gold_text": item["gold_text"], "control_text": known_control,
            "answers": item["answers"], "target_box": item["target_box"], "control_box": item["control_box"],
            "target_grid_box": item["target_grid_box"], "control_grid_box": item["control_grid_box"],
            "baseline_answer": item["baseline_answer"], "baseline_output_token_ids": item["baseline_output_token_ids"],
            "native_matches_historical_text": pred[STOCK] == item["baseline_answer"],
            "native_matches_historical_tokens": tokens[STOCK] == item["baseline_output_token_ids"],
            "predictions": pred, "output_token_ids": tokens, "literal_exact": literal,
            "official_score": {arm: scorer.score("TextVQA_VAL", value, target)["raw_score"]
                               for arm, value in pred.items()},
            "control_field_exact": ({arm: exact(value) == exact(known_control) for arm, value in pred.items()}
                                    if known_control else None),
            "empty": {arm: not value.strip() for arm, value in pred.items()},
            "truncated": {arm: quality[uid, arm]["truncated"] for arm in ARMS},
            "competed": {arm: quality[uid, arm]["resource"]["resource_competed"] for arm in ARMS},
            "actual_keep_tokens": item["visual_tokens"], "vision_rgb_sha256": item["rres_rgb_sha256"],
            "input_ids_sha256": quality[uid, STOCK]["input_ids_sha256"],
            "operators": {arm: quality[uid, arm]["arm_operator"] for arm in ARMS},
            "provenance": item.get("provenance"),
        }
    return rows


def summarize_cases(rows):
    all_cases = list(rows)
    errors = [uid for uid in all_cases if rows[uid]["stratum"] == "visible_error"]
    protected = [uid for uid in all_cases if rows[uid]["stratum"] == "protection"]
    reproduced_errors = [uid for uid in errors if not rows[uid]["literal_exact"][STOCK]]
    exact_flags = {uid: case["literal_exact"] for uid, case in rows.items()}
    group_ids = {"visible_error": errors, "protection": protected, "still_wrong_stock": reproduced_errors}
    summaries = {}
    clusters = {uid: case["parent"] for uid, case in rows.items()}
    for group, ids in group_ids.items():
        summaries[group] = {"ids": ids, "literal_exact_counts": {
            arm: sum(exact_flags[uid][arm] for uid in ids) for arm in ARMS}}
        for metric in ("literal_exact", "official_score"):
            values = {uid: case[metric] for uid, case in rows.items()}
            summaries[group][metric] = {
                f"{arm}-{ref}": paired(ids, values, arm, ref, clusters) for arm, ref in PAIRS
            }
    strict_repairs = [uid for uid in reproduced_errors if exact_flags[uid][LATE_TARGET]
                      and not (exact_flags[uid][LATE_ZERO] or exact_flags[uid][LATE_CONTROL])]
    return {
        "groups": summaries, "late_target_only_repairs": strict_repairs,
        "late_target_only_repairs_also_read_by_early_target": [
            uid for uid in strict_repairs if exact_flags[uid][EARLY_TARGET]],
        "late_control_transcribes_visible_control_field": [
            uid for uid in all_cases if rows[uid]["control_field_exact"] and
            rows[uid]["control_field_exact"][LATE_CONTROL]
            and not rows[uid]["control_field_exact"][LATE_ZERO]],
        "stock_changed_text": [uid for uid in all_cases if not rows[uid]["native_matches_historical_text"]],
        "stock_changed_tokens": [uid for uid in all_cases if not rows[uid]["native_matches_historical_tokens"]],
        "stock_no_longer_wrong": [uid for uid in errors if exact_flags[uid][STOCK]],
        "stock_no_longer_correct": [uid for uid in protected if not exact_flags[uid][STOCK]],
        "late_target_loses_stock_correct": [
            uid for uid in protected if exact_flags[uid][STOCK] and not exact_flags[uid][LATE_TARGET]],
        "outputs": {arm: {flag: sum(case[flag][arm] for case in rows.values())
                          for flag in ("empty", "truncated", "competed")} for arm in ARMS},
    }


def summarize_timing(times):
    result = {}
    for arm in ARMS:
        entries = {(uid, repeat): record for (uid, condition, repeat), record in times.items() if condition == arm}
        walls = [row["complete_wall_ms"] for row in entries.values()]
        firsts = [row["first_token_seconds"] * 1000 for row in entries.values()]
        base = [times[uid, STOCK, repeat]["complete_wall_ms"] for uid, repeat in entries]
        deltas = [wall - stock for wall, stock in zip(walls, base, strict=True)]
        result[arm] = {
            "requests": len(entries), "mean_ms": mean(walls), "median_ms": median(walls),
            "ttft_mean_ms": mean(firsts), "ttft_median_ms": median(firsts),
            "mean_paired_add_ms": mean(deltas), "mean_paired_add_pct": 100 * mean(deltas) / mean(base),
        }
    return result


def analyze(run):
    panel = read(run / "panel.json")
    items = panel_items(panel)
    quality, times, audit = audit_ledger(run, panel, items)
    cases = score_cases(items, quality)
    return {"audit": audit, "quality": summarize_cases(cases), "timing": summarize_timing(times), "cases": cases}


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").strip() or "〈空〉"


def render(result):
    quality, timing, cases, audit = (result[key] for key in ("quality", "timing", "cases", "audit"))
    errors = quality["groups"]["visible_error"]
    protection = quality["groups"]["protection"]
    still_wrong = quality["groups"]["still_wrong_stock"]
    strict = quality["late_target_only_repairs"]
    lines = [
        "# R-res 后段字段重新定位",
        "",
        f"原始照片及人写问题共 {len(cases)} 道，其中 {len(errors['ids'])} 道为已核对的可见字段错误，"
        f"{len(protection['ids'])} 道为原生正确对照。"
        f"本轮原生重跑仍错 {len(still_wrong['ids'])} 道。",
        "",
        f"在 {len(strict)} 道仍错题上，后段目标框准确转写，且原生、后段零偏置及后段错误区域"
        f"都没有读对。前段目标框也读对其中 {len(quality['late_target_only_repairs_also_read_by_early_target'])} 道。"
        f"后段目标框使 {len(quality['late_target_loses_stock_correct'])} 道原生正确对照失分。",
        "",
        "## 字面转写和延迟",
        "",
        "| 条件 | 历史错误组准确转写 | 本轮原生仍错组准确转写 | 保护组准确转写 | 固定 16 均值 ms | 首 token 均值 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        counts = [f"{group['literal_exact_counts'][arm]}/{len(group['ids'])}"
                  for group in (errors, still_wrong, protection)]
        speed = timing[arm]
        lines.append(f"| {arm} | " + " | ".join(counts) +
                     f" | {speed['mean_ms']:.2f} | {speed['ttft_mean_ms']:.2f} |")
    lines += [
        "",
        "## 历史错误组配对比较",
        "",
        "百分点评分差的 95% 区间按父图进行有放回抽样。区域框经目检预先标注，样本按历史错误富集。",
        "",
        "| 条件 | 对照 | 字面转写得／失 | 字面转写差［区间］ | TextVQA 十票共识分差［区间］ |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for arm, ref in PAIRS:
        name = f"{arm}-{ref}"
        literal, official = errors["literal_exact"][name], errors["official_score"][name]
        cols = [f"{v['delta_pp']:+.2f} ［{v['ci_pp'][0]:+.2f}, {v['ci_pp'][1]:+.2f}］"
                for v in (literal, official)]
        lines.append(f"| {arm} | {ref} | {literal['improved']}／{literal['worsened']} | " + " | ".join(cols) + " |")
    lines += [
        "",
        "## 逐题输出",
        "",
        "| 题号 | 分组 | 核对字面 | " + " | ".join(ARMS) + " |",
        "| --- | --- | --- |" + " --- |" * len(ARMS),
    ]
    for uid, case in cases.items():
        preds = " | ".join(cell(case["predictions"][arm]) for arm in ARMS)
        lines.append(f"| {cell(uid)} | {case['stratum']} | {cell(case['gold_text'])} | {preds} |")
    diverged = quality["stock_changed_tokens"]
    if diverged:
        lines += ["", "原生历史 token 未逐位复现的题号为 " + "、".join(diverged) + "。"]
    lines += [
        "",
        "## 运行复核",
        "",
        f"逐条复核 {audit['counts']['qa']} 条自然回答、{audit['counts']['timing']} 条正式计时、"
        f"{audit['counts']['gate']} 条门禁、{audit['counts']['warmup']} 条暖机及 "
        f"{audit['frozen_files']} 项冻结依赖。各配对臂使用同一原始问题、R-res RGB、"
        "输入 ID、视觉网格和视觉 token 数，并各执行一次视觉编码。"
        "固定 16 门禁逐位复核处理器张量、视觉嵌入、mRoPE 和缓存位置。",
        "",
        "字面比较统一大小写、Unicode 形式、空格和末尾句号、问号及感叹号。"
        "十票共识使用冻结的原生评分实现，原始回答及逐题两种分数均保存在 [JSON 报告](report.json)。"
        "已知干扰字段、配对修复题号以及零偏置的首 logits 和固定长度 token 身份也可逐项核对。",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    output = args.output_dir or run / "analysis"
    report = analyze(run)
    save(output / "report.json", report)
    (output / "report.md").write_text(render(report), encoding="utf-8")
    print(output / "report.md")
