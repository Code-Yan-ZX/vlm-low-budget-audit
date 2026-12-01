"""Audit and score the fixed-native-canvas ROI diagnostic on CPU."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
import unicodedata

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics


NATIVE, TARGET, CONTROL, LOW, UNIFORM = ARMS = ("native", "target_hr", "control_hr", "target_lr", "uniform118")
ERROR = "visible_error"
PROTECTION = "protection"
REPEATS = (0, 1)
TIMING_CAP = 16
DRAWS = 20_000
SEED = 20261126
EPS = 1e-10
CONTRASTS = (
    (TARGET, NATIVE),
    (TARGET, CONTROL),
    (TARGET, LOW),
    (LOW, NATIVE),
    (CONTROL, NATIVE),
    (UNIFORM, NATIVE),
    (TARGET, UNIFORM),
)
LABELS = {
    NATIVE: "原生 R-res",
    TARGET: "原图放大目标框",
    CONTROL: "原图放大位移框",
    LOW: "低清放大目标框",
    UNIFORM: "整图 +18%",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def exact(value):
    # Preserve scripts/rres_breadth_20261124/report.py:exact.
    return " ".join(unicodedata.normalize("NFKC", value).casefold().strip().rstrip(".!?").split())


def read_ledger(path, keys):
    events = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = tuple(row[field] for field in keys)
            require(key not in events, f"Duplicate ledger row in {path}: {key}")
            events[key] = row
    return events


def read_artifacts(run):
    names = ("manifest.json", "targets_private.json", "views.json", "qa.jsonl", "timing.jsonl")
    paths = {name: run / name for name in names}
    manifest = load(paths["manifest.json"])
    targets = load(paths["targets_private.json"])["targets"]
    view_artifact = load(paths["views.json"])
    views = view_artifact.get("views", view_artifact)
    items = {item["id"]: item for item in manifest["items"]}
    require(len(items) == len(manifest["items"]) == len({item["parent"] for item in items.values()}) == 30,
            "Expected thirty independent ROI parent images")
    require(Counter(item["stratum"] for item in items.values()) == {ERROR: 19, PROTECTION: 11},
            "Wrong historical strata")
    require(items.keys() == targets.keys() == views.keys(), "Targets and expected views must match the roster")
    timing_ids = manifest["timing"]
    require(len(timing_ids) == len(set(timing_ids)) == 8 and set(timing_ids) <= items.keys(),
            "Expected eight independent, frozen timing parents")
    qa = read_ledger(paths["qa.jsonl"], ("id", "arm"))
    timing = read_ledger(paths["timing.jsonl"], ("id", "arm", "repeat"))
    require(qa.keys() == {(uid, arm) for uid in items for arm in ARMS}, "Natural QA ledger did not cover the full panel")
    require(timing.keys() == {(uid, arm, repeat) for uid in timing_ids for arm in ARMS for repeat in REPEATS},
            "Timing ledger did not cover the full panel")
    hashes = {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    return items, targets, views, qa, timing, timing_ids, hashes


def check_row(row, item, arm, expected_view, *, formal_timing=False):
    uid, view = item["id"], row["view"]
    t, height, width = grid = item["C_grid"] if arm == UNIFORM else item["A_grid"]
    k = t * height * width // 4
    expected_rgb = {NATIVE: "A", UNIFORM: "C"}.get(arm)
    require(row["status"] == "complete" and not row.get("deadline_exceeded_on_return")
            and not row.get("budget_interrupted") and not row.get("error"), f"Unsuccessful request {uid}/{arm}")
    require(row["runtime_integrity"] and all(row["runtime_integrity"].values()), f"Native runtime audit failed {uid}/{arm}")
    require(row["image_grid_thw"] == [grid] and row["actual_keep_tokens"] == row["initial_visual_tokens"] == k
            and row["pixel_values_shape"][0] == 4 * k and view["delivered_wh"] == [14 * width, 14 * height],
            f"Wrong delivered geometry {uid}/{arm}")
    require(row["prompt"] == item["prompt"] and row["kept_prompt_tokens"] == row["original_prompt_tokens"],
            f"Native question or prefix changed for {uid}/{arm}")
    if expected_rgb is not None:
        require(view["rgb_sha256"] == item["expected_rgb_sha256"][expected_rgb], f"Stock RGB differs for {uid}/{arm}")
    fixed_view_keys = ("rgb_sha256", "source_rgb_sha256", "delivered_wh", "plan")
    require(all(view[key] == expected_view[key] for key in fixed_view_keys),
            f"Actual pixels, source or warp differ from the prepared view for {uid}/{arm}")
    count = row["generated_tokens"]
    require(type(count) is int and count > 0 and count == len(row["output_token_ids"]),
            f"Missing generated token stream for {uid}/{arm}")
    require(isinstance(row["text"], str), f"Missing decoded answer text for {uid}/{arm}")
    if formal_timing:
        require(row["force_length"] and count == TIMING_CAP and not row["resource"]["resource_competed"],
                f"Unqualified fixed-length request for {uid}/{arm}")
        latency(row)
    else:
        require(not row["force_length"], f"Expected natural termination for {uid}/{arm}")


def check_views(item, rows):
    uid = item["id"]
    native, target, control, low, uniform = (rows[arm] for arm in ARMS)
    require(all(rows[arm]["input_ids_sha256"] == native["input_ids_sha256"] == item["input_ids_sha256"]
                for arm in ARMS if arm != UNIFORM),
            f"Native input IDs changed in a same-grid arm for {uid}")
    stock_view, target_view, control_view, low_view, uniform_view = (row["view"] for row in
                                                                    (native, target, control, low, uniform))
    require(stock_view["plan"] is None and uniform_view["plan"] is None
            and low_view["source_rgb_sha256"] == stock_view["rgb_sha256"]
            and target_view["source_rgb_sha256"] == control_view["source_rgb_sha256"],
            f"Wrong pixel-source contrast for {uid}")
    plan, control_plan = target_view["plan"], control_view["plan"]
    require(plan and control_plan and low_view["plan"] == plan
            and plan["source_box"] == item["target_roi"] and control_plan["source_box"] == item["control_roi"]
            and plan["source_box"] != control_plan["source_box"]
            and plan["requested_gain"] == control_plan["requested_gain"]
            and plan["target_wh"] == control_plan["target_wh"] == stock_view["delivered_wh"],
            f"Unmatched target, low-resolution or displaced warp for {uid}")
    for axis in ("x", "y"):
        target_axis, control_axis = plan["axes"][axis], control_plan["axes"][axis]
        require(math.isclose(target_axis["inner_gain"], control_axis["inner_gain"], abs_tol=1e-9, rel_tol=1e-8)
                and target_axis["box_pixels"] == control_axis["box_pixels"],
                f"Displaced ROI has different gain for {uid}/{axis}")


def latency(row):
    total = row["complete_wall_ms"] if "complete_wall_ms" in row else row["elapsed_ms"]
    ttft = 1_000 * row["first_token_seconds"]
    require(math.isfinite(total) and math.isfinite(ttft) and 0 < ttft <= total + EPS,
            f"Invalid elapsed or first-token time for {row['id']}/{row['arm']}")
    return total, ttft


def extract_cases(items, targets, views, qa):
    metrics = official_metrics()
    cases = {}
    for uid, item in items.items():
        annotation = targets[uid]
        gold = annotation["gold_text"]
        historical = annotation["baseline_answer"]
        ten_votes = annotation["answers"]
        require(exact(gold) and len(ten_votes) == 10 and
                (exact(historical) == exact(gold)) == (item["stratum"] == PROTECTION),
                f"Frozen historical outcome differs from literal stratum for {uid}")
        rows = {arm: qa[uid, arm] for arm in ARMS}
        for arm, row in rows.items():
            check_row(row, item, arm, views[uid][arm])
        check_views(item, rows)
        baseline = rows[NATIVE]
        texts = {arm: row["text"] for arm, row in rows.items()}
        scores = {arm: metrics.score("TextVQA_VAL", text, annotation)["raw_score"] for arm, text in texts.items()}
        flags = {arm: exact(text) == exact(gold) for arm, text in texts.items()}
        require(abs(metrics.score("TextVQA_VAL", historical, annotation)["raw_score"] - annotation["baseline_score"]) < EPS,
                f"Historical consensus score changed for {uid}")
        cases[uid] = {
            "id": uid, "parent": item["parent"], "question": item["question"], "stratum": item["stratum"],
            "gold_text": gold, "answers": ten_votes, "control_text": annotation.get("control_text"),
            "historical_answer": historical,
            "native_replay_text_matches": baseline["text"] == historical,
            "native_replay_tokens_match": baseline["output_token_ids"] == annotation["baseline_output_token_ids"],
            "predictions": texts, "literal": flags, "consensus": scores,
            "tokens_by_arm": {arm: row["output_token_ids"] for arm, row in rows.items()},
            "visual_k": {arm: row["actual_keep_tokens"] for arm, row in rows.items()},
            "rgb_sha256": {arm: row["view"]["rgb_sha256"] for arm, row in rows.items()},
            "control_field_literal": {arm: bool(annotation.get("control_text")) and
                                      exact(text) == exact(annotation["control_text"]) for arm, text in texts.items()},
        }
    return cases, metrics.metadata


def pair_interval(delta):
    if not len(delta):
        return None
    rng = np.random.default_rng(SEED)
    resamples = rng.integers(len(delta), size=(DRAWS, len(delta)))
    return [float(point) for point in np.quantile(delta[resamples].mean(axis=1), [.025, .975])]


def paired_cases(cases, arm, ref, metric):
    values = np.array([(case[metric][arm], case[metric][ref]) for case in cases], dtype=np.float64)
    if not len(values):
        return None
    test, baseline = values.T
    delta = test - baseline
    more = [case["id"] for case, change in zip(cases, delta) if change > EPS]
    fewer = [case["id"] for case, change in zip(cases, delta) if change < -EPS]
    discordant = len(more) + len(fewer)
    result = {
        "parents": len(cases), "delta_pp": float(delta.mean() * 100),
        "ci_pp": pair_interval(delta * 100), "gain_ids": more, "loss_ids": fewer,
    }
    if metric == "literal":
        p = 2 * sum(math.comb(discordant, k) for k in range(min(len(more), len(fewer)) + 1)) / (2 ** discordant)
        result.update(net_parents=len(more) - len(fewer), paired_exact_two_sided_p=min(1.0, p))
    return result


def group_quality(cases):
    return {
        "parents": len(cases),
        "arms": {
            arm: {
                "literal_count": sum(case["literal"][arm] for case in cases),
                "consensus_score_pct": 100 * mean(case["consensus"][arm] for case in cases) if cases else None,
                "control_field_count": sum(case["control_field_literal"][arm] for case in cases),
            }
            for arm in ARMS
        },
        "paired": {
            f"{arm}-{ref}": {metric: paired_cases(cases, arm, ref, metric) for metric in ("literal", "consensus")}
            for arm, ref in CONTRASTS
        },
    }


def timing_summary(items, views, records, timing_ids):
    results = {}
    for uid in timing_ids:
        for repeat in REPEATS:
            rows = {arm: records[uid, arm, repeat] for arm in ARMS}
            for arm, row in rows.items():
                check_row(row, items[uid], arm, views[uid][arm], formal_timing=True)
            check_views(items[uid], rows)
    rng = np.random.default_rng(SEED)
    resamples = rng.integers(len(timing_ids), size=(DRAWS, len(timing_ids)))
    times = {arm: np.array([[latency(records[uid, arm, repeat]) for repeat in REPEATS] for uid in timing_ids])
             for arm in ARMS}
    draws = {arm: values.mean(axis=1)[resamples].mean(axis=1) for arm, values in times.items()}
    for arm, values in times.items():
        walls, firsts = values.reshape(-1, 2).T
        speed = values.mean(axis=(0, 1))
        over = 100 * (speed / times[NATIVE].mean(axis=(0, 1)) - 1)
        intervals = np.quantile(100 * (draws[arm] / draws[NATIVE] - 1), [.025, .975], axis=0)
        results[arm] = {
            "requests": len(walls), "parents": len(timing_ids),
            "mean_ms": float(speed[0]), "median_ms": median(walls),
            "ttft_mean_ms": float(speed[1]), "ttft_median_ms": median(firsts),
            "relative_to_native_pct": float(over[0]), "relative_to_native_ci_pct": intervals[:, 0].tolist(),
            "ttft_relative_to_native_pct": float(over[1]), "ttft_relative_to_native_ci_pct": intervals[:, 1].tolist(),
        }
    return results


def decision(quality, times, cases):
    by_id = list(cases.values())
    wrong = [case for case in by_id if case["stratum"] == ERROR and not case["literal"][NATIVE]]
    correct = [case for case in by_id if case["stratum"] == PROTECTION and case["literal"][NATIVE]]
    fixes = {arm: [case["id"] for case in wrong if case["literal"][arm]] for arm in ARMS}
    broken = {arm: [case["id"] for case in correct if not case["literal"][arm]] for arm in ARMS}
    checks = {
        "net_at_least_2_vs_native": quality["all"]["paired"][f"{TARGET}-{NATIVE}"]["literal"]["net_parents"] >= 2,
        "net_at_least_2_vs_control": quality["all"]["paired"][f"{TARGET}-{CONTROL}"]["literal"]["net_parents"] >= 2,
        "at_least_3_wrong_repaired": len(fixes[TARGET]) >= 3,
        "at_most_1_original_correct_broken": len(broken[TARGET]) <= 1,
        "target_mean_latency_at_most_3pct_over_native": times[TARGET]["relative_to_native_pct"] <= 3 + EPS,
    }
    uniform = {
        "strictly_more_error_repairs": len(fixes[UNIFORM]) > len(fixes[TARGET]),
        "at_least_as_many_whole_panel_exact": quality["all"]["arms"][UNIFORM]["literal_count"]
        >= quality["all"]["arms"][TARGET]["literal_count"],
        "at_most_3pct_slower": times[UNIFORM]["mean_ms"] <= 1.03 * times[TARGET]["mean_ms"] + EPS,
    }
    if all(uniform.values()):
        conclusion = "STOP_UNIFORM_PRIORITY"
    elif all(checks.values()):
        conclusion = "PASS_ROI_LOCALIZATION"
    else:
        conclusion = "STOP_ROI_SCREEN"
    return {
        "outcome": conclusion, "roi_checks": checks, "uniform_priority_checks": uniform,
        "historical_errors_still_wrong": len(wrong), "historical_protections_still_correct": len(correct),
        "strict_repair_ids": fixes, "break_ids": broken,
        "target_repairs_absent_in_displaced_control": [case["id"] for case in wrong
                                                    if case["literal"][TARGET] and not case["literal"][CONTROL]],
    }


def analyze(run):
    items, targets, views, qa, timing, timing_ids, hashes = read_artifacts(run)
    cases, scoring = extract_cases(items, targets, views, qa)
    groups = {
        "all": list(cases.values()),
        ERROR: [case for case in cases.values() if case["stratum"] == ERROR],
        PROTECTION: [case for case in cases.values() if case["stratum"] == PROTECTION],
    }
    quality = {key: group_quality(group) for key, group in groups.items()}
    times = timing_summary(items, views, timing, timing_ids)
    result = decision(quality, times, cases)
    return {
        "state": "complete", "decision": result["outcome"], "decision_details": result,
        "artifact_hashes": hashes, "scoring": scoring,
        "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "parent image", "method": "paired percentile"},
        "audit": {
            "qa_rows": len(qa), "timing_rows": len(timing),
            "timing_parent_ids": timing_ids,
            "historical_native_text_changes": [uid for uid, case in cases.items() if not case["native_replay_text_matches"]],
            "historical_native_token_changes": [uid for uid, case in cases.items() if not case["native_replay_tokens_match"]],
            "empty_qa": sum(not row["text"].strip() for row in qa.values()),
            "truncated_qa": sum(bool(row["truncated"]) for row in qa.values()),
            "competed_qa": sum(bool(row["resource"]["resource_competed"]) for row in qa.values()),
            "visual_k_by_arm": {arm: sorted({case["visual_k"][arm] for case in cases.values()}) for arm in ARMS},
            "target_hr_lr_distinct_rgb": sum(case["rgb_sha256"][TARGET] != case["rgb_sha256"][LOW]
                                              for case in cases.values()),
        },
        "quality": quality, "timing": times, "cases": cases,
    }


def cell(value):
    return " ".join(str(value).split()).replace("|", "&#124;").replace("<", "&lt;") or "〈空〉"


def effect_text(effect):
    lo, hi = effect["ci_pp"]
    return f'{effect["delta_pp"]:+.2f}pp [{lo:+.2f}, {hi:+.2f}]'


def render(report):
    q, t, result, audit = (report[key] for key in ("quality", "timing", "decision_details", "audit"))
    conclusions = {
        "PASS_ROI_LOCALIZATION": "目标框方案通过此面板的继续资格",
        "STOP_UNIFORM_PRIORITY": "此面板优先保留整图 +18% 参考",
        "STOP_ROI_SCREEN": "目标框方案未达到继续门槛",
    }
    lines = [
        "# R-res 固定画布局部放大诊断",
        "",
        f'**{conclusions[result["outcome"]]}。** 30 道已接触的真实 TextVQA 题各占一个父图，'
        f'含 19 道历史读字错误及 11 道历史正确题。原生重放仍错 '
        f'{result["historical_errors_still_wrong"]} 道，保住 {result["historical_protections_still_correct"]} 道历史正确题。',
        "",
        "|条件|历史错误组准确转写|历史正确组准确转写|全组十票共识分|实际视觉 token|固定 16 均值 ms|首 token 均值 ms|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        error_count = q[ERROR]["arms"][arm]["literal_count"]
        protection_count = q[PROTECTION]["arms"][arm]["literal_count"]
        score = q["all"]["arms"][arm]["consensus_score_pct"]
        ks = audit["visual_k_by_arm"][arm]
        lines.append(
            f'|{LABELS[arm]}|{error_count}/19|{protection_count}/11|{score:.2f}%|'
            f'{ks[0]}–{ks[-1]}|{t[arm]["mean_ms"]:.2f}|{t[arm]["ttft_mean_ms"]:.2f}|'
        )
    lines += [
        "",
        "全组配对按同一父图计量。字面端点沿用历史转写规范化口径，十票共识分另行报告。",
        "",
        "|全组配对|字面得／失|字面差及配对 95% 区间|二项精确 p|共识分差及配对 95% 区间|",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, ref in CONTRASTS:
        pair = q["all"]["paired"][f"{arm}-{ref}"]
        literal = pair["literal"]
        lines.append(f'|{LABELS[arm]}−{LABELS[ref]}|{len(literal["gain_ids"])}／{len(literal["loss_ids"])}|'
                     f'{effect_text(literal)}|{literal["paired_exact_two_sided_p"]:.3f}|{effect_text(pair["consensus"])}|')
    roi_checks = (
        ("net_at_least_2_vs_native", "相对原生净多对至少两题"),
        ("net_at_least_2_vs_control", "相对同形位移框净多对至少两题"),
        ("at_least_3_wrong_repaired", "严格修复至少三道历史错题"),
        ("at_most_1_original_correct_broken", "破坏原生正确题至多一题"),
        ("target_mean_latency_at_most_3pct_over_native", "固定 16 平均端到端开销至多 3%"),
    )
    checks = "，".join(f'{label}{"通过" if result["roi_checks"][key] else "未通过"}' for key, label in roi_checks)
    repairs, broken = result["strict_repair_ids"], result["break_ids"]
    overhead = t[TARGET]["relative_to_native_pct"]
    overhead_ci = t[TARGET]["relative_to_native_ci_pct"]
    relative_uniform = 100 * (t[UNIFORM]["mean_ms"] / t[TARGET]["mean_ms"] - 1)
    lines += [
        "",
        f'目标框严格修复 {len(repairs[TARGET])} 题，含 {len(result["target_repairs_absent_in_displaced_control"])} '
        f'道位移框仍错的题。原生正确题损失 {len(broken[TARGET])} 道。'
        f'相对原生平均端到端开销 {overhead:+.2f}% [{overhead_ci[0]:+.2f}, {overhead_ci[1]:+.2f}]。{checks}。',
        f'整图 +18% 严格修复 {len(repairs[UNIFORM])} 题，相对目标框的平均时延差 {relative_uniform:+.2f}%。',
        "",
        f'两种目标框共享空间变形，实际 RGB 在 {audit["target_hr_lr_distinct_rgb"]}/30 图上有差别。'
        "原图臂直接重采样，低清臂从已缩放的原生像素再重采样。其质量差同时包括源采样及重采样次数。"
        "目标位置来自事先目检，固定 16 计时计入已给出坐标后的整请求开销。结果限于位置已知、按历史得失选入的面板。",
        "",
        f'复核 {audit["qa_rows"]} 条自然 QA 及 {audit["timing_rows"]} 条固定长度计时。'
        f'原生答案／生成 token 历史不一致各 {len(audit["historical_native_text_changes"])}／'
        f'{len(audit["historical_native_token_changes"])} 条。QA 空答／截断／观察到其他计算进程各 '
        f'{audit["empty_qa"]}／{audit["truncated_qa"]}／{audit["competed_qa"]} 条。',
        "",
        "## 逐题原答",
        "",
        "|题目 ID|参考转写|原生|原图目标框|原图位移框|低清目标框|整图 +18%|",
        "|---|---|---|---|---|---|---|",
    ]
    for uid, case in report["cases"].items():
        lines.append("|" + "|".join([uid, cell(case["gold_text"]), *(cell(case["predictions"][arm]) for arm in ARMS)]) + "|")
    return "\n".join(lines) + "\n"


def publish(run, report):
    destination = run / "analysis"
    with TemporaryDirectory(prefix=".analysis-", dir=run) as temporary:
        draft = Path(temporary)
        (draft / "report.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                           encoding="utf-8")
        (draft / "report.md").write_text(render(report), encoding="utf-8")
        with (draft / "scores.jsonl").open("w", encoding="utf-8") as stream:
            for case in report["cases"].values():
                stream.write(json.dumps(case, ensure_ascii=False, allow_nan=False) + "\n")
        if destination.exists():
            require(all((destination / path.name).is_file() and
                        (destination / path.name).read_bytes() == path.read_bytes() for path in draft.iterdir()),
                    "Refusing to replace a different existing analysis")
        else:
            draft.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", "--run-dir", dest="run", type=Path, required=True)
    run = parser.parse_args().run.resolve()
    report = analyze(run)
    publish(run, report)
    print(f'{report["decision"]} {run / "analysis" / "report.json"}')


if __name__ == "__main__":
    main()
