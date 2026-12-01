"""Measure quality, retained sampling and request cost for frozen crop plans."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import re
import sqlite3

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import read, save, sha

from .protocol import ARMS, NATURAL_CAP, NEW, ROLES as DATASET_ROLES, TIMING_CAP, TIMING_REPEATS


STOCK_ARMS = ("rres20", "uniform106")
TRIM_ARMS = ("trim106", "trim85")
FALLBACKS = {"trim106": "uniform106", "trim85": "uniform85"}
SCORE_ARMS = (*ARMS, "hawk20")
ROLE_LABELS = {"confirm": "TextVQA", "transfer": "ChartQA", "real": "RealWorldQA",
               "test_human": "ChartQA 人写题", "test_augmented": "ChartQA 自动题",
               "test_human_color": "ChartQA 人写颜色题", "test_human_other": "ChartQA 其余人写题"}
COLORS = re.compile(r"\b(?:red|blue|green|orange|yellow|purple|black|grey|gray|pink|colou?r)\b", re.I)
DRAWS = 5000
EPS = 1e-9
QUALITY_COMPARISONS = (
    ("uniform106", "rres20"), ("uniform85", "rres20"), ("uniform85", "uniform106"),
    ("trim106", "uniform106"), ("trim85", "uniform85"), ("trim85", "uniform106"), ("trim85", "rres20"),
    ("guarded", "rres20"), ("guarded", "uniform106"), ("guarded", "uniform85"),
    ("guarded", "hawk20"),
)
CROP_COMPARISONS = (("trim106", "uniform106"), ("trim85", "uniform85"), ("trim85", "uniform106"))


def cluster_draws(values, parents, rng):
    """Resample whole source parents and retain the per-question weighting."""
    table = np.asarray(values, dtype=float)
    if table.ndim != 2 or not len(table) or len(table) != len(parents) or not np.isfinite(table).all():
        raise ValueError("Expected a finite paired observation matrix")
    _, inverse = np.unique(parents, return_inverse=True)
    sizes = np.bincount(inverse)
    totals = np.zeros((len(sizes), table.shape[1]))
    np.add.at(totals, inverse, table)
    blocks = []
    for start in range(0, DRAWS, 128):
        picked = rng.integers(len(sizes), size=(min(128, DRAWS-start), len(sizes)))
        blocks.append(totals[picked].sum(axis=1) / sizes[picked].sum(axis=1)[:, None])
    return np.concatenate(blocks, axis=0)


def grouped_quality(rows, rng, comparisons=QUALITY_COMPARISONS):
    if not rows:
        return {"questions": 0, "parents": 0, "scores_pct": {}, "contrasts": {}}
    parents = [row["parent"] for row in rows]
    scores = {arm: np.array([row["scores"][arm] for row in rows]) for arm in SCORE_ARMS}
    deltas = np.column_stack([scores[a] - scores[b] for a, b in comparisons])
    ci = 100*np.quantile(cluster_draws(deltas, parents, rng), [.025, .975], axis=0)
    pairs = {}
    for index, (arm, reference) in enumerate(comparisons):
        delta = deltas[:, index]
        pairs[f"{arm} − {reference}"] = {
            "pp": float(100*delta.mean()), "ci_pp": ci[:, index].tolist(),
            "gains": int((delta > EPS).sum()), "harms": int((delta < -EPS).sum()),
            "gain_mass_pp": float(100*np.maximum(delta, 0.).mean()),
            "harm_mass_pp": float(100*np.maximum(-delta, 0.).mean()),
            "zero_to_positive": int(((scores[reference] == 0) & (scores[arm] > 0)).sum()),
            "perfect_to_lower": int(((scores[reference] == 1) & (scores[arm] < 1)).sum()),
        }
    return {
        "questions": len(rows), "parents": len(set(parents)),
        "scores_pct": {arm: float(100*v.mean()) for arm, v in scores.items()}, "contrasts": pairs,
    }


def numeric_summary(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    if not np.isfinite(values).all():
        raise ValueError("Non-finite summary input")
    return {"min": float(values.min()), "median": float(np.median(values)), "mean": float(values.mean()),
            "p10": float(np.quantile(values, .10)), "p90": float(np.quantile(values, .90)),
            "max": float(values.max())}


def retained_fraction(box, source_wh):
    x0, y0, x1, y1 = box
    w, h = source_wh
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"Crop is outside source raster: {box}/{source_wh}")
    return (x1-x0)*(y1-y0)/(w*h)


def actual_sampling_xy(action, stock, source_wh):
    x0, y0, x1, y1 = action["bbox"]
    ratios = zip(action["wh"], (x1-x0, y1-y0), stock["wh"], source_wh)
    return [min(1., new_pixels/content_pixels) / min(1., stock_pixels/full_pixels)
            for new_pixels, content_pixels, stock_pixels, full_pixels in ratios]


def action_grid(action):
    w, h = action["wh"]
    if w % 28 or h % 28 or w*h//784 != action["actual_k"]:
        raise ValueError(f"Reported processor grid and measured budget disagree: {action}")
    return [[1, h//14, w//14]]


def full_box(plan):
    return [0, 0, *plan["trim"]["source_wh"]]


def is_cropped(plan, arm):
    return list(plan["actions"][arm]["bbox"]) != full_box(plan)


def expected_keys(panel, plans):
    main = panel["main"]
    timings = panel["timing"]
    if len(set(main)) != len(main) or len(set(timings)) != len(timings) or not set(timings) <= set(main):
        raise ValueError("Invalid question roster")
    grouped_timing = [identity for group in panel["timing_groups"].values() for identity in group]
    if len(grouped_timing) != len(timings) or set(grouped_timing) != set(timings):
        raise ValueError("Timing groups must cover the timing roster with no repeated questions")
    return {
        ("qa", identity, arm, 0)
        for identity in main
        for arm in NEW
        if arm == "uniform85" or is_cropped(plans[identity], arm)
    } | {
        ("timing", identity, arm, repeat)
        for identity in timings
        for arm in ARMS
        for repeat in range(TIMING_REPEATS)
    }


def load_ledger(run, panel, plans):
    uri = (run/"requests.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        counts = dict(db.execute("SELECT kind,COUNT(*) FROM records GROUP BY kind"))
        attempts = dict(db.execute("SELECT status,COUNT(*) FROM attempts GROUP BY status"))
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",) or counts != panel["expected"]:
            raise ValueError(f"Native journal integrity or counts failed: {counts}")
        records = {}
        for kind, identity, arm, repeat, cap, payload in db.execute(
                "SELECT kind,id,arm,repeat,cap,payload_json FROM records WHERE kind IN ('qa','timing')"):
            key = kind, identity, arm, repeat
            if key in records:
                raise ValueError(f"Duplicate completed request: {key}")
            records[key] = cap, json.loads(payload)
    if records.keys() != expected_keys(panel, plans):
        raise ValueError("Joined logical/physical roster differs from the frozen panel and crop plans")
    return counts, attempts, records


def checked_native(key, row, item, plan, action, timing):
    cap, payload = row
    native = payload["native"]
    x0, y0, x1, y1 = plan["bbox"]
    if (any(payload[name] != item[name] for name in ("id", "dataset", "parent"))
            or payload["action"] != action or payload["crop_bbox"] != plan["bbox"]
            or payload["effective_input_wh"] != [x1 - x0, y1 - y0]
            or native["status"] != "complete" or not native["runtime_integrity"]
            or not all(native["runtime_integrity"].values())
            or native["image_grid_thw"] != action_grid(plan)
            or native["actual_keep_tokens"] != native["initial_visual_tokens"]
            or native["actual_keep_tokens"] != plan["actual_k"]
            or native["min_pixels"] != native["max_pixels"] or native["min_pixels"] != plan["pixels"]
            or native["source_image_size"] != item["source_wh"]
            or native["generated_tokens"] != len(native["output_token_ids"])
            or not 1 <= native["generated_tokens"] <= cap):
        raise ValueError(f"Native identity or geometry mismatch: {key}")
    if timing:
        if not native["force_length"] or cap != TIMING_CAP or native["generated_tokens"] != TIMING_CAP:
            raise ValueError(f"Fixed16 count mismatch: {key}")
        resource = payload["resource"]
        if resource["resource_competed"]:
            raise ValueError(f"Contended request entered the timing ledger: {key}")
    elif native["force_length"] or cap != NATURAL_CAP:
        raise ValueError(f"Natural request has forced generation: {key}")
    return native


def verify_plan(item, plan):
    source_wh = item["source_wh"]
    if plan["trim"]["source_wh"] != source_wh:
        raise ValueError(f"Crop source size differs from the manifest: {item['id']}")
    actions = plan["actions"]
    for arm in (*STOCK_ARMS, *NEW):
        action_grid(actions[arm])
        retained_fraction(actions[arm]["bbox"], source_wh)
        if actions[arm]["trim_applied"] != is_cropped(plan, arm):
            raise ValueError(f"Crop flag and physical extent disagree: {item['id']}/{arm}")
    for arm in (*STOCK_ARMS, "uniform85"):
        if is_cropped(plan, arm):
            raise ValueError(f"Whole-image condition was cropped: {item['id']}/{arm}")
    for arm, fallback in FALLBACKS.items():
        if not is_cropped(plan, arm) and actions[arm]["wh"] != actions[fallback]["wh"]:
            raise ValueError(f"Cannot replay {fallback} at a different output grid")
    ratio = actual_sampling_xy(actions["trim85"], actions["uniform106"], source_wh)
    if len(plan["sampling_ratio_xy"]) != 2 or any(
            not math.isclose(x, y, abs_tol=1e-7, rel_tol=1e-7) for x, y in zip(ratio, plan["sampling_ratio_xy"])):
        raise ValueError(f"Guarded effective sampling disagrees with geometry: {item['id']}")
    if bool(plan["adaptive_eligible"]) != (plan["adaptive_action"] == "trim85"):
        raise ValueError(f"Guarded action differs from frozen eligibility: {item['id']}")
    if plan["adaptive_action"] not in ("trim85", "uniform106"):
        raise ValueError(f"Unknown adaptive action: {item['id']}")
    if plan["adaptive_eligible"] and (
            not is_cropped(plan, "trim85") or actions["trim85"]["actual_k"] >= actions["uniform106"]["actual_k"]
            or min(ratio) < .98 - EPS):
        raise ValueError(f"Guarded action violated its actual K or sampling constraint: {item['id']}")


def score_questions(panel, items, plans, targets, history, records):
    metrics = official_metrics()
    rows = []
    for identity in panel["main"]:
        item, plan, targets_row = items[identity], plans[identity], targets[identity]
        verify_plan(item, plan)
        raw = {}
        logical_sources = {}
        historical = history[identity]
        for arm in (*STOCK_ARMS, "hawk20"):
            reference = historical[arm]
            if reference["image_path"] != item["image_path"] or reference["prompt"] != item["prompt"]:
                raise ValueError(f"Historical source or prompt mismatch: {identity}/{arm}")
            if arm != "hawk20" and (reference["image_grid_thw"] != action_grid(plan["actions"][arm])
                                    or reference["actual_keep_tokens"] != plan["actions"][arm]["actual_k"]):
                raise ValueError(f"Historical actual grid differs from the current plan: {identity}/{arm}")
            if reference["score"] != metrics.score(item["dataset"], reference["text"], targets_row)["raw_score"]:
                raise ValueError(f"Historical native score failed to reproduce: {identity}/{arm}")
            raw[arm] = reference
            logical_sources[arm] = "historical"

        for arm in NEW:
            if arm in FALLBACKS and not is_cropped(plan, arm):
                logical_sources[arm] = FALLBACKS[arm]
                raw[arm] = raw[logical_sources[arm]]
                continue
            key = ("qa", identity, arm, 0)
            native = checked_native(key, records[key], item, plan["actions"][arm], arm, timing=False)
            score = metrics.score(item["dataset"], native["text"], targets_row)["raw_score"]
            raw[arm] = {**native, "score": score}
            logical_sources[arm] = "fresh"

        guard = plan["adaptive_action"]
        raw["guarded"] = raw[guard]
        logical_sources["guarded"] = guard
        role = DATASET_ROLES[item["dataset"]]
        if item.get("role", role) != role:
            raise ValueError(f"Item is in the wrong official evaluation role: {identity}")
        ratio = {a: actual_sampling_xy(plan["actions"][a], plan["actions"]["uniform106"], item["source_wh"])
                 for a in TRIM_ARMS}
        result = {
            "id": identity, "parent": item["parent"], "dataset": item["dataset"], "role": role,
            "scores": {arm: raw[arm]["score"] for arm in SCORE_ARMS},
            "predictions": {arm: raw[arm]["text"] for arm in SCORE_ARMS},
            "output_token_ids": {arm: raw[arm]["output_token_ids"] for arm in SCORE_ARMS},
            "actual_k": {arm: raw[arm]["actual_keep_tokens"] for arm in SCORE_ARMS},
            "grids": {arm: raw[arm]["image_grid_thw"] for arm in SCORE_ARMS},
            "truncated": {arm: raw[arm]["truncated"] for arm in SCORE_ARMS},
            "logical_sources": logical_sources,
            "cropped": {arm: is_cropped(plan, arm) for arm in TRIM_ARMS},
            "trim_bbox": plan["trim"]["bbox"], "source_wh": item["source_wh"],
            "crop_reason": plan["trim"]["reason"], "detected": plan["trim"]["detected"],
            "removed_area_fraction": 1.-retained_fraction(plan["trim"]["bbox"], item["source_wh"]),
            "sampling_ratio_xy_to_uniform106": ratio,
            "adaptive_eligible": plan["adaptive_eligible"],
        }
        if role == "transfer":
            split = targets_row.get("split") or targets_row["source_annotation_fields"]["split"]
            result.update(chart_split=split, chart_human_color=(split == "test_human" and bool(COLORS.search(item["question"]))))
        rows.append(result)
    return rows


def crop_diagnostics(rows, rng):
    summaries = {}
    for arm, reference in CROP_COMPARISONS:
        cropped = [r for r in rows if r["cropped"][arm]]
        exact = [r for r in cropped if r["actual_k"][arm] == r["actual_k"][reference]]
        close = [r for r in cropped if abs(r["actual_k"][arm]-r["actual_k"][reference]) <=
                 max(4, .03*r["actual_k"][reference])]
        stats = {"cropped_questions": len(cropped), "cropped_share": len(cropped)/len(rows)}
        plans = (("all_cropped", cropped), ("exact_k", exact), ("within_3pct_or_4_tokens", close))
        for key, subset in plans:
            stats[key] = grouped_quality(subset, rng, ((arm, reference),))
        summaries[f"{arm} − {reference}"] = stats
    cropped_rows = [r for r in rows if any(r["cropped"].values())]
    eligible = [r for r in rows if r["adaptive_eligible"]]
    result = {
        "crop_count": len(cropped_rows), "crop_share": len(cropped_rows)/len(rows),
        "detected_count": sum(r["detected"] for r in rows),
        "guarded_accept_count": len(eligible), "guarded_accept_share": len(eligible)/len(rows),
        "guarded_perfect_on_eligible_ceiling_pp_vs_uniform106": (
            100*sum(1.-r["scores"]["uniform106"] for r in eligible)/len(rows)),
        "removed_area_fraction_among_effective_crops": numeric_summary([r["removed_area_fraction"] for r in cropped_rows]),
        "actual_k": {arm: numeric_summary([r["actual_k"][arm] for r in rows]) for arm in SCORE_ARMS},
        "same_grid_as_uniform106_counts": {arm: sum(r["grids"][arm] == r["grids"]["uniform106"] for r in rows)
                                             for arm in STOCK_ARMS[:1]+("uniform85",)},
        "sampling_ratio_xy_to_uniform106_among_effective_crop": {
            arm: {axis: numeric_summary([r["sampling_ratio_xy_to_uniform106"][arm][k]
                                          for r in cropped_rows if r["cropped"][arm]])
                  for k, axis in enumerate(("x","y"))}
            for arm in TRIM_ARMS},
        "sampled_x_and_y_ge_uniform106_count": {
            arm:sum(r["cropped"][arm] and min(r["sampling_ratio_xy_to_uniform106"][arm]) >= 1.-EPS for r in rows)
            for arm in TRIM_ARMS},
        "crop_reason_counts": dict(Counter(r["crop_reason"] for r in rows)),
        "guarded_eligible_quality": grouped_quality(eligible, rng, (("guarded", "uniform106"),)),
        "comparison": summaries,
    }
    return result


def timing_for_group(ids, items, plans, records, rng):
    if not ids:
        return {}
    timings, means = {}, []
    for arm in ARMS:
        rows, per_item = [], []
        for identity in ids:
            plan = plans[identity]
            action = plan["adaptive_action"] if arm == "guarded" else arm
            call_ms = []
            for repeat in range(TIMING_REPEATS):
                key = ("timing", identity, arm, repeat)
                row = records[key]
                native = checked_native(key, row, items[identity], plan["actions"][action], action, timing=True)
                payload = row[1]
                elapsed, transit = payload["elapsed_ms"], payload["router_ms"]
                if not all(math.isfinite(t) for t in (elapsed, transit)) or not (
                        0 <= transit <= elapsed and elapsed > 0):
                    raise ValueError(f"Fresh timing changed its plan or reported invalid time: {key}")
                rows.append((elapsed, transit, 1000*native["first_logits_seconds"], 1000*native["first_token_seconds"],
                             native["actual_keep_tokens"], native["peak_allocated_bytes"], action, is_cropped(plan, action)))
                call_ms.append(elapsed)
            per_item.append(float(np.mean(call_ms)))
        means.append(per_item)
        values = np.array([row[:6] for row in rows])
        if not np.isfinite(values).all() or np.any(values[:, 2:4] <= 0):
            raise ValueError(f"Invalid ordered token timings for {arm}")
        timings[arm] = {
            "requests": len(rows), "questions": len(ids), "parents": len({items[i]["parent"] for i in ids}),
            "mean_ms": float(values[:, 0].mean()), "median_ms": float(np.median(values[:, 0])),
            "p95_ms": float(np.quantile(values[:, 0], .95)),
            "router_mean_ms": float(values[:, 1].mean()),
            "model_first_logits_mean_ms": float(values[:, 2].mean()),
            "model_first_token_mean_ms": float(values[:, 3].mean()),
            "mean_actual_k": float(values[:, 4].mean()),
            "model_phase_peak_allocated_bytes": int(values[:, 5].max()),
            "cropped_requests": sum(row[7] for row in rows),
            "action_counts": dict(Counter(row[6] for row in rows)),
        }
    bootstrap = cluster_draws(np.array(means).T, [items[i]["parent"] for i in ids], rng)
    for arm, value in timings.items():
        col = ARMS.index(arm)
        for ref in STOCK_ARMS:
            ref_col = ARMS.index(ref)
            value[f"over_{ref}_pct"] = 100*(value["mean_ms"]/timings[ref]["mean_ms"] - 1.)
            value[f"over_{ref}_ci_pct"] = (100*np.quantile(bootstrap[:, col]/bootstrap[:, ref_col] - 1.,
                                                            [.025, .975])).tolist()
    return timings


def workload_accounting(quality, timing):
    """Give conditional compensation under observed reference timings, without a deployment mixture."""
    if any(not timing.get(domain) for domain in ("confirm", "transfer", "real")):
        return {}
    savings = {role: timing[role]["rres20"]["mean_ms"]-timing[role]["uniform85"]["mean_ms"]
               for role in ("transfer", "real")}
    text_increases = {arm: timing["confirm"][arm]["mean_ms"]-timing["confirm"]["rres20"]["mean_ms"]
                      for arm in ("uniform106", "guarded")}
    lower = {}
    for role, saving in savings.items():
        lower[role] = {"savings_ms_per_request_vs_rres20": saving,
                       "gain_vs_rres": quality[role]["contrasts"]["uniform85 − rres20"],
                       "gain_vs_uniform106": quality[role]["contrasts"]["uniform85 − uniform106"]}
    mixes = {}
    for arm, added in text_increases.items():
        cases = {}
        for role, savings_per_call in savings.items():
            cases[role+"_requests_per_text"] = (0. if added <= 0 else
                                                added/savings_per_call if savings_per_call > 0 else None)
        mixes[arm] = {"extra_text_ms_per_request_vs_rres20": added, **cases}
    return {
        "lower_uniform85": lower, "conditional_offsets": mixes,
        "scope": "Uses only the public hash timing strata. Equal expected mean latency assumes unchanged "
                 "request mix and these empirical per-domain costs; no deployment mix is specified.",
    }


def render(report):
    lines = [
        "# R-res 裁白与固定分辨率全量配对", "",
        "R-res、Uniform106 和 HAWK 的同题原始回答从冻结记录重新核分。"
        "Uniform85 逐题实跑。有效裁剪的两档逐题实跑，整图回退沿用相同网格的回答。"
        "guarded 使用诊断前冻结的采样条件。各档时延均为独立实测。", "",
        "|范围|题数|父图数|R-res|Uniform106|Uniform85|Trim106|Trim85|Guarded|历史 HAWK|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    quality = report["quality"]
    for role, row in quality.items():
        values = " | ".join(f'{row["scores_pct"][arm]:.2f}%' for arm in SCORE_ARMS)
        lines.append(f'|{ROLE_LABELS.get(role, role)}|{row["questions"]}|{row["parents"]}|{values}|')

    for role in ("confirm", "transfer", "real"):
        panel = quality[role]
        crop = report["geometry"][role]
        lines.extend([
            "", f'## {ROLE_LABELS[role]}', "",
            f'边框检测触发 {crop["detected_count"]} 题，有效裁剪 {crop["crop_count"]}/{panel["questions"]} 题。'
            f'Guarded 选择低预算裁剪 {crop["guarded_accept_count"]}/{panel["questions"]} 题。'
            f'其已选题全部满分时，相对 Uniform106 的全组增分上限为 '
            f'{crop["guarded_perfect_on_eligible_ceiling_pp_vs_uniform106"]:.2f} pp。'
            f'独立计时覆盖 {report["timing"][role]["rres20"]["questions"]} 张哈希抽图。', "",
            "|配对比较|差值 pp|父图配对 95% 区间|提分|降分|", "|---|---:|---:|---:|---:|",
        ])
        for compare, q in panel["contrasts"].items():
            lo, hi = q["ci_pp"]
            lines.append(f'|{compare}|{q["pp"]:+.2f}|[{lo:+.2f}, {hi:+.2f}]|{q["gains"]}|{q["harms"]}|')
        lines.extend([
            "", "|有效裁剪中的比较|样本口径|题数|差值 pp|提分|降分|", "|---|---|---:|---:|---:|---:|",
        ])
        for compare, stats in crop["comparison"].items():
            for key, label in (("all_cropped", "全部有效裁剪"), ("exact_k", "实际 K 完全相同"),
                               ("within_3pct_or_4_tokens", "实际 K 差在 3% 或 4 个 token 以内")):
                group = stats[key]
                q = group["contrasts"].get(compare)
                score = f'{q["pp"]:+.2f}|{q["gains"]}|{q["harms"]}' if q else "—|—|—"
                lines.append(f'|{compare}|{label}|{group["questions"]}|{score}|')
        lines.extend(["", "|计时面板|条件|平均 ms|中位 ms|P95 ms|路由平均 ms|首 logits 均值 ms|相对 R-res|相对 Uniform106|实际 K 均值|",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for group, label in ((role, "哈希抽图"), ("cropped_"+role, "裁剪富集")):
            for arm, v in report["timing"].get(group, {}).items():
                lines.append(f'|{label}|{arm}|{v["mean_ms"]:.2f}|{v["median_ms"]:.2f}|{v["p95_ms"]:.2f}|'
                             f'{v["router_mean_ms"]:.2f}|{v["model_first_logits_mean_ms"]:.2f}|'
                             f'{v["over_rres20_pct"]:+.2f}%|{v["over_uniform106_pct"]:+.2f}%|{v["mean_actual_k"]:.2f}|')

    lines.extend(["", "## 跨请求的时延账", ""])
    for role, result in report["conditional_workload"]["lower_uniform85"].items():
        diff = result["gain_vs_rres"]
        lines.append(f'- {ROLE_LABELS[role]} 改用 Uniform85，每请求节省 '
                     f'{result["savings_ms_per_request_vs_rres20"]:+.2f} ms，'
                     f'相对 R-res 净变化 {diff["pp"]:+.2f} pp（{diff["gains"]} 提分／{diff["harms"]} 降分）。')
    for arm, cost in report["conditional_workload"]["conditional_offsets"].items():
        chart = cost["transfer_requests_per_text"]
        real = cost["real_requests_per_text"]
        prices = [f'{name} {count:.2f} 次' for name, count in (("ChartQA", chart), ("RealWorldQA", real))
                  if count is not None]
        scenario = "。单独用其中一域来抵销时，每条 Text 请求对应 " + " 或 ".join(prices) if prices else ""
        lines.append(f'- TextVQA 改用 {arm}，每请求变化 {cost["extra_text_ms_per_request_vs_rres20"]:+.2f} ms{scenario}。')
    lines.extend([
        "", "抵销比例用哈希抽图的平均时延估算。需结合实际各域请求份额，单独核对各域的质量损失。"
        "裁剪富集计时单列。几何采样是按每轴输出对源像素的比率，源像素以上的放大按 1 计。"
        "实际 K、采样分布、每题修复和损伤、置信区间及逻辑回退见 JSON。",
        "",
    ])
    return "\n".join(lines)


def analyze(run, output="analysis"):
    run = Path(run).resolve()
    if Path(output).name != output:
        raise ValueError("Analysis output must name a single directory")
    panel = read(run/"panel.json")
    manifest = read(run/"data/manifest.json")
    items = {item["id"]: item for item in manifest}
    plans = read(run/"data/plans.json")
    history = read(run/"data/historical.json")
    targets = read(run/"data/targets_private.json")
    if len(items) != len(manifest) or not (set(items) == set(panel["main"]) == set(plans) == set(history) == set(targets)):
        raise ValueError("Frozen physical inputs, plans, references and targets must share the same identity set")
    counts, attempts, ledger = load_ledger(run, panel, plans)
    rows = score_questions(panel, items, plans, targets, history, ledger)
    groups = {role: [] for role in DATASET_ROLES.values()}
    for row in rows:
        role = row["role"]
        groups[role].append(row)
        if role == "transfer":
            split = row["chart_split"]
            groups.setdefault(split, []).append(row)
            if split == "test_human":
                group = "test_human_color" if row["chart_human_color"] else "test_human_other"
                groups.setdefault(group, []).append(row)
    if any(not group for group in groups.values()) or (len(groups["transfer"]) == 2500 and
                                                       len(groups.get("test_human_color", ())) != 232):
        raise ValueError("The official evaluation or Chart color subgroup is incomplete")
    rng = np.random.default_rng(20261122)
    quality = {role: grouped_quality(group, rng) for role, group in groups.items()}
    geometry = {role: crop_diagnostics(group, rng) for role, group in groups.items()}
    timings = {role: timing_for_group(ids, items, plans, ledger, rng)
               for role, ids in panel["timing_groups"].items()}
    diagnostics = defaultdict(Counter)
    for row in rows:
        for arm in SCORE_ARMS:
            key = row["role"]
            diagnostics[key][arm+"_blank"] += not row["predictions"][arm].strip()
            diagnostics[key][arm+"_truncated"] += row["truncated"][arm]
    report = {
        "counts": counts, "attempts": attempts, "freeze_sha256": sha(run/"freeze.json"),
        "quality": quality, "geometry": geometry, "timing": timings,
        "conditional_workload": workload_accounting(quality, timings),
        "diagnostics": {role: dict(counts) for role, counts in diagnostics.items()},
    }
    markdown = render(report)
    destination = run/output
    destination.mkdir(exist_ok=False)
    save(destination/"report.json", report)
    (destination/"report.md").write_text(markdown, encoding="utf-8")
    with (destination/"scores.jsonl").open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", default="analysis")
    args = parser.parse_args()
    analyze(args.run, args.output)
