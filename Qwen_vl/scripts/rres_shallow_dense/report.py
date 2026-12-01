"""Score the completed shallow-dense run against the frozen full-benchmark answers."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from scripts.hawk_full.analyze_full import DATASET_COUNTS, official_metrics, target_split
from scripts.rres_night_uniform.report import COLORS, DRAWS, EPS, bootstrap
from scripts.rres_repair.common import read, save, sha

from .protocol import BASELINES as FIXED, CANDIDATE, MATCH_TOLERANCE, NATURAL_CAP, TEXT, TIMING_CAP


STOCK = "rres20"
HISTORY = (*FIXED, "hawk20")
CHART = "ChartQA_TEST"
SEED = 20261124


def unique(items, name):
    result = {row["id"]: row for row in items}
    if len(items) != len(result):
        raise ValueError(f"Duplicate question in {name}")
    return result


def load_inputs(run, panel):
    items = unique(read(run / panel["items_manifest"])["items"], "manifest")
    targets = read(run / panel["targets"])["targets"]
    with (run / panel["references"]).open(encoding="utf-8") as handle:
        references = unique([json.loads(line) for line in handle], "frozen reference")
    main = [uid for ids in panel["main"].values() for uid in ids]
    if (set(items) != set(targets) or set(items) != set(references) or set(main) != set(items)
            or len(main) != len(items) or {d: len(v) for d, v in panel["main"].items()} != DATASET_COUNTS):
        raise ValueError("The official populations or frozen identities differ")
    for domain, ids in panel["main"].items():
        for uid in ids:
            item, ref = items[uid], references[uid]
            if (item["dataset"] != domain or ref["dataset"] != domain or targets[uid]["dataset"] != domain
                    or ref["parent"] != item["parent"] or set(ref["scores"]) != set(HISTORY)):
                raise ValueError(f"Historical and current identities or reference arms differ for {uid}")
    return items, targets, references


def load_requests(run, panel, plan, choice, items):
    timing_arms = plan["timing_arms"]
    if isinstance(timing_arms, list):
        timing_arms = {domain: timing_arms for domain in DATASET_COUNTS}
    if set(timing_arms) != set(DATASET_COUNTS):
        raise ValueError("Missing timing domains")
    for arms in timing_arms.values():
        if len(arms) != len(set(arms)) or not {*FIXED, CANDIDATE} <= set(arms):
            raise ValueError(f"Invalid timing arms {arms}")
    new_arm_run = choice["is_new"] and choice["within_calibration_tolerance"]
    if (not choice["is_new"] or new_arm_run) and choice["arm"] not in timing_arms[TEXT]:
        raise ValueError("The chosen comparator lacks formal TextVQA timing")
    extra = set(plan["matched_qa_ids"])
    expected_extra = set(panel["main"][TEXT]) if new_arm_run else set()
    if (extra != expected_extra or len(extra) != len(plan["matched_qa_ids"])
            or choice["arm"] not in (("uniform_matched",) if choice["is_new"] else FIXED)):
        raise ValueError("The matched-resolution quality roster differs from the calibration decision")
    qa_keys = {(uid, CANDIDATE) for uid in items} | {(uid, choice["arm"]) for uid in extra}
    timing_ids = panel["timing"]
    if len({items[uid]["parent"] for uid in timing_ids}) != len(timing_ids):
        raise ValueError("Each formal timing question must have a distinct parent")
    repeats = plan["timing_repeats"]
    if repeats < 1:
        raise ValueError("Missing timing repetitions")
    time_keys = {(uid, arm, rep) for uid in timing_ids for arm in timing_arms[items[uid]["dataset"]]
                 for rep in range(repeats)}
    qa, timings = {}, {}
    with closing(sqlite3.connect((run / "requests.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        counts = dict(db.execute("SELECT kind, COUNT(*) FROM records GROUP BY kind"))
        attempts = dict(db.execute("SELECT status, COUNT(*) FROM attempts GROUP BY status"))
        if counts != plan["expected"] or db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"Ledger incomplete or corrupt: {counts}, expected {plan['expected']}")
        for kind, uid, domain, parent, arm, rep, cap, raw in db.execute(
            "SELECT kind,id,dataset,parent,arm,repeat,cap,payload_json FROM records WHERE kind IN ('qa','timing')"
        ):
            row = json.loads(raw)
            if (uid not in items or domain != items[uid]["dataset"] or parent != items[uid]["parent"]
                    or row["status"] != "complete" or not row["runtime_integrity"]
                    or not all(row["runtime_integrity"].values())
                    or len(row["output_token_ids"]) != row["generated_tokens"]):
                raise ValueError(f"Unqualified request {kind}/{uid}/{arm}/{rep}")
            if kind == "qa":
                key = (uid, arm)
                if (key not in qa_keys or key in qa or rep != 0 or row["force_length"] or cap != NATURAL_CAP
                        or not 0 < row["generated_tokens"] <= cap):
                    raise ValueError(f"Unexpected natural generation {key}")
                qa[key] = {k: row[k] for k in ("text", "output_token_ids", "actual_keep_tokens",
                                                "image_grid_thw", "truncated", "elapsed_ms")}
            else:
                key = (uid, arm, rep)
                if (key not in time_keys or key in timings or cap != TIMING_CAP or not row["force_length"]
                        or row["generated_tokens"] != cap or row["resource"]["resource_competed"]):
                    raise ValueError(f"Unexpected fixed-length timing {key}")
                wall, first = row["elapsed_ms"], 1000 * row["first_token_seconds"]
                if not (math.isfinite(wall) and math.isfinite(first) and 0 < first <= wall):
                    raise ValueError(f"Invalid clocks at {key}")
                stages = {"vision_encoder": row["stage_milliseconds"]["vision_encoder"]}
                if arm == CANDIDATE:
                    for name in ("shallow_dense_ingress", "shallow_dense_block0", "shallow_dense_fold"):
                        stages[name] = row["stage_milliseconds"][name]
                    stages["dense_resize_wall"] = row["view"]["dense_resize_wall_ms"]
                if any(not math.isfinite(v) or v < 0 for v in stages.values()):
                    raise ValueError(f"Invalid stage duration at {key}")
                timings[key] = (wall, first, stages)
    if set(qa) != qa_keys or set(timings) != time_keys:
        raise ValueError("Missing expected natural generations or paired formal fixed-length calls")
    return counts, attempts, qa, timings, timing_arms


def score_questions(items, targets, references, qa, choice):
    metrics = official_metrics()
    groups = defaultdict(list)
    details = []
    for uid, item in items.items():
        domain, target, ref = item["dataset"], targets[uid], references[uid]
        row = {"id": uid, "dataset": domain, "parent": item["parent"]}
        for field in ("predictions", "scores", "output_ids", "visual_tokens", "grids", "truncated"):
            row[field] = dict(ref[field])
        for arm in HISTORY:
            score = metrics.score(domain, row["predictions"][arm], target)["raw_score"]
            if not math.isclose(score, row["scores"][arm], rel_tol=0, abs_tol=EPS):
                raise ValueError(f"Frozen score for {uid}/{arm} differs from official rescore")
            row["scores"][arm] = score
        arms = [CANDIDATE]
        if choice["is_new"] and choice["within_calibration_tolerance"] and domain == TEXT:
            arms.append(choice["arm"])
        for arm in arms:
            result = qa[uid, arm]
            row["predictions"][arm] = result["text"]
            row["scores"][arm] = metrics.score(domain, result["text"], target)["raw_score"]
            row["output_ids"][arm] = result["output_token_ids"]
            row["visual_tokens"][arm] = result["actual_keep_tokens"]
            row["grids"][arm] = result["image_grid_thw"]
            row["truncated"][arm] = result["truncated"]
        if domain == CHART:
            split = target_split(target)
            color = split == "test_human" and bool(COLORS.search(item["question"]))
            if split != ref["chart_split"] or color != ref["chart_human_color"]:
                raise ValueError(f"Frozen ChartQA subgroup changed for {uid}")
            row.update(chart_split=split, chart_human_color=color)
            groups[split].append(row)
            if split == "test_human":
                groups["test_human_color" if color else "test_human_other"].append(row)
        groups[domain].append(row)
        details.append(row)
    if len(groups["test_human_color"]) != 232 or len(groups["test_human"]) != 1250:
        raise ValueError("ChartQA human or human color-word membership changed")
    return details, groups


def summarize_quality(rows, rng):
    parents = [r["parent"] for r in rows]
    arms = list(rows[0]["scores"])
    values = {a: np.array([r["scores"][a] for r in rows]) for a in arms}
    refs = [a for a in arms if a != CANDIDATE]
    deltas = np.column_stack([values[CANDIDATE] - values[a] for a in refs])
    ci = 100 * np.quantile(bootstrap(deltas, parents, rng), [.025, .975], axis=0)
    contrasts = {}
    for j, arm in enumerate(refs):
        delta = deltas[:, j]
        contrasts[arm] = {
            "delta_pp": float(100 * delta.mean()), "ci_pp": ci[:, j].tolist(),
            "gains": int((delta > EPS).sum()), "harms": int((delta < -EPS).sum()),
        }
    return {"questions": len(rows), "parents": len(set(parents)), "candidate_minus": contrasts,
            "scores_pct": {a: float(100 * v.mean()) for a, v in values.items()},
            "blank": {a: sum(not r["predictions"][a].strip() for r in rows) for a in arms},
            "truncated": {a: sum(r["truncated"][a] for r in rows) for a in arms}}


def summarize_timing(ids, arms, timings, repeats, items, rng):
    parents = [items[uid]["parent"] for uid in ids]
    # axes: question, repetition, arm, (total, first token)
    calls = np.array([[[timings[uid, a, rep][:2] for a in arms] for rep in range(repeats)] for uid in ids])
    averages = calls.mean(axis=(0, 1))
    draws = bootstrap(calls.mean(axis=1).reshape(len(ids), -1), parents, rng).reshape(-1, len(arms), 2)
    costs = {}
    for j, arm in enumerate(arms):
        raw = calls[:, :, j, :]
        stages = [timings[uid, arm, rep][2] for uid in ids for rep in range(repeats)]
        stage_stats = {k: {"mean_ms": float(np.mean([s[k] for s in stages])),
                           "p95_ms": float(np.quantile([s[k] for s in stages], .95))}
                       for k in stages[0]}
        cost = {"parents": len(parents), "requests": len(parents) * repeats, "stage_ms": stage_stats}
        for i, name in enumerate(("total", "first_token")):
            cost[name] = {"mean_ms": float(averages[j, i]), "p50_ms": float(np.median(raw[:, :, i])),
                          "p95_ms": float(np.quantile(raw[:, :, i], .95))}
            for baseline in (STOCK, CANDIDATE):
                base_index = arms.index(baseline)
                ratios = 100 * (draws[:, j, i] / draws[:, base_index, i] - 1)
                cost[name]["over_" + baseline] = {
                    "pct": float(100 * (averages[j, i] / averages[base_index, i] - 1)),
                    "ci_pct": np.quantile(ratios, [.025, .975]).tolist(),
                }
        costs[arm] = cost
    return costs


def render(report):
    lines = ["# 浅层密网格的三域全量结果", "",
             "A 在全部 8,265 道公开题上重新生成。R-res、两档固定升清及 HAWK 使用冻结的逐题回答，"
             "按同一版本的原始指标重新核分。时延来自本次独立固定 16 token 的请求。", "",
             "|范围|题数|A|R-res|+6%|+12%|HAWK|", "|---|---:|---:|---:|---:|---:|---:|"]
    for group, q in report["quality"].items():
        scores = "|".join(f'{q["scores_pct"][arm]:.2f}%' for arm in (CANDIDATE, *HISTORY))
        lines.append(f'|{group}|{q["questions"]}|{scores}|')
    lines += ["", "区间按父图配对重采样，保持逐题权重。提分与掉分分别按逐题共识分或正确率计算。", "",
              "|范围|A 的比较基线|净差 pp|95% 区间|提分 / 掉分|", "|---|---|---:|---:|---:|"]
    for group, quality in report["quality"].items():
        for arm, comparison in quality["candidate_minus"].items():
            lo, hi = comparison["ci_pp"]
            lines.append(f'|{group}|{arm}|{comparison["delta_pp"]:+.2f}|[{lo:+.2f}, {hi:+.2f}]|'
                         f'{comparison["gains"]} / {comparison["harms"]}|')
    lines += ["", "|范围|固定 16 档位|总均值 ms|总 P95 ms|首 token 均值 ms|总时延相对 R-res|首 token 相对 R-res|",
              "|---|---|---:|---:|---:|---:|---:|"]
    for domain, timing in report["timing"].items():
        for arm, v in timing.items():
            wall, first = v["total"], v["first_token"]
            lines.append(f'|{domain}|{arm}|{wall["mean_ms"]:.2f}|{wall["p95_ms"]:.2f}|{first["mean_ms"]:.2f}|'
                         f'{wall["over_rres20"]["pct"]:+.2f}%|{first["over_rres20"]["pct"]:+.2f}%|')
    lines += ["", "各阶段的均值和 P95 单独报告。三个密网格 GPU 事件嵌套在视觉编码事件内。", "",
              "|范围|条件|阶段|平均 ms|P95 ms|", "|---|---|---|---:|---:|"]
    for domain, timing in report["timing"].items():
        for arm, v in timing.items():
            for name, stage in v["stage_ms"].items():
                lines.append(f'|{domain}|{arm}|{name}|{stage["mean_ms"]:.2f}|{stage["p95_ms"]:.2f}|')
    m = report["matched_comparison"]
    label = "通过" if m["time_match_qualified"] else "未通过"
    if m["quality"] is not None:
        matched_text = (f'该整图基线相对 A 的正式平均时延差为 {m["formal_baseline_over_candidate_pct"]:+.2f}%，'
                        f'校准和正式计时的 ±5% 匹配条件{label}。A 相对该基线的全量分差为 '
                        f'{m["quality"]["delta_pp"]:+.2f}pp。')
    else:
        matched_text = (f'最接近档位在校准中仍偏离 {m["calibration_baseline_over_candidate_pct"]:+.2f}%，'
                        '超出 ±5% 门槛，按协议结束该档比较。')
    lines += ["", f'TextVQA 校准选择面积倍率 {m["factor"]:.2f}。' + matched_text, "",
              "三个数据集分别报告。公开基准有既往研究曝光，计时覆盖抽取的父图。各区间为描述性 95% 区间，"
              "未调整多重比较。逐题分数、原始回答及输出 token 见 scores.jsonl。", ""]
    return "\n".join(lines)


def analyze(run, output="analysis"):
    run = Path(run).resolve()
    if not output or Path(output).name != output:
        raise ValueError("Output must name a single new analysis directory")
    dest = run / output
    if dest.exists():
        raise FileExistsError(dest)
    panel = read(run / "panel.json")
    plan = read(run / "execution_plan.json")
    choice = read(run / "data/latency_choice.json")
    items, targets, refs = load_inputs(run, panel)
    counts, attempts, qa, timings, arms = load_requests(run, panel, plan, choice, items)
    rows, groups = score_questions(items, targets, refs, qa, choice)
    rng = np.random.default_rng(SEED)
    quality = {key: summarize_quality(group, rng) for key, group in groups.items()}
    cost = {}
    for domain in DATASET_COUNTS:
        ids = [uid for uid in panel["timing"] if items[uid]["dataset"] == domain]
        cost[domain] = summarize_timing(ids, arms[domain], timings, plan["timing_repeats"], items, rng)
    matched_arm = choice["arm"]
    formal = cost[TEXT].get(matched_arm)
    formal_diff = formal["total"]["over_" + CANDIDATE] if formal else None
    cal_diff = choice["calibration_relative_diff"]
    calibration_ok = abs(cal_diff) <= MATCH_TOLERANCE
    if calibration_ok != choice["within_calibration_tolerance"]:
        raise ValueError("Calibration decision inconsistent with the recorded relative difference")
    formal_ok = formal_diff is not None and abs(formal_diff["pct"]) <= 100 * MATCH_TOLERANCE
    report = {
        "counts": counts, "attempts": attempts, "freeze_sha256": sha(run / "freeze.json"),
        "historical_scores_sha256": sha(run / panel["references"]), "bootstrap_seed": SEED,
        "bootstrap_draws": DRAWS, "quality": quality, "timing": cost,
        "matched_comparison": {
            "arm": matched_arm, "factor": choice["factor"], "new_text_answers": len(plan["matched_qa_ids"]),
            "calibration_baseline_over_candidate_pct": 100 * cal_diff,
            "formal_baseline_over_candidate_pct": formal_diff["pct"] if formal_diff else None,
            "formal_ci_pct": formal_diff["ci_pct"] if formal_diff else None,
            "calibration_within_five_pct": calibration_ok,
            "formal_within_five_pct": formal_ok, "time_match_qualified": calibration_ok and formal_ok,
            "quality": quality[TEXT]["candidate_minus"].get(matched_arm),
        },
    }
    with TemporaryDirectory(prefix=".analysis-", dir=run) as temp:
        staged = Path(temp) / output
        staged.mkdir()
        save(staged / "report.json", report)
        (staged / "report.md").write_text(render(report), encoding="utf-8")
        with (staged / "scores.jsonl").open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        staged.rename(dest)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", default="analysis")
    args = parser.parse_args()
    analyze(args.run, args.output)
