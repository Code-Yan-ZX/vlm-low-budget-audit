"""Score the fixed aspect-preserving canvas and same-area distorted control."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from scripts.hawk_full.analyze_full import DATASET_COUNTS, official_metrics
from scripts.rres_night_uniform.report import DRAWS, EPS, bootstrap
from scripts.rres_repair.common import read, save, sha
from .protocol import ARMS, NATURAL_CAP, TIMING_CAP, TIMING_REPEATS


STOCK, FIT, CONTROL = ARMS
TEXT, REAL, CHART = "TextVQA_VAL", "RealWorldQA", "ChartQA_TEST"
MAIN, TRANSFER, TRAIN = "text_val", "real", "text_train"
SEED = 20261124


def load_inputs(run, panel):
    manifest = read(run / panel["items_manifest"])["items"]
    items = {r["id"]: r for r in manifest}
    labels = read(run / panel["targets"])["targets"]
    refs = read(run / panel["references"])
    official = read(run / "data/official_baseline.json")
    groups = panel["groups"]
    if (set(groups) != {MAIN, TRANSFER, TRAIN} or sum(map(len, groups.values())) != len(items)
            or len(manifest) != len(items) or set().union(*groups.values()) != set(items)
            or len(panel["main"]) != len(items) or set(panel["main"]) != set(items)
            or set(items) != set(refs) or set(items) != set(labels)
            or Counter(r["dataset"] for r in official.values()) != DATASET_COUNTS):
        raise ValueError("Evaluation rosters, historical references or full policy population differ")
    if {key: len(ids) for key, ids in groups.items()} != {MAIN: 1568, TRANSFER: 32, TRAIN: 111}:
        raise ValueError("Incomplete official trigger or training-split transfer cohort")
    if {items[u]["parent"] for u in groups[MAIN]} & {items[u]["parent"] for u in groups[TRAIN]}:
        raise ValueError("Transfer and discovery images must be disjoint")
    for group, ids in groups.items():
        for uid in ids:
            item = items[uid]
            w, h = item["source_wh"]
            grid = item["A_grid"]
            if (item["group"] != group or max(w, h) * 3 != min(w, h) * 4 or
                    grid != ([1, 26, 36] if w > h else [1, 36, 26])):
                raise ValueError(f"Incorrect trigger geometry {uid}")
            if group == TRAIN:
                if uid in official:
                    raise ValueError(f"TRAIN identity in full official roster {uid}")
            elif (uid not in official or item["dataset"] != official[uid]["dataset"]
                    or item["parent"] != official[uid]["parent"]):
                raise ValueError(f"Historical policy population mismatch {uid}")
    return items, labels, refs, official


def read_requests(run, panel, items, refs):
    plan = read(run / "execution_plan.json")
    timing_arms = plan["timing_arms"]
    reps = plan["timing_repeats"]
    if tuple(timing_arms) != ARMS or reps != TIMING_REPEATS:
        raise ValueError("Timing arms or repetitions changed")
    expected_qa = {(u, a) for u in items for a in (FIT, CONTROL)} | {(u, STOCK) for u in panel["groups"][TRAIN]}
    expected_time = {(u, a, r) for u in panel["timing"] for a in ARMS for r in range(reps)}
    qa, times = {}, {}
    with closing(sqlite3.connect((run / "requests.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        counts = dict(db.execute("SELECT kind,COUNT(*) FROM records GROUP BY kind"))
        attempts = dict(db.execute("SELECT status,COUNT(*) FROM attempts GROUP BY status"))
        if counts != plan["expected"] or db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"Incomplete or corrupt request ledger: {counts}")
        sql = ("SELECT kind,id,dataset,parent,arm,repeat,cap,payload_json FROM records "
               "WHERE kind IN ('qa','timing')")
        for kind, uid, dataset, parent, arm, rep, cap, payload in db.execute(sql):
            item, row = items[uid], json.loads(payload)
            if (row["status"] != "complete" or not row["runtime_integrity"] or not all(row["runtime_integrity"].values())
                    or dataset != item["dataset"] or parent != item["parent"] or arm not in ARMS
                    or row["image_grid_thw"] != [item["A_grid"]] or row["actual_keep_tokens"] != 234
                    or row["view"]["delivered_rgb_sha256"] != refs[uid]["expected_rgb_sha256"][arm]
                    or row["generated_tokens"] != len(row["output_token_ids"]) or not 0 < row["generated_tokens"] <= cap):
                raise ValueError(f"Wrong native interface, pixels or output at {kind}/{uid}/{arm}")
            if kind == "qa":
                key = uid, arm
                if key not in expected_qa or rep or cap != NATURAL_CAP or row["force_length"] or key in qa:
                    raise ValueError(f"Unexpected natural answer {key}")
                qa[key] = {k: row[k] for k in ("text", "output_token_ids", "truncated")}
            else:
                key = uid, arm, rep
                wall, first = row["elapsed_ms"], 1000 * row["first_token_seconds"]
                vision = row["stage_milliseconds"]["vision_encoder"]
                if (key not in expected_time or key in times or cap != TIMING_CAP or not row["force_length"]
                        or row["generated_tokens"] != TIMING_CAP or row["resource"]["resource_competed"]
                        or not math.isfinite(wall) or not 0 < first <= wall or not math.isfinite(vision) or vision <= 0):
                    raise ValueError(f"Unqualified fixed-length timing {key}")
                times[key] = wall, first, vision
    if set(qa) != expected_qa or set(times) != expected_time:
        raise ValueError("Missing scheduled questions or paired timing calls")
    gates = read(run / "gpu_gates.json")
    if {g["id"] for g in gates} != set(panel["gates"]) or not all(g["checks"] and all(g["checks"].values()) for g in gates):
        raise ValueError("Missing or failed native interface gate")
    return qa, times, counts, attempts, gates


def score_rows(panel, items, labels, refs, official, qa):
    metrics = official_metrics()
    rows = {}
    for uid in panel["main"]:
        i, ref, target = items[uid], refs[uid], labels[uid]
        group = i["group"]
        metric = REAL if group == TRANSFER else TEXT
        row = {"id": uid, "parent": i["parent"], "dataset": i["dataset"], "group": group,
               "orientation": i["orientation"], "question": i["question"], "scores": {}, "predictions": {},
               "output_ids": {}, "truncated": {}, "delivered_rgb_sha256": ref["expected_rgb_sha256"]}
        archive = {STOCK: "A", "uniform112": "U112"} if group != TRAIN else {}
        if group == MAIN:
            archive["uniform118"] = "C"
        for arm, old in archive.items():
            r = ref[old]
            score = metrics.score(metric, r["text"], target)["raw_score"]
            if (abs(score - r["score"]) > EPS or abs(score - official[uid][old]) > EPS):
                raise ValueError(f"Official score reproduction failed {uid}/{old}")
            row["scores"][arm], row["predictions"][arm] = score, r["text"]
            row["output_ids"][arm], row["truncated"][arm] = r["output_token_ids"], r.get("truncated", False)
        for arm in ARMS if group == TRAIN else (FIT, CONTROL):
            r = qa[uid, arm]
            row["scores"][arm] = metrics.score(metric, r["text"], target)["raw_score"]
            row["predictions"][arm], row["output_ids"][arm], row["truncated"][arm] = r["text"], r["output_token_ids"], r["truncated"]
        rows[uid] = row
    return rows


def summarize(rows, pairs, rng):
    parents = [r["parent"] for r in rows]
    arms = list(rows[0]["scores"])
    values = {arm: np.array([r["scores"][arm] for r in rows]) for arm in arms}
    deltas = np.column_stack([values[a] - values[b] for a, b in pairs])
    intervals = 100 * np.quantile(bootstrap(deltas, parents, rng), [.025, .975], axis=0)
    contrasts = {}
    for col, (a, b) in enumerate(pairs):
        d = deltas[:, col]
        contrasts[f"{a}-{b}"] = {"pp": float(100 * d.mean()), "ci_pp": intervals[:, col].tolist(),
                                 "gain": int((d > EPS).sum()), "harm": int((d < -EPS).sum())}
    return {"questions": len(rows), "parents": len(set(parents)), "contrasts": contrasts,
            "scores_pct": {arm: float(100 * vals.mean()) for arm, vals in values.items()}}


def quality_by_group(panel, rows, rng):
    groups = {}
    for group, ids in panel["groups"].items():
        data = [rows[u] for u in ids]
        pairs = [(FIT, STOCK), (FIT, CONTROL), (CONTROL, STOCK)]
        pairs.extend((FIT, a) for a in ("uniform112", "uniform118") if a in data[0]["scores"])
        result = summarize(data, pairs, rng)
        if group == MAIN:
            scores = result["scores_pct"]
            recovery = {}
            for baseline in ("uniform112", "uniform118"):
                reference_gain = scores[baseline] - scores[STOCK]
                recovery[baseline] = {"reference_gain_pp": reference_gain,
                                      "fit_fraction_of_gain": (scores[FIT] - scores[STOCK]) / reference_gain
                                      if reference_gain > EPS else None}
            result["fraction_of_scale_gain"] = recovery
        result["by_orientation"] = {
            orient: summarize([r for r in data if r["orientation"] == orient], pairs, rng)
            for orient in sorted({r["orientation"] for r in data})}
        result["blank"] = {a: sum(not r["predictions"][a].strip() for r in data) for a in data[0]["scores"]}
        result["truncated"] = {a: sum(r["truncated"][a] for r in data) for a in data[0]["scores"]}
        groups[group] = result
    return groups


def conditional_policy(official, rows, rng):
    result = {}
    for domain in DATASET_COUNTS:
        assembled = []
        triggers = 0
        for uid, r in official.items():
            if r["dataset"] != domain:
                continue
            baseline = r["A"]
            arms = {STOCK: baseline, FIT: baseline, CONTROL: baseline, "uniform112": r["U112"]}
            if domain == TEXT:
                arms["uniform118"] = r["C"]
            if uid in rows:
                arms[FIT], arms[CONTROL] = rows[uid]["scores"][FIT], rows[uid]["scores"][CONTROL]
                triggers += 1
            assembled.append({"parent": r["parent"], "scores": arms})
        pairs = [(FIT, STOCK), (FIT, CONTROL), (FIT, "uniform112")]
        if domain == TEXT:
            pairs.append((FIT, "uniform118"))
        result[domain] = summarize(assembled, pairs, rng)
        result[domain].update(triggered=triggers, coverage_pct=100 * triggers / len(assembled))
    return result


def summarize_timing(panel, items, times, rng):
    ids = panel["timing"]
    if (len(ids) != 24 or len(set(items[u]["parent"] for u in ids)) != 24
            or any(items[u]["group"] != MAIN for u in ids)):
        raise ValueError("Timing panel is not 24 distinct main-cohort parents")
    reps = TIMING_REPEATS
    orientation = sorted({items[u]["orientation"] for u in ids})
    if len(orientation) != 2:
        raise ValueError("Missing timing orientation")
    main_counts = Counter(items[u]["orientation"] for u in panel["groups"][MAIN])
    means, draws = {}, {}
    all_times = []
    for orient in orientation:
        subset = [u for u in ids if items[u]["orientation"] == orient]
        if len(subset) != 12:
            raise ValueError("Timing panel must be balanced by orientation")
        data = np.array([[[times[u, a, rep] for a in ARMS] for rep in range(reps)] for u in subset])
        all_times.append(data)
        means[orient] = data.mean(axis=(0, 1))
        draws[orient] = bootstrap(data.mean(axis=1).reshape(len(subset), -1),
                                  [items[u]["parent"] for u in subset], rng).reshape(-1, 3, 3)
    raw = np.concatenate(all_times)
    results = {}
    for name, weights in (("balanced", {o: .5 for o in orientation}),
                          ("val_trigger_mix", {o: main_counts[o] / sum(main_counts.values()) for o in orientation})):
        mean = sum(means[o] * weights[o] for o in orientation)
        boot = sum(draws[o] * weights[o] for o in orientation)
        arms = {}
        for j, a in enumerate(ARMS):
            stages = {}
            for k, stage in enumerate(("total", "first_token", "vision_cuda")):
                ci = np.quantile(boot[:, j, k] / boot[:, 0, k] - 1, [.025, .975])
                values = {"mean_ms": float(mean[j, k]), "over_stock_pct": float(100 * (mean[j, k] / mean[0, k] - 1)),
                          "over_stock_ci_pct": (100 * ci).tolist()}
                if name == "balanced":
                    values["p95_ms"] = float(np.quantile(raw[:, :, j, k], .95))
                stages[stage] = values
            arms[a] = stages
        results[name] = {"orientation_weights": weights, "arms": arms}
    return results


def decision(quality, timing):
    q = quality[MAIN]["contrasts"]["fit-stock"]
    c = quality[MAIN]["contrasts"]["fit-area_control"]
    t = quality[TRAIN]["contrasts"]["fit-stock"]
    m = timing["balanced"]["arms"][FIT]
    tests = {"main_gain_at_least_2pp": q["pp"] >= 2, "main_gain_ci_above_zero": q["ci_pp"][0] > 0,
             "main_above_area_control": c["pp"] > 0, "main_over_area_ci_above_zero": c["ci_pp"][0] > 0,
             "balanced_total_within_3pct": m["total"]["over_stock_pct"] <= 3,
             "balanced_first_token_within_3pct": m["first_token"]["over_stock_pct"] <= 3,
             "training_split_direction_positive": t["pp"] > 0}
    return {"checks": tests, "all_pass": all(tests.values()),
            "total_cost_ci_upper_within_3pct": m["total"]["over_stock_ci_pct"][1] <= 3,
            "first_token_cost_ci_upper_within_3pct": m["first_token"]["over_stock_ci_pct"][1] <= 3}


def render(result):
    groups = result["groups"]
    lines = ["# 固定画布上的等比例缩放", "",
             "触发条件为原图宽高比恰好 4∶3 或 3∶4，且原生 R-res 网格为 26×36 或其转置。"
             "每个新条件的原生网格和 234 个视觉 token 相同。", "",
             "|触发样本|题数|父图|原生|等比例适配|等面积对照|+12%|+18%|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in (MAIN, TRAIN, TRANSFER):
        g = groups[key]
        cells = [f'{g["scores_pct"][a]:.2f}%' if a in g["scores_pct"] else "—" for a in (*ARMS, "uniform112", "uniform118")]
        lines.append(f'|{key}|{g["questions"]}|{g["parents"]}|' + "|".join(cells) + "|")
    lines += ["", "|触发样本|比较|差值 pp|父图配对 95% 区间|提分 / 掉分|", "|---|---|---:|---:|---:|"]
    for key in (MAIN, TRAIN, TRANSFER):
        for name, v in groups[key]["contrasts"].items():
            lo, hi = v["ci_pp"]
            lines.append(f'|{key}|{name}|{v["pp"]:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{v["gain"]} / {v["harm"]}|')
    for baseline, v in groups[MAIN]["fraction_of_scale_gain"].items():
        if v["fit_fraction_of_gain"] is not None:
            lines += ["", f'触发主组上，{baseline} 相对原生得分增加 {v["reference_gain_pp"]:+.3f} pp。'
                      f'Fit 得分变化占该升清增益的 {100 * v["fit_fraction_of_gain"]:+.1f}%。']
    lines += ["", "## 按触发条件执行时的完整官方成绩", "",
              "在已触发的题上采用实际生成回答，其余题沿用同题原生回答。全量分差与区间均以完整官方题库为分母。", "",
              "|官方集|触发 / 总题|覆盖率|原生|策略|差值 pp|95% 区间|", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, group in result["full_policy"].items():
        q = group["contrasts"]["fit-stock"]
        lo, hi = q["ci_pp"]
        lines.append(f'|{name}|{group["triggered"]} / {group["questions"]}|{group["coverage_pct"]:.2f}%|'
                     f'{group["scores_pct"][STOCK]:.3f}%|{group["scores_pct"][FIT]:.3f}%|{q["pp"]:+.3f}|[{lo:+.3f}, {hi:+.3f}]|')
    lines += ["", "## 单独固定生成 16 token 的成本", "",
              "|时延口径|条件|总均值 ms|P95 ms|首 token 均值 ms|总时延相对原生|首 token 相对原生|",
              "|---|---|---:|---:|---:|---:|---:|"]
    for label, v in result["timing"].items():
        for a, m in v["arms"].items():
            wall, first = m["total"], m["first_token"]
            p95 = f'{wall["p95_ms"]:.2f}' if "p95_ms" in wall else "—"
            lines.append(f'|{label}|{a}|{wall["mean_ms"]:.2f}|{p95}|{first["mean_ms"]:.2f}|'
                         f'{wall["over_stock_pct"]:+.2f}%|{first["over_stock_pct"]:+.2f}%|')
    m = result["timing"]["balanced"]["arms"][FIT]
    wt, ft = m["total"]["over_stock_ci_pct"], m["first_token"]["over_stock_ci_pct"]
    lines += ["", "balanced 为横、竖各 12 个父图，每图每臂两重复。val_trigger_mix 按触发的 VAL 题目的横竖比例加权。"
              f'主面板 Fit 相对原生的端到端 95% 区间为 [{wt[0]:+.2f}%, {wt[1]:+.2f}%]，'
              f'首 token 区间为 [{ft[0]:+.2f}%, {ft[1]:+.2f}%]。', "", "## 预定条件", ""]
    for name, passed in result["decision"]["checks"].items():
        lines.append(f'- {name}　{"通过" if passed else "未通过"}')
    lines += ["", "触发几何来自已观察的 VAL；TRAIN 父图与主组排重，来自项目此前用过的面板。"
              "各 95% 区间为描述性父图配对重采样结果，未进行多重比较校正。", ""]
    return "\n".join(lines)


def analyze(run, output="analysis"):
    run = Path(run).resolve()
    if not output or Path(output).name != output or (run / output).exists():
        raise ValueError("A new analysis directory is required")
    panel = read(run / "panel.json")
    items, targets, refs, official = load_inputs(run, panel)
    qa, times, counts, attempts, gates = read_requests(run, panel, items, refs)
    rows = score_rows(panel, items, targets, refs, official, qa)
    rng = np.random.default_rng(SEED)
    quality, policy = quality_by_group(panel, rows, rng), conditional_policy(official, rows, rng)
    timing = summarize_timing(panel, items, times, rng)
    report = {"counts": counts, "attempts": attempts, "gpu_gates": gates, "freeze_sha256": sha(run / "freeze.json"),
              "bootstrap_draws": DRAWS, "bootstrap_seed": SEED, "groups": quality, "full_policy": policy,
              "timing": timing, "decision": decision(quality, timing)}
    with TemporaryDirectory(prefix=".analysis-", dir=run) as scratch:
        staged = Path(scratch) / output
        staged.mkdir()
        save(staged / "report.json", report)
        (staged / "report.md").write_text(render(report), encoding="utf-8")
        with (staged / "scores.jsonl").open("x", encoding="utf-8") as handle:
            for uid in panel["main"]:
                handle.write(json.dumps(rows[uid], ensure_ascii=False, allow_nan=False) + "\n")
        staged.rename(run / output)
    return report


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", default="analysis")
    args = p.parse_args()
    analyze(args.run, args.output)
