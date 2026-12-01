"""Recompute full official scores, request counts, and fixed-length costs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics, target_split
from scripts.rres_night_uniform.report import COLORS, bootstrap
from scripts.rres_repair.common import read, save, sha

from .launch import STOCK_ARMS
from .panel import CAP, FIXED, REPEATS, RUN, TEXT


def expected_questions(config, panel):
    main = {uid for domain in config["datasets"] for uid in panel["main"][domain]}
    if tuple(config["arms"]) == STOCK_ARMS:
        text = set(panel["main"][TEXT])
        expected = {"question_uniform118": main, "uniform118": main - text}
    else:
        expected = {arm: main for arm in config["arms"]}
    if sum(map(len, expected.values())) != config["expected_qa"]:
        raise ValueError("Declared QA total differs from the frozen question assignments")
    return expected


def read_stage(folder, status, items, panel, metrics, targets, geometry):
    config = read(folder / "stage.json")
    assignments = expected_questions(config, panel)
    timing_keys = {(uid, repeat) for uid in panel["timing"] for repeat in range(REPEATS)}
    observed = Counter()
    qa, timing = defaultdict(dict), defaultdict(dict)
    uri = (folder / "requests.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if status == "inference_complete" and db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"Broken SQLite journal at {folder}")
        for kind, uid, domain, parent, arm, repeat, cap, payload in db.execute(
            "SELECT kind,id,dataset,parent,arm,repeat,cap,payload_json FROM records WHERE kind IN ('qa','timing')"
        ):
            item = items[uid]
            row = json.loads(payload)
            if (domain != item["dataset"] or parent != item["parent"] or arm not in config["arms"]
                    or row["prompt"] != item["prompt"] or row["status"] != "complete"
                    or not row["runtime_integrity"] or not all(row["runtime_integrity"].values())):
                raise ValueError(f"Frozen request identity mismatch at {folder}: {uid}/{arm}")
            plan = geometry[uid][row["action"]]
            if row["actual_keep_tokens"] != plan["tokens"]:
                raise ValueError(f"Actual visual budget differs from the planned grid: {uid}/{arm}")
            if config.get("methods", {}).get(arm, {}).get("answer_adapter"):
                glance = row["glance"]
                real_passes = glance["actual_patch_embed_counts"]
                if (row["image_grid_thw"] != [item["image_grid_thw"]]
                        or row["initial_visual_tokens"] != item["native_visual_tokens"]
                        or glance["actual_llm_K"] != plan["tokens"]
                        or glance["native_patches"] != 4 * row["initial_visual_tokens"]
                        or len(real_passes) != 2
                        or real_passes != [glance["pass1_patches"], glance["pass2_patches"]]
                        or sum(real_passes) >= glance["native_patches"]):
                    raise ValueError(f"Unverified Glance encoding passes: {uid}/{arm}")
            elif row["image_grid_thw"] != [plan["grid"]]:
                raise ValueError(f"Actual image grid differs from planned grid: {uid}/{arm}")
            observed[kind, arm, domain] += 1
            if kind == "qa":
                if (uid not in assignments.get(arm, ()) or uid in qa[arm]
                        or cap != CAP or repeat or row["force_length"]):
                    raise ValueError(f"Wrong QA settings: {uid}/{arm}")
                qa[arm][uid] = {"score": metrics.score(domain, row["text"], targets[uid])["raw_score"],
                                "text": row["text"], "actual_keep_tokens": row["actual_keep_tokens"],
                                "evidence": row.get("evidence"),
                                "truncated": row["truncated"], "action": row.get("action")}
            else:
                key = uid, repeat
                if (key not in timing_keys or key in timing[arm] or cap != FIXED or not row["force_length"]
                        or row["generated_tokens"] != FIXED or row["resource"]["resource_competed"]
                        or not 0 < row["first_token_seconds"] <= row["elapsed_seconds"]):
                    raise ValueError(f"Wrong clock settings: {uid}/{arm}")
                timing[arm][key] = row
    if status == "inference_complete":
        if any(qa[arm].keys() != ids for arm, ids in assignments.items()):
            raise ValueError(f"Wrong complete QA roster at {folder}")
        if any(timing[arm].keys() != timing_keys for arm in config["arms"]):
            raise ValueError(f"Wrong complete timing roster at {folder}")
        gates = read(folder / "gpu_gates.json")
        if gates.keys() != set(panel["gates"]) or any(not row or not all(row.values()) for row in gates.values()):
            raise ValueError(f"Incomplete or failed GPU gates at {folder}")
    return qa, timing, [{"kind": k, "arm": a, "dataset": d, "n": n}
                        for (k, a, d), n in sorted(observed.items())]


def quality(ids, scores, items, rng):
    arms = set.intersection(*(set(scores[uid]) for uid in ids))
    values = {arm: np.array([scores[uid][arm] for uid in ids]) for arm in sorted(arms)}
    result = {arm: {"percent": float(100 * v.mean())} for arm, v in values.items()}
    parents = [items[uid]["parent"] for uid in ids]
    pairs = [(arm, ref) for arm in values for ref in ("rres20", "uniform118", "question_uniform118")
             if arm != ref and ref in values]
    if pairs:
        effects = np.column_stack([values[arm] - values[ref] for arm, ref in pairs])
        intervals = 100 * np.quantile(bootstrap(effects, parents, rng), [.025, .975], axis=0)
        for i, (arm, ref) in enumerate(pairs):
            deltas = effects[:, i]
            result[arm][f"versus_{ref}"] = {
                "delta_pp": float(100 * deltas.mean()), "interval_pp": intervals[:, i].tolist(),
                "improved": int((deltas > 1e-9).sum()), "degraded": int((deltas < -1e-9).sum()),
                "zero_to_full": int(((values[ref] == 0) & (values[arm] == 1)).sum()),
                "full_to_zero": int(((values[ref] == 1) & (values[arm] == 0)).sum()),
            }
    return {"n": len(ids), "parents": len(set(parents)), "arms": result}


def clocks(ids, data, rng):
    expected = {(uid, repeat) for uid in ids for repeat in range(REPEATS)}
    result, parent_times = {}, {}
    for arm, rows in data.items():
        if not expected <= rows.keys():
            continue
        trial = [rows[key] for key in sorted(expected)]
        wall = [r["elapsed_ms"] for r in trial]
        token = [1000 * r["first_token_seconds"] for r in trial]
        selection = [r["evidence"]["selector_ms"] for r in trial if "selector_ms" in r.get("evidence", {})]
        parent_times[arm] = [np.mean([rows[uid, repeat]["elapsed_ms"] for repeat in range(REPEATS)]) for uid in ids]
        result[arm] = {"requests": len(trial), "mean_ms": float(np.mean(wall)), "p95_ms": float(np.quantile(wall, .95)),
                       "first_token_mean_ms": float(np.mean(token)), "first_token_p95_ms": float(np.quantile(token, .95)),
                       "mean_frontend_ms": float(np.mean(selection)) if selection else None,
                       "separately_timed_frontend_requests": len(selection),
                       "mean_visual_tokens": float(np.mean([r["actual_keep_tokens"] for r in trial])),
                       "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in trial)}
        if all("glance" in row for row in trial):
            patches = np.array([row["glance"]["actual_patch_embed_counts"] for row in trial])
            native = np.array([row["glance"]["native_patches"] for row in trial])
            result[arm]["glance_patch_counts"] = {
                "mean_pass_counts": patches.mean(axis=0).tolist(),
                "mean_native_patches": float(native.mean()),
                "mean_encoded_fraction": float((patches.sum(axis=1) / native).mean()),
            }
    if "rres20" in parent_times:
        arms = list(parent_times)
        samples = bootstrap(np.column_stack([parent_times[a] for a in arms]), ids, rng)
        baseline = samples[:, arms.index("rres20")]
        for idx, arm in enumerate(arms):
            if arm != "rres20":
                changes = 100 * (samples[:, idx] / baseline - 1)
                result[arm]["relative_to_rres_pct"] = 100*(result[arm]["mean_ms"]/result["rres20"]["mean_ms"]-1)
                result[arm]["relative_to_rres_interval_pct"] = np.quantile(changes, (.025, .975)).tolist()
    return result


def foveated_results(folder, items, panel, metrics, targets, groups):
    report = read(folder / "report.json")
    receipt = read(folder / "eval.complete.json")
    if (report["freeze_sha256"] != sha(folder / "freeze.json")
            or receipt["panel_sha256"] != sha(folder.parent / "panel.json")):
        raise ValueError("Foveated report does not identify its frozen evaluation")
    arms = ("selector", "fixed", "matched_downsample")
    scores, tokens, timing = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    uri = (folder / "eval.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Broken Foveated evaluation journal")
        for kind, uid, arm, repeat, body in db.execute(
            "SELECT kind,id,arm,repeat,payload FROM requests WHERE kind IN ('qa','timing')"
        ):
            row = json.loads(body)
            item = items[uid]
            if (arm not in arms or row["arm"] != arm or row["id"] != uid
                    or any(row[key] != item[key] for key in ("parent", "dataset"))):
                raise ValueError(f"Foveated request identity differs: {uid}/{arm}")
            if arm in ("selector", "fixed") and 81 * row["actual_keep_tokens"] != 17 * row["native_visual_tokens"]:
                raise ValueError(f"Foveated equal-budget path differs: {uid}/{arm}")
            ids = row["output_token_ids"]
            if kind == "qa":
                if uid in scores[arm] or repeat or row["cap"] != CAP or not 0 < len(ids) <= CAP:
                    raise ValueError(f"Unexpected Foveated QA request: {uid}/{arm}")
                scores[arm][uid] = metrics.score(item["dataset"], row["text"], targets[uid])["raw_score"]
                tokens[arm][uid] = row["actual_keep_tokens"]
            else:
                if (uid not in panel["timing"] or not 0 <= repeat < REPEATS or len(ids) != FIXED
                        or row["cap"] != FIXED or row["resource"]["resource_competed"]
                        or (uid, repeat) in timing[arm]):
                    raise ValueError(f"Unexpected Foveated timing request: {uid}/{arm}")
                timing[arm][uid, repeat] = row
    timing_keys = {(uid, rep) for uid in panel["timing"] for rep in range(REPEATS)}
    if any(scores[arm].keys() != items.keys() or timing[arm].keys() != timing_keys for arm in arms):
        raise ValueError("Foveated evaluation has an incomplete request roster")
    for name, uids in groups.items():
        summary = report["groups"][name]
        if summary["questions"] != len(uids):
            raise ValueError(f"Foveated report subgroup coverage differs: {name}")
        summary["actual_mean_visual_tokens"] = {}
        for arm in arms:
            independently_scored = 100 * float(np.mean([scores[arm][uid] for uid in uids]))
            if abs(independently_scored - summary["scores_percent"][arm]) > 1e-9:
                raise ValueError(f"Foveated score differs from the raw evaluation: {name}/{arm}")
            summary["actual_mean_visual_tokens"][arm] = float(np.mean([tokens[arm][uid] for uid in uids]))
        summary["identical_selector_downsample_budgets"] = sum(
            tokens["selector"][uid] == tokens["matched_downsample"][uid] for uid in uids
        )
    return report["groups"]


def analyze(run):
    panel, items, targets, historical, geometry = (
        read(run / f"{key}.json") for key in ("panel", "items", "targets", "references", "geometry")
    )
    metrics = official_metrics()
    grouped = defaultdict(list)
    scores = {}
    for uid, item in items.items():
        domain = item["dataset"]
        grouped[domain].append(uid)
        if domain == "ChartQA_TEST":
            split = target_split(targets[uid])
            grouped[split].append(uid)
            if split == "test_human" and COLORS.search(item["question"]):
                grouped["test_human_color"].append(uid)
        score = historical[uid]["scores"].copy()
        for arm, prediction in historical[uid]["predictions"].items():
            rescored = metrics.score(domain, prediction, targets[uid])["raw_score"]
            if abs(rescored - score[arm]) > 1e-9:
                raise ValueError(f"Historical {arm} score mismatch: {uid}")
        scores[uid] = score
    if len(grouped["test_human_color"]) != 232:
        raise ValueError("Incorrect ChartQA color subgroup")
    separate_stages = {
        "foveated_official": "Foveated Compression",
        "foveated_oracle": "Foveated 九格择优诊断",
        "grounded_diagnostic": "低清定位的同框与错位诊断",
    }
    states, timing, predictions = {}, {}, defaultdict(dict)
    for folder in sorted(run.iterdir()):
        if folder.name in separate_stages:
            continue
        if not all((folder / path).is_file() for path in ("stage.json", "status.json")):
            continue
        manifest = read(folder / "status.json")
        stage = manifest["stage"]
        states[folder.name] = {"status": stage, "reported": manifest}
        if not (folder / "requests.sqlite").is_file():
            continue
        qa, timing_rows, observed = read_stage(folder, stage, items, panel, metrics, targets, geometry)
        states[folder.name]["verified"] = observed
        for arm, arm_values in qa.items():
            if arm in predictions:
                raise ValueError(f"Duplicate QA arm {arm}")
            predictions[arm] = arm_values
            for uid, row in arm_values.items():
                scores[uid][arm] = row["score"]
        timing.update(timing_rows)
    rng = np.random.default_rng(20261126)
    quality_groups = {name: quality(ids, scores, items, rng) for name, ids in grouped.items()}
    timing_groups = {domain: clocks([uid for uid in panel["timing"] if items[uid]["dataset"] == domain], timing, rng)
                     for domain in panel["datasets"]}
    for name in separate_stages:
        path = run / name / "status.json"
        if path.is_file():
            details = read(path)
            states[name] = {"status": details["stage"], "reported": details}
    foveated = None
    if states.get("foveated_official", {}).get("status") == "complete":
        foveated = foveated_results(run / "foveated_official", items, panel, metrics, targets, grouped)
    route_audit = {}
    for domain in panel["datasets"]:
        chosen = Counter()
        mismatches = []
        compared = 0
        for uid in grouped[domain]:
            decision = predictions.get("question_uniform118", {}).get(uid)
            if decision is None:
                continue
            action = decision["action"]
            chosen[action] += 1
            reference = historical[uid]["predictions"].get(action)
            if reference is None and uid in predictions.get(action, {}):
                reference = predictions[action][uid]["text"]
            if reference is not None:
                compared += 1
                if decision["text"] != reference:
                    mismatches.append(uid)
        route_audit[domain] = {"actions": dict(chosen), "text_compared": compared,
                               "mismatched_answer_ids": mismatches}
    summary = {"stages": states, "quality": quality_groups, "timing": timing_groups,
               "route_audit": route_audit, "foveated": foveated}
    analysis = run / "analysis"
    save(analysis / "report.json", summary)
    lines = ["# R-res 全量证据选择", "", "完整域或子组才列入相应质量表。各阶段原始答复保存在 SQLite。",
             "", "## 各阶段", ""]
    for name, state in states.items():
        count = sum(x["n"] for x in state.get("verified", []) if x["kind"] == "qa")
        if name in separate_stages:
            artifact = "report.md" if (run / name / "report.md").is_file() else "status.json"
            lines.append(f"- {separate_stages[name]} `{state['status']}`。[独立账本结果](../{name}/{artifact})")
        else:
            lines.append(f"- {name} `{state['status']}`，已核主问答 {count:,} 条。")
    for name, group in quality_groups.items():
        lines.extend(["", f"## {name}（{group['n']:,} 题）", "",
                      "|条件|得分 %|相对 R-res pp（95% 区间）|相对 R-res 提分／掉分|",
                      "|---|---:|---:|---:|"])
        for arm, stat in group["arms"].items():
            contrast = stat.get("versus_rres20")
            if contrast is None:
                effect = "—"
            else:
                lo, hi = contrast["interval_pp"]
                effect = f"{contrast['delta_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            churn = "—" if contrast is None else f"{contrast['improved']}／{contrast['degraded']}"
            lines.append(f"|{arm}|{stat['percent']:.3f}|{effect}|{churn}|")
    for domain, values in timing_groups.items():
        if not values:
            continue
        lines.extend(["", f"## {domain} 固定 16 token 时延", "",
                      "|条件|实际请求|端到端均值／P95 ms|首 token 均值／P95 ms|平均视觉 token|峰值显存 GiB|",
                      "|---|---:|---:|---:|---:|---:|"])
        for arm, value in values.items():
            lines.append(f"|{arm}|{value['requests']}|{value['mean_ms']:.2f}／{value['p95_ms']:.2f}|"
                         f"{value['first_token_mean_ms']:.2f}／{value['first_token_p95_ms']:.2f}|"
                         f"{value['mean_visual_tokens']:.1f}|{value['peak_allocated_bytes'] / 2**30:.2f}|")
    if foveated:
        lines.extend(["", "## Foveated Compression 的作者几何下结果", "",
                      "固定格与学习格的视觉 token 数逐题一致。均匀缩放使用作者的近似匹配预算。"
                      "这三臂使用同一套贪心解码与底座默认 1.05 重复惩罚。上表共用引擎采用 1.0 重复惩罚。", "",
                      "|集合|学习格得分 %|固定格得分 %|均匀缩放得分 %|学习格／均匀缩放平均实际视觉 token|",
                      "|---|---:|---:|---:|---:|"])
        for name, row in foveated.items():
            scores = row["scores_percent"]
            visual = row["actual_mean_visual_tokens"]
            lines.append(f"|{name}|{scores['selector']:.3f}|{scores['fixed']:.3f}|{scores['matched_downsample']:.3f}|"
                         f"{visual['selector']:.2f}／{visual['matched_downsample']:.2f}|")
    path = analysis / "report.md"
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp.replace(path)
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=RUN, type=Path)
    analyze(parser.parse_args().run.resolve())
