"""Recheck the raw generation ledger and compare quality at measured latency."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_repair.common import read, save, sha, verify_freeze

from .launch import RUN


ACTIONS = ("thumbnail", "nw", "ne", "sw", "se", "center")
BASELINE = "question_uniform118"
DEPLOY = "selector"
TIMING_ARMS = ("thumbnail", BASELINE, DEPLOY)
REPEATS = (0, 1)
EFFECT_EPS = 1e-9
QUALITY_DRAWS = 20000


def interval(values):
    return np.quantile(values, (.025, .975)).tolist()


def bootstrap(values, seed):
    """Return paired means. The frozen panel has one question per parent."""
    rng = np.random.default_rng(seed)
    for start in range(0, QUALITY_DRAWS, 500):
        indices = rng.integers(0, len(values), size=(min(500, QUALITY_DRAWS - start), len(values)))
        yield values[indices].mean(axis=1)


def quality(left, right):
    diff = np.asarray(left) - np.asarray(right)
    return {
        "n": len(diff), "score_pct": 100 * float(np.mean(left)), "reference_pct": 100 * float(np.mean(right)),
        "delta_pp": 100 * float(np.mean(diff)), "gain": int((diff > EFFECT_EPS).sum()),
        "loss": int((diff < -EFFECT_EPS).sum()), "tie": int((np.abs(diff) <= EFFECT_EPS).sum()),
        "zero_to_full": int(((np.asarray(right) == 0) & (np.asarray(left) == 1)).sum()),
        "full_to_zero": int(((np.asarray(right) == 1) & (np.asarray(left) == 0)).sum()),
        "ci95_pp": interval(100 * np.concatenate(list(bootstrap(diff, 20261127)))),
    }


def clocks(rows, ids):
    results, times = {}, {}
    for arm in TIMING_ARMS:
        nested = [[rows[uid, arm, repeat] for repeat in REPEATS] for uid in ids]
        all_rows = [record for group in nested for record in group]
        wall = np.array([[row["elapsed_ms"] for row in group] for group in nested])
        first = 1000 * np.array([[row["first_token_seconds"] for row in group] for group in nested])
        times[arm] = np.column_stack((wall.mean(axis=1), first.mean(axis=1)))
        results[arm] = {
            "n": len(all_rows), "mean_ms": float(wall.mean()), "p95_ms": float(np.quantile(wall, .95)),
            "first_mean_ms": float(first.mean()), "first_p95_ms": float(np.quantile(first, .95)),
            "mean_visual_tokens": float(np.mean([row["actual_keep_tokens"] for row in all_rows])),
            "mean_projected_patches": float(np.mean([row["pixel_values_shape"][0] for row in all_rows])),
            "min_visual_tokens": min(row["actual_keep_tokens"] for row in all_rows),
            "max_visual_tokens": max(row["actual_keep_tokens"] for row in all_rows),
            "peak_allocated_gib": max(row["peak_allocated_bytes"] for row in all_rows) / 2**30,
            "peak_reserved_gib": max(row["peak_reserved_bytes"] for row in all_rows) / 2**30,
            "mean_selection_ms": float(np.mean([row["view"].get("selection_ms", 0) for row in all_rows])),
        }
    both = np.concatenate((times[DEPLOY], times[BASELINE]), axis=1)
    means = both.mean(axis=0)
    draws = np.concatenate(list(bootstrap(both, 20261128)))
    return results, {
        "end_to_end_ratio": float(means[0] / means[2]), "end_to_end_ci95": interval(draws[:, 0] / draws[:, 2]),
        "end_to_end_difference_ms": float(means[0] - means[2]),
        "first_token_ratio": float(means[1] / means[3]), "first_token_ci95": interval(draws[:, 1] / draws[:, 3]),
        "first_token_difference_ms": float(means[1] - means[3]),
    }


def validate(item, row, arm, kind, cap):
    if (any(row[field] != item[field] for field in ("id", "parent", "dataset", "prompt"))
            or row["arm"] != arm or row["status"] != "complete" or row["vision_calls"] != 1
            or row["deadline_exceeded_on_return"] or not row["runtime_integrity"]
            or not all(row["runtime_integrity"].values()) or not 0 < row["generated_tokens"] <= cap
            or len(row["output_token_ids"]) != row["generated_tokens"]):
        raise ValueError(f"Request identity, integrity, or one-encode check failed: {kind}/{item['id']}/{arm}")
    if arm == BASELINE:
        action = "uniform118" if question_hints(item["question"])["text_readout"] else "rres20"
        if row["action"] != action:
            raise ValueError(f"Frozen question routing differs for {item['id']}")
    elif (arm != DEPLOY and row["action"] != arm) or row["action"] not in ACTIONS:
        raise ValueError(f"Wrong action for {item['id']}/{arm}")
    geometry = item["geometry"]["uniform118" if row["action"] == "uniform118" else "rres20"]
    if (row["actual_keep_tokens"] != geometry["tokens"] or row["image_grid_thw"] != [geometry["grid"]]
            or row["pixel_values_shape"][0] != 4 * geometry["tokens"]):
        raise ValueError(f"Actual visual budget differs for {item['id']}/{arm}")
    if (row["force_length"] != (kind == "timing")
            or (kind == "timing" and (cap != 16 or row["generated_tokens"] != 16
                                     or row["resource"]["resource_competed"]
                                     or not 0 < row["first_token_seconds"] <= row["elapsed_seconds"]))
            or (kind != "timing" and cap != 2048)):
        raise ValueError(f"Wrong decoding or timing qualification for {item['id']}/{arm}")


def rosters(panel):
    by_role = defaultdict(list)
    for item in panel["items"]:
        by_role[item["role"]].append(item["id"])
    test = by_role["test"]
    salt = "rres-keep-where-oracle-20261127"
    oracle = sorted(test, key=lambda uid: (sha256(f"{salt}/{uid}".encode()).digest(), uid))[:256]
    sets = {kind: {(uid, arm, 0) for uid in ids for arm in arms}
            for kind, ids, arms in (("fit_qa", by_role["fit"], (*ACTIONS, BASELINE)),
                                    ("dev_qa", by_role["dev"], (*ACTIONS, BASELINE)),
                                    ("heldout_qa", test, (DEPLOY, BASELINE)),
                                    ("oracle_qa", oracle, ACTIONS))}
    timing = panel["timing"]
    if len(timing) != 48 or len(set(timing)) != 48 or not set(timing) <= set(test):
        raise ValueError("Incorrect independent timing roster")
    sets["timing"] = {(uid, arm, repeat) for uid in timing for arm in TIMING_ARMS for repeat in REPEATS}
    return by_role, oracle, sets


def collect(run, panel, digest):
    items = {item["id"]: item for item in panel["items"]}
    if len(items) != 1568 or len({item["parent"] for item in items.values()}) != 1568:
        raise ValueError("Expected 1568 separate parent images")
    roles, oracle, expected = rosters(panel)
    records = defaultdict(dict)
    with closing(sqlite3.connect((run / "requests.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Invalid request ledger")
        meta = {key: json.loads(v) for key, v in db.execute("SELECT key, value FROM metadata")}
        if meta.get("freeze_sha256") != digest:
            raise ValueError("The raw ledger belongs to another execution")
        for rid, kind, uid, arm, repeat, cap, body in db.execute(
                "SELECT record_id,kind,id,arm,repeat,cap,payload_json FROM records ORDER BY record_id"):
            if kind not in expected:
                if kind not in {"gate", "selector_gate", "warmup", "historical_replay"}:
                    raise ValueError(f"Unregistered request kind: {kind}")
                continue
            key = uid, arm, repeat
            if key not in expected[kind] or key in records[kind]:
                raise ValueError(f"Unknown or duplicate request: {kind}/{key}")
            row = json.loads(body)
            validate(items[uid], row, arm, kind, cap)
            if arm == DEPLOY and row.get("selector_sha256") != meta.get("selector_sha256"):
                raise ValueError(f"The request did not use the sealed selector: {kind}/{uid}")
            records[kind][key] = row | {"ledger_record_id": rid}
        attempts = Counter(dict(db.execute("SELECT status, COUNT(*) FROM attempts GROUP BY status")))
        counts = dict(db.execute("SELECT kind, COUNT(*) FROM records GROUP BY kind"))
    for kind, keys in expected.items():
        if records[kind].keys() != keys:
            raise ValueError(f"Wrong {kind} roster: {len(records[kind])}/{len(keys)}")
    for kind, count in {"gate": 36, "historical_replay": 4, "selector_gate": 4, "warmup": 3}.items():
        if counts.get(kind) != count:
            raise ValueError(f"Wrong {kind} count: {counts.get(kind)} versus {count}")
    for uid in panel["timing"]:
        if any(records["timing"][uid, DEPLOY, repeat]["action"]
               != records["heldout_qa"][uid, DEPLOY, 0]["action"] for repeat in REPEATS):
            raise ValueError(f"A request changed chosen action between quality and timing: {uid}")
    last_deploy = max(r["ledger_record_id"] for r in records["heldout_qa"].values())
    last_timing = max(r["ledger_record_id"] for r in records["timing"].values())
    if min(r["ledger_record_id"] for r in records["oracle_qa"].values()) <= max(last_deploy, last_timing):
        raise ValueError("Oracle results appeared before deployable QA and timing completed")
    return items, roles, oracle, records, attempts, counts, meta


def summarize(run):
    digest = verify_freeze(run)
    if read(run / "status.json")["stage"] != "inference_complete":
        raise ValueError("Inference is incomplete")
    panel = read(run / "data/manifest.json")
    items, roles, oracle_ids, ledger, attempts, counts, meta = collect(run, panel, digest)
    model_sha = sha(run / "selector.json")
    if model_sha != meta.get("selector_sha256"):
        raise ValueError("The selector artifact does not match the journal")
    model = read(run / "selector.json")
    if (set(model["fit_ids"]) != set(roles["fit"]) or set(model["dev_ids"]) != set(roles["dev"])
            or model["actions"] != list(ACTIONS)
            or model["training_targets_sha256"] != sha(run / "data/fit_dev_targets_private.json")
            or model["score_rows_sha256"] != sha(run / "fit_dev_scores.json")):
        raise ValueError("Sealed selector training provenance does not match")
    initial_gate = read(run / "gpu_gates.json")
    selector_gate = read(run / "selector_gates.json")
    if (len(initial_gate) != 8 or any(not check or not all(check.values()) for check in initial_gate.values())
            or set(selector_gate) != set(panel["gates"]) or not all(check["exact"] for check in selector_gate.values())):
        raise ValueError("Generation and action replay gates do not qualify")
    source_targets = read(run / "data/fit_dev_targets_private.json")["targets"]
    test_targets = read(run / "data/test_targets_private.json")["targets"]
    if (set(source_targets) != set(roles["fit"] + roles["dev"]) or set(test_targets) != set(roles["test"])
            or source_targets.keys() & test_targets.keys()):
        raise ValueError("Target partition differs from the manifest")
    targets = source_targets | test_targets
    metric = official_metrics()
    scores, flags = {}, defaultdict(Counter)
    exported = []
    for kind, rows in ledger.items():
        if kind == "timing":
            continue
        scores[kind] = defaultdict(dict)
        for (uid, arm, _), row in rows.items():
            value = metric.score("TextVQA_VAL", row["text"], targets[uid])["raw_score"]
            scores[kind][uid][arm] = value
            flags[kind]["empty"] += int(not row["text"].strip())
            flags[kind]["truncated"] += int(row["truncated"])
            flags[kind]["resource_competed"] += int(row["resource"]["resource_competed"])
            exported.append({"kind": kind, "id": uid, "arm": arm, "action": row["action"],
                             "prediction": row["text"], "score": value, "visual_tokens": row["actual_keep_tokens"],
                             "record_id": row["ledger_record_id"]})
    heldout, fixed = scores["heldout_qa"], scores["oracle_qa"]
    supervised = read(run / "fit_dev_scores.json")
    if set(supervised) != set(source_targets):
        raise ValueError("Supervised rows do not match the fitting and validation rosters")
    for role in ("fit", "dev"):
        for uid in roles[role]:
            if (set(supervised[uid]) != set(ACTIONS)
                    or any(abs(supervised[uid][a] - scores[f"{role}_qa"][uid][a]) > EFFECT_EPS for a in ACTIONS)):
                raise ValueError(f"Supervision failed independent metric recomputation: {uid}")
    deployment = quality([heldout[uid][DEPLOY] for uid in roles["test"]],
                         [heldout[uid][BASELINE] for uid in roles["test"]])
    by_rule = {}
    for action in ("rres20", "uniform118"):
        group_ids = [uid for uid in roles["test"] if ledger["heldout_qa"][uid, BASELINE, 0]["action"] == action]
        if group_ids:
            by_rule[action] = quality([heldout[uid][DEPLOY] for uid in group_ids],
                                      [heldout[uid][BASELINE] for uid in group_ids])
    oracle, thumbnails, deployed, comparator = [], [], [], []
    available_counts, selected_gains = Counter(), Counter()
    for uid in oracle_ids:
        live = ledger["heldout_qa"][uid, DEPLOY, 0]
        action = live["action"]
        replay = ledger["oracle_qa"][uid, action, 0]
        if any(live[key] != replay[key] for key in ("text", "output_token_ids", "input_ids_sha256")):
            raise ValueError(f"Live selected action differs from independently generated explicit replay: {uid}")
        if live["view"]["rgb_sha256"] != replay["view"]["rgb_sha256"]:
            raise ValueError(f"Live selected raster differs from explicit replay: {uid}")
        cmp_row = ledger["heldout_qa"][uid, BASELINE, 0]
        thumb_row = ledger["oracle_qa"][uid, "thumbnail", 0]
        if (cmp_row["action"] == "rres20"
                and any(cmp_row[key] != thumb_row[key] for key in ("text", "output_token_ids", "input_ids_sha256"))):
            raise ValueError(f"Frozen comparator fallback differs from the audited thumbnail: {uid}")
        s = fixed[uid]
        best_local = max(s[arm] for arm in ACTIONS[1:])
        base = s["thumbnail"]
        has_gain = best_local > base + EFFECT_EPS
        available_counts["some_local_gains"] += int(has_gain)
        available_counts["some_local_losses"] += int(min(s[arm] for arm in ACTIONS[1:]) < base - EFFECT_EPS)
        available_counts["all_local_lose"] += int(best_local < base - EFFECT_EPS)
        available_counts["any_difference_across_locations"] += int(best_local - min(s[a] for a in ACTIONS[1:]) > EFFECT_EPS)
        if action == "thumbnail":
            selected_gains["thumbnail"] += 1
            selected_gains["missed_available_gain"] += int(has_gain)
        else:
            change = s[action] - base
            selected_gains["local_gain" if change > EFFECT_EPS else "local_loss" if change < -EFFECT_EPS else "local_tie"] += 1
            selected_gains["best_local_among_gain_available"] += int(has_gain and abs(s[action] - best_local) <= EFFECT_EPS)
        oracle.append(max(base, best_local))
        thumbnails.append(base)
        comparator.append(heldout[uid][BASELINE])
        deployed.append(heldout[uid][DEPLOY])
    timing, paired_timing = clocks(ledger["timing"], panel["timing"])
    actions = {arm: Counter(ledger["heldout_qa"][uid, arm, 0]["action"] for uid in roles["test"])
               for arm in (DEPLOY, BASELINE)}
    for role in ("fit", "dev"):
        partition = scores[f"{role}_qa"]
        report_vals = {arm: 100 * float(np.mean([partition[uid][arm] for uid in roles[role]]))
                       for arm in (*ACTIONS, BASELINE)}
        report_vals["oracle"] = 100 * float(np.mean([max(partition[uid][a] for a in ACTIONS) for uid in roles[role]]))
        scores[f"{role}_summary"] = report_vals
    decision = "qualifies" if (deployment["ci95_pp"][0] > 0 and paired_timing["end_to_end_ci95"][1] <= 1.03) else "stop_this_selector"
    result = {
        "decision": decision, "freeze_sha256": digest, "selector_sha256": model_sha, "requests": counts,
        "selector_model": model["model"], "selector_extractor": model["extractor"],
        "attempt_outcomes": dict(attempts), "natural_flags": {k: dict(v) for k, v in flags.items()},
        "registered_fresh_parents": len(items), "deployment_vs_question_rule": deployment,
        "deployment_by_question_rule_action_exploratory": by_rule,
        "heldout_action_counts": {k: dict(v) for k, v in actions.items()}, "timing": timing,
        "selector_vs_question_timing": paired_timing,
        "oracle_vs_question_rule": quality(oracle, comparator), "oracle_vs_thumbnail": quality(oracle, thumbnails),
        "oracle_vs_selector": quality(oracle, deployed), "selector_vs_thumbnail_oracle_panel": quality(deployed, thumbnails),
        "fixed_action_scores_on_oracle_panel_pct": {
            arm: float(100 * np.mean([fixed[uid][arm] for uid in oracle_ids])) for arm in ACTIONS},
        "uniform_random_local_expected_score_pct": float(100 * np.mean(
            [[fixed[uid][arm] for arm in ACTIONS[1:]] for uid in oracle_ids])),
        "oracle_opportunities": dict(available_counts), "selector_actions_on_oracle_panel": dict(selected_gains),
        "fit_arm_score_pct": scores["fit_summary"], "dev_arm_score_pct": scores["dev_summary"],
        "official_metric_sources": metric.metadata,
    }
    output = run / "analysis"
    save(output / "report.json", result)
    with (output / "scores.jsonl").open("w", encoding="utf-8") as handle:
        for record in exported:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    (output / "report.md").write_text(markdown(result), encoding="utf-8")
    return result


def markdown(result):
    d = result["deployment_vs_question_rule"]
    o = result["oracle_vs_question_rule"]
    t = result["selector_vs_question_timing"]
    c = result["oracle_opportunities"]
    a = result["selector_actions_on_oracle_panel"]
    actions = result["heldout_action_counts"][DEPLOY]
    conclusion = ("本版达到确认复验门槛。" if result["decision"] == "qualifies"
                  else "本版未达到继续投入门槛。")
    lines = ["# 一次 Qwen 视觉编码的局部保清", "", conclusion, "",
             f"768 张留出父图上，选择器得分 **{d['score_pct']:.2f}%**，题面升清规则 **{d['reference_pct']:.2f}%**。"
             f"配对差 **{d['delta_pp']:+.2f} 个百分点**（95% 区间 {d['ci95_pp'][0]:+.2f} 至 {d['ci95_pp'][1]:+.2f}），"
             f"{d['gain']} 题提分、{d['loss']} 题掉分、{d['tie']} 题同分。选择器在 {actions.get('thumbnail', 0)} 题保留完整缩略图。", "",
             "48 张留出父图各测两次，固定生成 16 token。", "",
             "| 条件 | 端到端均值 ms | 端到端 P95 ms | 首 token 均值 ms | 首 token P95 ms | 平均视觉 K | 峰值分配 GiB |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, name in (("thumbnail", "完整缩略图"), (BASELINE, "题面升清规则"), (DEPLOY, "选择器")):
        row = result["timing"][arm]
        lines.append(f"| {name} | {row['mean_ms']:.1f} | {row['p95_ms']:.1f} | {row['first_mean_ms']:.1f} | "
                     f"{row['first_p95_ms']:.1f} | {row['mean_visual_tokens']:.1f} | {row['peak_allocated_gib']:.2f} |")
    lines.extend(["", f"端到端时延比为 {t['end_to_end_ratio']:.4f}（95% 区间 {t['end_to_end_ci95'][0]:.4f} 至 "
                  f"{t['end_to_end_ci95'][1]:.4f}），继续投入的预定上界为 1.03。实际选区、预处理和一次视觉编码均计入。", "",
                  f"256 张事后动作诊断图中，{c['some_local_gains']} 张至少有一个区域能提高缩略图得分，"
                  f"{c['some_local_losses']} 张至少有一个区域会掉分，{c['any_difference_across_locations']} 张存在位置之间的得分差。"
                  f"实际选择局部相对缩略图有 {a.get('local_gain', 0)} 得、{a.get('local_loss', 0)} 失、{a.get('local_tie', 0)} 平。"
                  f"用标准答案回看六动作最高分为 {o['score_pct']:.2f}%，相对同图题面规则差 {o['delta_pp']:+.2f} 个百分点"
                  f"（95% 区间 {o['ci95_pp'][0]:+.2f} 至 {o['ci95_pp'][1]:+.2f}）。这是固定动作集的事后上限。", "",
                  "以上质量来自 TextVQA TRAIN 中项目留出的父图，底座预训练曝光未知。"
                  "此前 TextVQA VAL 的 77.26%、79.02%、79.09% 是原生、题面规则与全升清的历史全量参考。视频作为独立迁移实验。", "",
                  "[结构化结果](report.json)  [逐题评分](scores.jsonl)  [原始账本](../requests.sqlite)", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run_dir.resolve())["deployment_vs_question_rule"], ensure_ascii=False))
