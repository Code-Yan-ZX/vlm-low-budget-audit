"""Audit and score the exposed four-arm local-attention mechanism screen."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_counterfactual_train.report import time_comparison
from scripts.rres_patch_alignment.report import normalize_field, paired
from scripts.rres_repair.common import ROOT, read, save, verify_freeze

from .bridge import BLOCK, cumulative, partition


RUN = ROOT / "Qwen_vl/outputs/rres_window_bridge/mechanism_20261127"
STOCK, IDENTITY, HORIZONTAL, VERTICAL = ARMS = (
    "question_uniform118", "window_identity", "window_horizontal", "window_vertical",
)
IDENTICAL_INTERFACES = ("rgb_sha256", "input_ids_sha256", "image_grid_thw", "actual_keep_tokens")
IDENTICAL_ANSWERS = (*IDENTICAL_INTERFACES, "text", "output_token_ids")
IDENTICAL_GATES = (*IDENTICAL_ANSWERS, "embeddings_sha256", "first_logits_sha256", "runtime")
STRATA = {"join": 11, "split": 13, "neutral": 16}
WINDOW_ARMS = {IDENTITY: "identity", HORIZONTAL: "horizontal", VERTICAL: "vertical"}
FULL_ATTENTION = (7, 15, 23, 31)


def schedule_keys(schedule):
    qa = schedule["qa_ids"]
    gates = schedule["gate_ids"]
    timing = schedule["timing_ids"]
    if (len(qa) != sum(STRATA.values()) or len(gates) != 4 or len(timing) != 16
            or len(set(qa)) != len(qa) or len(set(gates)) != len(gates) or len(set(timing)) != len(timing)
            or set(qa).intersection(gates) or not set(timing) <= set(qa)
            or tuple(schedule["gate_arms"]) != ARMS or len(schedule["timing_arms_by_repeat"]) != 2):
        raise ValueError("Incorrect mechanism, identity-gate or timing roster")
    return {(kind, uid, arm, repeat, cap)
            for kind, ids, arms, repeats, cap in (
                ("qa", qa, ARMS, 1, 2048), ("gate", gates, ARMS, 1, 16),
                ("timing", timing, ARMS, 2, 16), ("warmup", timing[:1], ARMS, 1, 16),
                ("restoration", gates, (STOCK,), 1, 16),
            ) for uid in ids for arm in arms for repeat in range(repeats)}


def read_ledger(run, digest, schedule, items):
    rows = {}
    expected = schedule_keys(schedule)
    preflight = read(run / "cpu_preflight.json")["inputs"]
    with closing(sqlite3.connect((run / "requests.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")
        metadata = {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM metadata")}
        if metadata.get("freeze_sha256") != digest:
            raise ValueError("The request ledger belongs to a different frozen run")
        attempts = dict(db.execute("SELECT status,count(*) FROM attempts GROUP BY status"))
        for rid, kind, uid, parent, dataset, arm, repeat, cap, body in db.execute(
                "SELECT record_id,kind,id,parent,dataset,arm,repeat,cap,payload_json FROM records ORDER BY record_id"):
            key = kind, uid, arm, repeat, cap
            if key not in expected:
                raise ValueError(f"Unregistered qualified request: {key}")
            item, row, cpu = items[uid], json.loads(body), preflight[uid]
            geo = item["geometry"]["uniform118"]
            forced = kind != "qa"
            if (parent != item["parent"] or dataset != item["dataset"]
                    or any(row[field] != item[field] for field in ("id", "parent", "dataset", "prompt", "role"))
                    or (row["kind"], row["arm"], row["repeat"]) != (kind, arm, repeat)
                    or row["vision_calls"] != 1 or row["image_slots"] != 1 or row["status"] != "complete"
                    or row["deadline_exceeded_on_return"] or not row["runtime_integrity"]
                    or not all(row["runtime_integrity"].values()) or row["force_length"] != forced
                    or row["image_grid_thw"] != [geo["grid"]] or row["action"] != "uniform118"
                    or row["rgb_sha256"] != cpu["rgb_sha256"] or row["image_wh"] != cpu["image_wh"]
                    or row["actual_keep_tokens"] != row["initial_visual_tokens"]
                    or row["actual_keep_tokens"] != geo["tokens"]
                    or row["min_pixels"] != geo["pixels"] or row["max_pixels"] != geo["pixels"]
                    or row["pixel_values_shape"][0] != 4 * geo["tokens"]
                    or len(row["output_token_ids"]) != row["generated_tokens"]
                    or not 0 < row["generated_tokens"] <= cap
                    or not 0 < row["engine_elapsed_seconds"] <= row["elapsed_seconds"]
                    or row["resource"]["resource_competed"] or (forced and row["generated_tokens"] != cap)):
                raise ValueError(f"Unqualified request: {key}")
            trace = row["bridge"]
            if arm == STOCK:
                if trace is not None:
                    raise ValueError(f"Strong stock arm used a patched attention: {key}")
            else:
                _, height, width = geo["grid"]
                lengths = partition(height // 2, width // 2).lengths
                size = (len(lengths), sorted(lengths), sum(length**2 for length in lengths))
                if (trace["calls"] != 1 or trace["vision_calls"] != 1 or trace["block"] != BLOCK
                        or trace["grid_thw"] != geo["grid"] or trace["arm"] != WINDOW_ARMS[arm]
                        or (trace["window_count"], trace["window_lengths_multiset"], trace["query_key_pairs"]) != size
                        or (kind == "gate" and not trace["exact_physical_rope"])):
                    raise ValueError(f"Changed vision position or attention budget: {key}")
            rows[key] = row | {"record_id": rid}
    if set(rows) != expected:
        raise ValueError(f"Incomplete ledger, {len(expected - rows.keys())} qualified rows missing")
    timing_orders = schedule["timing_arms_by_repeat"]
    ordered = {
        "qa": [(uid, arm, 0) for uid in schedule["qa_ids"] for arm in schedule["qa_arms"][uid]],
        "timing": [(uid, arm, repeat) for repeat, arms in enumerate(timing_orders)
                   for uid in schedule["timing_ids"] for arm in arms[uid]],
    }
    for kind, order in ordered.items():
        if [(uid, arm, repeat) for k, uid, arm, repeat, _ in rows if k == kind] != order:
            raise ValueError(f"Observed {kind} pair and arm order differs from the freeze")
    return rows, attempts


def validate_pairs(rows, schedule):
    for kind, ids, repeats, cap in (("qa", schedule["qa_ids"], 1, 2048),
                                    ("gate", schedule["gate_ids"], 1, 16),
                                    ("timing", schedule["timing_ids"], 2, 16)):
        for uid in ids:
            for repeat in range(repeats):
                lookup = {arm: rows[kind, uid, arm, repeat, cap] for arm in ARMS}
                stock, identity = lookup[STOCK], lookup[IDENTITY]
                fields = IDENTICAL_GATES if kind == "gate" else IDENTICAL_ANSWERS
                if (any(row[key] != stock[key] for row in lookup.values() for key in IDENTICAL_INTERFACES)
                        or any(identity[key] != stock[key] for key in fields)):
                    raise ValueError(f"Same-image interface or identity replay changed: {kind}/{uid}")
                if kind == "gate":
                    restored = rows["restoration", uid, STOCK, 0, 16]
                    layout = stock["visual_layout"]
                    _, height, width = stock["image_grid_thw"][0]
                    if (any(restored[key] != stock[key] for key in (*IDENTICAL_GATES, "visual_layout"))
                            or any(row["visual_layout"] != layout or row["runtime"] != stock["runtime"]
                                   or not row["gate_finite"] for row in (*lookup.values(), restored))
                            or set(layout) != {str(block) for block in (BLOCK, *FULL_ATTENTION)}
                            or layout[str(BLOCK)]["attention_offsets"] != cumulative(partition(height // 2, width // 2).lengths)
                            or any(layout[str(block)]["attention_offsets"] != [0, height * width]
                                   for block in FULL_ATTENTION)
                            or any(len(layer["physical_rope_sha256"]) != 2 for layer in layout.values())
                            or len({lookup[arm]["embeddings_sha256"] for arm in (STOCK, HORIZONTAL, VERTICAL)}) != 3):
                        raise ValueError(f"Raw stock gate did not reproduce after removing the hook: {uid}")


def interaction(join, split):
    join, split = np.asarray(join, dtype=float), np.asarray(split, dtype=float)
    rng = np.random.default_rng(20261127)
    sampling = [join[rng.integers(0, len(join), (500, len(join)))].mean(axis=1)
                - split[rng.integers(0, len(split), (500, len(split)))].mean(axis=1) for _ in range(40)]
    return {"n_join": len(join), "n_split": len(split), "delta_pp": 100 * float(join.mean() - split.mean()),
            "ci95_pp": np.quantile(np.concatenate(sampling) * 100, [.025, .975]).tolist()}


def contrasts(scores, strata):
    pairs = ((HORIZONTAL, VERTICAL), (HORIZONTAL, STOCK), (HORIZONTAL, IDENTITY), (VERTICAL, STOCK))
    comparisons = {group: {f"{left}_minus_{right}": paired([scores[uid, left] for uid in ids],
                                                            [scores[uid, right] for uid in ids])
                           for left, right in pairs}
                   for group, ids in strata.items() if ids}
    if strata.get("join") and strata.get("split"):
        difference = lambda group: [scores[uid, HORIZONTAL] - scores[uid, VERTICAL] for uid in strata[group]]
        comparisons["join_minus_split_interaction"] = interaction(difference("join"), difference("split"))
    return comparisons


def score_answers(run, schedule, rows):
    data = run / "data"
    targets = read(data / "mechanism_targets_private.json")["targets"]
    literal = read(data / "mechanism_literal_private.json")["targets"]
    ids = schedule["qa_ids"]
    if set(ids) != targets.keys() or set(ids) != literal.keys():
        raise ValueError("Frozen vote and literal annotations must match the exact exposed QA roster")
    strata = {group: [uid for uid in ids if targets[uid]["geometry_stratum"] == group] for group in STRATA}
    if {group: len(members) for group, members in strata.items()} != STRATA:
        raise ValueError("Historical geometry groups changed after registration")
    metric = official_metrics()
    consensus, exact, scores = {}, {}, []
    for uid in ids:
        target = targets[uid]
        for arm in ARMS:
            row = rows["qa", uid, arm, 0, 2048]
            consensus[uid, arm] = metric.score("TextVQA_VAL", row["text"], target)["raw_score"]
            exact[uid, arm] = float(normalize_field(row["text"]) == normalize_field(literal[uid]))
            scores.append({"id": uid, "parent": row["parent"], "arm": arm, "text": row["text"],
                           "consensus": consensus[uid, arm], "literal": exact[uid, arm],
                           "geometry_stratum": target["geometry_stratum"], "dose": target["dose"],
                           "record_id": row["record_id"]})
    overall = strata | {"all": ids}
    dose_groups = {"same_exact_phase": {group: [uid for uid in group_ids
                                               if targets[uid]["dose"]["horizontal_phase_cells"]
                                               == targets[uid]["dose"]["vertical_phase_cells"]]
                                         for group, group_ids in overall.items()},
                   "same_shortest_phase": {group: [uid for uid in group_ids
                                                  if targets[uid]["dose"]["same_shortest_phase_dose"]]
                                            for group, group_ids in overall.items()}}
    subgroups = {name: {"counts": {g: len(p) for g, p in members.items()},
                        "consensus": contrasts(consensus, members), "literal": contrasts(exact, members)}
                 for name, members in dose_groups.items()}
    return {"consensus": contrasts(consensus, overall), "literal": contrasts(exact, overall),
            "descriptive_dose_subgroups": subgroups}, scores


def timings(rows, schedule):
    ids = schedule["timing_ids"]
    grouped = {arm: [[rows["timing", uid, arm, repeat, 16] for repeat in range(2)] for uid in ids] for arm in ARMS}
    samples = {arm: [[sample["elapsed_seconds"] * 1000 for sample in pair] for pair in parents]
               for arm, parents in grouped.items()}
    stats = {}
    for arm, parents in grouped.items():
        flat = [sample for pair in parents for sample in pair]
        wall = np.array(samples[arm]).ravel()
        if any(not 0 < row["first_token_seconds"] <= row["elapsed_seconds"] for row in flat):
            raise ValueError(f"The first-token clock is outside the timed request: {arm}")
        stats[arm] = {"rows": len(flat), "mean_ms": float(wall.mean()), "p95_ms": float(np.quantile(wall, .95)),
                      "first_token_mean_ms": float(1000 * np.mean([row["first_token_seconds"] for row in flat])),
                      "mean_k": float(np.mean([row["actual_keep_tokens"] for row in flat]))}
    return {"by_arm": stats, "ratios_vs_stock": {arm: time_comparison(samples[arm], samples[STOCK])
                                               for arm in ARMS if arm != STOCK}}


def analyze(run):
    freeze = verify_freeze(run)
    seal = read(run / "status.json")
    if seal["stage"] != "inference_complete":
        raise ValueError("Unfinished or failed mechanism screen")
    schedule = read(run / "data/schedule.json")
    manifest = read(run / "data/manifest.json")
    items = {item["id"]: item for item in manifest["items"]}
    if (len(items) != len(manifest["items"]) or len(items) != len({item["parent"] for item in items.values()})
            or set(items) != set(schedule["qa_ids"] + schedule["gate_ids"])):
        raise ValueError("The exposed manifest differs from the locked request schedule")
    gates = read(run / "gpu_gates.json")
    if (not gates["passed"] or set(gates["items"]) != set(schedule["gate_ids"])
            or any(not value["checks"] or not all(value["checks"].values())
                   or value["identity_max_abs_diff"] != {"embeddings": 0., "first_logits": 0.}
                   for value in gates["items"].values())):
        raise ValueError("The real BF16 identity-gate receipt is incomplete")
    rows, attempts = read_ledger(run, freeze, schedule, items)
    counts = dict(Counter(key[0] for key in rows))
    if seal["counts"] != counts:
        raise ValueError("Final status differs from the qualified request ledger")
    validate_pairs(rows, schedule)
    quality, scores = score_answers(run, schedule, rows)
    timing = timings(rows, schedule)
    primary = quality["consensus"]
    join = primary["join"]
    direction = f"{HORIZONTAL}_minus_{VERTICAL}"
    support = (all(join[f"{HORIZONTAL}_minus_{other}"]["delta_pp"] > 0 for other in (VERTICAL, STOCK, IDENTITY))
               and primary["join_minus_split_interaction"]["ci95_pp"][0] > 0)
    natural = [row for key, row in rows.items() if key[0] == "qa"]
    result = {"freeze_sha256": freeze, "scope": "exploratory mechanism screen on 40 historically exposed parents",
              "counts": counts, "attempts": attempts, "quality": quality, "timing": timing,
              "mechanism_screen_support": support, "deployment_evaluated": False,
              "empty": sum(not row["text"].strip() for row in natural),
              "truncated": sum(row["truncated"] for row in natural),
              "natural_qa_competed": sum(row["resource"]["resource_competed"] for row in natural)}
    dest = run / "analysis"
    save(dest / "scores.json", scores)
    save(dest / "report.json", result)

    def line(record):
        low, high = record["ci95_pp"]
        return f"{record['delta_pp']:+.2f} [{low:+.2f}, {high:+.2f}]"

    rows_text = ["# 单层等窗长重分组机制筛查", "", "40 张历史已接触父图，同一图与原题四臂各实际生成一次。", "",
                 "| 几何组 | 父图 | 横向−纵向 pp，95% CI | 横向−题面升清 pp，95% CI | 横向对纵向提分／掉分 |",
                 "|---|---:|---:|---:|---:|"]
    for group, name in (("join", "合并"), ("split", "拆开"), ("neutral", "始终同窗")):
        pair = primary[group][direction]
        stock = primary[group][f"{HORIZONTAL}_minus_{STOCK}"]
        rows_text.append(f"| {name} | {pair['n']} | {line(pair)} | {line(stock)} | {pair['gain']}／{pair['loss']} |")
    rows_text.extend(["", f"合并组与拆开组的横向−纵向差之差为 {line(primary['join_minus_split_interaction'])} pp。",
                      f"登记的机制观察条件{'获得支持' if support else '未获得支持'}。规模较小，区间宽时无法排除潜在效应。", "",
                      "| 条件 | 固定 16 token 均值 ms | P95 ms | 首 token 均值 ms |",
                      "|---|---:|---:|---:|"])
    for arm, values in timing["by_arm"].items():
        rows_text.append(f"| {arm} | {values['mean_ms']:.2f} | {values['p95_ms']:.2f} | {values['first_token_mean_ms']:.2f} |")
    ratio = timing["ratios_vs_stock"][HORIZONTAL]
    rows_text.extend(["", f"横向相对题面升清的端到端时延比为 {ratio['ratio']:.4f}，"
                      f"配对 95% 区间 [{ratio['ci95'][0]:.4f}, {ratio['ci95'][1]:.4f}]。"
                      "计时为 16 张同图两轮配对固定长度请求。", "",
                      "字面分、身份对照和横纵等位移的描述性分组见结构化结果。没有开展独立新图自然问答。", "",
                      "[结构化结果](report.json) · [逐题分数](scores.json) · [原始账本](../requests.sqlite)"])
    (dest / "report.md").write_text("\n".join(rows_text) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    result = analyze(parser.parse_args().run_dir.resolve())
    print(json.dumps({key: result[key] for key in ("counts", "mechanism_screen_support", "deployment_evaluated")}), flush=True)
