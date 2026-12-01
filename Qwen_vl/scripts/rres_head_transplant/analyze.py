"""Reduce the frozen one-shot head-transplant ledger using CPU-only scoring."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import takewhile
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics


EXPECTED_HOLDOUT = 640
EXPECTED_DISCOVERY_REPAIRS = 24
EXPECTED_DISCOVERY = 36
LAYERS = HEADS = 28
HEAD_COUNT = 3
NATIVE, TEACHER = "native", "teacher"
SELECTED = tuple(f"selected_{i}" for i in range(HEAD_COUNT))
RANDOM = tuple(f"random_{i}" for i in range(HEAD_COUNT))
HOLDOUT_ARMS = (NATIVE, TEACHER, *SELECTED, *RANDOM)
EPS = 1e-9
DRAWS = 20_000
SEED = 20261125


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bucket(score):
    if score <= EPS:
        return "zero"
    if score >= 1 - EPS:
        return "full"
    return "partial"


def ranked_heads(ranking):
    arms = {}
    for names, key in ((SELECTED, "selected"), (RANDOM, "random")):
        require(len(ranking[key]) == HEAD_COUNT, f"Expected {HEAD_COUNT} {key} heads")
        for name, head in zip(names, ranking[key]):
            address = head["layer"], head["head"]
            require(all(type(index) is int and 0 <= index < limit
                        for index, limit in zip(address, (LAYERS, HEADS))),
                    f"Invalid language query head for {name}: {address}")
            arms[name] = address
    require(len(set(arms.values())) == len(arms), "Selected and matched random heads must be distinct")
    for selected, random in zip(SELECTED, RANDOM):
        require(arms[selected][0] == arms[random][0], f"Layer mismatch for {selected}/{random}")
    return arms


def verify_ranking(path, ranking, expected_repairs):
    require(sha256(path.read_bytes()).hexdigest() == ranking["scans_sha256"], "Discovery scan digest changed")
    coordinates = {(layer, head) for layer in range(LAYERS) for head in range(HEADS)}
    gains = {coordinate: [] for coordinate in coordinates}
    scan_ids = []
    drifts = {"packed_vs_scalar_max_abs": [], "packed_vs_stock_max_abs": []}
    margin_drifts = []
    argmax_changes = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            scan = json.loads(line)
            scan_ids.append(scan["sample_id"])
            entries = {(entry["layer"], entry["head"]): entry for entry in scan["heads"]}
            require(len(scan["heads"]) == len(coordinates) and entries.keys() == coordinates,
                    f"Incomplete one-head scan for {scan['sample_id']}")
            require(set(scan["by_layer"]) == {str(layer) for layer in range(LAYERS)},
                    f"Incomplete numerical control for {scan['sample_id']}")
            stock = scan["stock_native"]
            for layer in scan["by_layer"].values():
                for key, values in drifts.items():
                    value = layer[key]
                    require(math.isfinite(value) and value >= 0, f"Invalid numerical control: {scan['sample_id']}")
                    values.append(value)
                packed = layer["packed_native"]
                margin_drifts.append(abs(stock["margin"] - packed["margin"]))
                argmax_changes += packed["winner_token"] != stock["winner_token"]
            for coordinate, entry in entries.items():
                layer, _ = coordinate
                control_margin = scan["by_layer"][str(layer)]["packed_native"]["margin"]
                delta = entry["teacher_logit"] - entry["native_logit"] - control_margin
                require(math.isfinite(delta) and delta == entry["delta_margin"],
                        f"Wrong branch margin for {scan['sample_id']}/{coordinate}")
                gains[coordinate].append(delta)
    require(scan_ids == ranking["discovery_repair_ids"] and set(scan_ids) == expected_repairs
            and len(scan_ids) == EXPECTED_DISCOVERY_REPAIRS,
            "The ranking must use each strict discovery repair once")
    averages = {coordinate: math.fsum(values) / len(values) for coordinate, values in gains.items()}
    order = sorted(coordinates, key=lambda coordinate: (-averages[coordinate], coordinate))
    expected = [(coordinate[0], coordinate[1], averages[coordinate]) for coordinate in order]
    actual = [(row["layer"], row["head"], row["mean_margin_gain"]) for row in ranking["all_heads"]]
    require(actual == expected and ranking["selected"] == ranking["all_heads"][:HEAD_COUNT],
            "Published head order differs from independently recomputed discovery order")
    controls = {}
    selected = {(row["layer"], row["head"]) for row in ranking["selected"]}
    for index, row in enumerate(ranking["selected"]):
        layer = row["layer"]
        order = [head for head in range(HEADS) if (layer, head) not in selected and (layer, head) not in controls]
        order.sort(key=lambda head: sha256(f"rres-head-transplant-20261125/random/{index}/{layer}/{head}".encode()).digest())
        controls[layer, order[0]] = index
    require(list(controls) == [(row["layer"], row["head"]) for row in ranking["random"]],
            "Random controls differ from their fixed hash draw")
    return {
        "scan_parents": len(scan_ids), "interventions": len(scan_ids) * len(coordinates),
        "packed_native_controls": len(margin_drifts),
        "packed_native_argmax_changes_vs_stock": argmax_changes,
        "max_abs_branch_margin_drift_vs_stock": max(margin_drifts),
        "max_abs_logit_drift": {key: max(values) for key, values in drifts.items()},
    }


def verify_gates(path, items, roles):
    gates = load(path)
    required = {"expected_prefix_position", "self_generation_identity", "self_logits_identity",
                "patches_applied", "same_native_instruction_and_input", "different_visual_token_count"}
    require(len(gates) == 2 and [roles[row["sample_id"]] for row in gates] == ["smoke", "discovery"],
            "Expected the smoke parent and a discovery parent with a later branch")
    for i, row in enumerate(gates):
        require(required <= row["checks"].keys() and all(value is True for value in row["checks"].values()),
                f"GPU gate failed for {row['sample_id']}")
        native = row["native"]["output_token_ids"]
        teacher = row["teacher"]["output_token_ids"]
        prefix = [pair[0] for pair in takewhile(lambda pair: pair[0] == pair[1], zip(native, teacher))]
        require(prefix == row["prefix"] and bool(prefix) == bool(i)
                and row["self"]["output_token_ids"] == native
                and row["patched"]["output_token_ids"][:len(prefix)] == prefix
                and row["self"]["patch"]["branch_logits_equal_native"] is True,
                f"Could not reproduce the GPU gate invariants for {row['sample_id']}")
        for arm, view in (("native", "A"), ("teacher", "B"), ("self", "A"), ("patched", "A")):
            validate_view(items[row["sample_id"]], view, row[arm]["actual_keep_tokens"], row[arm]["rgb_sha256"])
    return gates


def validate_view(item, view, visual_tokens, rgb_sha256):
    t, h, w = item["A_grid" if view == "A" else "C_grid"]
    require(visual_tokens == t * h * w // 4 and rgb_sha256 == item["expected_rgb_sha256"][view],
            f"Wrong RGB or visual-token count in {item['id']}/{view}")


def load_and_verify(run, expected_holdout=EXPECTED_HOLDOUT):
    paths = {name: run / relative for name, relative in {
        "manifest": "data/manifest.json",
        "targets": "data/targets_private.json",
        "qa": "qa.jsonl",
        "ranking": "ranking.json",
        "scans": "scans.jsonl",
        "gpu_gates": "gpu_gates.json",
    }.items()}
    manifest = load(paths["manifest"])["items"]
    targets = load(paths["targets"])["targets"]
    require(len({item["id"] for item in manifest}) == len(manifest), "Duplicate manifest ID")
    require(len({item["parent"] for item in manifest}) == len(manifest),
            "Parent reuse within or across the smoke, discovery and holdout panels")
    items = {item["id"]: item for item in manifest}
    require(items.keys() == targets.keys(), "Targets differ from the frozen manifest")
    role_names = {"smoke": "smoke", "discovery": "discovery", "confirmation": "holdout",
                  "holdout": "holdout"}
    roles = {uid: role_names[item["role"]] for uid, item in items.items()}
    require(Counter(roles.values()) == {"smoke": 1, "discovery": EXPECTED_DISCOVERY, "holdout": expected_holdout},
            "Manifest counts differ from the frozen smoke, discovery or holdout rosters")
    ranking = load(paths["ranking"])
    require(ranking["discovery_repair_count"] == EXPECTED_DISCOVERY_REPAIRS,
            "Ranking used a different number of strict discovery repairs")
    addresses = ranked_heads(ranking)

    gates = verify_gates(paths["gpu_gates"], items, roles)
    records = {uid: {} for uid in items if roles[uid] != "smoke"}
    with paths["qa"].open(encoding="utf-8") as stream:
        for line_num, line in enumerate(stream, 1):
            row = json.loads(line)
            uid, arm = row["sample_id"], row["arm"]
            require(uid in records and row["parent_id"] == items[uid]["parent"] and row["role"] == roles[uid],
                    f"Ledger row {line_num} disagrees with frozen identity")
            require(arm not in records[uid], f"Duplicate generation {uid}/{arm}")
            require(isinstance(row["answer"], str), f"Invalid decoded string for {uid}/{arm}")
            tokens = row["output_token_ids"]
            require(isinstance(tokens, list) and tokens and
                    all(type(token) is int and token >= 0 for token in tokens),
                    f"Missing or invalid raw answer tokens for {uid}/{arm}")
            require(not row.get("error") and row.get("status", "complete") == "complete",
                    f"Unsuccessful generation {uid}/{arm}")
            if "answers" in row:
                require(row["answers"] == targets[uid]["answers"], f"Votes changed in {uid}/{arm}")
            validate_view(items[uid], "B" if arm == TEACHER else "A", row["visual_tokens"], row["rgb_sha256"])
            records[uid][arm] = row

    for uid, rows in records.items():
        require(set(rows) == set(HOLDOUT_ARMS), f"Missing or additional arms for {uid}")
        verify_generations(uid, rows, addresses)
    hashes = {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    return items, targets, roles, records, ranking, gates, paths["scans"], hashes


def verify_generations(uid, rows, addresses):
    native_tokens = rows[NATIVE]["output_token_ids"]
    teacher_tokens = rows[TEACHER]["output_token_ids"]
    same = native_tokens == teacher_tokens
    prefix = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1],
                                      zip(native_tokens, teacher_tokens)))
    require(same or prefix < min(len(native_tokens), len(teacher_tokens)),
            f"No divergent answer token despite unequal generations for {uid}")
    if same:
        require(rows[NATIVE]["answer"] == rows[TEACHER]["answer"],
                f"Identical tokens decoded differently for {uid}")
    for arm, row in rows.items():
        physical = arm in (NATIVE, TEACHER) or not same
        require(row["physical_generation"] is physical and row["no_divergence"] is same,
                f"Incorrect physical-call or divergence flag: {uid}/{arm}")
        require(row["prefix_ids"] == native_tokens[:prefix] and row["prefix_length"] == prefix
                and row["native_branch_id"] == (None if same else native_tokens[prefix])
                and row["teacher_branch_id"] == (None if same else teacher_tokens[prefix]),
                f"Wrong recorded divergence token(s) or prefix: {uid}/{arm}")
        if arm in (NATIVE, TEACHER):
            continue
        require((row["layer"], row["head"]) == addresses[arm], f"Wrong intervention for {uid}/{arm}")
        require(row["generation"]["input_ids_sha256"] == rows[NATIVE]["generation"]["input_ids_sha256"],
                f"Patch changed the native input IDs for {uid}/{arm}")
        if same:
            require(row["output_token_ids"] == native_tokens and row["answer"] == rows[NATIVE]["answer"],
                    f"No-divergence arm changed native output for {uid}/{arm}")
        else:
            require(row["output_token_ids"][:prefix] == native_tokens[:prefix]
                    and len(row["output_token_ids"]) > prefix and row["generation"]["patch"]["applied"] is True,
                    f"Intervention changed or lost the shared prefix for {uid}/{arm}")


def paired_summary(deltas, rng):
    deltas = np.asarray(deltas, dtype=float)
    if len(deltas) == 0:
        return {"pp": None, "ci_pp": None, "wins": 0, "losses": 0, "ties": 0}
    draws = np.empty(DRAWS)
    for start in range(0, DRAWS, 256):
        end = min(start + 256, DRAWS)
        indexes = rng.integers(len(deltas), size=(end - start, len(deltas)))
        draws[start:end] = deltas[indexes].mean(axis=1)
    win = int((deltas > EPS).sum())
    loss = int((deltas < -EPS).sum())
    return {
        "pp": float(100 * deltas.mean()),
        "ci_pp": (100 * np.quantile(draws, [.025, .975])).tolist(),
        "wins": win,
        "losses": loss,
        "ties": len(deltas) - win - loss,
    }


def arm_values(scores, arms, outcome):
    return np.array([[outcome(row[arm]) for arm in arms] for row in scores], dtype=float)


def summarize_stratum(scores, outcome, rng):
    if not scores:
        return {"parents": 0, "counts": {}, "selected_pct": None, "random_pct": None,
                "selected_minus_random": paired_summary([], rng)}
    selected = arm_values(scores, SELECTED, outcome)
    random = arm_values(scores, RANDOM, outcome)
    return {
        "parents": len(scores),
        "counts": dict(zip((*SELECTED, *RANDOM), map(int, np.concatenate((selected, random), axis=1).sum(axis=0)))),
        "selected_pct": float(100 * selected.mean()),
        "random_pct": float(100 * random.mean()),
        "selected_minus_random": paired_summary(selected.mean(axis=1) - random.mean(axis=1), rng),
    }


def summarize_quality(scores, rng):
    selected = arm_values(scores, SELECTED, float).mean(axis=1)
    random = arm_values(scores, RANDOM, float).mean(axis=1)
    native = arm_values(scores, (NATIVE,), float)[:, 0]
    teacher = arm_values(scores, (TEACHER,), float)[:, 0]
    by_arm = {}
    for arm in HOLDOUT_ARMS:
        samples = np.array([row[arm] for row in scores])
        zero_to_full = int(((native <= EPS) & (samples >= 1 - EPS)).sum())
        full_to_zero = int(((native >= 1 - EPS) & (samples <= EPS)).sum())
        to_full = int(((native < 1 - EPS) & (samples >= 1 - EPS)).sum())
        from_full = int(((native >= 1 - EPS) & (samples < 1 - EPS)).sum())
        by_arm[arm] = {
            "score_pct": float(100 * samples.mean()),
            "gains": int(((samples - native) > EPS).sum()),
            "losses": int(((native - samples) > EPS).sum()),
            "zero_to_full": zero_to_full,
            "full_to_zero": full_to_zero,
            "strict_net": zero_to_full - full_to_zero,
            "to_full": to_full,
            "from_full": from_full,
            "full_net": to_full - from_full,
        }
    return {
        "arms": by_arm,
        "pooled": {"selected_score_pct": float(100 * selected.mean()),
                   "random_score_pct": float(100 * random.mean())},
        "contrasts": {label: paired_summary(delta, rng) for label, delta in (
            ("selected_minus_random", selected - random),
            ("selected_minus_native", selected - native),
            ("random_minus_native", random - native),
            ("teacher_minus_native", teacher - native),
        )},
    }


def analyze(run, expected_holdout=EXPECTED_HOLDOUT):
    items, targets, roles, records, ranking, gates, scan_path, hashes = load_and_verify(run, expected_holdout)
    metrics = official_metrics()
    scored, record_scores = {}, []
    for uid, rows in records.items():
        scored[uid] = {}
        for arm, row in rows.items():
            score = metrics.score("TextVQA_VAL", row["answer"], targets[uid])["raw_score"]
            scored[uid][arm] = score
            record_scores.append({**row, "score": score, "score_bucket": bucket(score)})
    holdout_ids = [uid for uid in items if roles[uid] == "holdout"]
    holdout = [scored[uid] for uid in holdout_ids]
    discovery_repairs = {uid for uid, score in scored.items() if roles[uid] == "discovery"
                         and (bucket(score[NATIVE]), bucket(score[TEACHER])) == ("zero", "full")}
    discovery_controls = verify_ranking(scan_path, ranking, discovery_repairs)
    cohorts = {
        "eligible_repair": lambda native, teacher: native == "zero" and teacher == "full",
        "all_native_zero": lambda native, teacher: native == "zero",
        "native_full": lambda native, teacher: native == "full",
        "reverse_guard": lambda native, teacher: native == "full" and teacher == "zero",
        "both_full_guard": lambda native, teacher: native == "full" and teacher == "full",
    }
    memberships = {key: [uid for uid in holdout_ids
                         if predicate(bucket(scored[uid][NATIVE]), bucket(scored[uid][TEACHER]))]
                   for key, predicate in cohorts.items()}
    is_full = lambda score: bucket(score) == "full"
    lost_full = lambda score: bucket(score) != "full"
    is_zero = lambda score: bucket(score) == "zero"
    rng = np.random.default_rng(SEED)
    strata = {
        key: summarize_stratum([scored[uid] for uid in members],
                                is_full if key in ("eligible_repair", "all_native_zero") else lost_full, rng)
        for key, members in memberships.items()
    }
    strict_damage = {
        key: summarize_stratum([scored[uid] for uid in memberships[key]], is_zero, rng)
        for key in ("native_full", "reverse_guard", "both_full_guard")
    }
    repairs = strata["eligible_repair"]
    correct = strata["native_full"]
    effect = repairs["selected_minus_random"]
    damage = correct["selected_minus_random"]
    checks = {
        "at_least_12_strict_repair_parents": repairs["parents"] >= 12,
        "at_least_100_native_full_parents": correct["parents"] >= 100,
        "strict_repair_gain_at_least_5pp_vs_random": effect["pp"] is not None and effect["pp"] >= 5 - EPS,
        "strict_repair_gain_ci_lower_above_zero": effect["ci_pp"] is not None and effect["ci_pp"][0] > EPS,
        "loss_of_full_at_most_2pp_more_than_random": damage["pp"] is not None and damage["pp"] <= 2 + EPS,
    }
    case_ids = set(memberships["eligible_repair"])
    case_ids.update(uid for uid in memberships["native_full"]
                    if any(not is_full(scored[uid][arm]) for arm in (*SELECTED, *RANDOM)))
    cases = {
        uid: {"parent": items[uid]["parent"], "question": items[uid]["question"],
              "answers": targets[uid]["answers"], "scores": scored[uid],
              "predictions": {arm: row["answer"] for arm, row in records[uid].items()},
              "eligible_repair": uid in memberships["eligible_repair"]}
        for uid in holdout_ids if uid in case_ids
    }
    no_op = sum(records[uid][SELECTED[0]]["no_divergence"] for uid in holdout_ids)
    costs = {}
    for arm in HOLDOUT_ARMS:
        times = [records[uid][arm].get("elapsed_s") for uid in holdout_ids
                 if arm in (NATIVE, TEACHER) or not records[uid][arm]["no_divergence"]]
        if times and all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in times):
            costs[arm] = {"physical_calls": len(times), "mean_s": sum(times) / len(times), "sum_s": sum(times)}
    report = {
        "state": "complete",
        "gate_decision": "TRAIN" if all(checks.values()) else "STOP",
        "gate_checks": checks,
        "gate_inputs": {"eligible_repair_parents": repairs["parents"], "native_full_parents": correct["parents"],
                        "strict_repair_advantage": effect, "excess_loss_of_native_full": damage},
        "gpu_gate_cases": {
            row["sample_id"]: {
                "prefix_length": len(row["prefix"]), "checks": row["checks"],
                "predictions": {arm: row[arm]["text"] for arm in ("native", "teacher", "self", "patched")},
                "scores": {arm: metrics.score("TextVQA_VAL", row[arm]["text"], targets[row["sample_id"]])["raw_score"]
                           for arm in ("native", "teacher", "self", "patched")},
            }
            for row in gates
        },
        "hashes": hashes,
        "panel_counts": dict(Counter(roles.values())),
        "ledger_counts": dict(Counter(row["role"] for row in record_scores)),
        "physical_qa_calls": dict(Counter(row["role"] for row in record_scores if row["physical_generation"])),
        "gate_generation_calls": len(gates) * 4,
        "generation_flags": {
            "truncated": sum(row["physical_generation"] and bool(row.get("truncated")) for row in record_scores),
            "resource_competed": sum(row["physical_generation"] and bool(row.get("resource", {}).get("resource_competed"))
                                    for row in record_scores),
            "empty": sum(row["physical_generation"] and not row["answer"].strip() for row in record_scores),
        },
        "scoring": metrics.metadata,
        "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "parent image", "interval": "95% percentile"},
        "ranking": ranking,
        "discovery_controls": discovery_controls,
        "no_divergence": {
            "parents": no_op, "logical_native_copy_arms": no_op * 2 * HEAD_COUNT,
            "divergent_parents": len(holdout_ids) - no_op,
            "prefix_length_counts": dict(sorted(Counter(records[uid][SELECTED[0]]["prefix_length"]
                for uid in holdout_ids if not records[uid][SELECTED[0]]["no_divergence"]).items())),
        },
        "offline_generation_cost": costs,
        "whole_holdout": summarize_quality(holdout, rng),
        "strata": strata,
        "strict_damage": strict_damage,
        "case_details": cases,
    }
    return report, record_scores


def format_contrast(value):
    if value["ci_pp"] is None:
        return "无样本"
    lower, upper = value["ci_pp"]
    return f'{value["pp"]:+.2f}pp [{lower:+.2f}, {upper:+.2f}]'


def format_rate(value):
    return "—" if value is None else f"{value:.2f}%"


def cell(value):
    return " ".join(value.split()).replace("|", "&#124;").replace("<", "&lt;")


def render(report):
    counts = report["panel_counts"]
    no_op = report["no_divergence"]
    quality = report["whole_holdout"]
    controls = report["discovery_controls"]
    flags = report["generation_flags"]
    decision = "进入条件微调" if report["gate_decision"] == "TRAIN" else "停止在诊断阶段"
    lines = [
        "# R-res 同像素单头替换",
        "",
        f'**{decision}。** 验证集含 {counts["holdout"]} 个预先抽取的 TextVQA TRAIN 独立父图。'
        f'其中 {no_op["divergent_parents"]} 题的两条贪心生成有 token 分歧。'
        f'其余 {no_op["parents"]} 题按预定无干预规则保留原生答案，计入全部验证分母。',
        "",
        "选头使用了与验证集父图隔离的 TextVQA VAL 发现集。验证时每次只替换一个头，"
        "两组分别在同一父图上平均三个单头结果。层号和头号从 0 开始。",
        "",
        f'发现集扫描了 {controls["scan_parents"]} 图上的 {controls["interventions"]:,} 个单头干预。'
        f'{controls["packed_native_controls"]} 个同批未改动对照中，相对原生改变最高 logit 的 token 者'
        f'有 {controls["packed_native_argmax_changes_vs_stock"]} 个，两分支 logit 差的最大漂移为'
        f' {controls["max_abs_branch_margin_drift_vs_stock"]:.4f}。',
        "",
        f'发现比较和验证实际生成 {sum(report["physical_qa_calls"].values()):,} 次，另有 '
        f'{report["gate_generation_calls"]} 次接口门禁生成。QA 保留截断 {flags["truncated"]} 条、'
        f'空答 {flags["empty"]} 条，采样观察到竞争的实际生成有 {flags["resource_competed"]} 次。',
        "",
        "|配对|选中（层，头）|随机（层，头）|",
        "|---|---:|---:|",
    ]
    for i, (selected, random) in enumerate(zip(report["ranking"]["selected"], report["ranking"]["random"]), 1):
        lines.append(f'|{i}|{selected["layer"]}, {selected["head"]}|{random["layer"]}, {random["head"]}|')
    lines.extend([
        "",
        "|验证集分层|父图|端点|选中|随机|选中−随机及配对 95% CI|",
        "|---|---:|---|---:|---:|---:|",
    ])
    labels = [
        ("eligible_repair", "原生零分且放大满分", "补到满分"),
        ("all_native_zero", "原生零分", "补到满分"),
        ("native_full", "原生满分", "掉出满分"),
        ("reverse_guard", "原生满分且放大零分", "掉出满分"),
        ("both_full_guard", "两路均满分", "掉出满分"),
    ]
    for key, label, endpoint in labels:
        row = report["strata"][key]
        lines.append(f'|{label}|{row["parents"]}|{endpoint}|{format_rate(row["selected_pct"])}|'
                     f'{format_rate(row["random_pct"])}|{format_contrast(row["selected_minus_random"])}|')
    lines.append("")
    gate_names = (
        ("at_least_12_strict_repair_parents", "至少 12 道严格可修复题"),
        ("at_least_100_native_full_parents", "至少 100 道原生满分题"),
        ("strict_repair_gain_at_least_5pp_vs_random", "修复率至少高于随机头 5pp"),
        ("strict_repair_gain_ci_lower_above_zero", "修复率差值区间下界高于零"),
        ("loss_of_full_at_most_2pp_more_than_random", "额外掉出满分的比例至多 2pp"),
    )
    lines += [f'- {"通过" if report["gate_checks"][key] else "未通过"}：{label}'
              for key, label in gate_names]
    lines.extend([
        "",
        "|验证集条件|共识分|较原生提分／掉分|零→满／满→零|严格净得失|",
        "|---|---:|---:|---:|---:|",
    ])
    names = {NATIVE: "原生 R-res", TEACHER: "同像素放大",
             **{arm: f"选中 {i}" for i, arm in enumerate(SELECTED, 1)},
             **{arm: f"随机 {i}" for i, arm in enumerate(RANDOM, 1)}}
    for arm, row in quality["arms"].items():
        lines.append(f'|{names[arm]}|{row["score_pct"]:.2f}%|{row["gains"]}／{row["losses"]}|'
                     f'{row["zero_to_full"]}／{row["full_to_zero"]}|{row["strict_net"]:+d}|')
    pooled, comparisons = quality["pooled"], quality["contrasts"]
    lines += [
        "",
        f'选中头和随机头的平均共识分分别为 {pooled["selected_score_pct"]:.2f}% 和 '
        f'{pooled["random_score_pct"]:.2f}%。配对差为 {format_contrast(comparisons["selected_minus_random"])}，'
        f'选中头相对原生为 {format_contrast(comparisons["selected_minus_native"])}。',
        "",
        "共识分来自每题十票的 TextVQA 原生评分。逐题表保留原始回答，便于区分读字变化、"
        "别名和格式差异。教师与原生的 token 分歧位置仅用于离线干预。本轮实测调用开销见 JSON，"
        "对应有教师的离线诊断流程。",
        "",
        "## 严格可修复题",
        "",
        "|题目 ID|原生|放大|选中头 1／2／3|随机头 1／2／3|",
        "|---|---|---|---|---|",
    ]
    for uid, row in report["case_details"].items():
        if row["eligible_repair"]:
            predictions = row["predictions"]
            selected = "／".join(cell(predictions[arm]) for arm in SELECTED)
            random = "／".join(cell(predictions[arm]) for arm in RANDOM)
            lines.append(f"|{uid}|{cell(predictions[NATIVE])}|{cell(predictions[TEACHER])}|{selected}|{random}|")
    return "\n".join(lines) + "\n"


def publish(run, report, rows):
    destination = run / "analysis"
    with TemporaryDirectory(prefix=".analyze-", dir=run) as temporary:
        tmp = Path(temporary)
        with (tmp / "scores.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        (tmp / "report.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                         encoding="utf-8")
        (tmp / "report.md").write_text(render(report), encoding="utf-8")
        if destination.exists():
            require(all((destination / path.name).is_file() and
                        (destination / path.name).read_bytes() == path.read_bytes() for path in tmp.iterdir()),
                    "Existing analysis differs from this read-only recomputation")
        else:
            tmp.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    options = parser.parse_args()
    report, rows = analyze(options.run_dir)
    publish(options.run_dir, report, rows)
    print(f'{report["gate_decision"]} {options.run_dir / "analysis" / "report.json"}')


if __name__ == "__main__":
    main()
