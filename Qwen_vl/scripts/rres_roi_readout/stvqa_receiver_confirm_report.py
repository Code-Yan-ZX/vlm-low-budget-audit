"""Audit and score the independent ST-VQA source-by-receiver experiment."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations
from math import isclose, isfinite
from pathlib import Path
from statistics import median

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import operational_report as common
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source
from scripts.rres_roi_readout.stvqa_transfer_worker import BAND_COUNTS, has_reference_aliases

ARMS = ("native", "uniform118", "low_56", "low_112", "src_56", "src_112", "half_56", "half_112")
CROP_ARMS = ARMS[2:]
TIMED_ARMS = ("native", "uniform118", "low_112", "src_112")
COUNTS = {"qa": 512, "gate": 16, "timing": 96}
REPEATS = (0, 1)
PRIMARY = ("src_112", "half_112")
NATURAL = ("src_112", "low_112")
PLANNED = (PRIMARY, ("src_56", "half_112"), ("src_56", "low_112"), NATURAL,
           ("src_56", "half_56"), ("src_56", "low_56"), ("half_112", "low_112"), ("half_56", "low_56"),
           ("src_112", "src_56"), ("half_112", "half_56"), ("low_112", "low_56"),
           ("src_112", "native"), ("src_112", "uniform118"), ("uniform118", "native"))
CONTRASTS = PLANNED + tuple((left, right) for left, right in combinations(reversed(ARMS), 2)
                            if (left, right) not in PLANNED and (right, left) not in PLANNED)
METRICS = ("anls", "anls_strict_boundary", "normalized_exact")
RESAMPLES = 20_000
SEED = 20261202
HEADROOM_SALT = "rres-stvqa-receiver-headroom-20261202"
EFFECT_FLOOR = 5.0


def label(pair):
    return f"{pair[0]}_minus_{pair[1]}"


def meets_gate(stat):
    return stat["delta_pp"] >= EFFECT_FLOOR - 1e-9 and stat["ci95_pp"][0] > 0


def context_height(item):
    return item["crop_status"]["context_fit_wh"][1]


def expected_headroom(items):
    groups = {}
    for band, n in BAND_COUNTS.items():
        rows = [item for item in items.values() if item["height_band"] == band]
        ratios = [(item["raw"]["wh"][1] / context_height(item), item["id"]) for item in rows]
        ranked = sorted(ratios, key=lambda pair: (pair[0], sha256(f"{HEADROOM_SALT}/{pair[1]}".encode()).digest()))
        common.require(len(ranked) == n and all(isfinite(value) and value > 0 for value, _ in ranked),
                       f"Unexpected or invalid raw-to-context geometry for {band}")
        for i, (ratio, uid) in enumerate(ranked):
            groups[uid] = {"raw_to_context_y": ratio, "group": "low" if i < n // 2 else "high"}
    return groups


def check_headroom(items, panel):
    receipt = panel["headroom"]
    expected = expected_headroom(items)
    common.require(receipt.keys() == expected.keys(), "Frozen headroom metadata does not cover exactly the QA parents")
    for uid, wanted in expected.items():
        actual = receipt[uid]
        common.require(wanted["group"] == actual["group"]
                       and isclose(wanted["raw_to_context_y"], actual["raw_to_context_y"], rel_tol=0, abs_tol=1e-10),
                       f"Headroom geometry or pre-outcome group was changed at {uid}")
    return expected


def bootstrap_cells(rows, *, by_headroom=False):
    units = {}
    for i, row in enumerate(rows):
        band = row["height_band"]
        key = (band, row["headroom_group"]) if by_headroom else (band,)
        units.setdefault(key, []).append(i)
    rng = np.random.default_rng(SEED)
    return {key: rng.choice(units[key], size=(RESAMPLES, len(units[key])), replace=True)
            for key in sorted(units)}


def boot_means(values, cells):
    denominator = sum(sample.shape[1] for sample in cells.values())
    return sum(values[sample].sum(axis=1) for sample in cells.values()) / denominator


def delta_stats(values, draws):
    values = np.asarray(values)
    return {"delta_pp": float(values.mean() * 100),
            "ci95_pp": (100 * np.quantile(draws, [.025, .975])).tolist(),
            "gain": int(np.count_nonzero(values > 1e-12)), "loss": int(np.count_nonzero(values < -1e-12)),
            "tie": int(np.count_nonzero(np.abs(values) <= 1e-12)), "n": len(values)}


def contrasts(rows, metric, pairs=CONTRASTS):
    cells = bootstrap_cells(rows)
    arms = {arm: np.array([row[metric][arm] for row in rows], dtype=float) for arm in ARMS}
    effects = {}
    for left, right in pairs:
        delta = arms[left] - arms[right]
        effects[label((left, right))] = delta_stats(delta, boot_means(delta, cells))
    return effects


def resize_interactions(rows, metric):
    cells = bootstrap_cells(rows)
    results = {}
    for source, lower in (("src", "half"), ("src", "low"), ("half", "low")):
        high = np.array([row[metric][f"{source}_112"] - row[metric][f"{lower}_112"] for row in rows])
        low = np.array([row[metric][f"{source}_56"] - row[metric][f"{lower}_56"] for row in rows])
        delta = high - low
        results[f"{source}_minus_{lower}_by_receiver_size"] = delta_stats(delta, boot_means(delta, cells))
    return results


def subtract_groups(rows, metric, first, second, contrast, *, headroom=False):
    values = np.array([row[metric][contrast[0]] - row[metric][contrast[1]] for row in rows])
    cells = bootstrap_cells(rows, by_headroom=headroom)
    first_cells = {key: cells[key] for key in first}
    second_cells = {key: cells[key] for key in second}
    # Point estimates use the full frozen groups instead of a bootstrap draw.
    assignments = [(row["height_band"], row["headroom_group"]) if headroom else (row["height_band"],) for row in rows]
    left = values[[which in first_cells for which in assignments]]
    right = values[[which in second_cells for which in assignments]]
    draws = boot_means(values, first_cells) - boot_means(values, second_cells)
    return {"delta_pp": float(100 * (left.mean() - right.mean())),
            "ci95_pp": (100 * np.quantile(draws, [.025, .975])).tolist(),
            "first_n": len(left), "second_n": len(right),
            "first_effect_pp": float(100 * left.mean()), "second_effect_pp": float(100 * right.mean())}


def within_band_slope(rows, metric):
    x = np.array([row["raw_to_context_y"] for row in rows])
    y = np.array([row[metric][NATURAL[0]] - row[metric][NATURAL[1]] for row in rows], dtype=float)
    indices = [np.flatnonzero([row["height_band"] == band for row in rows]) for band in BAND_COUNTS]
    centered_x = np.concatenate([x[idx] - x[idx].mean() for idx in indices])
    centered_y = np.concatenate([y[idx] - y[idx].mean() for idx in indices])
    variance = np.dot(centered_x, centered_x)
    if variance < 1e-14:
        return {"slope_pp_per_ratio_unit": None, "ci95_pp_per_ratio_unit": None,
                "reason": "no_headroom_variation_within_bands"}
    cov = 0
    var = 0
    for index in bootstrap_cells(rows).values():
        bx, by = x[index], y[index]
        bx -= bx.mean(axis=1, keepdims=True)
        by -= by.mean(axis=1, keepdims=True)
        cov += (bx * by).sum(axis=1)
        var += (bx * bx).sum(axis=1)
    valid = var >= 1e-14
    interval = (100 * np.quantile(cov[valid] / var[valid], [.025, .975])).tolist() if valid.any() else None
    return {"slope_pp_per_ratio_unit": float(100 * np.dot(centered_x, centered_y) / variance),
            "ci95_pp_per_ratio_unit": interval, "valid_bootstrap_draws": int(valid.sum())}


def quality(items, qa, headroom):
    rows = []
    for uid, item in items.items():
        outputs = {arm: qa[uid, arm] for arm in ARMS}
        predicts = {arm: value["answer"] for arm, value in outputs.items()}
        answers = item["answers"]
        normalized = {normalized_vote(answer) for answer in answers}
        row = {"id": uid, "parent": item["parent"], "question": item["question"],
               "reference_aliases": answers, "ocr_word": item["gold"], "predictions": predicts,
               "visual_k": {arm: value["visual_k"] for arm, value in outputs.items()},
               "truncated": {arm: value["truncated"] for arm, value in outputs.items()},
               "height_band": item["height_band"], "glyph_height_native": item["glyph_height_native"],
               "raw_to_context_y": headroom[uid]["raw_to_context_y"], "headroom_group": headroom[uid]["group"]}
        row["sampling"] = {arm: item["arms"][arm]["source_sample"] for arm in CROP_ARMS}
        row.update(anls={arm: anls(value, answers) for arm, value in predicts.items()},
                   anls_strict_boundary={arm: anls(value, answers, include_half=False) for arm, value in predicts.items()},
                   normalized_exact={arm: normalized_vote(value) in normalized for arm, value in predicts.items()})
        rows.append(row)
    pairs = {metric: contrasts(rows, metric) for metric in METRICS}
    high_group = {(band, "high") for band in BAND_COUNTS}
    low_group = {(band, "low") for band in BAND_COUNTS}
    headroom_test = {metric: subtract_groups(rows, metric, high_group, low_group, NATURAL, headroom=True)
                     for metric in METRICS}
    grouped = {name: [row for row in rows if row["height_band"] in groups]
               for name, groups in {"below_12": ("h00_06", "h06_09", "h09_12"),
                                    "from_12_to_24": ("h12_24",), "guard_24_to_64": ("h24_64",)}.items()}
    for band in BAND_COUNTS:
        grouped[band] = [row for row in rows if row["height_band"] == band]
    key_pairs = tuple(dict.fromkeys((PRIMARY, NATURAL, ("src_56", "half_112"), ("src_56", "low_112"))))
    return {
        "parents": len(rows), "bootstrap": {"resamples": RESAMPLES, "seed": SEED, "unit": "parent",
            "strata": "five frozen height bands; split-band x headroom group for predictor contrast"},
        "by_arm": {arm: {
            "anls_pct": 100 * sum(row["anls"][arm] for row in rows) / len(rows),
            "anls_strict_pct": 100 * sum(row["anls_strict_boundary"][arm] for row in rows) / len(rows),
            "normalized_exact_correct": sum(row["normalized_exact"][arm] for row in rows),
            "boundary_affected_count": sum(row["anls"][arm] != row["anls_strict_boundary"][arm] for row in rows),
            "visual_k_mean": float(np.mean([row["visual_k"][arm] for row in rows])),
            "visual_k_range": [min(row["visual_k"][arm] for row in rows), max(row["visual_k"][arm] for row in rows)],
            "empty": sum(not row["predictions"][arm].strip() for row in rows),
            "truncated": sum(row["truncated"][arm] for row in rows),
        } for arm in ARMS},
        "comparisons": pairs, "receiver_interactions": {metric: resize_interactions(rows, metric) for metric in METRICS},
        "sampling_geometry": {arm: {
            field: {"median": median(row["sampling"][arm][field] for row in rows),
                    "range": [min(row["sampling"][arm][field] for row in rows),
                              max(row["sampling"][arm][field] for row in rows)]}
            for field in ("vertical_word_samples_before_fit", "receiver_word_height_px")} for arm in CROP_ARMS},
        "height_groups": {group: {"n": len(local), **{metric: contrasts(local, metric, key_pairs) for metric in METRICS}}
                          for group, local in grouped.items()},
        "small_minus_guard_interactions": {metric: {
            label(pair): subtract_groups(rows, metric, {(band,) for band in ("h00_06", "h06_09", "h09_12")}, {("h24_64",)}, pair)
            for pair in (PRIMARY, NATURAL)} for metric in METRICS},
        "headroom": {"definition": "original RGB height divided by decoded whole-context content height",
            "primary_natural_high_minus_low": headroom_test,
            "continuous_within_band_slope": {metric: within_band_slope(rows, metric) for metric in METRICS},
            "groups": {group: {"n": sum(row["headroom_group"] == group for row in rows),
                                "median_ratio": median(row["raw_to_context_y"] for row in rows if row["headroom_group"] == group)}
                       for group in ("low", "high")}},
        "decision": {"minimum_pp": EFFECT_FLOOR,
                     "causal_sampling_gate_passed": meets_gate(pairs["anls"][label(PRIMARY)]),
                     "natural_headroom_predictor_gate_passed": meets_gate(headroom_test["anls"]),
                     "strict_anls_causal_sensitivity_gate_passed": meets_gate(pairs["anls_strict_boundary"][label(PRIMARY)]),
                     "strict_anls_predictor_sensitivity_gate_passed": meets_gate(headroom_test["anls_strict_boundary"])},
        "rows": rows,
    }


def audit(run, manifest, panel):
    from scripts.rres_roi_readout import stvqa_receiver_confirm_worker as worker

    common.require(ARMS == worker.ARMS and TIMED_ARMS == worker.TIMED_ARMS and COUNTS == worker.COUNTS,
                   "Receiver reporter and runtime contracts differ")
    items, gate_ids, timing_ids = worker.load_roster(manifest, panel)
    headroom = check_headroom(items, read(panel))
    resolved = worker.validate_cpu_preflight(run, manifest, panel, items, gate_ids, timing_ids)
    manifest_pin, panel_pin = sha(manifest), sha(panel)
    preflight_pin = sha(run / "worker_preflight.json")
    state, runtime, gates = (read(run / name) for name in ("status.json", "runtime.json", "gpu_gates.json"))
    elapsed = state["post_load_seconds"]
    common.require(state["stage"] == "complete" and state["counts"] == state["expected_counts"] == COUNTS
                   and state["manifest_sha256"] == manifest_pin and state["panel_sha256"] == panel_pin
                   and state["arms"] == list(ARMS) and state["gate_ids"] == gate_ids and state["timing_ids"] == timing_ids
                   and state["parents"] == len(items) and isfinite(elapsed) and 0 < elapsed <= worker.SECONDS
                   and runtime["worker_preflight_sha256"] == preflight_pin
                   and runtime["training"] is False and runtime["oracle_crop_box_given"] is True
                   and all(doc["study_kind"] == worker.STUDY and doc["independent"] is True
                           and doc["source_kind"] == worker.SOURCE_KIND and doc["uniform118_scope"] == "all_parents"
                           for doc in (state, runtime))
                   and gates["passed"] is True and gates["expected_count"] == COUNTS["gate"]
                   and gates["comparisons"].keys() == set(gate_ids),
                   "Missing terminal state, frozen inputs, exact arm roster, or actual GPU gates")
    counts = Counter(item["height_band"] for item in items.values())
    common.require(counts == BAND_COUNTS and len({item["parent"] for item in items.values()}) == 64,
                   "Frozen parent strata or independence changed")
    for uid, item in items.items():
        common.require(has_reference_aliases(item), f"Invalid original ST-VQA aliases at {uid}")
        original = item["arms"]
        expected = resolved[uid]
        for arm in TIMED_ARMS:
            common.require(expected[arm]["views"][0]["rgb_sha256"] == original[arm]["views"][0]["rgb_sha256"]
                           and [v["rgb_sha256"] for v in expected[arm]["views"]] ==
                               [v["rgb_sha256"] for v in original[arm]["views"]],
                           f"Inherited frozen view changed at {uid}/{arm}")
        plan = item["crop_status"]
        raw_word_y = item["ocr_bbox_xywh"][3]
        common.require(all(expected[arm]["source_sample"] is None for arm in ARMS[:2]),
                       f"A whole-image control was routed through a crop at {uid}")
        for arm in CROP_ARMS:
            family, size = arm.split("_")
            dose = expected[arm]["source_sample"]
            box = plan["context_box"] if family == "low" else plan["source_box"]
            word_y = raw_word_y * context_height(item) / item["raw"]["wh"][1] if family == "low" else raw_word_y
            box_h = box[3] - box[1]
            fit_y = word_y / box_h * plan["crop_fit_wh"][1] * int(size) / 112
            intermediate = ([max(1, round(.5 * (end - start))) for start, end in zip(box[:2], box[2:], strict=True)]
                            if family == "half" else None)
            source_y = word_y * intermediate[1] / box_h if intermediate is not None else word_y
            common.require(dose["box_xyxy"] == box and dose["intermediate_wh"] == intermediate
                           and dose["fit_resampler"] == "Bicubic"
                           and dose["input_raster"] == ("context" if family == "low" else "original")
                           and isclose(dose["vertical_word_samples_before_fit"], source_y, rel_tol=0, abs_tol=1e-8)
                           and isclose(dose["receiver_word_height_px"], fit_y, rel_tol=0, abs_tol=1e-8)
                           and (family != "half" or (dose["scale_before_render"] == .5 and dose["prefilter"] == "Lanczos")),
                           f"Source sampling or projected receiver height changed at {uid}/{arm}")
        common.require(all(ex["views"][1]["wh"] == [112, 112]
                           and ex["views"][1]["grid"] == [1, 8, 8]
                           and ex["views"][1]["content_canvas_xyxy"] == ([28, 28, 84, 84] if arm.endswith("_56") else [0, 0, 112, 112])
                           for arm, ex in expected.items() if arm in CROP_ARMS),
                       f"Local receiver or inset geometry changed at {uid}")
        item["arms"] = expected

    path = run / "requests.jsonl"
    records = common.load_rows(path)
    registered = {(kind, uid, arm, None)
                  for kind, ids in (("qa", items), ("gate", gate_ids)) for uid in ids for arm in ARMS}
    registered.update(("timing", uid, arm, repeat) for uid in timing_ids for arm in TIMED_ARMS for repeat in REPEATS)
    common.require(records.keys() == registered, "The ledger does not contain exactly the registered 624 requests")
    qa, timings = {}, {}
    for kind, ids, arms, repeats in (("gate", gate_ids, ARMS, (None,)), ("qa", items, ARMS, (None,)),
                                     ("timing", timing_ids, TIMED_ARMS, REPEATS)):
        for uid in ids:
            for repeat in repeats:
                rows = {arm: records[kind, uid, arm, repeat] for arm in arms}
                measured = kind == "timing"
                for arm, row in rows.items():
                    common.check_ingress(row, items[uid], arm)
                    check_keys = {"one_actual_vision_forward", "actual_vision_inputs_match_frozen",
                                  "actual_grid_matches_frozen", "visual_k_matches_frozen", "zero_cache_before_prefill",
                                  "deadline_respected", "photo_input_timing_observed"}
                    if not measured:
                        check_keys.update(("actual_rgb_matches_frozen", "prefill_positions_observed"))
                    common.require(check_keys <= row["runtime_integrity"].keys() and row["force_length"] is measured,
                                   f"Runtime integrity receipts incomplete at {kind}/{uid}/{arm}")
                    if measured:
                        first, total, photo = row["first_token_seconds"], row["elapsed_ms"], row["photo_input_ms"]
                        common.require(all(isfinite(x) for x in (first, total, photo))
                                       and 0 < 1_000 * first <= total and 0 <= photo <= total
                                       and row["generated_tokens"] == row["max_new_tokens"] == 16
                                       and row.get("resource_competed") is False,
                                       f"Fixed timing or quiet GPU evidence invalid at {uid}/{arm}/{repeat}")
                        timings[uid, arm, repeat] = row
                    elif kind == "qa":
                        qa[uid, arm] = row
                comparisons = worker.verify_crop_matches(rows, resolved[uid], capture=not measured)
                common.require(comparisons and all(val is True for val in comparisons.values())
                               and (kind != "gate" or comparisons == gates["comparisons"][uid]),
                               f"Live common context, mRoPE, input hash or crop intervention differed at {kind}/{uid}/{repeat}")
    proof = {"counts": COUNTS, "same_independent_parent_admissions": True, "height_bands": dict(counts),
             "actual_gate_parents": len(gate_ids), "actual_gate_passed": True,
             "actual_vision_encodes_per_request": 1, "identical_six_arm_context_grid_and_mrope": True,
             "different_six_arm_crop_bf16_inputs": True, "matched_crop_budget_at_most_native": True,
             "actual_roi_visual_k": 16, "context_matched_parent_count": len(items),
             "headroom_groups_verified": dict(Counter(group["group"] for group in headroom.values())),
             "manifest_sha256": manifest_pin, "panel_sha256": panel_pin, "ledger_sha256": sha(path),
             "worker_preflight_sha256": preflight_pin, "freeze_sha256": verify_freeze(run),
             "post_load_seconds": elapsed}
    return items, qa, timings, headroom, proof


def timing_summary(records, items):
    ids = list(dict.fromkeys(uid for uid, *_ in records))
    fields = ("elapsed_ms", "first_token_seconds", "photo_input_ms")
    parent = {}
    for uid in ids:
        row = {}
        for arm in TIMED_ARMS:
            replays = [records[uid, arm, repeat] for repeat in REPEATS]
            row[arm] = {field: median(replay[field] for replay in replays) for field in fields}
            row[arm]["first_token_ms"] = row[arm].pop("first_token_seconds") * 1000
            if all(isfinite(replay["stage_milliseconds"].get("vision_encoder", float("nan"))) for replay in replays):
                row[arm]["vision_encoder_ms"] = median(replay["stage_milliseconds"]["vision_encoder"] for replay in replays)
        parent[uid] = row
    measures = ("elapsed_ms", "first_token_ms", "photo_input_ms")
    by_arm = {arm: {key: median(row[arm][key] for row in parent.values()
                              if key in row[arm]) for key in parent[ids[0]][arm]} for arm in TIMED_ARMS}
    samples = {}
    rng = np.random.default_rng(SEED)
    for small in (False, True):
        idx = [i for i, uid in enumerate(ids) if (items[uid]["glyph_height_native"] < 12) == small]
        samples[small] = rng.choice(idx, size=(RESAMPLES, len(idx)), replace=True)
    paired_indices = np.concatenate(tuple(samples.values()), axis=1)
    pairs = {}
    for left, right in combinations(reversed(TIMED_ARMS), 2):
        stats = {}
        for key in measures:
            a = np.array([parent[uid][left][key] for uid in ids])
            b = np.array([parent[uid][right][key] for uid in ids])
            delta = a - b
            stats[key] = {"median_delta_ms": float(np.median(delta)),
                          "ci95_delta_ms": np.quantile(np.median(delta[paired_indices], axis=1), [.025, .975]).tolist()}
            if np.all(b > 0):
                ratio = a / b
                stats[key].update(median_ratio=float(np.median(ratio)),
                                  ci95_ratio=np.quantile(np.median(ratio[paired_indices], axis=1), [.025, .975]).tolist())
        pairs[label((left, right))] = stats
    return {"parents": len(ids), "repeats": 2, "fixed_output_tokens": 16, "by_arm": by_arm,
            "comparisons": pairs, "parent_medians": parent,
            "resource_observed_requests": len(records), "resource_competed_requests": 0,
            "cost_scope": "local read/decode, RGB rendering, image/tensor preprocessing, and complete generation; known box supplied",
            "bootstrap": "paired parents, retaining the registered below-12 vs at-least-12 timing strata"}


def row_text(name, stat):
    lo, hi = stat["ci95_pp"]
    return f"| {name} | {stat['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |"


def markdown(result):
    q, timing = result["quality"], result["timing"]
    gate = lambda passed: "通过" if passed else "未通过"
    lines = ["# ST-VQA 源采样与接收尺寸确认", "",
             f"{q['parents']} 张独立 ST-VQA 父图，保留原题、人类参考答案和人工词框。一题的六条裁图臂同用 112×112 画布、16 个局部视觉 token 和逐位相同的整图上下文。56 条件将缩小的裁图居中放入灰色边框。所有请求实测一次视觉编码，且未训练。", "",
             "| 条件 | ANLS ×100 | 严格端点 ANLS ×100 | 归一化精确匹配 | 平均视觉 token |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm, stat in q["by_arm"].items():
        lines.append(f"| `{arm}` | {stat['anls_pct']:.2f} | {stat['anls_strict_pct']:.2f} | "
                     f"{stat['normalized_exact_correct']}/{q['parents']} | {stat['visual_k_mean']:.2f} |")
    lines.extend(["", "| 配对 ANLS 对照 | 差值 pp | 95% 父图区间 pp |", "| --- | ---: | ---: |"])
    for pair in PLANNED:
        lines.append(row_text(f"`{pair[0]}` − `{pair[1]}`", q["comparisons"]["anls"][label(pair)]))
    for key, row in q["receiver_interactions"]["anls"].items():
        lines.append(row_text(f"交互 `{key}`", row))
    decisions = q["decision"]
    lines.extend(["",
                  f"`src_112 − half_112` {gate(decisions['causal_sampling_gate_passed'])}源采样主门槛。",
                  f"按五档字高计算的几何高低组预测{gate(decisions['natural_headroom_predictor_gate_passed'])}独立门槛。"
                  "各自要求至少 +5 pp 且 95% 区间下界大于零。", "",
                  "| 字高分层 | 父图 | 原图 − 半采样 pp | 原图 − 自然低清 pp |",
                  "| --- | ---: | ---: | ---: |"])
    for name in BAND_COUNTS:
        group = q["height_groups"][name]
        first, second = (group["anls"][label(pair)] for pair in (PRIMARY, NATURAL))
        lines.append(f"| `{name}` | {group['n']} | {first['delta_pp']:+.2f} | {second['delta_pp']:+.2f} |")
    lines.extend(["", "| 指标 | 高几何比组 − 低几何比组净效应 pp | 95% 父图区间 pp |", "| --- | ---: | ---: |"])
    for metric, stat in q["headroom"]["primary_natural_high_minus_low"].items():
        lines.append(row_text(metric, stat))
    lines.extend(["",
                  "几何比是原图高度除以共享低清上下文的内容高度。各字高层分别分组。"
                  "连续比值分析、严格端点和所有配对对照见结构化报告。", "",
                  "| 条件 | 垂直来源样本中位数 | 最终词框纵向投影中位数 px |", "| --- | ---: | ---: |"])
    for arm, row in q["sampling_geometry"].items():
        lines.append(f"| {arm} | {row['vertical_word_samples_before_fit']['median']:.2f} | "
                     f"{row['receiver_word_height_px']['median']:.2f} |")
    lines.extend(["",
                  f"固定 16 个生成 token，每臂在 {timing['parents']} 张父图运行两次后取题内中位数。",
                  "端到端计时以已知词框为条件。", "",
                  "| 条件 | 端到端中位数 ms | 首 token 中位数 ms | 照片输入中位数 ms |",
                  "| --- | ---: | ---: | ---: |"])
    for arm, row in timing["by_arm"].items():
        lines.append(f"| `{arm}` | {row['elapsed_ms']:.2f} | {row['first_token_ms']:.2f} | {row['photo_input_ms']:.2f} |")
    lines.extend(["", "[逐题、完整配对分析与审计](report.json) · [实际请求](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("run-dir", "manifest", "panel", "metric-source"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    run, manifest, panel, metric = (p.resolve(strict=True) for p in
                                    (args.run_dir, args.manifest, args.panel, args.metric_source))
    official = load_metric_source(metric, read(run / "freeze.json")["files"])
    items, qa, timings, headroom, proof = audit(run, manifest, panel)
    scores = quality(items, qa, headroom)
    result = {"scope": "Independent original ST-VQA and COCO-Text human word boxes",
              "training": False, "oracle_crop_box_given": True, "audit": proof, "quality": scores,
              "timing": timing_summary(timings, items), "decision": scores["decision"],
              "metric": {**official, "receipt": str(metric), "receipt_sha256": sha(metric)}}
    output = run / "analysis/report.json"
    save(output, result)
    output.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(result["decision"], output, flush=True)


if __name__ == "__main__":
    main()
