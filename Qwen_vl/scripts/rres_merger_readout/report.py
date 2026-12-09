"""Recompute the merger readout diagnostic from the frozen manifest and run outputs."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha


FIELDS = ("left", "right")
SCALES = ("native", "same_pixels", "source")
VARIANTS = ("00", "10", "01", "11")
SWAPPED = ("00", "11")
STAGES = ("patch", "prem", "norm", "postm")
CAUSAL_STAGES = ("prem", "postm")
INTERVENTIONS = ("target", "wrong")
DOSE_TOLERANCE = .01


def flipped(variant, field):
    index = FIELDS.index(field)
    return variant[:index] + ("1" if variant[index] == "0" else "0") + variant[index + 1:]


def other(field):
    return FIELDS[1 - FIELDS.index(field)]


def factorial_gold(family):
    values = family["variants"]
    if set(values) != set(VARIANTS):
        raise ValueError(f"Expected all four variants for {family['id']}")
    a, b = (str(values["00"][field]) for field in FIELDS)
    expected = dict(zip(VARIANTS, ((a, b), (b, b), (a, a), (b, a))))
    if (a == b or any(len(value) != 1 or value not in "0123456789" for value in (a, b))
            or any(tuple(str(values[variant][field]) for field in FIELDS) != expected[variant]
                   for variant in VARIANTS)):
        raise ValueError(f"Malformed factorial digit labels for {family['id']}")
    return {(variant, field): expected[variant][index] for variant in VARIANTS
            for index, field in enumerate(FIELDS)}


def answer(row):
    return row["answer"].strip()


def request_key(row):
    return tuple(row[key] for key in ("family", "scale", "variant", "field", "kind", "stage"))


def load_requests(path, gold, roster):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = request_key(row)
            family, scale, variant, field, kind, stage = key
            if (key in records or family not in gold or scale not in SCALES
                    or variant not in VARIANTS or field not in FIELDS or row["status"] != "complete"
                    or row["vision_calls"] != 1
                    or not isinstance(row["answer"], str) or not row["token_ids"]):
                raise ValueError(f"Invalid or duplicate request {key}")
            is_intervention = kind in INTERVENTIONS
            donor = flipped(variant, field) if is_intervention else variant
            expected_donor = donor if is_intervention else None
            if (str(row["target"]) != gold[family][donor, field] or row.get("donor") != expected_donor
                    or str(row["original_label"]) != gold[family][variant, field]):
                raise ValueError(f"Counterfactual request labels differ from the manifest: {key}")
            if kind in ("clean", "stock") and stage is None:
                pass
            elif (kind == "noop" or is_intervention) and scale == "native" and stage in CAUSAL_STAGES:
                pass
            else:
                raise ValueError(f"Unexpected condition {key}")
            item = roster[family]
            view = item["views"][scale]
            hashes = item["variants"][variant]["hashes"][scale]
            indices = item["roi_ownership"][scale][field]["row_major_indices"]
            if (row["target_indices"] != indices or row["grid_thw"] != [view["grid"]]
                    or row["visual_k"] != view["tokens"] or row["pixel_sha256"] != hashes["rgb_sha256"]
                    or row["source_sha256"] != hashes["sha256"]
                    or set(row["digit_logits"]) != set("0123456789")
                    or not all(np.isfinite(value) for value in row["digit_logits"].values())):
                raise ValueError(f"Request input, ROI or logit receipt disagrees with the frozen manifest: {key}")
            records[key] = row
    required_clean = {(family, scale, variant, field, "clean", None) for family in gold
                      for scale in SCALES for variant in VARIANTS for field in FIELDS}
    required_causal = {(family, "native", variant, field, kind, stage) for family in gold
                       for variant in SWAPPED for field in FIELDS for kind in INTERVENTIONS
                       for stage in CAUSAL_STAGES}
    main = {key for key in records if key[4] in (*INTERVENTIONS, "clean")}
    missing, extra = (required_clean | required_causal) - main, main - (required_clean | required_causal)
    if missing or extra:
        raise ValueError(f"Incomplete factorial or intervention groups. Missing {len(missing)} "
                         f"({sorted(missing)[:3]}), extra {len(extra)} ({sorted(extra)[:3]})")
    gate_key = (next(iter(gold)), "native", "00", "left")
    required_gates = {(*gate_key, "stock", None), *((*gate_key, "noop", stage) for stage in CAUSAL_STAGES)}
    if {key for key in records if key[4] in ("noop", "stock")} != required_gates:
        raise ValueError("Missing stock or no-op identity controls")
    stock = records[(*gate_key, "stock", None)]
    for stage in CAUSAL_STAGES:
        noop = records[(*gate_key, "noop", stage)]
        for name in ("packed_pixels_sha256", "input_ids_sha256", "final_merger_sha256",
                     "first_logits_sha256", "token_ids", "answer"):
            if noop[name] != stock[name]:
                raise ValueError(f"Identity control failed for {stage}: {name}")
    return records


def clean_metrics(family, gold, records, scale):
    predictions = {(variant, field): answer(records[family, scale, variant, field, "clean", None])
                   for variant in VARIANTS for field in FIELDS}
    correct = {key: pred == gold[key] for key, pred in predictions.items()}
    failures = []
    for (variant, field), pred in predictions.items():
        expected = gold[variant, field]
        opposite = gold[variant, other(field)]
        if pred == expected:
            continue
        if len(pred) != 1 or pred not in "0123456789":
            category = "format"
        elif expected != opposite and pred == opposite:
            category = "opposite_digit"
        else:
            category = "other_digit"
        failures.append({"variant": variant, "field": field, "answer": pred, "target": expected,
                         "opposite": opposite, "category": category})
    directional = [correct[variant, field] and correct[flipped(variant, field), field]
                   for variant in ("00", "11") for field in FIELDS]
    invariance = [correct[variant, field] and correct[flipped(variant, other(field)), field]
                  for variant in ("00", "11") for field in FIELDS]
    return {"query_accuracy": float(np.mean(list(correct.values()))),
            "empty_answers": sum(not pred for pred in predictions.values()),
            "non_digit_answers": sum(len(pred) != 1 or pred not in "0123456789" for pred in predictions.values()),
            "swapped_binding_4_of_4": all(correct[variant, field] for variant in SWAPPED for field in FIELDS),
            "factorial_binding_8_of_8": all(correct.values()),
            "own_edit_bidirectional": float(np.mean(directional)),
            "other_edit_invariant_correct": float(np.mean(invariance)),
            "failures": failures,
            "distinct_digit_queries": sum(gold[v, field] != gold[v, other(field)]
                                          for v in VARIANTS for field in FIELDS),
            "answers": {variant: {field: predictions[variant, field] for field in FIELDS}
                        for variant in VARIANTS}}


def cosine_distance(a, b):
    anorm, bnorm = np.linalg.norm(a), np.linalg.norm(b)
    if anorm == 0 or bnorm == 0:
        return float(anorm != bnorm)
    return float(1 - np.clip(np.dot(a, b) / (anorm * bnorm), -1, 1))


def rms_delta(a, b):
    return float(np.sqrt(np.mean(np.square(a - b))))


def readout_metrics(path, family):
    result = {}
    with np.load(path, allow_pickle=False) as arrays:
        for scale in SCALES:
            if arrays[f"{scale}__grid_thw"].tolist() != family["views"][scale]["grid"]:
                raise ValueError(f"Feature grid changed: {path}/{scale}")
            result[scale] = {}
            for stage in STAGES:
                scores, margins, same_distances, different_distances, own_delta, other_delta = [], [], [], [], [], []
                trials = {variant: {} for variant in VARIANTS}
                for field in FIELDS:
                    indices = family["roi_ownership"][scale][field]["row_major_indices"]
                    if arrays[f"{scale}__indices__{field}"].tolist() != indices:
                        raise ValueError(f"Feature indices changed: {path}/{scale}/{field}")
                    features = [np.asarray(arrays[f"{scale}__{variant}__{stage}__{field}"], dtype=np.float64)
                                for variant in VARIANTS]
                    if (not features[0].size or features[0].shape[0] != len(indices)
                            or any(feat.shape != features[0].shape
                            or not np.isfinite(feat).all() for feat in features)):
                        raise ValueError(f"Unmatched or invalid feature arrays: {path}/{scale}/{stage}/{field}")
                    vectors = dict(zip(VARIANTS, (feat.flatten() for feat in features)))
                    for variant, query in vectors.items():
                        positive = flipped(variant, other(field))
                        negative = flipped(positive, field)
                        near = cosine_distance(query, vectors[positive])
                        far = cosine_distance(query, vectors[negative])
                        margin = far - near
                        score = .5 if abs(margin) <= 1e-12 else float(margin > 0)
                        scores.append(score)
                        trials[variant][field] = {"score": score, "strict_correct": score == 1,
                                                  "cosine_margin": margin}
                        margins.append(margin)
                        same_distances.append(near)
                        different_distances.append(far)
                        if variant in SWAPPED:
                            own_delta.append(rms_delta(query, vectors[flipped(variant, field)]))
                            other_delta.append(rms_delta(query, vectors[positive]))
                own_rms, other_rms = float(np.mean(own_delta)), float(np.mean(other_delta))
                result[scale][stage] = {"template_2afc": float(np.mean(scores)),
                                        "template_ties": scores.count(.5),
                                        "cosine_margin": float(np.mean(margins)),
                                        "same_digit_distance": float(np.mean(same_distances)),
                                        "different_digit_distance": float(np.mean(different_distances)),
                                        "own_edit_rms": own_rms, "other_edit_rms": other_rms,
                                        "trials": trials,
                                        "own_to_other_rms": own_rms / other_rms if other_rms else None}
    return result


def causal_metrics(family, gold, records):
    result = {}
    for stage in CAUSAL_STAGES:
        rows = []
        for variant in SWAPPED:
            for field in FIELDS:
                key = (family, "native", variant, field)
                clean = records[(*key, "clean", None)]
                target, wrong = [records[(*key, kind, stage)] for kind in INTERVENTIONS]
                for intervention in (target, wrong):
                    if any(intervention[key] != clean[key]
                           for key in ("pixel_sha256", "grid_thw", "visual_k")):
                        raise ValueError(f"Causal request changed native input or budget: {intervention['id']}")
                indices = set(target["target_indices"])
                off = set(wrong["actual_indices"])
                if (not indices or not off or indices & off or indices != set(target["actual_indices"])
                        or indices != set(wrong["target_indices"]) or len(indices) != len(off)):
                    raise ValueError(f"Invalid target or wrong-location indices: {target['id']}")
                target_rms, wrong_rms = (float(row["actual_rms"]) for row in (target, wrong))
                if not (np.isfinite(target_rms) and np.isfinite(wrong_rms) and min(target_rms, wrong_rms) >= 0):
                    raise ValueError(f"Invalid intervention dose: {target['id']}")
                ratio = wrong_rms / target_rms if target_rms else None
                if (target["delta_rms"] != target_rms or wrong["delta_rms"] != target_rms
                        or wrong["dose_ratio"] != ratio
                        or not target["outside_stage_roi_exact"] or not wrong["outside_stage_roi_exact"]):
                    raise ValueError(f"Intervention dose or scope receipt disagrees: {target['id']}")
                donor = gold[flipped(variant, field), field]
                native = gold[variant, field]
                clean_answer, target_answer, wrong_answer = map(answer, (clean, target, wrong))
                clean_margin, target_margin, wrong_margin = (
                    row["digit_logits"][donor] - row["digit_logits"][native] for row in (clean, target, wrong))
                rows.append({"variant": variant, "field": field, "native_digit": native, "donor_digit": donor,
                             "clean_answer": clean_answer, "target_answer": target_answer, "wrong_answer": wrong_answer,
                             "clean_already_donor": clean_answer == donor,
                             "target_donor": target_answer == donor, "wrong_donor": wrong_answer == donor,
                             "target_strict_flip": clean_answer == native and target_answer == donor,
                             "wrong_strict_flip": clean_answer == native and wrong_answer == donor,
                             "wrong_retains_clean": wrong_answer == clean_answer,
                             "wrong_retains_gold": wrong_answer == native,
                             "target_margin_shift": target_margin - clean_margin,
                             "wrong_margin_shift": wrong_margin - clean_margin,
                             "target_actual_rms": target_rms, "wrong_actual_rms": wrong_rms,
                             "wrong_to_target_rms": ratio,
                             "matched_nonzero_dose": ratio is not None and abs(ratio - 1) <= DOSE_TOLERANCE})
        result[stage] = rows
    return result


def family_values(families, path):
    values = []
    for family in families:
        value = family
        for key in path:
            value = value[key]
        values.append(value)
    return values


def paired_difference(left, right):
    result = paired(left, right)
    return {"mean_difference": result["delta_pp"] / 100,
            "ci95": [bound / 100 for bound in result["ci95_pp"]], "n": result["n"]}


def clean_diagnostics(families, scale):
    heights = {}
    errors = Counter()
    probes = {stage: [] for stage in STAGES}
    parents_with_errors = 0
    for family in families:
        clean = family["clean"][scale]
        by_height = heights.setdefault(family["glyph_height_px"], {"n": 0, "correct": 0})
        by_height["n"] += 2 * len(VARIANTS)
        by_height["correct"] += 2 * len(VARIANTS) - len(clean["failures"])
        parents_with_errors += bool(clean["failures"])
        for failure in clean["failures"]:
            errors[failure["category"]] += 1
            for stage, results in family["readout"][scale].items():
                trial = results["trials"][failure["variant"]][failure["field"]]
                probes[stage].append(trial)
                failure.setdefault("probe", {})[stage] = trial
    comparisons = {}
    for stage, trials in probes.items():
        outcomes = Counter(trial["score"] for trial in trials)
        comparisons[stage] = {"queries": len(trials), "correct": outcomes[1], "tied": outcomes[.5],
                              "incorrect": outcomes[0], "mean_cosine_margin": (
                                  float(np.mean([trial["cosine_margin"] for trial in trials])) if trials else None)}
    if not parents_with_errors:
        status = "no_clean_errors"
    elif not any(row["correct"] for row in comparisons.values()):
        status = "no_correct_template_match_on_clean_errors"
    else:
        status = "correct_template_match_for_some_clean_errors"
    return {"status": status, "glyph_height_px": heights, "parents_with_clean_errors": parents_with_errors,
            "clean_error_queries": sum(errors.values()),
            "opposite_digit": errors["opposite_digit"], "format": errors["format"],
            "other_digit": errors["other_digit"], "probe_on_clean_errors": comparisons,
            "distinct_digit_queries": sum(family["clean"][scale]["distinct_digit_queries"] for family in families)}


def aggregate(families, counts):
    clean, readout, causal = {}, {}, {}
    clean_stats = ("query_accuracy", "swapped_binding_4_of_4", "factorial_binding_8_of_8",
                   "own_edit_bidirectional", "other_edit_invariant_correct")
    for scale in SCALES:
        clean[scale] = {metric: float(np.mean(family_values(families, ("clean", scale, metric))))
                        for metric in clean_stats}
        for metric in ("empty_answers", "non_digit_answers"):
            clean[scale][metric] = sum(family_values(families, ("clean", scale, metric)))
        readout[scale] = {}
        for stage in STAGES:
            keys = ("template_2afc", "cosine_margin", "same_digit_distance", "different_digit_distance")
            metrics = dict(family_count=len(families), template_trials=len(families) * 8)
            metrics.update({key: float(np.mean(family_values(families, ("readout", scale, stage, key))))
                            for key in keys})
            metrics["template_ties"] = sum(family_values(families, ("readout", scale, stage, "template_ties")))
            ratios = family_values(families, ("readout", scale, stage, "own_to_other_rms"))
            defined = [ratio for ratio in ratios if ratio is not None]
            metrics["median_own_to_other_rms"] = float(np.median(defined)) if defined else None
            metrics["undefined_own_to_other_rms"] = len(ratios) - len(defined)
            metrics["families_own_rms_gt_other"] = sum(
                family["readout"][scale][stage]["own_edit_rms"] > family["readout"][scale][stage]["other_edit_rms"]
                for family in families)
            readout[scale][stage] = metrics
    clean_deltas = {scale: {key: paired(family_values(families, ("clean", scale, key)),
                                         family_values(families, ("clean", "native", key)))
                            for key in clean_stats} for scale in SCALES[1:]}
    readout_deltas = {scale: paired(family_values(families, ("readout", scale, "postm", "template_2afc")),
                                    family_values(families, ("readout", scale, "prem", "template_2afc")))
                      for scale in SCALES}
    adjacent_readout = {}
    for scale in SCALES:
        adjacent_readout[scale] = {}
        for previous, following in zip(STAGES, STAGES[1:]):
            adjacent_readout[scale][f"{following}_minus_{previous}"] = {
                "template_2afc": paired(family_values(families, ("readout", scale, following, "template_2afc")),
                                        family_values(families, ("readout", scale, previous, "template_2afc"))),
                "cosine_margin": paired_difference(
                    family_values(families, ("readout", scale, following, "cosine_margin")),
                    family_values(families, ("readout", scale, previous, "cosine_margin"))),
            }
    for stage in CAUSAL_STAGES:
        groups = family_values(families, ("causal", stage))
        combined = [row for group in groups for row in group]
        both_directions = {kind: sum(all(row[f"{kind}_strict_flip"] for row in group if row["field"] == field)
                                     for group in groups for field in FIELDS) for kind in INTERVENTIONS}
        pairs = {metric: paired([np.mean([row[f"target_{metric}"] for row in group]) for group in groups],
                                [np.mean([row[f"wrong_{metric}"] for row in group]) for group in groups])
                 for metric in ("donor", "strict_flip")}
        matched = [group for group in groups if all(row["matched_nonzero_dose"] for row in group)]
        matched_delta = paired([np.mean([row["target_strict_flip"] for row in group]) for group in matched],
                               [np.mean([row["wrong_strict_flip"] for row in group]) for group in matched]) if matched else None
        ratios = [row["wrong_to_target_rms"] for row in combined if row["wrong_to_target_rms"] is not None]
        causal[stage] = {"n_directed": len(combined), "n_bidirectional": len(groups) * len(FIELDS),
                         "counts": {key: sum(row[key] for row in combined) for key in (
                             "clean_already_donor", "target_donor", "wrong_donor", "target_strict_flip",
                             "wrong_strict_flip", "wrong_retains_clean", "wrong_retains_gold", "matched_nonzero_dose")},
                         "bidirectional_strict_flip_counts": both_directions,
                         "target_minus_wrong": pairs,
                         "logit_margin_shift_target_minus_wrong": paired_difference(
                             [np.mean([row["target_margin_shift"] for row in group]) for group in groups],
                             [np.mean([row["wrong_margin_shift"] for row in group]) for group in groups]),
                         "fully_matched_families": len(matched), "matched_strict_flip_delta": matched_delta,
                         "dose_ratio_min": min(ratios) if ratios else None,
                         "dose_ratio_max": max(ratios) if ratios else None}
    return {"families": len(families), "ledger_counts": dict(counts), "clean": clean,
            "clean_deltas_vs_native": clean_deltas, "readout": readout, "readout_postm_minus_prem": readout_deltas,
            "clean_diagnostics": {scale: clean_diagnostics(families, scale) for scale in SCALES},
            "adjacent_readout": adjacent_readout,
            "causal": causal, "dose_match_relative_tolerance": DOSE_TOLERANCE}


def describe_delta(stats):
    low, high = stats["ci95_pp"]
    return f"{stats['delta_pp']:+.2f} pp [{low:+.2f}, {high:+.2f}]"


def render(result):
    labels = {"native": "原生低清", "same_pixels": "同低清像素放大", "source": "原图升清",
              "patch": "补丁投影", "prem": "合并前", "norm": "合并器归一化后", "postm": "合并后"}
    n = result["families"]
    out = ["# 视觉合并前后字符读出诊断", "",
           f"本轮覆盖 {n} 个独立父图的两字段数字编辑。表中区间均按父图配对重采样，"
           "比较使用自然生成的严格单数字答案。", "", "## 干净问答", "",
           "| 画面 | 单题正确率 | 交换版 4/4 | 四版 8/8 | 目标字段双向改答 | 另字段编辑时答对且保持 |",
           "|---|---:|---:|---:|---:|---:|"]
    for scale, row in result["clean"].items():
        out.append(f"| {labels[scale]} | {row['query_accuracy']:.2%} | "
                   f"{round(n * row['swapped_binding_4_of_4'])}/{n} | {round(n * row['factorial_binding_8_of_8'])}/{n} | "
                   f"{row['own_edit_bidirectional']:.2%} | {row['other_edit_invariant_correct']:.2%} |")
    for scale, deltas in result["clean_deltas_vs_native"].items():
        out.append(f"\n{labels[scale]}较原生低清的 4/4 差值为 {describe_delta(deltas['swapped_binding_4_of_4'])}。")
    out.extend(["", "| 画面 | 名义原生字高（像素）与单题答对数 | 错题 | 答成另一字段 | 非单数字 | 其他数字 |",
                "|---|---|---:|---:|---:|---:|"])
    for scale, row in result["clean_diagnostics"].items():
        heights = "、".join(f"{height} px {counts['correct']}/{counts['n']}"
                           for height, counts in sorted(row["glyph_height_px"].items()))
        out.append(f"| {labels[scale]} | {heights} | {row['clean_error_queries']} | {row['opposite_digit']} | "
                   f"{row['format']} | {row['other_digit']} |")
    out.append("\n另一字段答复只在两字段数字不同的题目上计数。字高分组为描述性统计。")
    out.extend(["", "## 跨上下文模板读出", "",
                "同一父图内，用另一字段处于相反数字时的两份模板比较同字段余弦距离。"
                "距离并列记半分。余弦边际等于异数字距离减同数字距离。RMS 比在相同层和同一目标框内计算。",
                "", "| 画面 | 层 | 二选一正确率 | 平均余弦边际 | 自身／另一字段编辑 RMS 比中位数 | 未定义父图 |",
                "|---|---|---:|---:|---:|---:|"])
    for scale, stages in result["readout"].items():
        for stage, row in stages.items():
            ratio = row["median_own_to_other_rms"]
            ratio_text = "—" if ratio is None else f"{ratio:.3f}"
            out.append(f"| {labels[scale]} | {labels[stage]} | {row['template_2afc']:.2%} | "
                       f"{row['cosine_margin']:.6f} | {ratio_text} | {row['undefined_own_to_other_rms']} |")
    out.extend(["", "| 画面 | 相邻阶段 | 二选一配对差 | 余弦边际配对差 |", "|---|---|---:|---:|"])
    for scale, comparisons in result["adjacent_readout"].items():
        for name, row in comparisons.items():
            following, previous = name.split("_minus_")
            margin = row["cosine_margin"]
            low, high = margin["ci95"]
            out.append(f"| {labels[scale]} | {labels[following]} − {labels[previous]} | "
                       f"{describe_delta(row['template_2afc'])} | {margin['mean_difference']:+.6f} [{low:+.6f}, {high:+.6f}] |")
    out.extend(["", "清洁错题的局部模板读出仅用于定位已观测的错误。", "",
                "| 画面 | 错题（父图） | 补丁投影 | 合并前 | 归一化后 | 合并后 |",
                "|---|---:|---:|---:|---:|---:|"])
    for scale, row in result["clean_diagnostics"].items():
        error_total = row["clean_error_queries"]
        cells = [f"{counts['correct']}/{error_total}（{counts['tied']} 平）" if error_total else "—"
                 for counts in row["probe_on_clean_errors"].values()]
        out.append(f"| {labels[scale]} | {error_total}（{row['parents_with_clean_errors']}） | "
                   + " | ".join(cells) + " |")
    out.extend(["", "## 原生网格上的特征替换", "",
                "错位将目标字段的供体差值加到另一字段位置。严格改答要求干净请求读对原数字，且替换后答供体数字。"
                "剂量匹配比较两次实际替换的非零 RMS，容差为 1%。", "",
                "| 层 | 目标／错位答供体数字 | 目标／错位严格改答 | 严格改答配对差 | 目标／错位双向严格改答 | 剂量匹配 |",
                "|---|---:|---:|---:|---:|---:|"])
    for stage, row in result["causal"].items():
        totals, bidirectional = row["counts"], row["bidirectional_strict_flip_counts"]
        directed, both = row["n_directed"], row["n_bidirectional"]
        out.append(f"| {labels[stage]} | {totals['target_donor']}/{directed}、{totals['wrong_donor']}/{directed} | "
                   f"{totals['target_strict_flip']}/{directed}、{totals['wrong_strict_flip']}/{directed} | "
                   f"{describe_delta(row['target_minus_wrong']['strict_flip'])} | "
                   f"{bidirectional['target']}/{both}、{bidirectional['wrong']}/{both} | "
                   f"{totals['matched_nonzero_dose']}/{directed} |")
    for stage, row in result["causal"].items():
        if row["fully_matched_families"] < n:
            matched = row["matched_strict_flip_delta"]
            detail = f"，严格改答配对差 {describe_delta(matched)}" if matched else ""
            out.append(f"\n{labels[stage]}全样本包含剂量未匹配的比较，{row['fully_matched_families']} 个父图的四组剂量均匹配{detail}。")
    out.extend(["", "结果衡量已知位置的受控数字读出和干预，不含自动定位、公开基准质量或端到端性能比较。", "",
                "[逐请求账本](../requests.jsonl) · [逐父图统计](families.json) · [结构化汇总](report.json)"])
    return "\n".join(out) + "\n"


def analyze(run, manifest=None):
    manifest = manifest or run / "data/manifest.json"
    plan = read(run / "stage.json")
    expected_families = plan["families"]
    roster_list = read(manifest)["families"]
    roster = {family["id"]: family for family in roster_list}
    gold = {uid: factorial_gold(family) for uid, family in roster.items()}
    if len(gold) != expected_families or len(roster_list) != len(gold):
        raise ValueError(f"Expected {expected_families} distinct frozen parent images")
    terminal = read(run / "status.json")
    gates = read(run / "gpu_gates.json")
    if (terminal["stage"] != "complete" or terminal["completed_families"] != expected_families
            or terminal["manifest_sha256"] != sha(manifest) or not gates["passed"]
            or set(gates["comparisons"]) != set(CAUSAL_STAGES)
            or any(not checks or not all(checks.values()) for checks in gates["comparisons"].values())):
        raise ValueError("The inference run or its identity controls did not complete")
    records = load_requests(run / "requests.jsonl", gold, roster)
    counts = Counter(row["kind"] for row in records.values())
    if counts != terminal["counts"]:
        raise ValueError("Request ledger counts disagree with worker terminal receipt")
    families = []
    for family, labels in gold.items():
        families.append({"family": family,
                         "glyph_height_px": roster[family]["synthetic"]["nominal_native_glyph_height_px"],
                         "clean": {scale: clean_metrics(family, labels, records, scale) for scale in SCALES},
                         "readout": readout_metrics(run / "features" / f"{family}.npz", roster[family]),
                         "causal": causal_metrics(family, labels, records)})
    result = aggregate(families, counts)
    destination = run / "analysis"
    save(destination / "families.json", families)
    save(destination / "report.json", result)
    (destination / "report.md").write_text(render(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    report = analyze(args.run_dir.resolve(), args.manifest)
    print(json.dumps({"families": report["families"], "ledger_counts": report["ledger_counts"]}), flush=True)
