"""Audit the paired HAWK experiment and score outputs from its read-only journal."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import unicodedata

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import read, save

from .protocol import (
    ARMS as MECHANISM_ARMS, CALIBRATION_ARMS, CALIBRATION_SCALES, DIRECT,
    LATENCY_TOLERANCE, NATURAL_CAP, TIMED_ARMS, TIMING_CAP, TIMING_REPEATS,
    expected as expected_counts, inspect_manifest,
)


DATASET = "TextVQA_VAL"
FRESH_ARMS = (*MECHANISM_ARMS, DIRECT)
BUCKETS = ("zero", "partial", "full")
EPS = 1e-9
DRAWS = 5000
SEED = 20261123


def atomic_write(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def score_bucket(value):
    if value is None:
        return "unmeasured"
    if not math.isfinite(value) or not 0 <= value <= 1.0 + EPS:
        raise ValueError(f"Invalid score {value}")
    if value < EPS:
        return "zero"
    return "full" if value >= 1 - EPS else "partial"


def table(before, after, before_buckets=BUCKETS):
    counts = Counter(zip(map(score_bucket, before), map(score_bucket, after)))
    return {a: {b: counts[a, b] for b in BUCKETS} for a in before_buckets}


def paired_draws(values, parents):
    """Question-weighted mean after drawing complete parent clusters."""
    _, inverse = np.unique(parents, return_inverse=True)
    sizes = np.bincount(inverse)
    sums = np.zeros((len(sizes), values.shape[1]))
    np.add.at(sums, inverse, values)
    rng = np.random.default_rng(SEED)
    batches = []
    for start in range(0, DRAWS, 128):
        size = min(128, DRAWS - start)
        drawn = rng.integers(len(sizes), size=(size, len(sizes)))
        batches.append(sums[drawn].sum(axis=1) / sizes[drawn].sum(axis=1)[:, None])
    return np.concatenate(batches)


def contrast_columns(scores):
    hawk_hd = scores["hawk_hd"]
    hawk_up = scores["hawk_up"]
    uniform_hd = scores["uniform_hd"]
    uniform_up = scores["uniform_up"]
    return {
        "hawk_hd_minus_hawk_up": hawk_hd - hawk_up,
        "uniform_hd_minus_uniform_up": uniform_hd - uniform_up,
        "hawk_hd_minus_uniform_hd": hawk_hd - uniform_hd,
        "hawk_up_minus_uniform_up": hawk_up - uniform_up,
        "raster_by_selector_interaction": (hawk_hd - uniform_hd) - (hawk_up - uniform_up),
        "hawk_hd_minus_rres106": hawk_hd - scores["rres106"],
        "hawk_up_minus_rres106": hawk_up - scores["rres106"],
        **({"hawk_hd_minus_scaled": hawk_hd - scores["scaled"]} if "scaled" in scores else {}),
    }


def paired_statistics(columns, parents, *, complete):
    values = np.column_stack(list(columns.values()))
    bounds = (
        np.quantile(paired_draws(values, parents), [.025, .975], axis=0) * 100
        if complete else None
    )
    return {
        name: {
            "delta_pp": float(column.mean() * 100),
            "ci95_pp": bounds[:, index].tolist() if bounds is not None else None,
            "positive_questions": int(np.count_nonzero(column > EPS)),
            "negative_questions": int(np.count_nonzero(column < -EPS)),
        }
        for index, (name, column) in enumerate(columns.items())
    }


def historical_panel(rows):
    completed = [r for r in rows if "hawk_up" in r["scores"]]
    hawk_up = [r["scores"]["hawk_up"] for r in completed]
    prior_up = [r["historical"]["dense_up_score"] for r in completed]
    categories = table(prior_up, hawk_up, (*BUCKETS, "unmeasured"))
    return {
        "questions_expected": len(rows),
        "parents_total": len({r["parent"] for r in rows}),
        "questions_completed": len(completed),
        "parents_completed": len({r["parent"] for r in completed}),
        "hawk_up_mean_pct": float(np.mean(hawk_up) * 100) if completed else None,
        "hawk_up_zero_partial_full": {bucket: sum(r[bucket] for r in categories.values()) for bucket in BUCKETS},
        "prior_dense_up_zero_partial_full": dict(Counter(
            score_bucket(row["historical"]["dense_up_score"]) for row in rows
        )),
        "prior_dense_up_by_hawk_up": categories,
        "hawk_up_full_ids": [r["id"] for r in completed if score_bucket(r["scores"]["hawk_up"]) == "full"],
    }


def fresh_panel(rows, *, scaled, complete):
    arms = (*FRESH_ARMS, "scaled") if scaled else FRESH_ARMS
    matched = [r for r in rows if all(arm in r["scores"] for arm in arms)]
    panel = {
        "questions_expected": len(rows),
        "questions_paired": len(matched),
        "parents_paired": len({r["parent"] for r in matched}),
        "arms": {arm: sum(arm in r["scores"] for r in rows) for arm in arms},
    }
    if not matched:
        return panel
    scores = {arm: np.array([r["scores"][arm] for r in matched]) for arm in arms}
    full = {arm: (column >= 1 - EPS).astype(float) for arm, column in scores.items()}
    parents = [r["parent"] for r in matched]
    contrasts = paired_statistics(contrast_columns(scores), parents, complete=complete)
    full_contrasts = paired_statistics(contrast_columns(full), parents, complete=complete)
    for key in contrasts:
        if key == "raster_by_selector_interaction":
            continue
        after, before = key.split("_minus_")
        contrasts[key]["transition_before_to_after"] = table(scores[before], scores[after])
    strict = (scores["hawk_hd"] >= 1 - EPS) & (scores["rres106"] < EPS)
    response = Counter(map(score_bucket, scores["hawk_up"][strict]))
    panel.update(
        mean_score_pct={arm: float(100 * column.mean()) for arm, column in scores.items()},
        full_score_pct={arm: float(100 * column.mean()) for arm, column in full.items()},
        continuous_contrasts=contrasts,
        full_score_contrasts=full_contrasts,
        strict_hawk_hd_wins_over_rres106={
            "questions": int(strict.sum()),
            "hawk_up_zero_partial_full": {name: response[name] for name in BUCKETS},
        },
    )
    return panel


def load_journal(run):
    database = run / "requests.sqlite"
    if not database.exists():
        return [], {}, {}
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Request journal failed SQLite integrity check")
        counts = dict(db.execute("SELECT kind, COUNT(*) FROM records GROUP BY kind"))
        attempts = dict(db.execute("SELECT status, COUNT(*) FROM attempts GROUP BY status"))
        records = []
        for kind, uid, dataset, parent, arm, repeat, cap, body in db.execute(
            "SELECT kind,id,dataset,parent,arm,repeat,cap,payload_json FROM records "
            "WHERE kind IN ('qa','timing','calibration') ORDER BY record_id"
        ):
            records.append((kind, uid, dataset, parent, arm, repeat, cap, json.loads(body)))
    return records, counts, attempts


def expected_schedule(items, timing_ids, choice):
    confirmed = choice.get("confirmed") is True
    qa_arms = (*FRESH_ARMS, "scaled") if confirmed else FRESH_ARMS
    expected = set()
    for uid, item in items.items():
        group = item["group"]
        if group == "historical":
            expected.add(("qa", uid, "hawk_up", 0))
        elif group in ("fresh", "edit"):
            arms = qa_arms if group == "fresh" else MECHANISM_ARMS
            expected.update(("qa", uid, arm, 0) for arm in arms)
        elif group == "calibration":
            expected.update(("calibration", uid, arm, rep)
                            for arm in CALIBRATION_ARMS for rep in range(TIMING_REPEATS))
        else:
            raise ValueError(f"Unknown roster group {group}")
    if len(set(timing_ids)) != len(timing_ids) or any(items[uid]["group"] != "fresh" for uid in timing_ids):
        raise ValueError("Timing IDs must be unique and on the fresh panel")
    expected.update(("timing", uid, arm, rep) for uid in timing_ids
                    for arm in TIMED_ARMS for rep in range(TIMING_REPEATS))
    return expected


def check_record(record, item):
    kind, uid, dataset, parent, arm, repeat, cap, payload = record
    native = payload.get("native", payload)
    timing = kind in ("timing", "calibration")
    generated = native["output_token_ids"]
    if (
        parent != item["parent"] or dataset != item.get("dataset", DATASET)
        or payload.get("id", uid) != uid or payload.get("parent", parent) != parent
        or payload.get("arm", arm) != arm or payload.get("repeat", repeat) != repeat
        or native["status"] != "complete" or native["force_length"] != timing
        or cap != (TIMING_CAP if timing else NATURAL_CAP) or native["deadline_exceeded_on_return"]
        or not native["runtime_integrity"] or not all(native["runtime_integrity"].values())
        or native["generated_tokens"] != len(generated) or not 0 < len(generated) <= cap
        or not isinstance(native["text"], str) or native["prompt"] != item["prompt"]
        or not 0 < native["actual_keep_tokens"] <= native["initial_visual_tokens"]
        or not math.isfinite(native["elapsed_ms"]) or native["elapsed_ms"] <= 0
    ):
        raise ValueError(f"Malformed {kind} result: {uid}/{arm}/{repeat}")
    if arm in MECHANISM_ARMS:
        grid = item["C_grid"]
        n = math.prod(grid) // 4
        if (native["image_grid_thw"] != [grid] or native["initial_visual_tokens"] != n
                or native["actual_keep_tokens"] != max(1, math.ceil(n * .2))):
            raise ValueError(f"High-grid/K mismatch: {kind}/{uid}/{arm}/{repeat}")
    elif arm == "rres106" and native["image_grid_thw"] != [item["A_grid"]]:
        raise ValueError(f"+6% grid mismatch: {kind}/{uid}/{repeat}")
    resource = payload.get("resource", native.get("resource", {}))
    view = native["same_pixel_view"]
    if view["vision_calls"] != 1 or not view["delivered_rgb_sha256"]:
        raise ValueError(f"Raster or encoder identity missing: {kind}/{uid}/{arm}/{repeat}")
    if timing and (len(generated) != cap or resource.get("resource_competed")):
        raise ValueError(f"Contested or wrong-length fixed timing: {kind}/{uid}/{arm}/{repeat}")
    return native, resource


def check_matched_interface(native_rows):
    for key, arms in native_rows.items():
        compressed = [arms[a] for a in MECHANISM_ARMS if a in arms]
        interface_fields = ("input_ids_sha256", "initial_visual_tokens", "actual_keep_tokens",
                            "kept_prompt_tokens", "rendered_prompt")
        if any(row[field] != compressed[0][field] for row in compressed[1:] for field in interface_fields):
            raise ValueError(f"Compressed arms have an unmatched input interface: {key}")
        if {"uniform_hd", "uniform_up"} <= arms.keys():
            hd, up = arms["uniform_hd"], arms["uniform_up"]
            if not hd["keep_indices_sha256"] or hd["keep_indices_sha256"] != up["keep_indices_sha256"]:
                raise ValueError(f"Uniform selection moved across pixel sources: {key}")
            if hd["runtime"]["prefill"]["position_ids"] != up["runtime"]["prefill"]["position_ids"]:
                raise ValueError(f"Uniform retained positions moved across pixel sources: {key}")
        views = {arm: row["same_pixel_view"] for arm, row in arms.items()}
        for source in ("hd", "up"):
            hawk, uniform = f"hawk_{source}", f"uniform_{source}"
            if {hawk, uniform} <= views.keys() and (
                    views[hawk]["delivered_rgb_sha256"] != views[uniform]["delivered_rgb_sha256"]):
                raise ValueError(f"Raster differs by selector: {key}/{source}")
        low = {views[arm]["low_rgb_sha256"] for arm in ("hawk_up", "uniform_up", DIRECT) if arm in views}
        if len(low) > 1 or None in low:
            raise ValueError(f"Low-raster ancestry differs across paired arms: {key}")


def timing_panel(timings):
    arm_reports = {}
    for arm in sorted({arm for _, arm, _ in timings}):
        records = [r for (_, a, _), r in timings.items() if a == arm]
        totals = [r["elapsed_ms"] for r in records]
        first = [r["first_token_seconds"] * 1000 for r in records]
        if not np.isfinite(first).all() or min(first) <= 0:
            raise ValueError(f"Invalid first-token timing for {arm}")
        arm_reports[arm] = {
            "requests": len(records), "mean_ms": float(np.mean(totals)), "p95_ms": float(np.quantile(totals, .95)),
            "mean_first_token_ms": float(np.mean(first)),
        }
    paired_keys = sorted((uid, repeat) for uid, arm, repeat in timings if arm == "scaled"
                         and (uid, "hawk_hd", repeat) in timings)
    if not paired_keys:
        return {"arms": arm_reports, "scaled_over_hawk_hd_ratio": None, "scaled_pairs": 0}
    times = {arm: np.mean([timings[uid, arm, repeat]["elapsed_ms"] for uid, repeat in paired_keys])
             for arm in ("scaled", "hawk_hd")}
    return {"arms": arm_reports, "scaled_over_hawk_hd_ratio": float(times["scaled"] / times["hawk_hd"]),
            "scaled_pairs": len(paired_keys)}


def edit_panel(rows):
    families = defaultdict(dict)
    for row in rows:
        family, variant = row["family"], row["variant"]
        within = families[family]
        if variant in within or variant not in ("base", "target", "distractor"):
            raise ValueError(f"Unexpected edit variant: {family}/{variant}")
        within[variant] = row
    per_family = []
    for family, within in sorted(families.items()):
        if set(within) != {"base", "target", "distractor"}:
            raise ValueError(f"Edit family is missing a roster variant: {family}")
        base, target, distractor = (within[key] for key in ("base", "target", "distractor"))
        if (base["target"] != distractor["target"] or base["target"] == target["target"]):
            raise ValueError(f"Edit family does not implement the target invariant: {family}")
        by_arm = {}
        for arm in MECHANISM_ARMS:
            if not all(arm in row["full_target_match"] for row in within.values()):
                continue
            match = {key: row["full_target_match"][arm] for key, row in within.items()}
            by_arm[arm] = {"target_follows": match["base"] and match["target"],
                           "distractor_invariant": match["base"] and match["distractor"],
                           "all_correct": all(match.values())}
        per_family.append({"family": family, "by_arm": by_arm})
    counts = {}
    for arm in MECHANISM_ARMS:
        observed = [r["by_arm"][arm] for r in per_family if arm in r["by_arm"]]
        counts[arm] = {key: sum(r[key] for r in observed)
                       for key in ("target_follows", "distractor_invariant", "all_correct")}
        counts[arm]["families_complete"] = len(observed)
    return {"families": len(families), "by_arm": counts, "per_family": per_family}


def field_normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().strip().rstrip(".!?").split())


def build_report(run, *, allow_partial=False):
    items, timing_ids, gates = inspect_manifest(run)
    targets = read(run / "data/targets_private.json")["targets"]
    references = read(run / "data/references.json")
    choice_path = run / "data/latency_choice.json"
    choice = read(choice_path) if choice_path.exists() else {}
    records, counts, attempts = load_journal(run)
    if items.keys() != targets.keys() or references.keys() != {uid for uid in items if items[uid]["group"] == "historical"}:
        raise ValueError("Missing labels or historical references")
    expected = expected_schedule(items, timing_ids, choice)
    seen = set()
    scored = {}
    for uid, item in items.items():
        group = item["group"]
        if group == "calibration":
            continue
        row = {"id": uid, "parent": item["parent"], "group": group, "scores": {}, "arms": {}}
        if group == "historical":
            reference = targets[uid]["historical"]
            if reference["hawk_hd_score"] != 1 or reference["rres106_score"] != 0:
                raise ValueError(f"Invalid historical strict-win reference for {uid}")
            row["historical"] = reference
        if group == "edit":
            target = targets[uid]
            row.update(family=item["family_id"], variant=item["variant"], target=target["exact_answer"],
                       full_target_match={})
            expected_field = target["target_edited" if item["variant"] == "target" else "target_original"]
            if (target["family_id"] != item["family_id"] or target["variant"] != item["variant"]
                    or field_normalize(expected_field) != field_normalize(target["exact_answer"])):
                raise ValueError(f"Edit target disagrees with the frozen family: {uid}")
        scored[uid] = row
    scorer = official_metrics()
    audit_rows = defaultdict(dict)
    timings = defaultdict(dict)
    for record in records:
        kind, uid, _, _, arm, repeat, _, _ = record
        key = kind, uid, arm, repeat
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicated result: {key}")
        seen.add(key)
        native, resource = check_record(record, items[uid])
        audit_rows[kind, uid, repeat][arm] = native
        if kind != "qa":
            timings[kind][uid, arm, repeat] = native
            continue
        row = scored[uid]
        if row["group"] == "edit":
            correct = field_normalize(native["text"]) == field_normalize(row["target"])
            row["full_target_match"][arm] = correct
            score = float(correct)
        else:
            # The same TextVQA metric applies to TRAIN and VAL annotations.
            score = scorer.score(DATASET, native["text"], targets[uid])["raw_score"]
            if row["group"] == "historical":
                old = references[uid]["dense_up"]
                if old is not None and (old["score"] != row["historical"]["dense_up_score"] or
                        old["resized_input_rgb_sha256"] != native["same_pixel_view"]["delivered_rgb_sha256"]):
                    raise ValueError(f"Historical replay differs from the same low-pixel input: {uid}")
        row["scores"][arm] = score
        row["arms"][arm] = {
            "prediction": native["text"], "output_token_ids": native["output_token_ids"],
            "input_grid": native["image_grid_thw"], "visual_tokens_initial": native["initial_visual_tokens"],
            "visual_tokens_kept": native["actual_keep_tokens"], "keep_indices_sha256": native["keep_indices_sha256"],
            "low_rgb_sha256": native["same_pixel_view"]["low_rgb_sha256"],
            "delivered_rgb_sha256": native["same_pixel_view"]["delivered_rgb_sha256"],
            "empty": not bool(native["text"].strip()), "truncated": native["truncated"],
            "resource_competed": bool(resource.get("resource_competed", False)),
        }
    check_matched_interface(audit_rows)
    missing = expected - seen
    complete = not missing and choice.get("heldout_ratio") is not None
    if not complete and not allow_partial:
        raise ValueError(f"Run is incomplete: {len(missing)} missing requests or pending timing decision")
    fresh = [r for r in scored.values() if r["group"] == "fresh"]
    history = [r for r in scored.values() if r["group"] == "historical"]
    edits = [r for r in scored.values() if r["group"] == "edit"]
    time = timing_panel(timings["timing"])
    calibration = timing_panel(timings["calibration"])
    if complete:
        gate_result = read(run / "gpu_gates.json")
        if (counts != expected_counts(latency_confirmed=choice["confirmed"]) or not gate_result["passed"]
                or set(case["id"] for case in gate_result["cases"]) != set(gates)
                or not all(all(case["checks"].values()) for case in gate_result["cases"])):
            raise ValueError("Complete run failed gate or journal count audit")
        measured = time["scaled_over_hawk_hd_ratio"]
        means = {arm: record["mean_ms"] for arm, record in calibration["arms"].items()}
        candidate = min(CALIBRATION_SCALES, key=lambda arm: (abs(means[arm] / means["hawk_hd"] - 1), arm))
        if (candidate != choice["candidate_calibration"] or CALIBRATION_SCALES[candidate] != choice["scale_percent"]
                or measured is None or not math.isclose(measured, choice["heldout_ratio"], abs_tol=EPS)
                or choice["confirmed"] != (abs(measured - 1) <= LATENCY_TOLERANCE)):
            raise ValueError("Same-latency calibration or held-out gate did not reproduce")
    return {
        "status": "complete" if complete else "partial",
        "journal_counts": counts,
        "attempts": attempts,
        "missing_counts": dict(Counter(key[0] for key in missing)),
        "missing_records": sorted(missing),
        "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "source parents", "weighting": "questions",
                      "confidence": "unadjusted percentile 95% intervals"},
        "historical": historical_panel(history),
        "fresh": fresh_panel(fresh, scaled=choice.get("confirmed") is True,
                             complete=not any(key[0] == "qa" and items[key[1]]["group"] == "fresh" for key in missing)),
        "timing": time,
        "calibration": calibration,
        "latency_choice": choice,
        "edits": edit_panel(edits) if edits else None,
        "quality_flags": {name: sum(r[name] for row in scored.values() for r in row["arms"].values())
                          for name in ("empty", "truncated", "resource_competed")},
    }, list(scored.values())


ARM_LABELS = {
    "hawk_hd": "HAWK 原图", "hawk_up": "HAWK 低清放大",
    "uniform_hd": "均匀保留 原图", "uniform_up": "均匀保留 低清放大",
    "rres106": "原生 +6% 整图缩放", "scaled": "同延迟整图缩放",
}
CONTRAST_LABELS = {
    "hawk_hd_minus_hawk_up": "HAWK 的原图收益",
    "uniform_hd_minus_uniform_up": "均匀保留的原图收益",
    "hawk_hd_minus_uniform_hd": "原图上的 HAWK 相对均匀保留",
    "hawk_up_minus_uniform_up": "低清放大上的 HAWK 相对均匀保留",
    "raster_by_selector_interaction": "原图收益 × 选择器交互",
    "hawk_hd_minus_rres106": "HAWK 原图相对原生 +6%",
    "hawk_up_minus_rres106": "HAWK 低清放大相对原生 +6%",
    "hawk_hd_minus_scaled": "HAWK 原图相对同延迟整图缩放",
}


def format_interval(value):
    interval = value["ci95_pp"]
    uncertainty = f"［{interval[0]:+.2f}, {interval[1]:+.2f}］" if interval is not None else ""
    return f"{value['delta_pp']:+.2f} {uncertainty}".rstrip()


def write_markdown(report):
    history = report["historical"]
    fresh = report["fresh"]
    transition = history["prior_dense_up_by_hawk_up"]
    labels = {"zero": "零分", "partial": "部分分", "full": "满分", "unmeasured": "未测"}
    h_counts = history["hawk_up_zero_partial_full"]
    prior_full = history["prior_dense_up_zero_partial_full"].get("full", 0)
    h_n = history["questions_completed"]
    h_total = history["questions_expected"]
    h_proportion = f"（{100 * h_counts['full'] / h_n:.2f}%）" if h_n else ""
    lines = [
        "# HAWK 的原图与同像素放大对照", "",
        f"结果状态 **{'完整' if report['status'] == 'complete' else '部分，只供核对运行进度'}**。"
        f"旧题已生成 {h_n}/{h_total}，新图完整配对 {fresh['questions_paired']}/{fresh['questions_expected']}。", "",
        "## 旧样本逐题回放", "",
        f"HAWK 原图满分且原生 +6% 零分的 {h_total} 题中，现有 HAWK 放大输入结果"
        f"零分 {h_counts['zero']}、部分分 {h_counts['partial']}、满分 {h_counts['full']}{h_proportion}。"
        f"此前不剪枝放大对照中有 {prior_full} 题满分。下表按此前对照成败汇总已生成的 HAWK 回放。", "",
        "| 此前不剪枝放大 | HAWK 放大零分 | HAWK 放大部分分 | HAWK 放大满分 |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(f"| {labels[key]} | " + " | ".join(str(row[bucket]) for bucket in BUCKETS) + " |"
                 for key, row in transition.items())
    lines.extend([
        "", "这组题按历史成绩筛选。放大后满分说明该输入和流程能得到满分答案。"
        "同网格放大后失分只度量对该放大流程的敏感性。", "", "## 新图配对结果", "",
    ])
    if fresh["questions_paired"]:
        lines.extend(["| 条件 | TextVQA 平均分（%） | 满分题占比（%） |", "|---|---:|---:|"])
        for arm, score in fresh["mean_score_pct"].items():
            lines.append(f"| {ARM_LABELS[arm]} | {score:.2f} | {fresh['full_score_pct'][arm]:.2f} |")
        lines.extend([
            "", "差值用百分点表示，方括号为按父图配对抽样的 95% 区间。", "",
            "| 对照 | 平均分差值 | 满分率差值 | 提分 / 掉分 | 零分→满分 / 满分→零分 |",
            "|---|---:|---:|---:|---:|",
        ])
        for key, value in fresh["continuous_contrasts"].items():
            changes = value.get("transition_before_to_after")
            forward_reverse = f"{changes['zero']['full']} / {changes['full']['zero']}" if changes else "—"
            gain_loss = f"{value['positive_questions']} / {value['negative_questions']}" if changes else "—"
            lines.append(f"| {CONTRAST_LABELS[key]} | {format_interval(value)} | "
                         f"{format_interval(fresh['full_score_contrasts'][key])} | {gain_loss} | {forward_reverse} |")
        strict = fresh["strict_hawk_hd_wins_over_rres106"]
        strict_counts = strict["hawk_up_zero_partial_full"]
        lines.extend([
            "", "交互量等于 HAWK 换回原图的收益减去均匀保留换回原图的收益。"
            "两个选择器都可能从原图获得共同收益。HAWK 的保留位置允许随输入变化。", "",
            f"新图中 HAWK 原图满分且原生 +6% 零分 {strict['questions']} 题。"
            f"其中 HAWK 放大后零分 {strict_counts['zero']}、部分分 {strict_counts['partial']}、满分 {strict_counts['full']}。",
        ])
    else:
        lines.append("新图的配对输出尚未齐备。")
    if report["edits"] is not None:
        lines.extend(["", "## 目标与干扰字段编辑", "",
                      "已暴露的实拍编辑家族。目标改写要跟随新值，干扰改写要保留原值，两项均要求原题正确。", "",
                      "| 条件 | 完整三联 | 目标跟随 | 干扰不变 | 三联全对 |", "|---|---:|---:|---:|---:|"])
        for arm, row in report["edits"]["by_arm"].items():
            lines.append(f"| {ARM_LABELS[arm]} | {row['families_complete']} | {row['target_follows']} | "
                         f"{row['distractor_invariant']} | {row['all_correct']} |")
    lines.extend(["", "## 固定生成 16 token 的端到端时延", ""])
    if report["timing"]["arms"]:
        lines.extend(["| 条件 | 测量次数 | 均值（ms） | P95（ms） | 首 token 均值（ms） |",
                      "|---|---:|---:|---:|---:|"])
        for arm, row in report["timing"]["arms"].items():
            lines.append(f"| {ARM_LABELS[arm]} | {row['requests']} | {row['mean_ms']:.2f} | "
                         f"{row['p95_ms']:.2f} | {row['mean_first_token_ms']:.2f} |")
    choice = report["latency_choice"]
    if choice.get("confirmed"):
        ratio = report["timing"]["scaled_over_hawk_hd_ratio"]
        if ratio is not None:
            lines.extend(["", f"整图缩放同延迟门禁通过，固定 16 token 的均值时延为 HAWK 原图的 {ratio:.3f} 倍。"])
    elif choice:
        lines.extend(["", "整图缩放同延迟门禁没有通过，质量表只提供预注册的机制对照和固定 +6% 参考。"])
    flags = report["quality_flags"]
    lines.extend(["", f"主 QA 空答 {flags['empty']}，自然生成截断 {flags['truncated']}，"
                  f"观测到 GPU 竞争 {flags['resource_competed']}。逐题原回答与评分快照见 `scores.jsonl`。", ""])
    return "\n".join(lines)


def save_report(output, report, scores):
    output.mkdir(parents=True, exist_ok=True)
    atomic_write(output / "scores.jsonl", "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                                                  for row in scores))
    atomic_write(output / "report.md", write_markdown(report))
    save(output / "report.json", report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true", help="Write an interim snapshot to analysis_partial")
    parser.add_argument("--output-dir", type=Path, help="Write to a separate analysis version")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    report, scores = build_report(run, allow_partial=args.allow_partial)
    output = args.output_dir or run / ("analysis_partial" if args.allow_partial else "analysis")
    save_report(output, report, scores)
    print(f"{report['status']}: {output / 'report.md'}")


if __name__ == "__main__":
    main()
