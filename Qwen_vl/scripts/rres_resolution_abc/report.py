"""Score and verify the paired TextVQA resolution discrimination run."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import read, save, sha


ARMS = ("A", "B", "C")
GROUPS = {"high_only": (129, 125), "low_only": (26, 26), "ordinary": (128, 128)}
LABELS = {"high_only": "正向", "low_only": "反向", "ordinary": "普通"}
COMPARISONS = (("B", "A"), ("C", "B"), ("C", "A"))
COUNTS = {"qa": 849, "timing": 72, "gate": 12, "warmup": 3}
NATURAL_CAP = 2048
TIMING_CAP = 16
TIMING_REPEATS = 2
BOOTSTRAP_SEED = 20261122
DRAWS = 5000


def cluster_draws(values, parents, rng):
    """Question-weighted draws using paired observations from whole source parents."""
    rows = np.asarray(values, dtype=float)
    _, inverse = np.unique(parents, return_inverse=True)
    sizes = np.bincount(inverse)
    totals = np.zeros((len(sizes), rows.shape[1]))
    np.add.at(totals, inverse, rows)
    picks = rng.integers(len(sizes), size=(DRAWS, len(sizes)))
    return totals[picks].sum(axis=1) / sizes[picks].sum(axis=1)[:, None]


def numeric_summary(values):
    return {
        "min": float(np.min(values)), "mean": float(np.mean(values)),
        "median": float(np.median(values)), "p95": float(np.quantile(values, .95)),
        "max": float(np.max(values)),
    }


def load_panel(run):
    manifest_path = run / "data/manifest.json"
    data = read(manifest_path)
    items = {item["id"]: item for item in data["items"]}
    targets = read(run / "data/targets_private.json")["targets"]
    references = read(run / "data/references.json")
    timing_ids = data["timing_ids"]
    if len(items) != sum(num for num, _ in GROUPS.values()) or len(items) != len(data["items"]):
        raise ValueError("Panel size or IDs differ from the protocol")
    if items.keys() != targets.keys() or items.keys() != references.keys():
        raise ValueError("Missing official targets or historical references for the panel")
    if Counter(item["group"] for item in items.values()) != {g: n for g, (n, _) in GROUPS.items()}:
        raise ValueError("Panel group counts differ from the protocol")
    parents = {g: {r["parent"] for r in items.values() if r["group"] == g} for g in GROUPS}
    if {g: len(value) for g, value in parents.items()} != {g: n for g, (_, n) in GROUPS.items()}:
        raise ValueError("Parent group counts differ from the protocol")
    if parents["ordinary"] & (parents["high_only"] | parents["low_only"]):
        raise ValueError("Ordinary parents overlap the outcome-selected panel")
    ordinary_hashes = [r["pixel_sha256"] for r in items.values() if r["group"] == "ordinary"]
    selected_hashes = {r["pixel_sha256"] for r in items.values() if r["group"] != "ordinary"}
    if len(set(ordinary_hashes)) != len(ordinary_hashes) or selected_hashes.intersection(ordinary_hashes):
        raise ValueError("Ordinary source image hashes overlap")
    if len(set(timing_ids)) != 12 or len(timing_ids) != 12 or any(
            items[identity]["group"] != "ordinary" for identity in timing_ids):
        raise ValueError("Timing panel requires 12 unique ordinary parents")
    return items, targets, references, timing_ids


def check_record(item, arm, timing, cap, payload):
    native = payload["native"]
    wanted_grid = item["A_grid"] if arm == "A" else item["C_grid"]
    wanted_tokens = math.prod(wanted_grid) // 4
    if (
        any(payload[field] != item[field] for field in ("id", "dataset", "parent"))
        or native["status"] != "complete"
        or native["prompt"] != item["prompt"]
        or native["image_grid_thw"] != [wanted_grid]
        or native["actual_keep_tokens"] != wanted_tokens
        or native["initial_visual_tokens"] != wanted_tokens
        or native["keep_ratio"] != 1.0
        or not native["runtime_integrity"]
        or not all(native["runtime_integrity"].values())
        or native["force_length"] != timing
        or native["generated_tokens"] != len(native["output_token_ids"])
        or not 1 <= native["generated_tokens"] <= cap
        or not payload["input_delivered_rgb_sha256"]
    ):
        raise ValueError(f"Runtime did not satisfy the frozen interface for {item['id']}/{arm}")
    elapsed = payload["elapsed_ms"]
    if (not math.isfinite(elapsed) or elapsed <= 0 or elapsed != native["elapsed_ms"]
            or not all(math.isfinite(native[k]) and native[k] > 0 for k in
                       ("first_logits_seconds", "first_token_seconds"))):
        raise ValueError(f"Invalid request timing for {item['id']}/{arm}")
    if timing and (native["generated_tokens"] != cap or payload["resource"]["resource_competed"]):
        raise ValueError(f"Formal timing did not qualify for {item['id']}/{arm}")


def check_triplet(identity, contents):
    a, b, c = (contents[arm] for arm in ARMS)
    if not a["input_a_rgb_sha256"] or a["input_a_rgb_sha256"] != a["input_delivered_rgb_sha256"]:
        raise ValueError(f"A was not delivered as its exact resized RGB for {identity}")
    if a["input_a_rgb_sha256"] != b["input_a_rgb_sha256"]:
        raise ValueError(f"B used a different input raster than A for {identity}")
    na, nb, nc = (record["native"] for record in (a, b, c))
    if not na["rendered_prompt"] == nb["rendered_prompt"] == nc["rendered_prompt"]:
        raise ValueError(f"Prompt differs across arms for {identity}")
    for name in ("image_grid_thw", "input_ids_sha256", "pixel_values_shape", "actual_keep_tokens"):
        if nb[name] != nc[name]:
            raise ValueError(f"B and C differ on {name} for {identity}")
    pb, pc = (x["runtime"]["prefill"]["position_ids"] for x in (nb, nc))
    if not pb or pb != pc:
        raise ValueError(f"B and C have different prefill position IDs for {identity}")
    if not nb["runtime"]["rope_deltas"] or nb["runtime"]["rope_deltas"] != nc["runtime"]["rope_deltas"]:
        raise ValueError(f"B and C have different RoPE deltas for {identity}")


def load_ledger(run, items, timing_ids):
    gates = read(run / "gpu_gates.json")
    if not gates["passed"] or len(gates["cases"]) != 4:
        raise ValueError("Missing successful native GPU gates")
    uri = (run / "requests.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        counts = dict(db.execute("SELECT kind, COUNT(*) FROM records GROUP BY kind"))
        if counts != COUNTS or db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"Incomplete or invalid request journal: {counts}")
        attempts = dict(db.execute("SELECT status, COUNT(*) FROM attempts GROUP BY status"))
        events = dict(db.execute("SELECT kind, COUNT(*) FROM events GROUP BY kind"))
        qa = {}
        timings = {}
        for kind, identity, dataset, parent, arm, repeat, cap, value in db.execute(
            "SELECT kind,id,dataset,parent,arm,repeat,cap,payload_json FROM records "
            "WHERE kind IN ('qa','timing')"
        ):
            key = kind, identity, arm, repeat
            timing = kind == "timing"
            item = items[identity]
            ledger = timings if timing else qa
            if (
                arm not in ARMS
                or (dataset, parent) != (item["dataset"], item["parent"])
                or cap != (TIMING_CAP if timing else NATURAL_CAP)
                or repeat not in range(TIMING_REPEATS if timing else 1)
                or (timing and identity not in timing_ids)
                or key in ledger
            ):
                raise ValueError(f"Unexpected physical request key {key}")
            payload = json.loads(value)
            check_record(item, arm, timing, cap, payload)
            ledger[key] = payload
    for identity in items:
        check_triplet(identity, {arm: qa["qa", identity, arm, 0] for arm in ARMS})
    for identity in timing_ids:
        for repeat in range(TIMING_REPEATS):
            check_triplet(identity, {arm: timings["timing", identity, arm, repeat] for arm in ARMS})
    return counts, attempts, events, qa, timings


def score_rows(items, targets, references, qa, metrics):
    rows = []
    for identity, item in items.items():
        refs = references[identity]
        row = {key: item[key] for key in ("id", "parent", "group", "image_path", "question")}
        row.update(answers=targets[identity]["answers"], arms={}, historical={})
        for arm in ARMS:
            payload = qa["qa", identity, arm, 0]
            native = payload["native"]
            result = metrics.score(item["dataset"], native["text"], targets[identity])
            row["arms"][arm] = {
                "score": result["raw_score"], "prediction": native["text"],
                "official_normalized_prediction": result["extracted"],
                "output_token_ids": native["output_token_ids"], "grid": native["image_grid_thw"],
                "visual_tokens": native["actual_keep_tokens"],
                "resized_input_rgb_sha256": payload["input_delivered_rgb_sha256"],
                "truncated": native["truncated"], "empty": not bool(native["text"].strip()),
                "resource_competed": payload["resource"]["resource_competed"],
            }
            if arm == "B":
                continue
            ref = refs[arm]
            ref_score = metrics.score(item["dataset"], ref["text"], targets[identity])["raw_score"]
            if (ref_score != ref["score"]
                    or ref["image_grid_thw"] != native["image_grid_thw"]):
                raise ValueError(f"Historical data failed provenance checks for {identity}/{arm}")
            row["historical"][arm] = {
                "score": ref_score, "prediction": ref["text"],
                "same_score": ref_score == result["raw_score"],
                "same_raw_answer": ref["text"] == native["text"],
                "same_output_token_ids": ref["output_token_ids"] == native["output_token_ids"],
                "same_input_ids": ref["input_ids_sha256"] == native["input_ids_sha256"],
            }
        rows.append(row)
    return rows


def count_mask(mask):
    return int(np.count_nonzero(mask))


def score_bucket(score):
    return "0" if score == 0 else ("1" if score == 1 else "partial")


def quality(rows, rng):
    # Identical vote counts can differ in the last floating-point bit when
    # VLMEvalKit averages the annotators' terms in a different order.
    scores = {arm: np.array([r["arms"][arm]["score"] for r in rows]).round(12) for arm in ARMS}
    a, b, c = (scores[arm] for arm in ARMS)
    parents = [row["parent"] for row in rows]
    deltas = np.column_stack([scores[new] - scores[ref] for new, ref in COMPARISONS])
    intervals = 100 * np.quantile(cluster_draws(deltas, parents, rng), [.025, .975], axis=0)
    contrasts = {}
    for i, (new, ref) in enumerate(COMPARISONS):
        delta, x, y = deltas[:, i], scores[ref], scores[new]
        contrasts[f"{new}-{ref}"] = {
            "delta_pp": float(100 * delta.mean()), "95pct_ci_pp": intervals[:, i].tolist(),
            "gained": count_mask(delta > 0), "lost": count_mask(delta < 0),
            "zero_to_positive": count_mask((x == 0) & (y > 0)),
            "zero_to_full": count_mask((x == 0) & (y == 1)),
            "full_to_lower": count_mask((x == 1) & (y < 1)),
            "full_to_zero": count_mask((x == 1) & (y == 0)),
            "bucketted_transitions": dict(sorted(Counter(
                f"{score_bucket(old)}->{score_bucket(after)}" for old, after in zip(x, y)
            ).items())),
        }
    not_full = a < 1
    refs = {
        arm: {name: sum(r["historical"][arm][name] for r in rows) for name in
              ("same_score", "same_raw_answer", "same_output_token_ids", "same_input_ids")}
        for arm in ("A", "C")
    }
    return {
        "questions": len(rows), "parents": len(set(parents)),
        "mean_scores_pct": {arm: float(100 * vals.mean()) for arm, vals in scores.items()},
        "joint_score_buckets_ABC": dict(sorted(Counter(
            "/".join(map(score_bucket, vals)) for vals in zip(a, b, c)
        ).items())),
        "contrasts": contrasts,
        "recoveries": {
            "A_below_full": count_mask(not_full),
            "B_full_given_A_below_full": count_mask(not_full & (b == 1)),
            "C_full_given_A_below_full": count_mask(not_full & (c == 1)),
            "C_only_full_given_A_below_full": count_mask(not_full & (b < 1) & (c == 1)),
            "B_and_C_full_given_A_below_full": count_mask(not_full & (b == 1) & (c == 1)),
            "B_only_full_given_A_below_full": count_mask(not_full & (b == 1) & (c < 1)),
            "A_and_B_zero_C_full": count_mask((a == 0) & (b == 0) & (c == 1)),
            "A_zero_B_partial_C_full": count_mask((a == 0) & (b > 0) & (b < 1) & (c == 1)),
            "A_full_B_and_C_zero": count_mask((a == 1) & (b == 0) & (c == 0)),
        },
        "historical_fidelity": refs,
        "visual_tokens": {arm: numeric_summary([r["arms"][arm]["visual_tokens"] for r in rows]) for arm in ARMS},
        "B_C_delivered_rgb_equal": sum(
            r["arms"]["B"]["resized_input_rgb_sha256"] == r["arms"]["C"]["resized_input_rgb_sha256"]
            for r in rows
        ),
    }


def timing_summary(timing_ids, timings, rng):
    arms = {}
    paired = []
    for arm in ARMS:
        nested = [[timings["timing", identity, arm, rep]["native"] for rep in range(TIMING_REPEATS)]
                  for identity in timing_ids]
        flat = [record for group in nested for record in group]
        elapsed = [r["elapsed_ms"] for r in flat]
        paired.append([np.mean([r["elapsed_ms"] for r in group]) for group in nested])
        arms[arm] = {
            "requests": len(flat), "elapsed_ms": numeric_summary(elapsed),
            "first_logits_ms": numeric_summary([r["first_logits_seconds"] * 1000 for r in flat]),
            "first_token_ms": numeric_summary([r["first_token_seconds"] * 1000 for r in flat]),
            "peak_allocated_mib": max(r["peak_allocated_bytes"] for r in flat) / (1024 * 1024),
            "visual_tokens": numeric_summary([r["actual_keep_tokens"] for r in flat]),
        }
    table = np.column_stack(paired)
    draws = cluster_draws(table, timing_ids, rng)
    deltas = {}
    for new, ref in COMPARISONS:
        i, j = ARMS.index(new), ARMS.index(ref)
        deltas[f"{new}-{ref}"] = {
            "mean_difference_ms": float((table[:, i] - table[:, j]).mean()),
            "95pct_ci_ms": np.quantile(draws[:, i] - draws[:, j], [.025, .975]).tolist(),
            "relative_pct": float(100 * (table[:, i].mean() / table[:, j].mean() - 1)),
        }
    return {"parents": len(timing_ids), "repeats": TIMING_REPEATS, "forced_tokens": TIMING_CAP,
            "arms": arms, "paired_differences": deltas}


def markdown(result):
    groups, timing = result["groups"], result["timing"]
    counts, run_checks = result["counts"], result["audit"]
    lines = [
        "# TextVQA 整图三输入对照", "",
        "A 使用固定 +6% 整图输入。B 将 A 的精确低清 RGB 双三次放大。"
        "C 将原图直接送入与 B 相同的历史 Full 整图网格。三个条件使用相同问题、底座和生成设置。", "",
        f"完成 {counts['qa']} 条自然问答、{counts['timing']} 条固定 16 token 计时、"
        f"{counts['gate']} 条 GPU 门禁和 {counts['warmup']} 条暖机。"
        f"自然问答含 {run_checks['empty_qa']} 条空答、{run_checks['truncated_qa']} 条截断、"
        f"{run_checks['contended_qa']} 条观察到计算竞争的请求，均保留在各组分母中。"
        "B/C 的真实图像网格、输入 ID、预填充位置和 RoPE 偏移均匹配。", "",
        "| 分组 | 题数／父图 | A 共识分 | B 共识分 | C 共识分 |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, q in groups.items():
        formatted = " | ".join(f"{q['mean_scores_pct'][arm]:.2f}%" for arm in ARMS)
        lines.append(f"| {LABELS[group]} | {q['questions']}／{q['parents']} | {formatted} |")
    lines.extend([
        "",
        "| 分组 | 配对差 | 共识分差（pp） | 父图配对 95% 区间 | 提分／掉分 | 零分→满分 | 满分→非满分／零分 |",
        "|---|---|---:|---|---:|---:|---:|",
    ])
    for group, q in groups.items():
        for name, delta in q["contrasts"].items():
            lo, hi = delta["95pct_ci_pp"]
            lines.append(f"| {LABELS[group]} | {name} | {delta['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}]"
                         f" | {delta['gained']}／{delta['lost']} | {delta['zero_to_full']}"
                         f" | {delta['full_to_lower']}／{delta['full_to_zero']} |")
    lines.extend([
        "", "## 满分恢复", "",
        "| 分组 | A 未满分 | 仅 B 满分 | B/C 均满分 | 仅 C 满分 | A/B 均零且 C 满分 | A 零分、B 部分得分、C 满分 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for group, q in groups.items():
        r = q["recoveries"]
        lines.append(f"| {LABELS[group]} | {r['A_below_full']} | {r['B_only_full_given_A_below_full']}"
                     f" | {r['B_and_C_full_given_A_below_full']} | {r['C_only_full_given_A_below_full']}"
                     f" | {r['A_and_B_zero_C_full']} | {r['A_zero_B_partial_C_full']} |")
    strict = groups["high_only"]["recoveries"]["A_and_B_zero_C_full"]
    lines.extend([
        "",
        f"正向组严格 C 恢复涉及全量 5,000 道官方验证题中的 {strict} 题（{strict / 50:.2f} 个百分点的题量）。"
        "这个折算只描述该已测切片的覆盖范围。",
        "",
        "B−A 测量在低清来源固定时，插值与视觉输入网格改变带来的响应。"
        "C−B 测量网格、位置相同时改变像素来源后的响应，仍可能受低清路径插值和平滑影响。"
        "严格 C 恢复可用于挑选后续成对字段核查样本；共识分本身可能受别名及标注投票影响。",
        "区间使用组内、父图配对重采样，正反两组由历史输出选出。普通组从不重叠的其余父图中随机取一题/图，"
        "以父图等权描述该面板。全体均来自项目已跑过的公开验证集。",
        "", "## 历史复现", "",
        "| 分组 | 臂 | 匹配分数 | 匹配原始回答 | 匹配生成 token | 匹配输入 ID |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for group, q in groups.items():
        for arm, ref in q["historical_fidelity"].items():
            total = q["questions"]
            vals = (ref["same_score"], ref["same_raw_answer"], ref["same_output_token_ids"], ref["same_input_ids"])
            formatted = " | ".join(f"{v}/{total}" for v in vals)
            lines.append(f"| {LABELS[group]} | {arm} | {formatted} |")
    lines.extend([
        "", "## 固定 16 token 请求成本", "",
        "单张 A40，12 个固定普通父图每臂各两次。时间为从图像读入到生成完成的单请求端到端时间。",
        "",
        "| 臂 | 平均视觉 token | 首 token 均值（ms） | 总时延均值（ms） | 总时延中位（ms） | 最高分配显存（MiB） |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for arm, cost in timing["arms"].items():
        lines.append(f"| {arm} | {cost['visual_tokens']['mean']:.1f} | {cost['first_token_ms']['mean']:.2f}"
                     f" | {cost['elapsed_ms']['mean']:.2f} | {cost['elapsed_ms']['median']:.2f}"
                     f" | {cost['peak_allocated_mib']:.0f} |")
    lines.append("")
    for name, cost in timing["paired_differences"].items():
        lo, hi = cost["95pct_ci_ms"]
        lines.append(f"- {name} 平均差 {cost['mean_difference_ms']:+.2f} ms"
                     f"［{lo:+.2f}, {hi:+.2f}］，相对变化 {cost['relative_pct']:+.1f}%。")
    lines.extend([
        "",
        "本轮以 +6% 为计时参照。R-res 的约 +2 pp 质量目标、同延迟均匀缩图、约 5% 端到端开销"
        "以及 ChartQA 布局表现属于后续候选方法的验证门槛。",
        "逐题原始回答、官方分数和输入记录见 [逐题输出](scores.jsonl)。"
        "完整转移表、计时与审计字段见 [结构化报告](report.json)。",
        "",
    ])
    return "\n".join(lines)


def analyze(run, output_name="analysis"):
    run = Path(run).resolve()
    items, targets, refs, timing_ids = load_panel(run)
    counts, attempts, events, qa, timings = load_ledger(run, items, timing_ids)
    metrics = official_metrics()
    rows = score_rows(items, targets, refs, qa, metrics)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    result = {
        "counts": counts, "attempts": attempts, "events": events, "metric": metrics.metadata,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": DRAWS, "cluster": "parent", "weights": "question"},
        "groups": {group: quality([r for r in rows if r["group"] == group], rng) for group in GROUPS},
        "timing": timing_summary(timing_ids, timings, rng),
        "audit": {
            "empty_qa": sum(r["arms"][arm]["empty"] for r in rows for arm in ARMS),
            "truncated_qa": sum(r["arms"][arm]["truncated"] for r in rows for arm in ARMS),
            "contended_qa": sum(r["arms"][arm]["resource_competed"] for r in rows for arm in ARMS),
            "BC_grid_ids_positions_matched_qa_pairs": len(rows),
            "BC_grid_ids_positions_matched_timing_pairs": len(timing_ids) * TIMING_REPEATS,
        },
        "inputs": {name: sha(run / name) for name in
                   ("data/manifest.json", "data/targets_private.json", "data/references.json", "gpu_gates.json")},
    }
    output = run / output_name
    output.mkdir()
    (output / "scores.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8",
    )
    (output / "report.md").write_text(markdown(result), encoding="utf-8")
    save(output / "report.json", result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", "--run-dir", dest="run", type=Path, required=True)
    parser.add_argument("--output-name", choices=("analysis", "analysis_v2"), default="analysis")
    args = parser.parse_args()
    analyze(args.run, args.output_name)


if __name__ == "__main__":
    main()
