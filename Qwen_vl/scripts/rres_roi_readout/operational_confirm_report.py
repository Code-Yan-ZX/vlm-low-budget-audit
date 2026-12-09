"""Audit and report the held-out TextVQA matched-crop confirmation."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import save
from scripts.rres_roi_readout import operational_report as pilot
from scripts.rres_roi_readout.operational_confirm_worker import BANDS, COUNTS, height_group, validate_confirm_roster


SOURCE_LOW = f"{pilot.SOURCE}_minus_{pilot.LOW}"
SOURCE_UNIFORM = f"{pilot.SOURCE}_minus_{pilot.UNIFORM}"
RESAMPLES = 20_000
SEED = 20261202


def source_scores(rows, metric):
    return [row[metric][pilot.SOURCE] for row in rows], [row[metric][pilot.LOW] for row in rows]


def subgroup(rows):
    votes = Counter(row["matched_votes"] for row in rows)
    return {"n": len(rows), "votes": dict(sorted(votes.items())),
            "height_bands": dict(sorted(Counter(row["height_band"] for row in rows).items())),
            "consensus": paired(*source_scores(rows, "consensus")) if rows else None,
            "literal": paired(*source_scores(rows, "literal")) if rows else None}


def height_interaction(small, guard, metric):
    rng = np.random.default_rng(SEED)
    draws = []
    means = []
    for group in (small, guard):
        totals = np.zeros(RESAMPLES)
        delta_total = 0.0
        for band in BANDS:
            selected = [row for row in group if row["height_band"] == band]
            if not selected:
                continue
            source, low = source_scores(selected, metric)
            delta = np.asarray(source, dtype=float) - np.asarray(low, dtype=float)
            delta_total += delta.sum()
            totals += delta[rng.integers(0, len(delta), size=(RESAMPLES, len(delta)))].sum(axis=1)
        draws.append(100 * totals / len(group))
        means.append(100 * delta_total / len(group))
    interval = np.quantile(draws[0] - draws[1], [0.025, 0.975]).tolist()
    return {"small_n": len(small), "guard_n": len(guard), "small_delta_pp": float(means[0]),
            "guard_delta_pp": float(means[1]), "interaction_pp": float(means[0] - means[1]),
            "ci95_pp": interval, "bootstrap_fixed_fine_bands": True, "resamples": RESAMPLES, "seed": SEED}


def measure_quality(items, qa):
    quality = pilot.measure_quality(items, qa)
    rows = quality["rows"]
    for row in rows:
        item = items[row["id"]]
        row.update({field: item[field] for field in ("glyph_height_native", "height_band", "matched_votes", "topic_upsampled")})
        row["source_original_mode"] = item.get("source_original_mode", "RGB")
    groups = {key: [row for row in rows if height_group(row["glyph_height_native"]) == key]
              for key in ("small", "middle", "guard")}
    quality["by_height_band"] = {band: subgroup([row for row in rows if row["height_band"] == band]) for band in BANDS}
    quality["by_height_group"] = {key: subgroup(group) for key, group in groups.items()}
    quality["by_vote_count"] = {str(votes): subgroup([row for row in rows if row["matched_votes"] == votes])
                                for votes in range(6, 11)}
    quality["height_interaction_under_12_minus_at_least_24"] = {
        metric: height_interaction(groups["small"], groups["guard"], metric) for metric in ("consensus", "literal")}
    quality["question_upsampled_parents"] = sum(row["topic_upsampled"] for row in rows)
    quality["source_over_question_gate_passed"] = quality["comparisons"]["consensus"][SOURCE_UNIFORM]["ci95_pp"][0] > 1e-9
    natural_rgb = [row for row in rows if row["source_original_mode"] == "RGB"]
    if len(natural_rgb) != len(rows):
        quality["original_rgb_only_sensitivity"] = {
            "parents": len(natural_rgb),
            "excluded_ids": [row["id"] for row in rows if row["source_original_mode"] != "RGB"],
            "consensus_contrasts": {
                f"{left}_minus_{right}": paired([row["consensus"][left] for row in natural_rgb],
                                                  [row["consensus"][right] for row in natural_rgb])
                for left, right in ((pilot.SOURCE, pilot.LOW), (pilot.SOURCE, pilot.UNIFORM))}}
    for arm, summary in quality["by_arm"].items():
        summary["visual_k_mean"] = sum(row["visual_k"][arm] for row in rows) / len(rows)
    return quality


def measure_timing(records, items):
    timing = pilot.measure_timing(records)
    parents = timing["parent_medians"]
    by_group = [[uid for uid in parents if height_group(items[uid]["glyph_height_native"]) == group]
                for group in ("small", "middle", "guard")]
    rng = np.random.default_rng(SEED)
    indices = [rng.integers(0, len(group), size=(RESAMPLES, len(group))) for group in by_group]
    for left, right in pilot.CONTRASTS:
        contrast = timing["comparisons"][f"{left}_minus_{right}"]
        for measure, summary in contrast.items():
            ratios = [np.asarray([parents[uid][left][measure] / parents[uid][right][measure] for uid in group])
                      for group in by_group]
            draws = np.concatenate([group[index] for group, index in zip(ratios, indices)], axis=1)
            summary["ratio_ci95"] = np.quantile(np.median(draws, axis=1), [0.025, 0.975]).tolist()
    timing["ratio_bootstrap"] = {"resamples": RESAMPLES, "seed": SEED, "preserve_pooled_height_group_counts": True}
    pilot.require(timing["resource_observed_requests"] == COUNTS["timing"] and timing["resource_competed_requests"] == 0,
                  "Every registered timing request needs an uncontended resource observation")
    return timing


def markdown(result):
    quality, timing = result["quality"], result["timing"]
    lines = ["# 独立 TextVQA 原题的同预算裁框确认", "",
             f"{quality['parents']} 张独立父图，每图一道原始问题。词框与十票答案来自原标注，全部位于冻结字高分层。"
             f"其中 {quality['question_upsampled_parents']} 题触发题面升清。", "",
             "| 条件 | 十票共识分 | 字面正确数 | 实际视觉 token 均值（范围） |",
             "| --- | ---: | ---: | ---: |"]
    for arm, row in quality["by_arm"].items():
        lo, hi = row["visual_k_range"]
        lines.append(f"| `{arm}` | {row['consensus_pct']:.2f}% | {row['literal_correct']}/{quality['parents']} | "
                     f"{row['visual_k_mean']:.2f}（{lo}–{hi}）|")
    lines.extend(["", "| 配对共识分对照 | 差值 pp | 95% 父图区间 pp | 提分／损分 |",
                  "| --- | ---: | ---: | ---: |"])
    for name, row in quality["comparisons"]["consensus"].items():
        lo, hi = row["ci95_pp"]
        lines.append(f"| `{name}` | {row['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {row['gain']}／{row['loss']} |")
    verdict = "通过" if quality["source_over_low_gate_passed"] else "未通过"
    method = "满足" if result["decision"]["advance_to_automatic_location"] else "未满足"
    lines.extend(["", f"原图减低清裁框{verdict}主门槛（差值至少 +5 pp，且 95% 父图区间下界大于零）。"
                  f"自动定位开发的条件{method}（主门槛通过，且原图裁框减题面升清的 95% 区间下界大于零）。", "",
                  "| 原生字高 px | 父图数 | 原图减低清裁框 pp | 95% 父图区间 pp |", "| --- | ---: | ---: | ---: |"])
    for band, (start, end) in BANDS.items():
        row = quality["by_height_band"][band]["consensus"]
        if row is None:
            lines.append(f"| [{start}, {end}) | 0 | — | — |")
        else:
            lo, hi = row["ci95_pp"]
            lines.append(f"| [{start}, {end}) | {row['n']} | {row['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    interaction = quality["height_interaction_under_12_minus_at_least_24"]["consensus"]
    lo, hi = interaction["ci95_pp"]
    lines.extend(["", f"预定字高交互比较字高小于 12 px 的 {interaction['small_n']} 张和至少 24 px 的 {interaction['guard_n']} 张。"
                  f"两组的来源效应差为 {interaction['interaction_pp']:+.2f} pp（95% 区间 [{lo:+.2f}, {hi:+.2f}]）。", "",
                  "| 答案票数 | 父图数 | 原图减低清裁框 pp | 95% 父图区间 pp |", "| --- | ---: | ---: | ---: |"])
    for votes, group in quality["by_vote_count"].items():
        row = group["consensus"]
        if row is None:
            lines.append(f"| {votes} | 0 | — | — |")
        else:
            lo, hi = row["ci95_pp"]
            lines.append(f"| {votes} | {row['n']} | {row['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    if sensitivity := quality.get("original_rgb_only_sensitivity"):
        contrast = sensitivity["consensus_contrasts"][SOURCE_LOW]
        lo, hi = contrast["ci95_pp"]
        lines.extend(["", f"只保留原文件为 RGB 的 {sensitivity['parents']} 张图时，原图减低清裁框为 "
                      f"{contrast['delta_pp']:+.2f} pp（95% 区间 [{lo:+.2f}, {hi:+.2f}]）。"])
    lines.extend(["", f"定长计时纳入 {timing['parents']} 张父图，每臂重复 {timing['repeats']} 次，每次生成 16 token。"
                  "计时含开图、裁剪、缩放、预处理、生成和文本解码，坐标由标注提供。", "",
                  "| 条件 | 端到端中位数 ms | 首 token 中位数 ms |", "| --- | ---: | ---: |"])
    for arm, row in timing["by_arm"].items():
        lines.append(f"| `{arm}` | {row['e2e_ms']:.2f} | {row['first_token_ms']:.2f} |")
    lines.extend(["", "| 配对端到端时延 | 父图中位比 | 95% 区间 |", "| --- | ---: | ---: |"])
    for name, contrast in timing["comparisons"].items():
        row = contrast["e2e_ms"]
        lo, hi = row["ratio_ci95"]
        lines.append(f"| `{name.replace('_minus_', ' / ')}` | {row['paired_median_ratio']:.3f} | [{lo:.3f}, {hi:.3f}] |")
    lines.extend(["", "[逐图评分、完整性与配对时延](report.json) · [实际请求](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("manifest", "panel", "run-dir"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    run, manifest, panel = (path.resolve(strict=True) for path in (args.run_dir, args.manifest, args.panel))
    items, qa, fixed, proof = pilot.audit(run, manifest, panel, roster_check=validate_confirm_roster, expected_counts=COUNTS)
    quality = measure_quality(items, qa)
    result = {"scope": "Outcome-independent TextVQA TRAIN parents with oracle TextOCR box locations",
              "training": False, "audit": {**proof, "independent": True}, "quality": quality,
              "timing": measure_timing(fixed, items),
              "decision": {"acquisition_effect_confirmed": quality["source_over_low_gate_passed"],
                           "advance_to_automatic_location": quality["source_over_low_gate_passed"]
                           and quality["source_over_question_gate_passed"]}}
    path = run / "analysis/report.json"
    save(path, result)
    path.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(result["decision"], path, flush=True)


if __name__ == "__main__":
    main()
