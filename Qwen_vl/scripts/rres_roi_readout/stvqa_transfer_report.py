"""Audit and score the independent ST-VQA open-answer transfer."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha
from scripts.rres_roi_readout import operational_report as pilot
from scripts.rres_roi_readout.operational_confirm_report import height_interaction
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.stvqa_transfer_worker import (
    BAND_COUNTS, COUNTS, SOURCE_KIND, has_reference_aliases, validate_stvqa_roster,
)
from scripts.rres_roi_readout.vizwiz_transfer_report import ARM_LABELS, measure_timing


OFFICIAL_SOURCE_SHA256 = "40c3d6e0a79247a5a4b598f67026b2b4b7151f6eb518ca4e10fd6d3bfb5c7d7e"
ARMS, SOURCE, LOW = pilot.ARMS, pilot.SOURCE, pilot.LOW
PRIMARY = f"{SOURCE}_minus_{LOW}"
SCORE_KEYS = ("anls", "normalized_exact", "anls_strict_boundary")
GROUP_LABELS = {"small": "小字 <12 px", "shoulder": "中段 [12,24) px", "guard": "对照 [24,64) px",
                "h00_06": "[0,6) px", "h06_09": "[6,9) px", "h09_12": "[9,12) px",
                "h12_24": "[12,24) px", "h24_64": "[24,64) px"}


def edit_distance(left, right):
    """Unit-cost character substitutions, insertions, and deletions."""
    if len(right) > len(left):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, first in enumerate(left, 1):
        current = [i]
        for j, second in enumerate(right, 1):
            current.append(min(current[j - 1] + 1, previous[j] + 1, previous[j - 1] + (first != second)))
        previous = current
    return previous[-1]


def anls(prediction, aliases, *, include_half=True):
    prediction = prediction.lower()
    scores = []
    for label in aliases:
        reference = label.lower()
        length = max(len(prediction), len(reference))
        if length == 0:
            scores.append(1.0)
            continue
        distance = edit_distance(prediction, reference)
        twice = 2 * distance
        matches_threshold = twice < length or (twice == length and include_half)
        scores.append((length - distance) / length if matches_threshold else 0.0)
    return max(scores)


def load_metric_source(path, frozen_files=None):
    pilot.require(sha(path) == OFFICIAL_SOURCE_SHA256, f"Unexpected ST-VQA publisher receipt at {path}")
    receipt = read(path)
    dependencies = {path.resolve(): OFFICIAL_SOURCE_SHA256}
    for name, digest in receipt["files_sha256"].items():
        artifact = path.parent / name
        pilot.require(sha(artifact) == digest, f"Publisher artifact changed: {artifact}")
        dependencies[artifact.resolve()] = digest
    if frozen_files is not None:
        present = {Path(entry["path"]).resolve(): entry["sha256"] for entry in frozen_files}
        pilot.require(all(present.get(path) == digest for path, digest in dependencies.items()),
                      "The run freeze does not bind the publisher receipt and all metric evidence")
    aliases = receipt["publisher_table"]["answers"]
    for prediction, expected in receipt["publisher_table"]["rows"]:
        pilot.require(round(anls(prediction, aliases), 2) == expected, f"Publisher scoring mismatch at {prediction!r}")
    return receipt


def contrasts(rows, metric, pairs=pilot.CONTRASTS):
    return {f"{left}_minus_{right}": paired([row[metric][left] for row in rows], [row[metric][right] for row in rows])
            for left, right in pairs}


def subgroup(rows):
    return {"n": len(rows), **{metric: contrasts(rows, metric, ((SOURCE, LOW),))[PRIMARY] for metric in SCORE_KEYS}}


def measure_quality(items, qa):
    rows = []
    for uid, item in items.items():
        outputs = {arm: qa[uid, arm] for arm in ARMS}
        predictions = {arm: row["answer"] for arm, row in outputs.items()}
        aliases = item["answers"]
        exact_refs = {normalized_vote(alias) for alias in aliases}
        rows.append({
            "id": uid, "parent": item["parent"], "question": item["question"],
            "reference_aliases": aliases, "word_annotation": item["gold"], "predictions": predictions,
            "anls": {arm: anls(pred, aliases) for arm, pred in predictions.items()},
            "anls_strict_boundary": {arm: anls(pred, aliases, include_half=False) for arm, pred in predictions.items()},
            "normalized_exact": {arm: normalized_vote(pred) in exact_refs for arm, pred in predictions.items()},
            "visual_k": {arm: row["visual_k"] for arm, row in outputs.items()},
            "truncated": {arm: row["truncated"] for arm, row in outputs.items()},
            "glyph_height_native": item["glyph_height_native"], "height_band": item["height_band"],
        })
    comparisons = {metric: contrasts(rows, metric) for metric in SCORE_KEYS}
    primary = comparisons["anls"][PRIMARY]
    by_arm = {}
    for arm in ARMS:
        tokens = [row["visual_k"][arm] for row in rows]
        by_arm[arm] = {
            "anls_pct": 100 * sum(row["anls"][arm] for row in rows) / len(rows),
            "anls_strict_boundary_pct": 100 * sum(row["anls_strict_boundary"][arm] for row in rows) / len(rows),
            "anls_boundary_score_changes": sum(row["anls"][arm] != row["anls_strict_boundary"][arm] for row in rows),
            "normalized_exact_correct": sum(row["normalized_exact"][arm] for row in rows),
            "mean_visual_k": sum(tokens) / len(tokens), "visual_k_range": [min(tokens), max(tokens)],
            "empty": sum(not row["predictions"][arm].strip() for row in rows),
            "truncated": sum(row["truncated"][arm] is True for row in rows),
        }
    groups = {"small": [row for row in rows if row["glyph_height_native"] < 12],
              "shoulder": [row for row in rows if 12 <= row["glyph_height_native"] < 24],
              "guard": [row for row in rows if row["glyph_height_native"] >= 24]}
    return {
        "parents": len(rows), "by_arm": by_arm, "comparisons": comparisons,
        "source_over_low_gate_passed": primary["delta_pp"] >= 5 - 1e-9 and primary["ci95_pp"][0] > 0,
        "by_height_group": {group: subgroup(cases) for group, cases in groups.items()},
        "by_height_band": {band: subgroup([row for row in rows if row["height_band"] == band]) for band in BAND_COUNTS},
        "descriptive_small_minus_guard": {
            metric: height_interaction(groups["small"], groups["guard"], metric) for metric in SCORE_KEYS},
        "median_native_word_height_px": median(row["glyph_height_native"] for row in rows),
        "rows": rows,
    }


def markdown(report):
    quality, timing, sources = report["quality"], report["timing"], report["metric"]
    lines = ["# ST-VQA 小字原题的同预算复验", "",
             f"{quality['parents']} 张独立 ST-VQA 训练集父图，词框来自 COCO-Text。原始问答采用开放生成与参考答案最大 ANLS。"
             f"词框位置由人工标注给出。 [ST-VQA 评测协议]({sources['source_url']})", "",
             "| 条件 | ANLS ×100 | 归一化精确匹配 | 实际视觉 token 均值（范围） |",
             "| --- | ---: | ---: | ---: |"]
    for arm, row in quality["by_arm"].items():
        low, high = row["visual_k_range"]
        lines.append(f"| {ARM_LABELS[arm]} | {row['anls_pct']:.2f} | {row['normalized_exact_correct']}/{quality['parents']} | "
                     f"{row['mean_visual_k']:.2f}（{low}–{high}） |")
    lines.extend(["", "| 配对 ANLS 对照 | 差值 pp | 95% 父图区间 pp | 提分／损分 |",
                  "| --- | ---: | ---: | ---: |"])
    for left, right in pilot.CONTRASTS:
        row = quality["comparisons"]["anls"][f"{left}_minus_{right}"]
        low, high = row["ci95_pp"]
        lines.append(f"| {ARM_LABELS[left]} − {ARM_LABELS[right]} | {row['delta_pp']:+.2f} | [{low:+.2f}, {high:+.2f}] | "
                     f"{row['gain']}／{row['loss']} |")
    verdict = "通过" if quality["source_over_low_gate_passed"] else "未通过"
    strict = quality["comparisons"]["anls_strict_boundary"][PRIMARY]
    lo, hi = strict["ci95_pp"]
    lines.extend(["",
                  f"同框原图减低清裁图{verdict}主门槛（至少 +5 pp 且 95% 父图区间下界大于零）。"
                  f"按评测网页正文，对相似度恰好 0.5 的答复保留得分。按公式将边界得分置零后，主对照为 "
                  f"{strict['delta_pp']:+.2f} pp（[{lo:+.2f}, {hi:+.2f}]）。", "",
                  "| 描述性字高分层 | 父图数 | 同框原图减低清 pp | 95% 父图区间 pp |",
                  "| --- | ---: | ---: | ---: |"])
    for groups in (quality["by_height_group"], quality["by_height_band"]):
        for group, row in groups.items():
            stat = row["anls"]
            lo, hi = stat["ci95_pp"]
            lines.append(f"| {GROUP_LABELS[group]} | {row['n']} | {stat['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    comparison = quality["descriptive_small_minus_guard"]["anls"]
    lo, hi = comparison["ci95_pp"]
    lines.extend(["",
                  f"小字组减大字对照组的源像素收益差为 {comparison['interaction_pp']:+.2f} pp（[{lo:+.2f}, {hi:+.2f}]）。",
                  "", f"{timing['parents']} 张父图每臂两次固定生成 16 token。照片输入阶段包含 JPEG 解码、缩放和需要时的裁图。", "",
                  "| 条件 | 端到端中位数 ms | 首 token 中位数 ms | 照片输入中位数 ms |",
                  "| --- | ---: | ---: | ---: |"])
    for arm, row in timing["by_arm"].items():
        lines.append(f"| {ARM_LABELS[arm]} | {row['e2e_ms']:.2f} | {row['first_token_ms']:.2f} | {row['photo_input_ms']:.2f} |")
    lines.extend(["", "[逐题评分与完整审计](report.json) · [逐请求记录](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("manifest", "panel", "run-dir", "metric-source"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    run, manifest, panel, metric = (path.resolve(strict=True)
                                    for path in (args.run_dir, args.manifest, args.panel, args.metric_source))
    receipt = load_metric_source(metric, read(run / "freeze.json")["files"])
    items, qa, fixed, proof = pilot.audit(run, manifest, panel, roster_check=validate_stvqa_roster,
                                         expected_counts=COUNTS, reference_check=has_reference_aliases)
    for name in ("status.json", "runtime.json"):
        pilot.require(read(run / name).get("uniform118_scope") == "all_parents",
                      "The unconditional +18 percent runtime signature is missing")
    quality = measure_quality(items, qa)
    report = {"scope": SOURCE_KIND, "training": False, "audit": {**proof, "uniform118_scope": "all_parents"},
              "metric": {**receipt, "receipt": str(metric), "receipt_sha256": OFFICIAL_SOURCE_SHA256},
              "quality": quality, "timing": measure_timing(fixed),
              "decision": {"acquisition_effect_transfer_gate_passed": quality["source_over_low_gate_passed"]}}
    path = run / "analysis/report.json"
    save(path, report)
    path.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(report["decision"], path, flush=True)


if __name__ == "__main__":
    main()
