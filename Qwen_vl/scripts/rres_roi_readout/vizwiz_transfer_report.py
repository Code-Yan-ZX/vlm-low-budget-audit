"""Score the audited four-arm VizWiz transfer with the publisher accuracy rules."""

from argparse import ArgumentParser
import ast
from collections import Counter
from pathlib import Path
import re
from statistics import median
from types import SimpleNamespace

import numpy as np

from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha
from scripts.rres_roi_readout import operational_report as pilot
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.vizwiz_transfer_worker import COUNTS, SOURCE_KIND, validate_vizwiz_roster


OFFICIAL_SOURCE = (Path(__file__).resolve().parents[2]
                   / "outputs/rres_roi_readout/cpu_vizwiz_transfer_metric_20261202/vqaEval.py")
OFFICIAL_SHA256 = "d26ef7ac2db06351444c3531f8d95fd9c454423fbcb9fd5dd984f12281146694"
METRIC_URL = "https://vizwiz.org/tasks-and-datasets/vqa/"
ARMS = pilot.ARMS
NATIVE, UNIFORM, LOW, SOURCE = ARMS
ARM_LABELS = {NATIVE: "原生整图", UNIFORM: "统一整图 +18%", LOW: "同框低清裁图", SOURCE: "同框原图裁图"}
RESAMPLES, SEED = 20_000, 20261202


class VizWizAccuracy:
    """Reuse the official prediction normalizer and compare the released votes verbatim."""

    def __init__(self, source):
        if sha(source) != OFFICIAL_SHA256:
            raise ValueError(f"Unexpected VizWiz evaluator source at {source}")
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        evaluator, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "VQAEval"]
        needed = {"__init__", "processPunctuation", "processDigitArticle"}
        evaluator.body = [node for node in evaluator.body if isinstance(node, ast.FunctionDef) and node.name in needed]
        if {node.name for node in evaluator.body} != needed:
            raise ValueError("Publisher prediction normalization functions differ")
        namespace = {"re": re}
        exec(compile(ast.Module(body=[evaluator], type_ignores=[]), str(source), "exec"), namespace)
        self.evaluator = namespace["VQAEval"](SimpleNamespace(getImgs=lambda: []), None)

    def score(self, prediction, ground_truth):
        answer = prediction.replace("\n", " ").replace("\t", " ").strip()
        answer = self.evaluator.processDigitArticle(self.evaluator.processPunctuation(answer))
        matches = ground_truth.count(answer)
        return sum(min(1, (matches - (vote == answer)) / 3) for vote in ground_truth) / len(ground_truth)


def score_contrasts(rows, key):
    return {f"{left}_minus_{right}": paired([row[key][left] for row in rows], [row[key][right] for row in rows])
            for left, right in pilot.CONTRASTS}


def subgroup(rows):
    return {"n": len(rows), "consensus_comparisons": score_contrasts(rows, "consensus") if rows else None}


def measure_quality(items, qa, scorer):
    rows = []
    for uid, item in items.items():
        outputs = {arm: qa[uid, arm] for arm in ARMS}
        predictions = {arm: row["answer"] for arm, row in outputs.items()}
        rows.append({
            "id": uid, "parent": item["parent"], "question": item["question"], "gold": item["gold"],
            "answers": predictions, "reference_votes": item["answers"],
            "consensus": {arm: scorer.score(answer, item["answers"]) for arm, answer in predictions.items()},
            "literal": {arm: normalized_vote(answer) == normalized_vote(item["gold"]) for arm, answer in predictions.items()},
            "visual_k": {arm: row["visual_k"] for arm, row in outputs.items()},
            "truncated": {arm: row["truncated"] for arm, row in outputs.items()},
            "native_grounding_height_px": item["native_grounding_height_px"],
            "padded_crop_area_fraction": item["padded_crop_area_fraction"],
        })
    comparisons = {metric: score_contrasts(rows, metric) for metric in ("consensus", "literal")}
    primary = comparisons["consensus"][f"{SOURCE}_minus_{LOW}"]
    by_arm = {}
    for arm in ARMS:
        slots = [row["visual_k"][arm] for row in rows]
        by_arm[arm] = {"consensus_pct": 100 * sum(row["consensus"][arm] for row in rows) / len(rows),
                       "literal_correct": sum(row["literal"][arm] for row in rows),
                       "visual_k_mean": sum(slots) / len(slots), "visual_k_range": [min(slots), max(slots)],
                       "empty": sum(not row["answers"][arm].strip() for row in rows),
                       "truncated": sum(row["truncated"][arm] is True for row in rows)}
    return {
        "parents": len(rows), "by_arm": by_arm, "comparisons": comparisons,
        "source_over_low_gate_passed": primary["delta_pp"] >= 5 - 1e-9 and primary["ci95_pp"][0] > 1e-9,
        "observed_native_visual_k": dict(sorted(Counter(row["visual_k"][NATIVE] for row in rows).items())),
        "by_native_budget": {"below_400_tokens": subgroup([row for row in rows if row["visual_k"][NATIVE] < 400]),
                             "at_least_400_tokens": subgroup([row for row in rows if row["visual_k"][NATIVE] >= 400])},
        "by_grounding_height": {
            band: subgroup([row for row in rows if lo <= row["native_grounding_height_px"] < hi])
            for band, lo, hi in (("below_12_px", 0, 12), ("12_to_24_px", 12, 24),
                                 ("at_least_24_px", 24, float("inf")))},
        "median_padded_crop_area_fraction": median(row["padded_crop_area_fraction"] for row in rows),
        "rows": rows,
    }


def measure_timing(records):
    timing = pilot.measure_timing(records)
    pilot.require(timing["resource_observed_requests"] == COUNTS["timing"]
                  and timing["resource_competed_requests"] == 0, "A fixed timing request lacks quiet GPU evidence")
    for (uid, arm, repeat), row in records.items():
        pilot.require(row["runtime_integrity"].get("photo_input_timing_observed") is True
                      and 0 <= row["photo_input_ms"] <= row["elapsed_ms"],
                      f"Missing synchronized request photo timing at {uid}/{arm}/{repeat}")
    parents = timing["parent_medians"]
    for uid, values in parents.items():
        for arm, stats in values.items():
            stats["photo_input_ms"] = median(records[uid, arm, repeat]["photo_input_ms"] for repeat in pilot.REPEATS)
    for arm, stats in timing["by_arm"].items():
        stats["photo_input_ms"] = median(values[arm]["photo_input_ms"] for values in parents.values())
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, len(parents), size=(RESAMPLES, len(parents)))
    for left, right in pilot.CONTRASTS:
        contrast = timing["comparisons"][f"{left}_minus_{right}"]
        for key, stats in contrast.items():
            ratios = np.array([values[left][key] / values[right][key] for values in parents.values()])
            stats["ratio_ci95"] = np.quantile(np.median(ratios[sample], axis=1), [.025, .975]).tolist()
    timing["photo_input_scope"] = "Wall time in vision-image preparation through decoded, resized and optionally cropped RGB, before model tensor processing."
    timing["ratio_bootstrap"] = {"resamples": RESAMPLES, "seed": SEED}
    return timing


def markdown(result):
    quality, timing = result["quality"], result["timing"]
    lines = ["# VizWiz 原题同预算源像素复验", "",
             f"{quality['parents']} 个独立 VizWiz TRAIN 父图。按官方十票问答准确率计分，预测归一化后与发布答案逐一比较。"
             f"统一升清臂对每张图请求增加 18% 面积。 [VizWiz 评测协议]({METRIC_URL})", "",
             "| 条件 | 十票共识分 | 字面正确数 | 实际视觉 token 均值（范围） |",
             "| --- | ---: | ---: | ---: |"]
    for arm, stats in quality["by_arm"].items():
        lo, hi = stats["visual_k_range"]
        lines.append(f"| {ARM_LABELS[arm]} | {stats['consensus_pct']:.2f}% | {stats['literal_correct']}/{quality['parents']} | "
                     f"{stats['visual_k_mean']:.2f}（{lo}–{hi}） |")
    lines.extend(["", "| 对照 | 差值 pp | 95% 父图配对区间 | 提分／损分 |", "| --- | ---: | ---: | ---: |"])
    for left, right in pilot.CONTRASTS:
        stats = quality["comparisons"]["consensus"][f"{left}_minus_{right}"]
        lo, hi = stats["ci95_pp"]
        lines.append(f"| {ARM_LABELS[left]} − {ARM_LABELS[right]} | {stats['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
                     f"{stats['gain']}／{stats['loss']} |")
    verdict = "通过" if quality["source_over_low_gate_passed"] else "未通过"
    lines.extend(["", f"原图裁图减低清裁图{verdict}主门槛（至少 +5 pp，且 95% 区间下界大于零）。"
                  f"含边距裁框的中位面积占比为 {quality['median_padded_crop_area_fraction']:.2%}。", "",
                  "| 描述性分层 | 父图数 | 原图裁图减低清裁图 pp | 95% 区间 |",
                  "| --- | ---: | ---: | ---: |"])
    labels = {"below_400_tokens": "原生低于 400 token", "at_least_400_tokens": "原生至少 400 token",
              "below_12_px": "原生证据框高低于 12 px", "12_to_24_px": "原生证据框高 12–24 px",
              "at_least_24_px": "原生证据框高至少 24 px"}
    for key, group in {**quality["by_native_budget"], **quality["by_grounding_height"]}.items():
        comparisons = group["consensus_comparisons"]
        if comparisons:
            stats = comparisons[f"{SOURCE}_minus_{LOW}"]
            lo, hi = stats["ci95_pp"]
            lines.append(f"| {labels[key]} | {group['n']} | {stats['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
        else:
            lines.append(f"| {labels[key]} | 0 | — | — |")
    lines.extend(["", f"{timing['parents']} 张父图各重复两次固定 16-token 生成，"
                  "照片输入计时包含 JPEG 解码、缩放和需要时的裁图。坐标由标注提供。", "",
                  "| 条件 | 端到端中位数 ms | 首 token 中位数 ms | 照片输入中位数 ms |",
                  "| --- | ---: | ---: | ---: |"])
    for arm, stats in timing["by_arm"].items():
        lines.append(f"| {ARM_LABELS[arm]} | {stats['e2e_ms']:.2f} | {stats['first_token_ms']:.2f} | "
                     f"{stats['photo_input_ms']:.2f} |")
    lines.extend(["", "[逐图评分和完整性](report.json) · [逐请求记录](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("manifest", "panel", "run-dir", "metric-source"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    run, manifest, panel, metric = (path.resolve(strict=True)
                                    for path in (args.run_dir, args.manifest, args.panel, args.metric_source))
    items, qa, fixed, proof = pilot.audit(run, manifest, panel, roster_check=validate_vizwiz_roster, expected_counts=COUNTS)
    for name in ("status.json", "runtime.json"):
        pilot.require(read(run / name).get("uniform118_scope") == "all_parents",
                      "The uniform +18% transfer runtime signature was not recorded")
    pinned = read(run / "freeze.json")["files"]
    pilot.require(any(Path(row["path"]).resolve() == metric and row["sha256"] == OFFICIAL_SHA256 for row in pinned),
                  "The run freeze does not bind the official metric source")
    quality = measure_quality(items, qa, VizWizAccuracy(metric))
    result = {"scope": SOURCE_KIND, "training": False, "audit": {**proof, "uniform118_scope": "all_parents"},
              "metric": {"protocol_url": METRIC_URL, "publisher_sha256": OFFICIAL_SHA256, "source": str(metric),
                         "policy": "Normalize prediction only, then score the raw released ten ground truth votes."},
              "quality": quality, "timing": measure_timing(fixed),
              "decision": {"acquisition_effect_transfer_gate_passed": quality["source_over_low_gate_passed"]}}
    path = run / "analysis/report.json"
    save(path, result)
    path.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(result["decision"], path, flush=True)


if __name__ == "__main__":
    main()
