"""Audit the four-arm EST-VQA run and measure OCR false negatives."""

from argparse import ArgumentParser
from math import comb
from pathlib import Path
from statistics import median
import sys

from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import operational_report as pilot
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.stvqa_transfer_report import edit_distance


COUNTS = {"gate": 8, "qa": 64, "timing": 64}
METRIC_SHA = "6ec5f19766a23d68f08d3df6fc31fab3f523d24d7ef07b12ec6c6c5ac8de2d1a"
FORECAST_SHA = "08152b971c24292ca1843227a6817f5f4d5d1ece49d07528ee13b8550a7499a6"
PRIMARY = f"{pilot.SOURCE}_minus_{pilot.LOW}"


def converter(receipt_path, run):
    if sha(receipt_path) != METRIC_SHA:
        raise ValueError("Official EST-VQA scoring receipt changed")
    receipt = read(receipt_path)
    paths = {Path(row["path"]).resolve(): row.get("sha256") for row in read(run / "freeze.json")["files"]}
    expected = {receipt_path: METRIC_SHA}
    expected.update({(receipt_path.parent / name).resolve(): digest for name, digest in receipt["files_sha256"].items()})
    if any(paths.get(path) != digest or sha(path) != digest for path, digest in expected.items()):
        raise ValueError("The run freeze must bind both the EST-VQA scoring source and converter")
    sys.path.insert(0, str(receipt_path.parent / "vendor"))
    try:
        import zhconv
    finally:
        sys.path.pop(0)
    if Path(zhconv.__file__).resolve() != receipt_path.parent / "vendor/zhconv/__init__.py":
        raise ValueError("Unexpected Chinese normalization dependency in the scoring runtime")
    return receipt, zhconv.convert


def text_correctness(prediction, answer, convert):
    prediction, answer = (convert(value.lower(), "zh-cn") for value in (prediction, answer))
    if not answer:
        raise ValueError("A human reference is required")
    length = max(len(prediction), len(answer))
    edits = edit_distance(prediction, answer)
    return 1.0 - edits / length if edits * 2 < length else 0.0


def binomial_interval(successes, trials):
    def inverse(cdf_count, target):
        left, right = 0.0, 1.0
        for _ in range(60):
            p = (left + right) / 2
            mass = sum(comb(trials, i) * p**i * (1 - p)**(trials - i) for i in range(cdf_count + 1))
            if mass > target:
                left = p
            else:
                right = p
        return (left + right) / 2

    return [0.0 if successes == 0 else inverse(successes - 1, .975),
            1.0 if successes == trials else inverse(successes, .025)]


def reference(item):
    return (len(item["answers"]) == 1 and isinstance(item["gold"], str)
            and item["gold"] == item["answers"][0] and bool(item["gold"].strip()))


def analyze(items, qa, forecasts, convert):
    if set(items) != set(forecasts) or len(items) != 16:
        raise ValueError("Exact 16-parent untriggered cohort required")
    rows = []
    for uid, item in items.items():
        forecast = forecasts[uid]
        if (forecast["parent"] != item["parent"] or forecast["ocr_disagreement_group"] is not False
                or item["ocr_disagreement_group"] is not False):
            raise ValueError(f"The frozen OCR witness or model roster changed at {uid}")
        low, source = (forecast["views"][label] for label in ("low_112", "src_112"))
        confident = (source["mean_ctc_confidence"] is not None and source["mean_ctc_confidence"] >= .90
                     and source["min_ctc_confidence"] >= .70)
        group = "confident_agreement" if confident and low["normalized_text"] == source["normalized_text"] else "source_low_confidence"
        outputs = {arm: qa[uid, arm]["answer"] for arm in pilot.ARMS}
        tokens = {arm: qa[uid, arm]["visual_k"] for arm in pilot.ARMS}
        rows.append({"id": uid, "parent": item["parent"], "height_band": item["height_band"], "reference": item["gold"],
                     "prediction": outputs, "ocr_nontrigger_reason": group, "visual_k": tokens,
                     "text_correctness": {arm: text_correctness(answer, item["gold"], convert) for arm, answer in outputs.items()},
                     "normalized_exact": {arm: normalized_vote(answer) == normalized_vote(item["gold"])
                                          for arm, answer in outputs.items()}})

    def contrast(cases, score, left, right):
        return paired([row[score][left] for row in cases], [row[score][right] for row in cases])

    comparisons = {score: {f"{left}_minus_{right}": contrast(rows, score, left, right)
                           for left, right in pilot.CONTRASTS} for score in ("text_correctness", "normalized_exact")}
    primary = comparisons["text_correctness"][PRIMARY]
    by_ocr = {key: contrast([row for row in rows if row["ocr_nontrigger_reason"] == key],
                            "text_correctness", pilot.SOURCE, pilot.LOW)
              for key in ("confident_agreement", "source_low_confidence")}
    if (by_ocr["confident_agreement"]["n"], by_ocr["source_low_confidence"]["n"]) != (13, 3):
        raise ValueError("The two pre-QA OCR subgroups changed")
    by_arm = {arm: {"text_correctness": 100 * sum(row["text_correctness"][arm] for row in rows) / len(rows),
                    "normalized_exact_correct": sum(row["normalized_exact"][arm] for row in rows),
                    "visual_k_range": [min(row["visual_k"][arm] for row in rows), max(row["visual_k"][arm] for row in rows)],
                    "truncated": sum(qa[uid, arm]["truncated"] for uid in items)} for arm in pilot.ARMS}
    return {"parents": len(rows), "by_arm": by_arm, "comparisons": comparisons, "by_frozen_ocr_reason": by_ocr,
            "miss_fraction": primary["gain"] / len(rows), "miss_fraction_exact_ci95": binomial_interval(primary["gain"], len(rows)),
            "positive_average_miss_gate_passed": primary["delta_pp"] >= 5 - 1e-9 and primary["ci95_pp"][0] > 1e-9,
            "rows": rows}


def make_report(run, manifest, panel, metric, witness):
    from scripts.rres_roi_readout.estvqa_receiver_qa_worker import validate_estvqa_roster

    receipt, convert = converter(metric, run)
    if verify_freeze(witness) != FORECAST_SHA:
        raise ValueError("Expected the original frozen 16-photo OCR prediction")
    forecast_path = witness / "predictions.json"
    forecasts = {row["id"]: row for row in read(forecast_path)["requests"]}
    items, qa, fixed, audit = pilot.audit(run, manifest, panel, roster_check=validate_estvqa_roster,
                                        expected_counts=COUNTS, reference_check=reference)
    quality = analyze(items, qa, forecasts, convert)
    timing = pilot.measure_timing(fixed)
    if timing["resource_observed_requests"] != COUNTS["timing"] or timing["resource_competed_requests"]:
        raise ValueError("Timing requires clear GPU resource observation for all requests")
    for arm, stats in timing["by_arm"].items():
        items_by_parent = [[row["photo_input_ms"] for (parent, key, _), row in fixed.items() if key == arm and uid == parent]
                           for uid in timing["parent_medians"]]
        stats["photo_input_ms"] = median(median(values) for values in items_by_parent)
    result = {"training": False, "scope": "Known evidence, untriggered high-support EST-VQA small-text cohort only",
              "metric": {**receipt, "receipt_sha256": sha(metric)}, "witness_predictions_sha256": sha(forecast_path),
              "audit": audit, "quality": quality, "timing": timing}
    output = run / "analysis/report.json"
    if output.exists():
        raise FileExistsError(f"Preserving {output}")
    save(output, result)
    low, high = quality["miss_fraction_exact_ci95"]
    primary = quality["comparisons"]["text_correctness"][PRIMARY]
    ci_low, ci_high = primary["ci95_pp"]
    names = dict(zip(pilot.ARMS, ("原生整图", "统一整图升清", "同框低清", "同框原图"), strict=True))
    lines = ["# EST-VQA 未触发组的原题检验", "",
             f"同框原图减低清 **{primary['delta_pp']:+.2f} TC 点**（95% 父图区间 {ci_low:+.2f} 至 {ci_high:+.2f}）。"
             f"提分／损分为 {primary['gain']}／{primary['loss']}，在 16 张规则未触发图上提分比例的双侧精确区间为 {low:.1%} 至 {high:.1%}。",
             "", "| 条件 | 官方文本正确性 TC ×100 | 归一化准确匹配 | 实际视觉 token | 定长端到端中位数 ms |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm, row in quality["by_arm"].items():
        first, last = row["visual_k_range"]
        lines.append(f"| {names[arm]} | {row['text_correctness']:.2f} | {row['normalized_exact_correct']}/16 | "
                     f"{first}–{last} | {timing['by_arm'][arm]['e2e_ms']:.2f} |")
    lines.extend(["", "| 冻结 OCR 分组 | 父图数 | 原图减低清 TC 点 | 提分／损分 |", "| --- | ---: | ---: | ---: |"])
    for key, label in (("confident_agreement", "原图高置信且两路一致"), ("source_low_confidence", "原图置信不足")):
        row = quality["by_frozen_ocr_reason"][key]
        lines.append(f"| {label} | {row['n']} | {row['delta_pp']:+.2f} | {row['gain']}／{row['loss']} |")
    lines.extend(["", "本轮提供人标词框。定长计时包含图像处理和生成。"
                  "提分比例只覆盖这批高源像素余量的未触发图。各预测组之间的效果仍需触发样本。", "",
                  "[配对结果和逐图计分](report.json) · [实际请求](../requests.jsonl)"])
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"EST-VQA nontrigger source delta {primary['delta_pp']:+.2f} TC, {primary['gain']}/16 missed gains", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("run-dir", "manifest", "panel", "metric-source", "witness"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    make_report(*(path.resolve(strict=True) for path in (args.run_dir, args.manifest, args.panel, args.metric_source, args.witness)))


if __name__ == "__main__":
    main()
