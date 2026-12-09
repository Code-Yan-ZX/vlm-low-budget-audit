"""Audit and score reciprocal target-area source swaps on independent ST-VQA."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.operational_report import load_rows, require
from scripts.rres_roi_readout.stroke_band_replay import summary as matched_quota_summary
from scripts.rres_roi_readout.stvqa_receiver_confirm_report import RESAMPLES, SEED, boot_means, bootstrap_cells, delta_stats
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source
from scripts.rres_roi_readout.stvqa_transfer_worker import has_reference_aliases


ARMS = NATIVE, UNIFORM, LOW, SOURCE, TARGET, SHAM, RESTORE, SHAM_RESTORE = (
    "native", "question_uniform118", "context_lowcrop", "context_sourcecrop", "stroke_blur", "sham_blur",
    "stroke_restore", "sham_restore",
)
CROPS = ARMS[2:]
BANDS = ("h06_09", "h09_12", "h12_24")
METRICS = ("anls", "anls_strict_boundary", "normalized_exact")
MIN_PRIMARY_PP, MAX_SHAM_PP, EPSILON = 5.0, 5.0, 1e-12
CONTRASTS = {
    "forward_sham_minus_target": (SHAM, TARGET), "reverse_target_minus_sham": (RESTORE, SHAM_RESTORE),
    "natural_source_minus_low": (SOURCE, LOW), "clean_source_minus_sham": (SOURCE, SHAM),
    "removed_source_minus_target": (SOURCE, TARGET), "remainder_target_minus_low": (TARGET, LOW),
    "recovered_target_minus_low": (RESTORE, LOW), "reverse_sham_minus_low": (SHAM_RESTORE, LOW),
    "unrecovered_source_minus_restore": (SOURCE, RESTORE), "source_minus_native": (SOURCE, NATIVE),
    "source_minus_uniform118": (SOURCE, UNIFORM), "uniform118_minus_native": (UNIFORM, NATIVE),
}
ARM_LABELS = dict(zip(ARMS, ("原生整图", "统一请求面积 +18% 的整图", "实际低清裁图 L", "原图裁图 S",
                            "在 S 替换目标为 L", "在 S 替换等剂量邻区", "在 L 恢复目标为 S", "在 L 恢复等剂量邻区"), strict=True))


def audit(prep, run, ocr, metric_source=None):
    from scripts.rres_roi_readout.stroke_actual_transfer_worker import (
        MODEL_IDENTITY, SECONDS, STUDY, arm_order, audit_item, load_inputs,
    )

    items, panel, expected = load_inputs(prep, run)
    gate_ids = panel["gate_ids"]
    counts = {"gate": len(gate_ids) * len(ARMS), "qa": len(items) * len(ARMS), "timing": 0}
    digest = verify_freeze(run)
    bindings = read(run / "freeze.json")["files"]
    current = {Path(row["path"]).resolve(): row.get("sha256") for row in bindings}
    snapshot = run / "snapshot"
    score_path = metric_source if metric_source is not None else snapshot / "metric/source.json"
    metric = load_metric_source(score_path, bindings)
    state, stage, runtime = (read(run / f"{name}.json") for name in ("status", "stage", "runtime"))
    reference_path = snapshot / "runtime_reference.json"
    reference = read(reference_path)
    manifest = prep / "manifest.json"
    panel_file = run / "panel.json"
    preflight = run / "preflight.json"
    elapsed = state["post_load_seconds"]
    required_paths = (manifest, panel_file, preflight, run / "stage.json", reference_path, score_path)
    require(all(current.get(path) == sha(path) for path in required_paths),
            "The run freeze omits a necessary roster, protocol, or scoring dependency")
    manifest_data = read(manifest)
    require(manifest_data["outcome_exposure"] == "previously_unanswered_in_project"
            and manifest_data["uniform_baseline_unconditional"] is True,
            "The terminal report requires separately enrolled parents and unconditional +18% baseline")
    require(state["stage"] == "complete" and state["counts"] == counts and state["expected_counts"] == counts
            and state["freeze_sha256"] == digest and state["gate_ids"] == gate_ids
            and state["study_kind"] == runtime["study_kind"] == STUDY
            and read(panel_file) == panel and state["panel_sha256"] == stage["panel_sha256"] == sha(panel_file)
            and stage["training"] is False and runtime["training"] is False and stage["expected_counts"] == counts
            and 0 < elapsed <= SECONDS and isfinite(elapsed)
            and read(run / "gpu_gates.json") == {"passed": True, "gate_ids": gate_ids, "count": counts["gate"]},
            "The terminal run, verified gates, or registered request counts differ")
    require(stage["preflight_sha256"] == runtime["worker_preflight_sha256"] == sha(preflight)
            and stage["runtime_reference_sha256"] == runtime["reference_runtime_sha256"] == sha(reference_path)
            and all(runtime[key] == reference[key] for key in MODEL_IDENTITY),
            "The live model or decode configuration differs from the frozen lineage")

    ledger = run / "requests.jsonl"
    rows = load_rows(ledger)
    required = [(kind, uid, arm, None) for kind, roster in (("gate", gate_ids), ("qa", items))
                for uid in roster for arm in arm_order(uid, kind)]
    require(list(rows) == required, "The request grid is incomplete or the registered order changed")
    qa = {}
    for kind, roster in (("gate", gate_ids), ("qa", items)):
        for uid in roster:
            family = {arm: rows[kind, uid, arm, None] for arm in ARMS}
            audit_item(items[uid], family, expected[uid], kind)
            if kind == "qa":
                qa[uid] = family
    output_fields = ("answer", "token_ids", "generated_tokens", "truncated")
    replays = {arm: sum(all(rows["gate", uid, arm, None][key] == qa[uid][arm][key] for key in output_fields)
                        for uid in gate_ids) for arm in ARMS}
    require(replays[NATIVE] == len(gate_ids), "Native gate does not replay the actual QA output")

    ocr_digest = verify_freeze(ocr)
    ocr_path, ocr_summary = ocr / "predictions.json", ocr / "report.json"
    ocr_prediction, result = read(ocr_path), read(ocr_summary)
    ocr_rows = {row["id"]: row for row in result["rows"]}
    require(stage["ocr_freeze_sha256"] == ocr_digest and current.get(ocr_path) == sha(ocr_path)
            and current.get(ocr_summary) == sha(ocr_summary) and result["prediction_sha256"] == sha(ocr_path)
            and ocr_prediction["prep_manifest_sha256"] == sha(manifest)
            and ocr_prediction["prep_freeze_sha256"] == verify_freeze(prep) and ocr_prediction["gpu_requests"] == 0
            and len(ocr_rows) == len(result["rows"]) == result["parents"] == len(items) and set(ocr_rows) == set(items)
            and all(ocr_rows[uid]["parent"] == item["parent"] and ocr_rows[uid]["reference"] == item["gold"]
                    for uid, item in items.items()), "OCR result and runtime panel differ")
    proof = {"counts": counts, "run_freeze_sha256": digest, "audit_passed": True, "post_load_seconds": elapsed,
             "ledger_sha256": sha(ledger), "ocr_freeze_sha256": ocr_digest, "metric_sha256": sha(score_path),
             "manifest_sha256": sha(manifest), "gate_generation_replays": replays}
    return items, qa, ocr_rows, metric, proof


def scoring_rows(items, qa, ocr_rows):
    rows = []
    require(items.keys() == qa.keys() and (ocr_rows is None or items.keys() == ocr_rows.keys()), "Question roster differs")
    for uid, item in items.items():
        aliases = item["answers"]
        require(has_reference_aliases(item) and aliases == item["original_answer_aliases"],
                f"Missing published answer aliases at {uid}")
        require(set(qa[uid]) == set(ARMS) and item["height_band"] in BANDS, f"Invalid arms or height group at {uid}")
        answers = {arm: qa[uid][arm]["answer"] for arm in ARMS}
        exact_refs = {normalized_vote(alias) for alias in aliases}
        row = {"id": uid, "parent": item["parent"], "question": item["question"], "reference_aliases": aliases,
               "word_annotation": item["gold"], "predictions": answers, "height_band": item["height_band"],
               "glyph_height_native": item["glyph_height_native"], "intervention": item["stroke_filter"],
               "anls": {arm: anls(answer, aliases) for arm, answer in answers.items()},
               "anls_strict_boundary": {arm: anls(answer, aliases, include_half=False) for arm, answer in answers.items()},
               "normalized_exact": {arm: normalized_vote(answer) in exact_refs for arm, answer in answers.items()},
               "visual_k": {arm: qa[uid][arm]["visual_k"] for arm in ARMS},
               "truncated": {arm: qa[uid][arm]["truncated"] for arm in ARMS}}
        if ocr_rows is not None:
            row["ocr"] = ocr_rows[uid]
        rows.append(row)
    require(rows and len({row["parent"] for row in rows}) == len(rows), "Expected one original question per parent")
    return rows


def summarize(rows, metric):
    cells = bootstrap_cells(rows)
    vector = {arm: np.array([row[metric][arm] for row in rows], dtype=float) for arm in ARMS}
    comparison = {name: delta_stats(vector[left] - vector[right], boot_means(vector[left] - vector[right], cells))
                  for name, (left, right) in CONTRASTS.items()}
    d = vector[SOURCE] - vector[LOW]
    r = vector[SOURCE] - vector[TARGET]
    natural_up = d > EPSILON
    forward_up = vector[SHAM] - vector[TARGET] > EPSILON
    reverse_up = vector[RESTORE] - vector[SHAM_RESTORE] > EPSILON
    gains = np.maximum(d, 0)
    erased = np.minimum(gains, np.maximum(r, 0))
    signed_half = r - d / 2
    capped_half = erased - gains / 2
    draw_gain = boot_means(gains, cells)
    shares = boot_means(erased, cells)[draw_gain > EPSILON] / draw_gain[draw_gain > EPSILON]
    share = float(erased.sum() / gains.sum()) if gains.sum() > EPSILON else None
    natural = comparison["natural_source_minus_low"]
    signed = delta_stats(signed_half, boot_means(signed_half, cells))
    capped = delta_stats(capped_half, boot_means(capped_half, cells))
    stats = {"natural_source_positive": int(natural_up.sum()),
             "natural_gain_diminished": int(np.count_nonzero(natural_up & (r > EPSILON))),
             "natural_gain_erased": int(np.count_nonzero(natural_up & (vector[TARGET] <= vector[LOW] + EPSILON))),
             "target_removed_gain_where_natural_not_positive": int(np.count_nonzero(~natural_up & (r > EPSILON))),
             "target_only_restoration_diminished_error_on_natural_gains": int(np.count_nonzero(natural_up & (vector[RESTORE] > vector[LOW] + EPSILON))),
             "target_only_restoration_reaches_source_on_natural_gains": int(np.count_nonzero(natural_up & (vector[RESTORE] + EPSILON >= vector[SOURCE]))),
             "forward_positive": int(forward_up.sum()), "reverse_positive": int(reverse_up.sum()),
             "both_directions_positive": int(np.count_nonzero(forward_up & reverse_up)),
             "signed_localized_half_contrast": signed, "capped_positive_localized_half_contrast": capped,
             "signed_half_claim_passed": natural["delta_pp"] > EPSILON and signed["ci95_pp"][0] > EPSILON,
             "capped_half_positive_claim_passed": share is not None and capped["ci95_pp"][0] > EPSILON,
             "capped_share_positive_natural_gain": share, "capped_share_ci95_conditional_on_gain":
             np.quantile(shares, [.025, .975]).tolist() if len(shares) else None,
             "share_bootstrap_replicates_with_positive_gain": len(shares)}
    return {"by_arm_pct": {arm: float(scores.mean() * 100) for arm, scores in vector.items()},
            "comparisons": comparison, "localization": stats}


def predictions_replay(rows):
    forecasts = [dict(row["ocr"]["band_feature"], height_band=row["height_band"],
                      low_mean_ctc=row["ocr"]["low_mean_ctc"], source_minus_low=row["anls"][SOURCE] - row["anls"][LOW])
                 for row in rows if row["ocr"]["band_feature"] is not None]
    groups = {band: [entry for entry in forecasts if entry["height_band"] == band] for band in BANDS}
    return {"not_available": len(rows) - len(forecasts),
            "scope": "Both source pixels and known target used by band contrast; exploratory prediction at matched acquisition quota",
            "quota_fraction": 0.25, "all": matched_quota_summary(forecasts) if forecasts else None,
            "by_height_band": {band: matched_quota_summary(group) if group else None for band, group in groups.items()}}


def measure(items, qa, ocr_rows=None):
    rows = scoring_rows(items, qa, ocr_rows)
    overall = {metric: summarize(rows, metric) for metric in METRICS}
    by_band = {}
    for band in BANDS:
        members = [row for row in rows if row["height_band"] == band]
        by_band[band] = {"parents": len(members), **{metric: summarize(members, metric)
                                                        for metric in METRICS if members}}
    comparisons = overall["anls"]["comparisons"]
    primary, natural, clean, reverse = (comparisons[name] for name in
        ("forward_sham_minus_target", "natural_source_minus_low", "clean_source_minus_sham", "reverse_target_minus_sham"))
    gate = {"forward_at_least_5_points_and_ci_positive": primary["delta_pp"] >= MIN_PRIMARY_PP - EPSILON and primary["ci95_pp"][0] > 0,
            "natural_source_gain_positive": natural["delta_pp"] > EPSILON,
            "absolute_clean_source_minus_sham_at_most_5_points": abs(clean["delta_pp"]) <= MAX_SHAM_PP + EPSILON}
    return {"parents": len(rows), "by_metric": overall, "by_band": by_band, "advance": all(gate.values()),
            "forward_gate": gate, "reverse_ci_positive": reverse["ci95_pp"][0] > 0,
            "both_directions_supported": all(gate.values()) and reverse["ci95_pp"][0] > 0,
            "visual_k": {arm: {"median": median(row["visual_k"][arm] for row in rows),
                               "range": [min(row["visual_k"][arm] for row in rows), max(row["visual_k"][arm] for row in rows)]}
                         for arm in ARMS},
            "truncation_count": {arm: sum(row["truncated"][arm] for row in rows) for arm in ARMS},
            "score_bootstrap": {"seed": SEED, "replicates": RESAMPLES, "scheme": "paired parents within fixed height strata"},
            "band_prediction_replay": predictions_replay(rows) if ocr_rows is not None else None,
            "uniform118_trigger": "always upsample; separate from the text-conditioned historical rule", "rows": rows}


def markdown(report):
    q = report["quality"]
    primary = q["by_metric"]["anls"]
    lines = ["# ST-VQA 实际低清目标互换", "",
             f"{q['parents']} 张此前未作答的 ST-VQA 父图完成八臂冻结问答。六条局部臂使用相同的上下文和局部视觉 token。",
             "ANLS 主分析纳入相似度恰为 0.5 的答案，另保存严格端点和字面匹配。", "",
             "| 输入 | ANLS | 视觉 token 中位数 |", "| --- | ---: | ---: |"]
    for arm in ARMS:
        lines.append(f"| {ARM_LABELS[arm]} | {primary['by_arm_pct'][arm]:.2f} | {q['visual_k'][arm]['median']} |")
    lines.extend(["", "| 父图配对比较 | ANLS 点 | 95% 区间 | 正／负题数 |", "| --- | ---: | ---: | ---: |"])
    for name, (left, right) in CONTRASTS.items():
        stat = primary["comparisons"][name]
        lo, hi = stat["ci95_pp"]
        lines.append(f"| {ARM_LABELS[left]} 减 {ARM_LABELS[right]} | {stat['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {stat['gain']}／{stat['loss']} |")
    local = primary["localization"]
    lines.extend(["", f"自然原图提分共 {local['natural_source_positive']} 题，其中 {local['natural_gain_diminished']} 题的收益在目标替换后减少，"
                  f"{local['natural_gain_erased']} 题的收益消失。正、逆两个位置对照均提分的题数为 {local['both_directions_positive']}。",
                  f"正向预定门槛{'通过' if q['advance'] else '未通过'}。逆向位置对照的区间下界"
                  f"{'大于零' if q['reverse_ci_positive'] else '未大于零'}。", ""])
    if report.get("ocr") is not None:
        tight = report["ocr"]["measures"]["tight_target"]
        lines.extend([f"固定 PP-OCRv4 在紧词框核验了 {tight['forward_witness']} 道正向文字损失题和 "
                      f"{tight['reverse_witness']} 道逆向文字恢复题。实际 RGB 剂量最大相对差 "
                      f"{report['ocr']['maximum_actual_rms_gap'] * 100:.2f}%。", ""])
    lines.extend([
                  "[逐题分数、字高分层与像素收据](report.json) · [逐请求账本](../requests.jsonl)", ""])
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("prep-dir", "run-dir", "ocr-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--metric-source", type=Path)
    args = parser.parse_args()
    prep, run, ocr = (path.resolve(strict=True) for path in (args.prep_dir, args.run_dir, args.ocr_dir))
    metric_source = args.metric_source.resolve(strict=True) if args.metric_source else None
    output = run / "analysis/report.json"
    if output.exists() or output.with_suffix(".md").exists():
        raise FileExistsError(f"Preserving {output}")
    items, qa, ocr_rows, metric, proof = audit(prep, run, ocr, metric_source)
    ocr_summary = read(ocr / "report.json")
    result = {"scope": "Independent ST-VQA original questions with reciprocal region pixel swaps",
              "training": False, "audit": proof, "metric": metric, "quality": measure(items, qa, ocr_rows),
              "ocr": {key: ocr_summary[key] for key in ("measures", "maximum_actual_rms_gap")}}
    save(output, result)
    output.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print({"advance": result["quality"]["advance"], "path": str(output)}, flush=True)


if __name__ == "__main__":
    main()
