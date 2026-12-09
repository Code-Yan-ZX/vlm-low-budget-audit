"""Audit and score the TextVQA target-word filtering experiment."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_auto_roi.analyze import exact
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.operational_report import has_ten_reference_votes, load_rows, require
from scripts.rres_roi_readout.stroke_filter_ocr import LOW, MAX_RMS_GAP, MIN_OCR_LOSS_PARENTS, SHAM, SOURCE, TARGET


NATIVE, UNIFORM = "native", "question_uniform118"
ARMS = (NATIVE, UNIFORM, LOW, SOURCE, TARGET, SHAM)
PRIMARY = (SHAM, TARGET)
PRIMARY_MIN_PP = 5.0
SHAM_MAX_PP = 5.0
CONTRASTS = (PRIMARY, (SOURCE, LOW), (SHAM, LOW), (SOURCE, SHAM), (SOURCE, TARGET), (TARGET, LOW),
             (SOURCE, NATIVE), (SOURCE, UNIFORM))


def audit_inputs(prep, run, ocr):
    from scripts.rres_roi_readout.stroke_filter_worker import MODEL_IDENTITY, SECONDS, STUDY, arm_order, audit_item, load_inputs

    items, panel, expected = load_inputs(prep, run)
    gate_ids = panel["gate_ids"]
    counts = {"gate": len(gate_ids) * len(ARMS), "qa": len(items) * len(ARMS), "timing": 0}
    freeze_digest = verify_freeze(run)
    state, stage, runtime = (read(run / f"{name}.json") for name in ("status", "stage", "runtime"))
    reference_path = run / "snapshot/runtime_reference.json"
    reference = read(reference_path)
    elapsed = state["post_load_seconds"]
    gate_receipt = read(run / "gpu_gates.json")
    require(state["stage"] == "complete" and state["counts"] == counts and state["expected_counts"] == counts
            and state["freeze_sha256"] == freeze_digest and state["gate_ids"] == gate_ids
            and isfinite(elapsed) and 0 < elapsed <= SECONDS
            and gate_receipt == {"passed": True, "gate_ids": gate_ids, "count": counts["gate"]},
            "GPU terminal state does not match the frozen panel")
    require(stage["training"] is False and runtime["training"] is False and stage["expected_counts"] == counts
            and state["study_kind"] == runtime["study_kind"] == STUDY
            and stage["preflight_sha256"] == runtime["worker_preflight_sha256"] == sha(run / "preflight.json")
            and stage["runtime_reference_sha256"] == runtime["reference_runtime_sha256"] == sha(reference_path)
            and all(runtime[key] == reference[key] for key in MODEL_IDENTITY),
            "Actual model, decode identity or CPU preflight differs from the run freeze")
    required = [(kind, uid, arm, None) for kind, roster in (("gate", gate_ids), ("qa", items))
                for uid in roster for arm in arm_order(uid, kind)]
    ledger = run / "requests.jsonl"
    rows = load_rows(ledger)
    require(list(rows) == required, "GPU ledger order or completeness differs from the frozen request grid")
    qa = {}
    for kind, roster in (("gate", gate_ids), ("qa", items)):
        for uid in roster:
            family = {arm: rows[kind, uid, arm, None] for arm in ARMS}
            audit_item(items[uid], family, expected[uid], kind)
            if kind == "qa":
                qa[uid] = family
    generation = ("answer", "token_ids", "generated_tokens", "truncated")
    replayed = {(uid, arm): all(rows["gate", uid, arm, None][field] == qa[uid][arm][field] for field in generation)
                for uid in gate_ids for arm in ARMS}
    require(all(replayed[uid, NATIVE] for uid in gate_ids), "Native gate output differs from deterministic QA replay")

    ocr_digest = verify_freeze(ocr)
    ocr_path = ocr / "predictions.json"
    ocr_predictions, ocr_report = read(ocr_path), read(ocr / "report.json")
    ocr_rows = {row["id"]: row for row in ocr_report["rows"]}
    require(ocr_predictions["prep_manifest_sha256"] == sha(prep / "manifest.json")
            and ocr_predictions["prep_freeze_sha256"] == verify_freeze(prep)
            and stage["ocr_freeze_sha256"] == ocr_digest and ocr_report["dose_ranges"]["relative_rms_gap"][1] <= MAX_RMS_GAP
            and ocr_predictions["gpu_requests"] == 0 and ocr_report["prediction_sha256"] == sha(ocr_path)
            and len(ocr_rows) == len(ocr_report["rows"]) == ocr_report["parents"] == len(items)
            and set(ocr_rows) == set(items), "OCR evidence does not match the model panel")
    require(all(ocr_rows[uid]["parent"] == item["parent"] and ocr_rows[uid]["reference"] == item["gold"]
                for uid, item in items.items()), "OCR parent or text target differs from the model panel")
    proof = {"ledger_sha256": sha(ledger), "counts": counts, "gate_ids": gate_ids, "freeze_sha256": freeze_digest,
             "prep_manifest_sha256": sha(prep / "manifest.json"), "ocr_freeze_sha256": ocr_digest,
             "ocr_prediction_sha256": sha(ocr_path), "post_load_seconds": elapsed,
             "actual_input_audit_passed": True, "gate_qa_exact_generation_replays": sum(replayed.values())}
    return items, qa, ocr_rows, ocr_report, proof


def frequency_interaction(rows):
    groups = {"ocr_loss": [], "other": []}
    for row in rows:
        target = "ocr_loss" if row["tight_ocr_loss"] else "other"
        v = row["consensus"]
        groups[target].append((v[SHAM], v[TARGET]))
    stats = {name: paired(*zip(*value)) if value else None for name, value in groups.items()}
    interaction = None
    if min(len(group) for group in groups.values()) >= MIN_OCR_LOSS_PARENTS:
        rng = np.random.default_rng(20261127)
        means = []
        bounds = []
        for values in groups.values():
            a, b = np.array(values).T
            delta = (a - b) * 100
            means.append(float(delta.mean()))
            bounds.append(delta[rng.integers(len(delta), size=(20_000, len(delta)))].mean(axis=1))
        interaction = {"delta_pp": means[0] - means[1],
                       "ci95_pp": np.quantile(bounds[0] - bounds[1], [.025, .975]).tolist()}
    return {**stats, "difference": interaction, "scope": "Descriptive stratification on OCR response to filtering"}


def measure(items, qa, ocr_rows, ocr_report):
    metric = official_metrics()
    rows = []
    for uid, item in items.items():
        require(has_ten_reference_votes(item), f"Missing ten original answer votes at {uid}")
        predicted = {arm: qa[uid][arm]["answer"] for arm in ARMS}
        rows.append({"id": uid, "parent": item["parent"], "question": item["question"], "gold": item["gold"],
                     "references": item["answers"], "answers": predicted, "glyph_height_native": item["glyph_height_native"],
                     "consensus": {arm: metric.score("TextVQA_VAL", answer, {"answers": item["answers"]})["raw_score"]
                                   for arm, answer in predicted.items()},
                     "literal": {arm: exact(answer) == exact(item["gold"]) for arm, answer in predicted.items()},
                     "visual_k": {arm: qa[uid][arm]["visual_k"] for arm in ARMS},
                     "truncated": {arm: qa[uid][arm]["truncated"] for arm in ARMS},
                     "tight_ocr_loss": ocr_rows[uid]["clean_and_sham_correct_target_wrong"]["tight_target"],
                     "intervention": item["stroke_filter"]})
    contrasts = {name: {f"{left}_minus_{right}": paired([row[name][left] for row in rows], [row[name][right] for row in rows])
                        for left, right in CONTRASTS} for name in ("consensus", "literal")}
    by_arm = {arm: {"consensus_pct": 100 * sum(row["consensus"][arm] for row in rows) / len(rows),
                    "literal_correct": sum(row["literal"][arm] for row in rows),
                    "visual_k_median": median(row["visual_k"][arm] for row in rows),
                    "truncated": sum(row["truncated"][arm] for row in rows)} for arm in ARMS}
    consensus = contrasts["consensus"]
    primary = consensus[f"{SHAM}_minus_{TARGET}"]
    losses = sum(row["tight_ocr_loss"] for row in rows)
    require(ocr_report["min_ocr_loss_parents"] == MIN_OCR_LOSS_PARENTS
            and ocr_report["ocr_adequate"] == (losses >= MIN_OCR_LOSS_PARENTS), "OCR threshold disagrees with its frozen rows")
    gate = {"sham_minus_target_at_least_5_points_with_ci_above_zero":
            primary["delta_pp"] >= PRIMARY_MIN_PP - 1e-9 and primary["ci95_pp"][0] > 1e-9,
            "sham_minus_low_positive": consensus[f"{SHAM}_minus_{LOW}"]["delta_pp"] > 1e-9,
            "abs_clean_minus_sham_at_most_5_points": abs(consensus[f"{SOURCE}_minus_{SHAM}"]["delta_pp"]) <= SHAM_MAX_PP + 1e-9,
            "tight_ocr_manipulation_adequate": ocr_report["ocr_adequate"]}
    return {"parents": len(rows), "metric_sources": metric.metadata, "by_arm": by_arm, "comparisons": contrasts,
            "ocr": ocr_report["measures"], "dose_ranges": ocr_report["dose_ranges"],
            "descriptive_ocr_interaction": frequency_interaction(rows),
            "advance": all(gate.values()), "gate": gate, "rows": rows}


def markdown(report):
    q, audit = report["quality"], report["audit"]
    lines = ["# TextVQA 目标字区域滤波诊断", "",
             f"{q['parents']} 张已接触父图完成 {audit['counts']['qa']} 次正式问答和 {audit['counts']['gate']} 次门禁。"
             "四条局部条件使用相同的问题、整图上下文、局部物理框和接收布局。模型权重冻结。", "",
             "| 条件 | 十票共识分 | 字面正确数 | 视觉 token 中位数 |",
             "| --- | ---: | ---: | ---: |"]
    for arm, record in q["by_arm"].items():
        lines.append(f"| `{arm}` | {record['consensus_pct']:.2f}% | {record['literal_correct']}/{q['parents']} | {record['visual_k_median']} |")
    lines.extend(["", "| 配对共识分 | 差值 pp | 95% 父图区间 pp | 提分／损分 |", "| --- | ---: | ---: | ---: |"])
    for label, result in q["comparisons"]["consensus"].items():
        lo, hi = result["ci95_pp"]
        lines.append(f"| `{label}` | {result['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {result['gain']}／{result['loss']} |")
    ocr = q["ocr"]["tight_target"]
    max_gap = q["dose_ranges"]["relative_rms_gap"][1] * 100
    lines.extend(["", f"固定 PP-OCRv4 在目标紧框中同时读对原图和邻区滤波、并在目标滤波后读错的父图有 "
                  f"{ocr['clean_and_sham_correct_target_wrong']}/{q['parents']} 张。",
                  f"按最终 RGB 复算，目标与邻区滤波的逐图 RMS 剂量最大相对差为 {max_gap:.2f}%。",
                  f"预定扩展条件{'全部满足' if q['advance'] else '未全部满足'}。该诊断用于解释给定目标词框的局部滤波效应。", "",
                  "[逐题结果与检查](report.json) · [真实请求](../requests.jsonl)", ""])
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("prep-dir", "run-dir", "ocr-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    prep, run, ocr = (path.resolve(strict=True) for path in (args.prep_dir, args.run_dir, args.ocr_dir))
    path = run / "analysis/report.json"
    if path.exists() or path.with_suffix(".md").exists():
        raise FileExistsError(f"Preserving {path}")
    items, qa, ocr_rows, ocr_report, proof = audit_inputs(prep, run, ocr)
    report = {"scope": "Controlled filtering of known word crops on previously answered TextVQA parents",
              "training": False, "audit": proof, "quality": measure(items, qa, ocr_rows, ocr_report)}
    save(path, report)
    path.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print({"advance": report["quality"]["advance"], "path": str(path)}, flush=True)


if __name__ == "__main__":
    main()
