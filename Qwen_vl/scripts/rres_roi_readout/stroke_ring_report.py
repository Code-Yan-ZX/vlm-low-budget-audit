"""Score the registered word-ring assay after checking the full real request ledger."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.operational_report import load_rows, require
from scripts.rres_roi_readout.stroke_filter_worker import MODEL_IDENTITY
from scripts.rres_roi_readout.stroke_ring_ocr import ANCHORS, ARMS, CORE_AND_FAR, EXPOSURE, INSIDE, LOW, NEAR, OUTSIDE, SOURCE
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source
from scripts.rres_roi_readout.stvqa_transfer_worker import has_reference_aliases


OLD_RUN = "stroke_actual_transfer_final_replay_20261202"
OLD_RUN_SHA = "46157f5013530b9b2a4699a8045ef42c76768a6536740fe3776de32fd1f623ff"
OLD_METRIC = ("answer", "token_ids", "generated_tokens", "truncated")
OLD_INPUT = ("source_sha256", "input_ids_sha256", "attention_mask_sha256", "rendered_prompt_sha256",
             "prompt_sha256", "view_rgb_sha256", "context_patch_sha256", "crop_patch_sha256", "image_grid_thw",
             "visual_k", "prefill_position_ids_sha256", "prefill_cache_position_sha256", "rope_deltas_sha256")
EPSILON = 1e-12


def audit(prep, run, ocr, metric_path=None):
    from scripts.rres_roi_readout.stroke_ring_worker import SECONDS, STUDY, arm_order, audit_item, load_inputs

    items, panel, expected = load_inputs(prep, run)
    gate_ids = panel["gate_ids"]
    counts = {"gate": 12, "qa": 36, "timing": 0}
    freeze = verify_freeze(run)
    bindings = read(run / "freeze.json")["files"]
    bound = {Path(row["path"]).resolve(): row.get("sha256") for row in bindings}
    state, stage, runtime = (read(run / f"{name}.json") for name in ("status", "stage", "runtime"))
    manifest, panel_file, preflight = prep / "manifest.json", run / "panel.json", run / "preflight.json"
    ref_runtime_path = run / "snapshot/runtime_reference.json"
    historic = prep.parent / OLD_RUN
    historic_report, historic_requests = historic / "analysis/report.json", historic / "requests.jsonl"
    ocr_path, ocr_report = ocr / "predictions.json", ocr / "report.json"
    ocr_data, ocr_result = read(ocr_path), read(ocr_report)
    ocr_freeze = verify_freeze(ocr)
    source_freeze = verify_freeze(prep)
    metric_path = metric_path or run / "snapshot/metric/source.json"
    metric = load_metric_source(metric_path, bindings)
    required_files = (manifest, panel_file, preflight, run / "stage.json", ref_runtime_path,
                      historic_report, historic_requests, ocr_path, ocr_report)
    require(all(bound.get(path) == sha(path) for path in required_files),
            "Ring freeze omits an input, OCR record or historical anchor")
    require(len(items) == 3 and len(gate_ids) == 1 and set(ARMS) == set(panel["arms"])
            and read(manifest)["outcome_exposure"] == EXPOSURE, "Expected 3 selected development witnesses and 12 arms")
    require(state["stage"] == "complete" and state["counts"] == counts and state["expected_counts"] == counts
            and stage["expected_counts"] == counts and state["freeze_sha256"] == freeze
            and state["gate_ids"] == gate_ids and read(panel_file) == panel
            and state["panel_sha256"] == stage["panel_sha256"] == sha(panel_file)
            and state["study_kind"] == runtime["study_kind"] == STUDY
            and stage["training"] is False and runtime["training"] is False
            and isfinite(state["post_load_seconds"]) and 0 < state["post_load_seconds"] <= SECONDS
            and read(run / "gpu_gates.json") == {"passed": True, "gate_ids": gate_ids, "count": counts["gate"]},
            "Ring completion, request counts, or gate receipt differ from the plan")
    reference = read(ref_runtime_path)
    require(stage["preflight_sha256"] == runtime["worker_preflight_sha256"] == sha(preflight)
            and stage["runtime_reference_sha256"] == runtime["reference_runtime_sha256"] == sha(ref_runtime_path)
            and all(runtime[key] == reference[key] for key in MODEL_IDENTITY), "Live checkpoint or decode changed")

    old_report = read(historic_report)
    positive = {row["id"] for row in old_report["quality"]["rows"] if row["anls"][SOURCE] > row["anls"][LOW]}
    require(verify_freeze(historic) == OLD_RUN_SHA and old_report["audit"]["run_freeze_sha256"] == OLD_RUN_SHA
            and sha(historic_requests) == old_report["audit"]["ledger_sha256"] and positive == set(items),
            "The case subset must be exactly the prior natural source gains")
    old_rows = load_rows(historic_requests)
    ledger = run / "requests.jsonl"
    rows = load_rows(ledger)
    required = [(kind, uid, arm, None) for kind, roster in (("gate", gate_ids), ("qa", items))
                for uid in roster for arm in arm_order(uid, kind)]
    require(list(rows) == required, "Ring ledger has missing, extra or unordered requests")
    for kind, roster in (("gate", gate_ids), ("qa", items)):
        for uid in roster:
            audit_item(items[uid], {arm: rows[kind, uid, arm, None] for arm in ARMS}, expected[uid], kind)
    qa = {uid: {arm: rows["qa", uid, arm, None] for arm in ARMS} for uid in items}
    for uid in gate_ids:
        for arm in ARMS:
            require(all(rows["gate", uid, arm, None][key] == qa[uid][arm][key] for key in OLD_METRIC + OLD_INPUT),
                    f"Real gate failed to replay at {uid}/{arm}")
    for uid in items:
        for arm in ANCHORS:
            previous = old_rows["qa", uid, arm, None]
            require(all(previous[key] == qa[uid][arm][key] for key in OLD_METRIC + OLD_INPUT),
                    f"Historical anchor failed exact RGB, token, position or output replay at {uid}/{arm}")

    ocr_rows = {row["id"]: row for row in ocr_result["rows"]}
    measured = {row["id"]: row for row in ocr_data["rows"]}
    require(ocr_data["scope"] == EXPOSURE and stage["ocr_freeze_sha256"] == ocr_freeze
            and ocr_data["prep_freeze_sha256"] == source_freeze == panel["source_freeze_sha256"]
            and ocr_data["prep_manifest_sha256"] == sha(manifest) and ocr_result["prediction_sha256"] == sha(ocr_path)
            and ocr_data["gpu_requests"] == 0 and ocr_data["ocr_requests"] == 72 and ocr_result["parents"] == len(items)
            and len(ocr_result["rows"]) == len(ocr_data["rows"]) == len(items)
            and set(ocr_rows) == set(measured) == set(items)
            and all(ocr_rows[uid]["parent"] == item["parent"] and ocr_rows[uid]["reference"] == item["gold"]
                    for uid, item in items.items()), "Frozen OCR and real ring input panel differ")
    proof = {"counts": counts, "run_freeze_sha256": freeze, "manifest_sha256": sha(manifest),
             "ledger_sha256": sha(ledger), "ocr_freeze_sha256": ocr_freeze, "historical_run_sha256": OLD_RUN_SHA,
             "historical_anchor_input_output_exact": len(ANCHORS) * len(items), "gate_input_output_exact": len(ARMS),
             "runtime_seconds": state["post_load_seconds"]}
    return items, qa, ocr_rows, measured, metric, proof


def characterize(anls_by_arm):
    v = anls_by_arm
    require(v[SOURCE] > v[LOW] + EPSILON, "Known low/source scoring advantage failed to replay")
    reached = {arm: score + EPSILON >= v[SOURCE] for arm, score in v.items()}
    near, far = reached[NEAR], reached[OUTSIDE[4]]
    if near and far:
        category = "near_and_far_each_reach_source"
    elif near:
        category = "near_reaches_source_far_does_not"
    elif far:
        category = "far_reaches_source_near_does_not"
    elif reached[OUTSIDE[0]]:
        category = "near_and_far_combined_reach_source"
    else:
        category = "remainder_anchor_does_not_reach_source"
    return {"near_far_pattern": category, "reaches_source": reached,
            "near_minus_low_pp": 100 * (v[NEAR] - v[LOW]),
            "far_minus_low_pp": 100 * (v[OUTSIDE[4]] - v[LOW]),
            "full_minus_core_and_far_pp": 100 * (v[SOURCE] - v[CORE_AND_FAR]),
            "first_inside_radius_reaching_source": next((radius for radius, arm in INSIDE.items() if reached[arm]), None),
            "first_outside_radius_below_source": next((radius for radius, arm in OUTSIDE.items() if not reached[arm]), None)}


def result_rows(items, qa, ocr_rows, measured):
    results = []
    for uid, item in items.items():
        expected = item["answers"]
        require(has_reference_aliases(item) and expected == item["original_answer_aliases"],
                f"Published references changed at {uid}")
        guesses = {arm: qa[uid][arm]["answer"] for arm in ARMS}
        aliases = {normalized_vote(answer) for answer in expected}
        scores = {arm: anls(guess, expected) for arm, guess in guesses.items()}
        results.append({"id": uid, "parent": item["parent"], "reference_aliases": expected,
                        "height_band": item["height_band"], "answers": guesses, "anls": scores,
                        "anls_strict_boundary": {arm: anls(guess, expected, include_half=False) for arm, guess in guesses.items()},
                        "normalized_exact": {arm: normalized_vote(guess) in aliases for arm, guess in guesses.items()},
                        "visual_k": {arm: qa[uid][arm]["visual_k"] for arm in ARMS},
                        "case_diagnostic": characterize(scores), "ocr_exact": ocr_rows[uid]["exact"],
                        "regions_xyxy": measured[uid]["regions_xyxy"], "pixels": measured[uid]["pixel_audit"]})
    return results


def markdown(rows):
    labels = {
        "near_and_far_each_reach_source": "近环、远区各自达到原图分数",
        "near_reaches_source_far_does_not": "近环单独达到原图分数",
        "far_reaches_source_near_does_not": "远区单独达到原图分数",
        "near_and_far_combined_reach_source": "近环合远区达到原图分数",
        "remainder_anchor_does_not_reach_source": "词框外锚点未达到原图分数",
    }
    lines = ["# ST-VQA 词框环带的像素来源诊断", "",
             "前轮问答结束后选出的 3 个原图提分案例。保持词框、全局上下文、提示与实际视觉预算，"
             "只替换裁框内事先登记的像素来源。分数为 ANLS ×100，按个案解释。", "",
             "| 按原图像素恢复的范围 | 第一例 | 第二例 | 第三例 |",
             "| --- | ---: | ---: | ---: |"]
    arm_labels = {LOW: "无，使用原低清", SOURCE: "完整同框原图", NEAR: "仅 0–4 像素近环",
                  CORE_AND_FAR: "词框和远区，近环保持低清"}
    arm_labels.update({arm: f"距词框 {radius} 像素的扩框内" for radius, arm in INSIDE.items()})
    arm_labels.update({arm: f"距词框 {radius} 像素的扩框外" for radius, arm in OUTSIDE.items()})
    for arm in ARMS:
        lines.append("| " + arm_labels[arm] + " | " + " | ".join(f"{row['anls'][arm] * 100:.2f}" for row in rows) + " |")
    lines.extend(["", "| 个案 | 达到完整原图 ANLS 的布局 | 紧框 OCR 读对近环条件／远区条件 |",
                  "| --- | --- | --- |"])
    for row in rows:
        exact = row["ocr_exact"]["tight_target"]
        reads = "／".join("是" if exact[arm] else "否" for arm in (NEAR, OUTSIDE[4]))
        lines.append(f"| {row['id']} | {labels[row['case_diagnostic']['near_far_pattern']]} | {reads} |")
    lines.extend(["", "[逐题文本、严格端点、OCR 与像素审计](report.json) · [真实问答账本](../requests.jsonl)", ""])
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("prep-dir", "run-dir", "ocr-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--metric-source", type=Path)
    args = parser.parse_args()
    prep, run, ocr = (path.resolve(strict=True) for path in (args.prep_dir, args.run_dir, args.ocr_dir))
    output = run / "analysis/report.json"
    if output.exists() or output.with_suffix(".md").exists():
        raise FileExistsError(f"Preserving existing outcome evidence: {output}")
    metric_path = args.metric_source.resolve(strict=True) if args.metric_source else None
    items, qa, ocr_rows, measured, metric, proof = audit(prep, run, ocr, metric_path)
    results = result_rows(items, qa, ocr_rows, measured)
    save(output, {"scope": EXPOSURE, "training": False, "metric": metric, "audit": proof, "rows": results})
    output.with_suffix(".md").write_text(markdown(results), encoding="utf-8")
    print({"parents": len(results), "historical_anchor_replays": proof["historical_anchor_input_output_exact"],
           "report": str(output)}, flush=True)


if __name__ == "__main__":
    main()
