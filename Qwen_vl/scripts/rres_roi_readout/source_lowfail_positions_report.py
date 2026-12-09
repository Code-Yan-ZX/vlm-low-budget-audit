"""Audit the frozen 2×2 source restoration and score exact recovery paths."""

from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean, median

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_report as first
from scripts.rres_roi_readout.operational_report import LOW, SOURCE, load_rows, require
from scripts.rres_roi_readout.stroke_filter_ocr import open_crop
from scripts.rres_roi_readout.stroke_ring_grid_report import grid_closure
from scripts.rres_roi_readout.stroke_ring_ocr import mask_for
from scripts.rres_roi_readout.stroke_ring_report import OLD_INPUT, OLD_METRIC
from scripts.rres_roi_readout.stvqa_paired_field_worker import MODEL_IDENTITY
from scripts.rres_roi_readout.stvqa_receiver_confirm_report import RESAMPLES, SEED, boot_means, bootstrap_cells, delta_stats
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source


INSIDE, OUTSIDE = "source_inside_merge_closure", "source_outside_merge_closure"
ARMS = (LOW, SOURCE, INSIDE, OUTSIDE)
LABELS = {LOW: "全部实际低清", SOURCE: "完整原图", INSIDE: "只补目标单元", OUTSIDE: "只补外围"}
METRICS = ("anls", "normalized_exact", "anls_strict_boundary")
PAIRS = ((SOURCE, LOW), (INSIDE, LOW), (OUTSIDE, LOW), (INSIDE, OUTSIDE), (SOURCE, INSIDE), (SOURCE, OUTSIDE))
PATHS = {(True, False): "target_only", (False, True): "exterior_only",
         (True, True): "either_suffices", (False, False): "both_needed_for_tested_inputs"}
PATH_LABELS = {"target_only": "仅目标恢复", "exterior_only": "仅外围恢复", "either_suffices": "任一处单独即可",
               "both_needed_for_tested_inputs": "两处单独均未恢复"}


def prior_anchors(prep, stage, bound):
    archive = Path(stage["archive_run"]).resolve(strict=True)
    historical_report, historical_ledger = (archive / name for name in ("analysis/report.json", "requests.jsonl"))
    dependencies = (historical_report, historical_ledger, archive / "freeze.json", archive / "runtime.json")
    require(all(bound.get(path) == sha(path) for path in dependencies), "Position freeze omits the prior anchor evidence")
    historical_pin = verify_freeze(archive)
    archived = read(historical_report)
    require(archived["audit"]["run_freeze_sha256"] == historical_pin
            and archived["audit"]["ledger_sha256"] == stage["archive_requests_sha256"] == sha(historical_ledger),
            "The bound anchor run, ledger and its report disagree")
    prep_source = read(prep / "manifest.json")
    original = Path(prep_source["source_manifest_path"]).resolve(strict=True)
    require(original.name == "manifest.json" and prep_source["source_manifest_sha256"] == sha(original)
            and prep_source["source_freeze_sha256"] == verify_freeze(original.parent),
            "Position preparation is outside the reviewed anchor cohort")
    prior_items, prior_qa, wrong, _, proof, minima = first.audit(original.parent, archive)
    require(proof["ledger_sha256"] == stage["archive_requests_sha256"], "Exact re-audit of the source stage disagrees")
    decisions = first.decision(first.score_rows(prior_items, prior_qa), wrong, minima)
    require(decisions == archived["decision"] and decisions["advance_position_comparison"],
            "The predeclared source repair supply gate was not passed")
    prior_rows = {row["id"]: row for row in prep_source["items"]}
    require(list(prior_rows) == list(prior_items) and len(prior_rows) == len(prep_source["items"]),
            "The position raster manifest does not cover the intact first-stage cohort")
    qualified = [uid for uid, item in prior_rows.items() if item["stroke_ring_grid"]["physics_qualified"]]
    exceptions = Counter(reason for item in prior_rows.values() for reason in item["stroke_ring_grid"]["qualification_exceptions"])
    return prior_items, prior_qa, wrong, decisions, qualified, exceptions, proof


def audit(prep, run, metric_path=None):
    from scripts.rres_roi_readout import source_lowfail_positions_worker as worker

    items, panel, expected = worker.load_inputs(prep, run)
    gate_ids, counts = panel["gate_ids"], panel["counts"]
    run_freeze = verify_freeze(run)
    bindings = read(run / "freeze.json")["files"]
    bound = {Path(stamp["path"]).resolve(): stamp.get("sha256") for stamp in bindings}
    manifest, panel_path, preflight = prep / "manifest.json", run / "panel.json", run / "preflight.json"
    stage_file, runtime_reference = run / "stage.json", run / "snapshot/runtime_reference.json"
    ledger = run / "requests.jsonl"
    deps = (manifest, prep / "freeze.json", panel_path, preflight, stage_file, runtime_reference)
    require(all(bound.get(path) == sha(path) for path in deps), "Position run is missing a frozen input")
    state, stage, runtime, reference = map(read, (run / "status.json", stage_file, run / "runtime.json", runtime_reference))
    metric = load_metric_source(metric_path or run / "snapshot/metric/source.json", bindings)
    require(set(ARMS) == set(panel["arms"]) and len(gate_ids) == 2 and panel["parents"] == len(items)
            and Counter(items[uid]["height_band"] for uid in gate_ids) == {band: 1 for band in first.HEIGHTS}
            and counts == {"gate": 2 * len(ARMS), "qa": len(items) * len(ARMS), "timing": 0}
            and panel["source_freeze_sha256"] == verify_freeze(prep) == stage["source_freeze_sha256"],
            "Position cohort, frozen preparation or gate assignments changed")
    require(state["stage"] == "complete" and state["counts"] == state["expected_counts"] == stage["expected_counts"] == counts
            and state["freeze_sha256"] == run_freeze and state["gate_ids"] == gate_ids and read(panel_path) == panel
            and state["panel_sha256"] == stage["panel_sha256"] == sha(panel_path)
            and panel["study_kind"] == state["study_kind"] == runtime["study_kind"] == worker.STUDY
            and stage["training"] is False and runtime["training"] is False and isfinite(state["post_load_seconds"])
            and 0 < state["post_load_seconds"] <= worker.SECONDS
            and stage["preflight_sha256"] == runtime["worker_preflight_sha256"] == sha(preflight)
            and stage["runtime_reference_sha256"] == runtime["reference_runtime_sha256"] == sha(runtime_reference)
            and all(runtime[key] == reference[key] for key in MODEL_IDENTITY)
            and read(run / "gpu_gates.json") == {"passed": True, "gate_ids": gate_ids, "count": counts["gate"]},
            "Position run did not complete on the same frozen runtime")
    prior_items, prior_qa, wrong, advancement, qualified, exceptions, old_proof = prior_anchors(prep, stage, bound)
    require(list(items) == qualified, "Every physically qualified source case must be run in frozen cohort order")
    for uid, item in items.items():
        parent = prior_items[uid]
        require(all(item[key] == parent[key] for key in ("parent", "raw", "layout", "height_band", "question", "prompt", "answers"))
                and all(item["arms"][arm] == parent["arms"][arm] for arm in (LOW, SOURCE)),
                f"The prior parent, source or actual-low anchor changed at {uid}")

    schedule = tuple(worker.request_schedule(items, panel))
    records = load_rows(ledger)
    require(list(records) == [(kind, uid, arm, None) for kind, uid, arm in schedule]
            and len(records) == counts["qa"] + counts["gate"], "Position ledger is incomplete, duplicated or reordered")
    for kind, roster in (("gate", gate_ids), ("qa", items)):
        for uid in roster:
            rows = {arm: records[kind, uid, arm, None] for arm in ARMS}
            worker.audit_rows(items[uid], rows, expected[uid], kind)
            for arm in (LOW, SOURCE):
                require(all(prior_qa[uid][arm][key] == rows[arm][key] for key in OLD_INPUT + OLD_METRIC),
                        f"The registered actual-low or full-source anchor did not replay exactly at {uid}/{arm}")
    qa = {uid: {arm: records["qa", uid, arm, None] for arm in ARMS} for uid in items}
    for uid in gate_ids:
        for arm in ARMS:
            require(all(records["gate", uid, arm, None][key] == qa[uid][arm][key] for key in OLD_INPUT + OLD_METRIC),
                    f"Input or generation replay differs for {uid}/{arm}")
    proof = {"counts": counts, "run_freeze_sha256": run_freeze, "manifest_sha256": sha(manifest), "ledger_sha256": sha(ledger),
             "archive_run_freeze_sha256": old_proof["run_freeze_sha256"], "archive_ledger_sha256": old_proof["ledger_sha256"],
             "archive_qa_anchor_input_output_exact": 2 * len(items), "archive_gate_anchor_input_output_exact": 2 * len(gate_ids),
             "gate_input_output_exact": counts["gate"], "runtime_seconds": state["post_load_seconds"],
             "eligibility": {"first_stage_parents": len(prior_items), "qualified_parents": len(items),
                             "low_wrong_ids_before_placement": wrong, "low_wrong_ids_after_geometry": [uid for uid in wrong if uid in items],
                             "repair_ids_before_placement": advancement["full_source_exact_repair_ids"],
                             "repair_ids_after_geometry": [uid for uid in advancement["full_source_exact_repair_ids"] if uid in items],
                             "geometry_exception_counts": exceptions}}
    return items, qa, prior_qa, metric, proof


def pixel_support(item, prep):
    grid, layout = item["stroke_ring_grid"], item["layout"]
    closure = grid_closure(layout["expanded_target_xyxy"], 28)
    core = layout["target_xyxy"]
    fit = layout["content_bounds_xyxy"]
    r4 = [core[0] - 4, core[1] - 4, core[2] + 4, core[3] + 4]
    effective = [max(closure[0], fit[0]), max(closure[1], fit[1]), min(closure[2], fit[2]), min(closure[3], fit[3])]
    annotation = grid["annotation_audit"]
    raw_evidence = grid["closure_audit"]["merge"]
    require(r4 == layout["expanded_target_xyxy"] and grid["closure_roi_xyxy"]["merge"] == closure
            and grid["effective_closure_roi_xyxy"]["merge"] == effective and not np.any(mask_for(r4) & ~mask_for(fit))
            and not grid["qualification_exceptions"] and not annotation["overlapping_protected_words"]
            and all(raw_evidence[key] is True for key in ("source_outside_closure_patch_rows_match_low",
                     "source_inside_closure_patch_rows_match_source", "complementary_patch_rows_exact", "signed_rgb_complement_exact")),
            f"Qualified cell geometry or CPU patch partition mismatch at {item['id']}")
    content, inside = mask_for(fit), mask_for(effective)
    masks = {LOW: np.zeros_like(content), SOURCE: content, INSIDE: inside, OUTSIDE: content & ~inside}
    arrays = {arm: np.asarray(open_crop(item["arms"][arm]["views"][1], prep)[0]) for arm in ARMS}
    delta = arrays[SOURCE].astype(np.int32) - arrays[LOW].astype(np.int32)
    energy = np.sum(delta * delta, axis=-1, dtype=np.int64)
    total = int(energy.sum())
    require(total and not np.any(energy[~content]) and np.any(energy[inside]) and np.any(energy[masks[OUTSIDE]]),
            f"Shared padding or actual source difference changed at {item['id']}")
    dose = {}
    for arm, mask in masks.items():
        require(np.array_equal(arrays[arm], np.where(mask[..., None], arrays[SOURCE], arrays[LOW])),
                f"Exact RGB source partition differs at {item['id']}/{arm}")
        squared = int(energy[mask].sum())
        dose[arm] = {"source_mask_pixels": int(mask.sum()), "source_different_pixels": int(np.count_nonzero(energy[mask])),
                     "source_low_delta_sum_squared_rgb": squared, "share_of_total_source_low_squared_difference": squared / total}
    require(dose == grid["arms"], f"Frozen dose receipt disagrees with exact RGB at {item['id']}")
    return {"word_xyxy": core, "expanded_word_xyxy": r4, "closure_xyxy": closure, "effective_closure_xyxy": effective,
            "context_annotations": annotation, "closure_patch_rows_zero_based": raw_evidence["closure_patch_rows_zero_based"],
            "arms": dose}


def result_rows(items, qa, old_qa, prep):
    output = []
    for uid, item in items.items():
        aliases = first.answers(item)
        predictions = {arm: qa[uid][arm]["answer"] for arm in ARMS}
        controls = {arm: old_qa[uid][arm]["answer"] for arm in (first.NATIVE, first.TOPIC)}
        output.append({"id": uid, "parent": item["parent"], "height_band": item["height_band"],
                       "word_annotation": item["gold"], "question": item["question"], "reference_aliases": aliases,
                       "predictions": predictions, "archived_whole_image_predictions": controls,
                       "archived_whole_image_exact": {arm: first.exact(pred, aliases) for arm, pred in controls.items()},
                       "anls": {arm: anls(pred, aliases) for arm, pred in predictions.items()},
                       "anls_strict_boundary": {arm: anls(pred, aliases, include_half=False) for arm, pred in predictions.items()},
                       "normalized_exact": {arm: first.exact(pred, aliases) for arm, pred in predictions.items()},
                       "visual_k": {arm: qa[uid][arm]["visual_k"] for arm in ARMS},
                       "truncated": {arm: qa[uid][arm]["truncated"] for arm in ARMS}, "pixel_support": pixel_support(item, prep)})
    return output


def summary(rows):
    if not rows:
        return {"parents": 0, "by_arm": {}, "effects": {}}
    cells = bootstrap_cells(rows)
    effects = {}
    for metric in METRICS:
        vectors = {arm: np.asarray([row[metric][arm] for row in rows], dtype=float) for arm in ARMS}
        contrasts = {f"{left}_minus_{right}": vectors[left] - vectors[right] for left, right in PAIRS}
        contrasts["joint_minus_additive_effects"] = vectors[SOURCE] - vectors[INSIDE] - vectors[OUTSIDE] + vectors[LOW]
        effects[metric] = {name: delta_stats(delta, boot_means(delta, cells)) for name, delta in contrasts.items()}
    arms = {}
    for arm in ARMS:
        tokens = [row["visual_k"][arm] for row in rows]
        arms[arm] = {"anls_pct": 100 * mean(row["anls"][arm] for row in rows),
                     "anls_strict_boundary_pct": 100 * mean(row["anls_strict_boundary"][arm] for row in rows),
                     "normalized_exact_correct": sum(row["normalized_exact"][arm] for row in rows),
                     "visual_k_range": [min(tokens), max(tokens)], "truncated": sum(row["truncated"][arm] for row in rows)}
    return {"parents": len(rows), "by_arm": arms, "effects": effects}


def repair_paths(rows, proof):
    types = {path: [] for path in PATHS.values()}
    harms, new_paths = ({arm: [] for arm in (SOURCE, INSIDE, OUTSIDE)}, {arm: [] for arm in (INSIDE, OUTSIDE)})
    repairs = []
    for row in rows:
        uid, exact = row["id"], row["normalized_exact"]
        if exact[LOW]:
            for arm in harms:
                if not exact[arm]:
                    harms[arm].append(uid)
        elif exact[SOURCE]:
            repairs.append(uid)
            types[PATHS[exact[INSIDE], exact[OUTSIDE]]].append(uid)
        else:
            for arm in new_paths:
                if exact[arm]:
                    new_paths[arm].append(uid)
    require(repairs == proof["eligibility"]["repair_ids_after_geometry"], "Exact replay changed the prior conditional rescue set")
    return {"full_source_repair_denominator": len(repairs), "canonical_exact_paths": types,
            "harm_to_already_correct": harms, "partial_arm_repairs_when_complete_source_does_not": new_paths}


def dose_summary(rows):
    if not rows:
        return {}
    annotation = [row["pixel_support"]["context_annotations"] for row in rows]
    return {"median_source_raster_fraction_of_actual_delta_energy": {
                arm: median(row["pixel_support"]["arms"][arm]["share_of_total_source_low_squared_difference"] for row in rows)
                for arm in (INSIDE, OUTSIDE)},
            "parents_with_other_annotated_words_in_exterior_crop": sum(bool(a["other_protected_words_outside_closure_in_crop"]) for a in annotation),
            "parents_with_same_target_label_elsewhere_in_photo": sum(bool(a["duplicate_target_annotations_outside_closure_in_photo"]) for a in annotation)}


def markdown(report):
    qual, paths = report["quality"], report["paths"]
    full, failure = qual["all"], qual["actual_low_wrong"]
    audit, eligible = report["audit"], report["audit"]["eligibility"]
    text = ["# ST-VQA 目标视觉单元与外围原图补采", "",
            f"{eligible['qualified_parents']}/{eligible['first_stage_parents']} 张首轮图满足位置比较的物理要求。"
            f"{audit['archive_qa_anchor_input_output_exact']} 条真实低清与完整原图问答逐条重放。"
            f"{audit['gate_input_output_exact']} 条同轮输入与输出门禁通过。", "",
            "| 取用原图的范围 | 全部题 ANLS × 100 | 全部题精确答对 | 低清错答题精确修复 |",
            "| --- | ---: | ---: | ---: |"]
    for arm in ARMS:
        scores = full["by_arm"][arm]
        fixes = failure["by_arm"].get(arm, {}).get("normalized_exact_correct", 0)
        text.append(f"| {LABELS[arm]} | {scores['anls_pct']:.2f} | {scores['normalized_exact_correct']}/{full['parents']} | "
                    f"{fixes}/{failure['parents']} |")
    text.extend(["", "| 配对 ANLS 差值 | 全部题，95% 父图区间 | 低清错答，95% 父图区间 |", "| --- | --- | --- |"])
    for left, right in PAIRS:
        key = f"{left}_minus_{right}"
        values = []
        for result in (full, failure):
            if not result["parents"]:
                values.append("无样本")
                continue
            stat = result["effects"]["anls"][key]
            lo, hi = stat["ci95_pp"]
            values.append(f"{stat['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        text.append(f"| {LABELS[left]} − {LABELS[right]} | " + " | ".join(values) + " |")
    text.extend(["", f"完整原图把低清错答变为精确正确的题在首轮有 {len(eligible['repair_ids_before_placement'])} 道。"
                 f"其中 {paths['full_source_repair_denominator']} 道满足位置比较资格。", "",
                 "| 精确恢复的条件 | 题数 |", "| --- | ---: |"])
    for key, values in paths["canonical_exact_paths"].items():
        text.append(f"| {PATH_LABELS[key]} | {len(values)} |")
    harm = paths["harm_to_already_correct"]
    new = paths["partial_arm_repairs_when_complete_source_does_not"]
    text.extend(["", f"目标单元与外围单独补采分别损害 {len(harm[INSIDE])} 与 {len(harm[OUTSIDE])} 道低清已答对题。"
                 f"在完整原图也答错的低清错答中，两臂分别答对 {len(new[INSIDE])} 与 {len(new[OUTSIDE])} 题。", "",
                 "两处取样保留的面积和实际像素差异不同。逐题报告保留这些差异，并记录外围的其他标注词及整图重复标注。"
                 "闭包外恢复是对固定视觉入口的充分性检验。视觉编码器在输入后仍可交换空间信息。", "",
                 "[逐题评分、交互、剂量和审计](report.json) · [真实问答账本](../requests.jsonl)", ""])
    return "\n".join(text)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--metric-source", type=Path)
    args = parser.parse_args()
    prep, run = (path.resolve(strict=True) for path in (args.prep_dir, args.run_dir))
    output = run / "analysis/report.json"
    if output.exists() or output.with_suffix(".md").exists():
        raise FileExistsError(f"Preserving terminal position evidence at {output}")
    items, qa, old, metric, proof = audit(prep, run, args.metric_source)
    rows = result_rows(items, qa, old, prep)
    wrong = [row for row in rows if not row["normalized_exact"][LOW]]
    repair = [row for row in wrong if row["normalized_exact"][SOURCE]]
    require([row["id"] for row in wrong] == proof["eligibility"]["low_wrong_ids_after_geometry"], "The actual-low cohort changed")
    report = {"scope": "st_vqa_source_resolution_2x2_in_physics_qualified_original_photos", "training": False,
              "metric": metric, "audit": proof, "paths": repair_paths(rows, proof),
              "quality": {"all": summary(rows), "actual_low_wrong": summary(wrong),
                          "actual_low_exact": summary([row for row in rows if row["normalized_exact"][LOW]]),
                          "by_height_band": {band: summary([row for row in rows if row["height_band"] == band]) for band in first.HEIGHTS},
                          "bootstrap": {"seed": SEED, "replicates": RESAMPLES, "unit": "parent within frozen height band"}},
              "dose": {"all": dose_summary(rows), "actual_low_wrong": dose_summary(wrong), "full_source_repairs": dose_summary(repair)},
              "rows": rows}
    save(output, report)
    output.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print({"parents": len(rows), "prior_anchor_replays": proof["archive_qa_anchor_input_output_exact"],
           "paths": {name: len(values) for name, values in report["paths"]["canonical_exact_paths"].items()}, "report": str(output)}, flush=True)


if __name__ == "__main__":
    main()
