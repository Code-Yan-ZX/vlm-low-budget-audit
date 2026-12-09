"""Audit and score the prospectively gated independent ST-VQA ring pilot."""

from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.operational_report import load_rows, require
from scripts.rres_roi_readout.stroke_filter_ocr import open_crop
from scripts.rres_roi_readout.stroke_ring_grid_report import grid_closure
from scripts.rres_roi_readout.stroke_ring_grid_support import intersects
from scripts.rres_roi_readout.stroke_ring_ocr import LOW, SOURCE, mask_for
from scripts.rres_roi_readout.stroke_ring_report import EPSILON, OLD_INPUT, OLD_METRIC
from scripts.rres_roi_readout.stvqa_paired_field_worker import MODEL_IDENTITY
from scripts.rres_roi_readout.stvqa_receiver_confirm_report import RESAMPLES, SEED, boot_means, bootstrap_cells, delta_stats
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import normalize as normalize_ocr
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source
from scripts.rres_roi_readout.stvqa_transfer_worker import has_reference_aliases


STUDY = "stvqa_stroke_ring_fresh_pilot_20261202"
EXPOSURE = "previously_unanswered_in_project"
PILOT = "cpu_stroke_ring_fresh_pilot_20261202"
BLIND = "cpu_stroke_ring_fresh_blind_20261202"
ARCHIVE = "stroke_ring_grid_witnesses_20261202"
ARCHIVE_FREEZE = "9cc0e7aab04aa385c3351e9221b9659e5118d1002d9a7a1bb2657cc1c2c047cd"
INSIDE, OUTSIDE, FAR = "stroke_restore", "stroke_blur", "source_outside_r4"
MERGE_IN, MERGE_OUT = "source_inside_merge_closure", "source_outside_merge_closure"
ARMS = (LOW, SOURCE, INSIDE, OUTSIDE, FAR, MERGE_IN, MERGE_OUT)
PRIMARY = f"{MERGE_OUT}_minus_{LOW}"
GROUPS = {"source_only": 4, "both": 8}
OCR_LABELS = {(True, False): "source_only", (True, True): "both", (False, True): "low_only", (False, False): "neither"}
BANDS = {"h06_09": 24, "h09_12": 16}
METRICS = ("anls", "anls_strict_boundary", "normalized_exact")
PAIRS = tuple((arm, LOW) for arm in ARMS if arm != LOW) + ((MERGE_OUT, SOURCE), (MERGE_OUT, FAR), (MERGE_OUT, MERGE_IN))


def classified_ocr(row):
    gold = normalize_ocr(row["gold"])
    exact = {region: {arm: row["ocr_readings"][region][arm]["normalized_text"] == gold for arm in (SOURCE, LOW)}
             for region in ("tight", "guard4")}
    groups = {region: OCR_LABELS[pair[SOURCE], pair[LOW]] for region, pair in exact.items()}
    require(groups == row["ocr_groups"], f"Frozen exact OCR assignment differs at {row['id']}")
    return {"exact": exact, "groups": groups}


def registered_geometry(row, prep):
    layout, geometry = row["layout"], row["merge_geometry"]
    left, top, right, bottom = closure = grid_closure(layout["expanded_target_xyxy"], 28)
    x0, y0, x1, y1 = layout["content_bounds_xyxy"]
    effective = [max(left, x0), max(top, y0), min(right, x1), min(bottom, y1)]
    protected = [word for word in layout["projected_neighbors"] if intersects(effective, word["protected_roi_xyxy"])]
    low, source = (np.asarray(open_crop(row["arms"][arm]["views"][1], prep)[0]) for arm in (LOW, SOURCE))
    changed = np.any(source != low, axis=-1)
    inside = int(np.count_nonzero(changed & mask_for(effective)))
    outside = int(np.count_nonzero(changed)) - inside
    admitted = inside > 0 and outside > 0 and not protected
    require(geometry == {"cell_side_px": 28, "closure_roi_xyxy": closure, "effective_closure_roi_xyxy": effective,
                         "changed_pixels_inside": inside, "changed_pixels_outside": outside,
                         "overlapping_protected_words": protected, "witness_geometry_pass": admitted},
            f"Frozen closure admission differs from the measured geometry at {row['id']}")
    return admitted


def cohort_check(prep, items):
    root = prep.parent
    blind, intake = root / BLIND, root / PILOT
    strata_path, merged_path = blind / "pilot_strata.json", blind / "merged_review.json"
    dependencies = {Path(row["path"]).resolve(): row.get("sha256") for row in read(prep / "freeze.json")["files"]}
    require(all(dependencies.get(path) == sha(path) for path in (strata_path, blind / "freeze.json")),
            "Prep freeze does not bind the fixed first-window OCR and blind cohort")
    blind_freeze = verify_freeze(blind)
    intake_freeze = verify_freeze(intake)
    strata, window = read(strata_path), read(intake / "intake.json")
    require(strata["pilot_freeze_sha256"] == intake_freeze and strata["blind_receipt_sha256"] == sha(merged_path)
            and strata["vlm_requests"] == window["vlm_requests"] == 0 and window["sealed_before_source_download"] is True
            and window["window_counts"] == BANDS and set(strata["primary_groups"]) == set(GROUPS),
            "Blind decisions and fixed 40-picture window differ from registration")
    candidate = {row["id"]: (band, row["parent"], row["reserve_rank"])
                 for band, rows in window["windows"].items() for row in rows}
    registered = {row["id"]: row for row in strata["items"]}
    require(len(candidate) == sum(BANDS.values()) and len(registered) == len(strata["items"])
            and all((row["height_band"], row["parent"], row["reserve_rank"]) == candidate[uid]
                    for uid, row in registered.items()), "Blind roster is outside the first forty candidates")
    ocr_strata = {uid: classified_ocr(row) for uid, row in registered.items()}
    eligible = {}
    for uid, row in registered.items():
        accepted = row["blind_referent"]["decision"] == "accept" and row["ring_has_changed_pixels_in_all_three_regions"]
        has_primary_group = ocr_strata[uid]["groups"]["tight"] in GROUPS
        require(row["eligible_for_primary_stratum"] == (accepted and has_primary_group), f"Blind eligibility differs at {uid}")
        if accepted and has_primary_group:
            eligible[uid] = row
    frozen_groups = {uid: ocr_strata[uid]["groups"]["tight"] for uid, row in eligible.items() if registered_geometry(row, prep)}
    require(list(items) == list(frozen_groups) and len({item["parent"] for item in items.values()}) == len(items),
            "Every eligible independent parent must appear once in frozen cohort order")
    group_counts = Counter(frozen_groups.values())
    require(set(group_counts) == set(GROUPS) and all(group_counts[key] >= minimum for key, minimum in GROUPS.items()),
            "Blind OCR strata fell below the registered execution minima")
    fixed = ("parent", "height_band", "reserve_rank", "layout", "question", "prompt", "gold", "answers",
             "original_answer_aliases", "ocr_groups", "ocr_readings", "merge_geometry")
    for uid, item in items.items():
        original = registered[uid]
        require(all(item[key] == original[key] for key in fixed) and item["ocr_stratum"] == frozen_groups[uid],
                f"Frozen OCR or referent differs at {uid}")
    proof = {"first_window_counts": BANDS, "blind_reviewed_parents": len(registered),
             "enrolled_by_tight_ocr": dict(group_counts), "merge_geometry_excluded_ids": sorted(eligible.keys() - items.keys()),
             "blind_freeze_sha256": blind_freeze, "intake_freeze_sha256": sha(intake / "intake_freeze.json"),
             "physical_intake_freeze_sha256": intake_freeze, "cohort_sha256": sha(strata_path)}
    return {uid: ocr_strata[uid] for uid in items}, proof


def audit(prep, run, metric_path=None):
    from scripts.rres_roi_readout.stroke_ring_worker import SECONDS, arm_order, audit_item, load_inputs

    items, panel, expected = load_inputs(prep, run)
    strata, cohort_proof = cohort_check(prep, items)
    gate_ids = panel["gate_ids"]
    counts = {"gate": len(ARMS) * len(GROUPS), "qa": len(ARMS) * len(items), "timing": 0}
    freeze = verify_freeze(run)
    bindings = read(run / "freeze.json")["files"]
    bound = {Path(row["path"]).resolve(): row.get("sha256") for row in bindings}
    state, stage, runtime = (read(run / f"{name}.json") for name in ("status", "stage", "runtime"))
    manifest, panel_file, preflight = prep / "manifest.json", run / "panel.json", run / "preflight.json"
    reference = run / "snapshot/runtime_reference.json"
    historic = prep.parent / ARCHIVE
    metric = load_metric_source(metric_path or run / "snapshot/metric/source.json", bindings)
    required = (manifest, prep / "freeze.json", panel_file, preflight, run / "stage.json", reference)
    require(all(bound.get(path) == sha(path) for path in required), "Run freeze omits a pilot lineage dependency")
    require(set(ARMS) == set(panel["arms"]) and len(panel["arms"]) == len(ARMS) and len(gate_ids) == len(GROUPS)
            and set(items[uid]["ocr_stratum"] for uid in gate_ids) == set(GROUPS)
            and panel["source_freeze_sha256"] == verify_freeze(prep) == stage["source_freeze_sha256"]
            and read(manifest)["outcome_exposure"] == EXPOSURE, "Frozen pilot arms, strata, or intake exposure differ")
    require(state["stage"] == "complete" and state["counts"] == state["expected_counts"] == stage["expected_counts"] == counts
            and state["freeze_sha256"] == freeze and state["gate_ids"] == gate_ids and read(panel_file) == panel
            and state["panel_sha256"] == stage["panel_sha256"] == sha(panel_file)
            and panel["study_kind"] == state["study_kind"] == runtime["study_kind"] == STUDY
            and stage["training"] is False and runtime["training"] is False and isfinite(state["post_load_seconds"])
            and 0 < state["post_load_seconds"] <= SECONDS
            and read(run / "gpu_gates.json") == {"passed": True, "gate_ids": gate_ids, "count": counts["gate"]},
            "Pilot completion, runtime budget, or gate receipt differs from plan")
    frozen_runtime = read(reference)
    require(Path(stage["archive_run"]).resolve() == historic and sha(historic / "runtime.json") == sha(reference)
            and verify_freeze(historic) == ARCHIVE_FREEZE and read(historic / "status.json")["stage"] == "complete"
            and stage["preflight_sha256"] == runtime["worker_preflight_sha256"] == sha(preflight)
            and stage["runtime_reference_sha256"] == runtime["reference_runtime_sha256"] == sha(reference)
            and all(runtime[key] == frozen_runtime[key] for key in MODEL_IDENTITY), "Live runtime is outside the frozen checkpoint lineage")
    ledger = run / "requests.jsonl"
    rows = load_rows(ledger)
    expected_order = [(kind, uid, arm, None) for kind, roster in (("gate", gate_ids), ("qa", items))
                      for uid in roster for arm in arm_order(uid, kind, panel["arms"])]
    require(list(rows) == expected_order, "Pilot ledger is incomplete, duplicated, or reordered")
    for kind, roster in (("gate", gate_ids), ("qa", items)):
        for uid in roster:
            audit_item(items[uid], {arm: rows[kind, uid, arm, None] for arm in ARMS}, expected[uid], kind)
    qa = {uid: {arm: rows["qa", uid, arm, None] for arm in ARMS} for uid in items}
    for uid in gate_ids:
        for arm in ARMS:
            require(all(rows["gate", uid, arm, None][key] == qa[uid][arm][key] for key in OLD_METRIC + OLD_INPUT),
                    f"Same-run exact gate replay failed at {uid}/{arm}")
    proof = {"counts": counts, "run_freeze_sha256": freeze, "manifest_sha256": sha(manifest),
             "ledger_sha256": sha(ledger), "gate_input_output_exact": counts["gate"],
             "runtime_seconds": state["post_load_seconds"], "runtime_reference_sha256": sha(reference),
             "runtime_archive_freeze_sha256": ARCHIVE_FREEZE, **cohort_proof}
    return items, qa, strata, metric, proof


def pixel_support(item, prep):
    uid, layout = item["id"], item["layout"]
    tight_box, r4_box, fit_box = (layout[key] for key in ("target_xyxy", "expanded_target_xyxy", "content_bounds_xyxy"))
    merge_box = grid_closure(r4_box, 28)
    tight, r4, fit, merge = (mask_for(box) for box in (tight_box, r4_box, fit_box, merge_box))
    require(not np.any(tight & ~r4) and not np.any(r4 & ~fit), f"Nested support is invalid at {uid}")
    arrays = {arm: np.asarray(open_crop(item["arms"][arm]["views"][1], prep)[0]) for arm in ARMS}
    delta = arrays[SOURCE].astype(np.int32) - arrays[LOW].astype(np.int32)
    energy = np.sum(delta * delta, axis=-1, dtype=np.int64)
    total = int(energy.sum())
    require(not np.any(energy[~fit]) and all(np.any(energy[mask]) for mask in (tight, r4 & ~tight, ~merge)),
            f"Shared padding or changed pixels in a required region are missing at {uid}")
    masks = {LOW: np.zeros_like(fit), SOURCE: fit, INSIDE: tight, OUTSIDE: fit & ~tight,
             FAR: fit & ~r4, MERGE_IN: merge & fit, MERGE_OUT: fit & ~merge}
    dose = {}
    for arm, mask in masks.items():
        observed = arrays[arm]
        require(np.array_equal(observed[mask], arrays[SOURCE][mask]) and np.array_equal(observed[~mask], arrays[LOW][~mask]),
                f"Raster differs from its signed source/low partition at {uid}/{arm}")
        dose[arm] = {"source_pixels": int(mask.sum()), "source_changed_pixels": int(np.count_nonzero(energy[mask])),
                     "source_low_rgb_squared_difference_share": float(int(energy[mask].sum()) / total)}
    annotation_audit = item["stroke_ring_grid"]["annotation_audit"]
    require(not annotation_audit["overlapping_protected_words"], f"Protected target neighbor overlaps closure at {uid}")
    margins = [min(box[0] - fit_box[0], box[1] - fit_box[1], fit_box[2] - box[2], fit_box[3] - box[3])
               for box in (tight_box, r4_box)]
    return {"tight_xyxy": tight_box, "r4_xyxy": r4_box, "merge_closure_xyxy": merge_box, "content_xyxy": fit_box,
            "tight_min_content_margin_px": margins[0], "r4_min_content_margin_px": margins[1],
            "merge_overlap_other_annotated_word_ids": [], "annotation_audit": annotation_audit,
            "total_source_low_rgb_squared_difference": total, "arms": dose}


def result_rows(items, qa, strata, prep):
    rows = []
    for uid, item in items.items():
        references = item["answers"]
        require(has_reference_aliases(item) and references == item["original_answer_aliases"], f"Publisher aliases differ at {uid}")
        guesses = {arm: qa[uid][arm]["answer"] for arm in ARMS}
        aliases = {normalized_vote(answer) for answer in references}
        tight_ocr = strata[uid]["exact"]["tight"]
        support = pixel_support(item, prep)
        inherited_tight_ocr = {arm: tight_ocr[SOURCE if arm in (SOURCE, INSIDE, MERGE_IN) else LOW] for arm in ARMS}
        rows.append({"id": uid, "parent": item["parent"], "question": item["question"], "word_annotation": item["gold"],
                     "height_band": item["height_band"], "ocr_stratum": item["ocr_stratum"], "ocr": strata[uid],
                     "tight_ocr_exact_inherited_from_identical_rgb": inherited_tight_ocr,
                     "reference_aliases": references, "predictions": guesses, "pixel_support": support,
                     "anls": {arm: anls(answer, references) for arm, answer in guesses.items()},
                     "anls_strict_boundary": {arm: anls(answer, references, include_half=False) for arm, answer in guesses.items()},
                     "normalized_exact": {arm: normalized_vote(answer) in aliases for arm, answer in guesses.items()},
                     "visual_k": {arm: qa[uid][arm]["visual_k"] for arm in ARMS},
                     "truncated": {arm: qa[uid][arm]["truncated"] for arm in ARMS}})
    return rows


def rescues(values, arm):
    low, full, recovered = (values[key] for key in (LOW, SOURCE, arm))
    natural_gain = full > low + EPSILON
    reaches_full = recovered >= full - EPSILON
    improved = recovered > low + EPSILON
    harmed = recovered < low - EPSILON
    return {"n": len(low), "n_full_source_gains": int(natural_gain.sum()),
            "full_source_gain_and_restored": int(np.count_nonzero(natural_gain & reaches_full)),
            "full_source_gain_and_partial": int(np.count_nonzero(natural_gain & improved & ~reaches_full)),
            "full_source_gain_and_tied_low": int(np.count_nonzero(natural_gain & ~improved & ~harmed)),
            "full_source_gain_and_below_low": int(np.count_nonzero(natural_gain & harmed)),
            "arm_gain_without_full_source_gain": int(np.count_nonzero(~natural_gain & improved)),
            "arm_below_low": int(harmed.sum())}


def group_summary(rows):
    if not rows:
        return {"n": 0}
    cells = bootstrap_cells(rows)
    metrics = {}
    for metric in METRICS:
        values = {arm: np.asarray([row[metric][arm] for row in rows], dtype=float) for arm in ARMS}
        contrasts = {}
        for left, right in PAIRS:
            deltas = values[left] - values[right]
            contrasts[f"{left}_minus_{right}"] = delta_stats(deltas, boot_means(deltas, cells))
        metrics[metric] = {"scores_pct": {arm: float(100 * vector.mean()) for arm, vector in values.items()},
                           "contrasts": contrasts, "rescue": {arm: rescues(values, arm) for arm in ARMS if arm not in (LOW, SOURCE)}}
    return {"n": len(rows), "height_counts": dict(Counter(row["height_band"] for row in rows)),
            "guard4_ocr_counts": dict(Counter(row["ocr"]["groups"]["guard4"] for row in rows)), "metrics": metrics}


def summarize(rows):
    by_group = {group: [row for row in rows if row["ocr_stratum"] == group] for group in GROUPS}
    groups = {group: group_summary(members) for group, members in by_group.items()}
    heights = {group: {band: group_summary([row for row in members if row["height_band"] == band]) for band in BANDS}
               for group, members in by_group.items()}
    guards = {group: group_summary([row for row in rows if row["ocr"]["groups"]["guard4"] == group]) for group in GROUPS}
    primary, control = (groups[group]["metrics"]["anls"]["contrasts"][PRIMARY] for group in GROUPS)
    return {"by_tight_ocr": groups, "by_tight_ocr_and_height": heights, "by_guard4_ocr_within_enrolled": guards,
            "primary": primary, "descriptive_primary_delta_source_only_minus_both_pp": primary["delta_pp"] - control["delta_pp"],
            "bootstrap": {"replicates": RESAMPLES, "seed": SEED, "confidence": 0.95,
                          "scheme": "Equal-parent paired percentile bootstrap, sampling within frozen height bands"}}


def markdown(report):
    quality, audit = report["quality"], report["audit"]
    labels = {LOW: "实际低清", SOURCE: "完整原图", INSIDE: "仅原词框内", OUTSIDE: "仅原词框外", FAR: "仅扩四像素框外",
              MERGE_IN: "仅目标 28×28 组内", MERGE_OUT: "仅目标 28×28 组外"}
    lines = ["# ST-VQA 独立父图环带问答先导", "",
             f"候选在问答前封存。{audit['counts']['qa']} 条模型问答，{audit['gate_input_output_exact']} 条门控输入和输出精确重放。"
             "表中是发布者 ANLS ×100。", "", "| 原图像素位置 | 仅原图紧框 OCR 正确 | 原图和低清紧框 OCR 均正确 |",
             "| --- | ---: | ---: |"]
    groups = quality["by_tight_ocr"]
    for arm, label in labels.items():
        scores = [f"{groups[group]['metrics']['anls']['scores_pct'][arm]:.2f}" for group in GROUPS]
        lines.append(f"| {label} | " + " | ".join(scores) + " |")
    lines.extend(["", "| 紧框 OCR 组 | 父图数 | 组外减低清 | 95% 配对区间 | 提分／损分／持平 | 完整原图提分且组外达到原图 |",
                  "| --- | ---: | ---: | --- | --- | --- |"])
    for group, label in (("source_only", "仅原图正确，主比较"), ("both", "均正确，守护组")):
        metric = groups[group]["metrics"]["anls"]
        diff, restored = metric["contrasts"][PRIMARY], metric["rescue"][MERGE_OUT]
        lo, hi = diff["ci95_pp"]
        lines.append(f"| {label} | {diff['n']} | {diff['delta_pp']:+.2f} | {lo:+.2f} 至 {hi:+.2f} | "
                     f"{diff['gain']}／{diff['loss']}／{diff['tie']} | "
                     f"{restored['full_source_gain_and_restored']}／{restored['n_full_source_gains']} |")
    between = quality["descriptive_primary_delta_source_only_minus_both_pp"]
    lines.extend(["", f"两组主对比的描述性差值为 {between:+.2f} 点，按仅原图正确组减均正确组。",
                  "", "组外、组内与词框对照保留的像素支持和差异能量不同。结果限定于固定 40 图窗口中符合筛查条件的父图。"
                  "区间反映该先导在现有字高构成下的父图抽样波动。",
                  "", "[逐题结果、次要评分和字高分层](report.json) · [问答账本](../requests.jsonl)", ""])
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--metric-source", type=Path)
    args = parser.parse_args()
    prep, run = (path.resolve(strict=True) for path in (args.prep_dir, args.run_dir))
    output = run / "analysis/report.json"
    if output.exists() or output.with_suffix(".md").exists():
        raise FileExistsError(f"Preserving the existing independent pilot report: {output}")
    metric_path = args.metric_source.resolve(strict=True) if args.metric_source else None
    items, qa, strata, metric, proof = audit(prep, run, metric_path)
    rows = result_rows(items, qa, strata, prep)
    report = {"scope": EXPOSURE, "study_kind": STUDY, "training": False, "metric": metric, "audit": proof,
              "quality": summarize(rows), "rows": rows}
    save(output, report)
    output.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print({"parents": len(rows), "primary": report["quality"]["primary"], "report": str(output)}, flush=True)


if __name__ == "__main__":
    main()
