"""Audit patch- and merger-cell closures on the three exposed ring witnesses."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.operational_report import load_rows, require
from scripts.rres_roi_readout.stroke_filter_ocr import open_crop
from scripts.rres_roi_readout.stroke_ring_ocr import ANCHORS as BASE_ANCHORS
from scripts.rres_roi_readout.stroke_ring_ocr import EXPOSURE, LOW, SOURCE, mask_for
from scripts.rres_roi_readout.stroke_ring_report import EPSILON, OLD_INPUT, OLD_METRIC
from scripts.rres_roi_readout.stvqa_paired_field_worker import MODEL_IDENTITY
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source
from scripts.rres_roi_readout.stvqa_transfer_worker import has_reference_aliases


STUDY = "stvqa_stroke_ring_grid_witnesses_20261202"
ARCHIVE = "stroke_ring_witnesses_20261202"
ARCHIVE_FREEZE = "7679e1dcdc9b4a678ff301100481960e90bb2bb710c1fa46068404feda3fff0a"
FAR = "source_outside_r4"
ANCHORS = (*BASE_ANCHORS, FAR)
CLOSURES = {"patch": 14, "merge": 28}
ARMS = (*ANCHORS, *(f"source_{side}_{key}_closure" for key in CLOSURES for side in ("inside", "outside")))
COUNTS = {"gate": 9, "qa": 27, "timing": 0}


def grid_closure(box, unit):
    l, t, r, b = box
    return [l // unit * unit, t // unit * unit, (r + unit - 1) // unit * unit, (b + unit - 1) // unit * unit]


def pixels(item, prep, previous):
    uid = item["id"]
    r4 = previous["regions_xyxy"]["dilated_target_r4"]
    box = item["stroke_filter"]["content_bounds_xyxy"]
    grid = item["stroke_ring_grid"]
    support = mask_for(r4)
    real_content = mask_for(box)
    require(not np.any(support & ~real_content), f"Historical r4 support extends into padding at {uid}")
    closures = {key: grid_closure(r4, unit) for key, unit in CLOSURES.items()}
    clipped = {key: [max(l, box[0]), max(t, box[1]), min(r, box[2]), min(b, box[3])]
               for key, (l, t, r, b) in closures.items()}
    require(r4 == item["stroke_ring"]["dilation_roi_xyxy"]["4"]
            and closures == grid["closure_roi_xyxy"] and clipped == grid["effective_closure_roi_xyxy"],
            f"Historical r4 or the two closure rectangles changed at {uid}")
    masks = {FAR: ~support}
    for key, coordinates in closures.items():
        closure = mask_for(coordinates)
        masks[f"source_inside_{key}_closure"] = closure
        masks[f"source_outside_{key}_closure"] = ~closure
    arrays = {arm: np.asarray(open_crop(item["arms"][arm]["views"][1], prep)[0]) for arm in ARMS}
    delta = arrays[SOURCE].astype(np.int32) - arrays[LOW].astype(np.int32)
    energy = np.sum(delta * delta, axis=-1, dtype=np.int64)
    total = int(energy.sum())
    require(total > 0 and not np.any(energy[~real_content]), f"Historical source/low dose or common padding changed at {uid}")
    tight_box = previous["regions_xyxy"]["tight_target"]
    tight = mask_for(tight_box)
    require(tight_box == item["stroke_filter"]["target_roi_xyxy"] and not np.any(tight & ~support),
            f"Frozen tight OCR region changed at {uid}")
    summary = {}
    for arm, mask in masks.items():
        observed = arrays[arm]
        require(np.array_equal(observed[mask], arrays[SOURCE][mask]) and np.array_equal(observed[~mask], arrays[LOW][~mask]),
                f"Receiver RGB differs from the intended complete-cell partition at {uid}/{arm}")
        tight_donor = SOURCE if arm.startswith("source_inside") else LOW
        require(np.array_equal(observed[tight], arrays[tight_donor][tight]), f"Tight text pixels changed at {uid}/{arm}")
        summary[arm] = {"source_donor_content_pixels": int((mask & real_content).sum()),
                        "changed_vs_low_pixels": int(np.count_nonzero(energy[mask])),
                        "source_low_squared_difference_share": float(int(energy[mask].sum()) / total)}
    return {"coordinates_xyxy": {"r4": r4, **closures}, "effective_closure_xyxy": clipped,
            "total_source_low_squared_difference": total, "arms": summary}


def audit(prep, run, metric_path=None):
    from scripts.rres_roi_readout.stroke_ring_worker import SECONDS, arm_order, audit_item, load_inputs

    items, panel, expected = load_inputs(prep, run)
    gate_ids = panel["gate_ids"]
    freeze = verify_freeze(run)
    bindings = read(run / "freeze.json")["files"]
    bound = {Path(row["path"]).resolve(): row.get("sha256") for row in bindings}
    state, stage, runtime = (read(run / f"{name}.json") for name in ("status", "stage", "runtime"))
    manifest, panel_file, preflight = prep / "manifest.json", run / "panel.json", run / "preflight.json"
    ref_runtime_path = run / "snapshot/runtime_reference.json"
    historic = prep.parent / ARCHIVE
    historic_report, historic_requests = historic / "analysis/report.json", historic / "requests.jsonl"
    metric_path = metric_path or run / "snapshot/metric/source.json"
    metric = load_metric_source(metric_path, bindings)
    required = (manifest, prep / "freeze.json", panel_file, preflight, run / "stage.json", ref_runtime_path,
                historic_report, historic_requests)
    require(all(bound.get(path) == sha(path) for path in required), "Grid freeze omits lineage or an anchor ledger")
    require(len(items) == 3 and len(gate_ids) == 1 and set(ARMS) == set(panel["arms"])
            and panel["source_freeze_sha256"] == verify_freeze(prep) == stage["source_freeze_sha256"]
            and read(manifest)["outcome_exposure"] == EXPOSURE, "Expected three exposed witnesses and nine grid arms")
    require(state["stage"] == "complete" and state["counts"] == state["expected_counts"] == stage["expected_counts"] == COUNTS
            and state["freeze_sha256"] == freeze and state["gate_ids"] == gate_ids and read(panel_file) == panel
            and state["panel_sha256"] == stage["panel_sha256"] == sha(panel_file) and state["study_kind"] == runtime["study_kind"] == STUDY
            and stage["training"] is False and runtime["training"] is False and isfinite(state["post_load_seconds"])
            and 0 < state["post_load_seconds"] <= SECONDS
            and read(run / "gpu_gates.json") == {"passed": True, "gate_ids": gate_ids, "count": COUNTS["gate"]},
            "Grid completion, frozen request counts or gates differ from plan")
    reference = read(ref_runtime_path)
    require(stage["preflight_sha256"] == runtime["worker_preflight_sha256"] == sha(preflight)
            and stage["runtime_reference_sha256"] == runtime["reference_runtime_sha256"] == sha(ref_runtime_path)
            and all(runtime[key] == reference[key] for key in MODEL_IDENTITY), "Live checkpoint or decode identity changed")
    old_report = read(historic_report)
    previous = {row["id"]: row for row in old_report["rows"]}
    require(Path(stage["archive_run"]).resolve() == historic and verify_freeze(historic) == ARCHIVE_FREEZE
            and old_report["scope"] == EXPOSURE and len(old_report["rows"]) == len(items)
            and old_report["audit"]["run_freeze_sha256"] == ARCHIVE_FREEZE
            and sha(historic_requests) == old_report["audit"]["ledger_sha256"] and set(previous) == set(items)
            and stage["archive_requests_sha256"] == sha(historic_requests)
            and all(row["anls"][SOURCE] > row["anls"][LOW] for row in previous.values()),
            "The old ring witnesses do not match the new panel")
    ledger = run / "requests.jsonl"
    old_rows, rows = load_rows(historic_requests), load_rows(ledger)
    expected_order = [(kind, uid, arm, None) for kind, roster in (("gate", gate_ids), ("qa", items))
                      for uid in roster for arm in arm_order(uid, kind, panel["arms"])]
    require(list(rows) == expected_order, "Grid ledger is incomplete, duplicated, or changed order")
    for kind, roster in (("gate", gate_ids), ("qa", items)):
        for uid in roster:
            audit_item(items[uid], {arm: rows[kind, uid, arm, None] for arm in ARMS}, expected[uid], kind)
    qa = {uid: {arm: rows["qa", uid, arm, None] for arm in ARMS} for uid in items}
    for uid in gate_ids:
        for arm in ARMS:
            require(all(rows["gate", uid, arm, None][key] == qa[uid][arm][key] for key in OLD_METRIC + OLD_INPUT),
                    f"Live gate did not replay at {uid}/{arm}")
    for uid in items:
        for arm in ANCHORS:
            require(all(old_rows["qa", uid, arm, None][key] == qa[uid][arm][key] for key in OLD_METRIC + OLD_INPUT),
                    f"Historical ring anchor did not replay at {uid}/{arm}")
    proof = {"counts": COUNTS, "run_freeze_sha256": freeze, "manifest_sha256": sha(manifest),
             "ledger_sha256": sha(ledger), "archived_run_sha256": ARCHIVE_FREEZE,
             "historical_anchor_input_output_exact": len(ANCHORS) * len(items), "gate_input_output_exact": len(ARMS),
             "runtime_seconds": state["post_load_seconds"]}
    return items, qa, previous, metric, proof


def result_rows(items, qa, previous, prep):
    result = []
    for uid, item in items.items():
        references = item["answers"]
        require(has_reference_aliases(item) and references == item["original_answer_aliases"],
                f"Published references changed at {uid}")
        guesses = {arm: qa[uid][arm]["answer"] for arm in ARMS}
        aliases = {normalized_vote(answer) for answer in references}
        scores = {arm: anls(answer, references) for arm, answer in guesses.items()}
        geometry = pixels(item, prep, previous[uid])
        old_exact = previous[uid]["ocr_exact"]["tight_target"]
        inside = {f"source_inside_{key}_closure": old_exact[SOURCE] for key in CLOSURES}
        outside = {f"source_outside_{key}_closure": old_exact[LOW] for key in CLOSURES}
        tight_ocr = {FAR: old_exact[FAR], **inside, **outside}
        result.append({"id": uid, "parent": item["parent"], "reference_aliases": references, "answers": guesses,
                       "anls": scores, "anls_strict_boundary": {arm: anls(answer, references, include_half=False)
                                                               for arm, answer in guesses.items()},
                       "normalized_exact": {arm: normalized_vote(guess) in aliases for arm, guess in guesses.items()},
                       "reaches_full_source_anls": {arm: value + EPSILON >= scores[SOURCE] for arm, value in scores.items()},
                       "above_low_anls": {arm: value > scores[LOW] + EPSILON for arm, value in scores.items()},
                       "visual_k": {arm: qa[uid][arm]["visual_k"] for arm in ARMS}, "pixel_audit": geometry,
                       "tight_ocr_exact_inferred_from_identical_rgb": tight_ocr})
    return result


def markdown(rows):
    labels = {LOW: "实际低清", SOURCE: "完整原图", "stroke_blur": "仅词框外原图", "stroke_restore": "仅词框内原图",
              FAR: "仅扩 4 像素的词框外原图", "source_inside_patch_closure": "仅与扩框相交的 14×14 patch 内原图",
              "source_outside_patch_closure": "仅这些 patch 外原图", "source_inside_merge_closure": "仅与扩框相交的 28×28 组内原图",
              "source_outside_merge_closure": "仅这些组外原图"}
    lines = ["# ST-VQA 词框外像素的网格对照", "",
             "上一轮事后选中的三个原图提分样本。将同一扩框分别对齐到 14×14 和 28×28 的接收格，再逐像素选择原图或低清来源。"
             "ANLS ×100，差异按个案解释。", "", "| 原图像素来源 | 第一例 | 第二例 | 第三例 |", "| --- | ---: | ---: | ---: |"]
    lines.extend(f"| {labels[arm]} | " + " | ".join(f"{row['anls'][arm] * 100:.2f}" for row in rows) + " |" for arm in ARMS)
    lines.extend(["", "| 扩框外恢复是否达到完整原图分数 | 原扩框外 | 14×14 格外 | 28×28 组外 |",
                  "| --- | --- | --- | --- |"])
    for row in rows:
        arms = (FAR, "source_outside_patch_closure", "source_outside_merge_closure")
        reached = ["是" if row["reaches_full_source_anls"][arm] else "否" for arm in arms]
        lines.append(f"| {row['id']} | " + " | ".join(reached) + " |")
    lines.extend(["", "网格对照改变原图像素的面积及差异能量。28×28 是接收像素分组，视觉层间仍可交换信息。"
                  "紧框 OCR 以相同 RGB 与已冻结环带转写的对应关系复用。", "",
                  "[逐题评分与像素剂量](report.json) · [真实问答账本](../requests.jsonl)", ""])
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
        raise FileExistsError(f"Preserving existing grid outcome evidence: {output}")
    metric_path = args.metric_source.resolve(strict=True) if args.metric_source else None
    items, qa, previous, metric, proof = audit(prep, run, metric_path)
    rows = result_rows(items, qa, previous, prep)
    save(output, {"scope": EXPOSURE, "training": False, "metric": metric, "audit": proof, "rows": rows})
    output.with_suffix(".md").write_text(markdown(rows), encoding="utf-8")
    print({"parents": len(rows), "historical_anchor_replays": proof["historical_anchor_input_output_exact"],
           "report": str(output)}, flush=True)


if __name__ == "__main__":
    main()
