"""Audit the six-arm low-budget ST-VQA experiment and score independent recovery paths."""

from argparse import ArgumentParser
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_report as position
from scripts.rres_roi_readout import source_lowfail_report as anchor
from scripts.rres_roi_readout.operational_report import load_rows, require
from scripts.rres_roi_readout.stroke_ring_report import OLD_INPUT, OLD_METRIC
from scripts.rres_roi_readout.stvqa_paired_field_worker import MODEL_IDENTITY
from scripts.rres_roi_readout.stvqa_receiver_confirm_report import boot_means, bootstrap_cells, delta_stats
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source


NATIVE, TOPIC = anchor.NATIVE, anchor.TOPIC
LOW, SOURCE, INSIDE, OUTSIDE = position.ARMS
ARMS = (NATIVE, TOPIC, LOW, SOURCE, INSIDE, OUTSIDE)
BANDS = ("h12_15", "h15_18")
LABELS = {**position.LABELS, NATIVE: "原生整图", TOPIC: "题面升清整图"}
PAIRS = (
    *position.PAIRS,
    (SOURCE, NATIVE), (SOURCE, TOPIC),
    (LOW, NATIVE), (LOW, TOPIC),
    (OUTSIDE, NATIVE), (OUTSIDE, TOPIC),
)
MIN_LOW_WRONG, MIN_SOURCE_RESCUES, MIN_SOURCE_AND_OUTSIDE = 12, 6, 2


def audit(prep, run, *, worker=None, bands=BANDS):
    if worker is None:
        from scripts.rres_roi_readout import source_lowfail_budget96_worker as worker
    arms = worker.ARMS

    items, panel, expected = worker.load_inputs(prep, run)
    run_freeze, source_freeze = verify_freeze(run), verify_freeze(prep)
    bindings = read(run / "freeze.json")["files"]
    bound = {Path(entry["path"]).resolve(): entry.get("sha256") for entry in bindings}
    manifest, panel_path, preflight = prep / "manifest.json", run / "panel.json", run / "preflight.json"
    stage_path, reference_path = run / "stage.json", run / "snapshot/runtime_reference.json"
    active_worker = run / "snapshot/Qwen_vl/scripts/rres_roi_readout/source_lowfail_budget96_worker.py"
    deps = (manifest, prep / "freeze.json", panel_path, preflight, stage_path, reference_path, active_worker)
    require(all(bound.get(path) == sha(path) for path in deps), "Low-budget run is missing a frozen input or code dependency")
    metric = load_metric_source(run / "snapshot/metric/source.json", [entry for entry in bindings if "sha256" in entry])
    state, stage, runtime, reference = map(read, (run / "status.json", stage_path, run / "runtime.json", reference_path))
    archive = Path(stage["archive_run"]).resolve(strict=True)
    archive_runtime = archive / "runtime.json"
    require(bound.get(archive_runtime) == sha(archive_runtime) == sha(reference_path)
            and all(runtime[key] == reference[key] for key in MODEL_IDENTITY)
            and runtime["worker_sha256"] == sha(active_worker), "Live Qwen checkpoint or processor differs from the bound reference")
    gates, counts = panel["gate_ids"], panel["counts"]
    band_counts = Counter(item["height_band"] for item in items.values())
    require(set(band_counts) == set(bands) and band_counts == panel["by_height_band"]
            and len(items) == len({item["parent"] for item in items.values()}) == panel["parents"]
            and len(gates) == len(bands) and Counter(items[uid]["height_band"] for uid in gates) == dict.fromkeys(bands, 1)
            and len(panel["arms"]) == len(arms) and set(panel["arms"]) == set(arms)
            and counts == {"gate": len(bands) * len(arms), "qa": len(items) * len(arms), "timing": 0}
            and panel["manifest_sha256"] == sha(manifest) and panel["source_freeze_sha256"] == source_freeze,
            "Unexpected low-budget roster, frozen bands, arm count or source identity")
    require(state["stage"] == "complete" and state["counts"] == state["expected_counts"] == stage["expected_counts"] == counts
            and state["freeze_sha256"] == run_freeze and state["gate_ids"] == gates and read(panel_path) == panel
            and state["panel_sha256"] == stage["panel_sha256"] == sha(panel_path)
            and stage["source_freeze_sha256"] == source_freeze
            and stage["preflight_sha256"] == runtime["worker_preflight_sha256"] == sha(preflight)
            and stage["runtime_reference_sha256"] == runtime["reference_runtime_sha256"] == sha(reference_path)
            and panel["study_kind"] == state["study_kind"] == runtime["study_kind"] == worker.STUDY
            and stage["training"] is False and state["training"] is False and runtime["training"] is False
            and isfinite(state["post_load_seconds"]) and 0 < state["post_load_seconds"] <= worker.SECONDS
            and read(run / "gpu_gates.json") == {"passed": True, "gate_ids": gates, "count": counts["gate"]},
            "The independent run or exact gate ledger is incomplete")

    ledger = run / "requests.jsonl"
    records = load_rows(ledger)
    schedule = tuple(worker.request_schedule(items, panel))
    require(list(records) == [(kind, uid, arm, None) for kind, uid, arm in schedule]
            and len(records) == counts["qa"] + counts["gate"], "The six-arm ledger is incomplete, duplicated or reordered")
    qa = {}
    for kind, roster in (("gate", gates), ("qa", items)):
        for uid in roster:
            rows = {arm: records[kind, uid, arm, None] for arm in arms}
            worker.audit_rows(items[uid], rows, expected[uid], kind)
            if kind == "qa":
                qa[uid] = rows
                if uid in gates:
                    for arm in arms:
                        previous = records["gate", uid, arm, None]
                        require(all(rows[arm][key] == previous[key] for key in OLD_INPUT + OLD_METRIC),
                                f"Input or generation changed between gate and scored QA at {uid}/{arm}")
    proof = {"counts": counts, "run_freeze_sha256": run_freeze, "manifest_sha256": sha(manifest), "ledger_sha256": sha(ledger),
             "source_freeze_sha256": source_freeze, "gate_input_output_exact": counts["gate"], "by_height_band": dict(band_counts),
             "window_parents": panel["window_parents"], "blind_accepted_before_physics": panel["blind_accepted_before_physics"],
             "nominal_native_k": panel["nominal_native_k"],
             "runtime_reference_path": str(archive_runtime), "runtime_reference_sha256": sha(reference_path),
             "runtime_seconds": state["post_load_seconds"]}
    return items, qa, metric, proof


def score_rows(items, qa, prep, *, reference_aliases=anchor.answers):
    rows = []
    for uid, item in items.items():
        aliases = reference_aliases(item)
        success = qa[uid]
        guesses = {arm: success[arm]["answer"] for arm in ARMS}
        rows.append({"id": uid, "parent": item["parent"], "height_band": item["height_band"], "question": item["question"],
                     "reference_aliases": aliases, "word_annotation": item["gold"], "predictions": guesses,
                     "anls": {arm: anls(guess, aliases) for arm, guess in guesses.items()},
                     "anls_strict_boundary": {arm: anls(guess, aliases, include_half=False) for arm, guess in guesses.items()},
                     "normalized_exact": {arm: anchor.exact(guess, aliases) for arm, guess in guesses.items()},
                     "visual_k": {arm: success[arm]["visual_k"] for arm in ARMS},
                     "cap_reached": {arm: success[arm]["generated_tokens"] == success[arm]["max_new_tokens"] for arm in ARMS},
                     "truncated": {arm: success[arm]["truncated"] for arm in ARMS},
                     "pixel_support": position.pixel_support(item, prep)})
    return rows


def summarize(rows):
    if not rows:
        return {"parents": 0, "by_arm": {}, "effects": {}}
    cells = bootstrap_cells(rows)
    effects = {}
    for metric in position.METRICS:
        vectors = {arm: np.array([r[metric][arm] for r in rows], dtype=float) for arm in ARMS}
        diffs = {f"{left}_minus_{right}": vectors[left] - vectors[right] for left, right in PAIRS}
        diffs["joint_minus_additive_effects"] = vectors[SOURCE] - vectors[INSIDE] - vectors[OUTSIDE] + vectors[LOW]
        effects[metric] = {key: delta_stats(value, boot_means(value, cells)) for key, value in diffs.items()}
    by_arm = {}
    for arm in ARMS:
        budget = [row["visual_k"][arm] for row in rows]
        by_arm[arm] = {"anls_pct": 100 * mean(row["anls"][arm] for row in rows),
                       "anls_strict_boundary_pct": 100 * mean(row["anls_strict_boundary"][arm] for row in rows),
                       "normalized_exact_correct": sum(row["normalized_exact"][arm] for row in rows),
                       "cap_reached": sum(row["cap_reached"][arm] for row in rows),
                       "truncated": sum(row["truncated"][arm] for row in rows),
                       "empty": sum(not row["predictions"][arm].strip() for row in rows),
                       "visual_k_mean": mean(budget), "visual_k_range": [min(budget), max(budget)]}
    return {"parents": len(rows), "by_arm": by_arm, "effects": effects}


def paths(rows):
    low_wrong = [row for row in rows if not row["normalized_exact"][LOW]]

    def get_ids(cohort, arm):
        return [row["id"] for row in cohort if row["normalized_exact"][arm]]

    source_fixes = [row for row in low_wrong if row["normalized_exact"][SOURCE]]
    canonical = {key: [] for key in position.PATHS.values()}
    for row in source_fixes:
        grade = row["normalized_exact"]
        canonical[position.PATHS[grade[INSIDE], grade[OUTSIDE]]].append(row["id"])
    outside = get_ids(low_wrong, OUTSIDE)
    outside_and_source = get_ids(source_fixes, OUTSIDE)
    source_ids = get_ids(low_wrong, SOURCE)
    low_and_source_wrong = [row for row in low_wrong if not row["normalized_exact"][SOURCE]]
    harms = {arm: [row["id"] for row in rows if row["normalized_exact"][LOW] and not row["normalized_exact"][arm]]
             for arm in ARMS if arm != LOW}
    adequate = len(low_wrong) >= MIN_LOW_WRONG and len(source_fixes) >= MIN_SOURCE_RESCUES
    return {"parents": len(rows), "low_wrong_count": len(low_wrong), "low_wrong_ids": [row["id"] for row in low_wrong],
            "exterior_rescue_count": len(outside), "exterior_rescue_ids": outside,
            "exterior_rescue_fraction_all_parents": len(outside) / len(rows),
            "exterior_rescue_fraction_of_low_wrong": len(outside) / len(low_wrong) if low_wrong else None,
            "full_source_rescue_count": len(source_fixes), "full_source_rescue_ids": source_ids,
            "exterior_and_full_source_rescue_count": len(outside_and_source),
            "exterior_and_full_source_rescue_ids": outside_and_source,
            "canonical_exact_paths": canonical,
            "partial_arm_repairs_when_full_source_does_not": {arm: get_ids(low_and_source_wrong, arm) for arm in (INSIDE, OUTSIDE)},
            "exact_rescue_from_low_by_arm": {arm: get_ids(low_wrong, arm) for arm in ARMS if arm != LOW},
            "harm_to_already_correct": harms,
            "canonical_exterior_rescues_with_both_whole_image_arms_wrong": [row["id"] for row in source_fixes
                    if row["normalized_exact"][OUTSIDE] and not (row["normalized_exact"][NATIVE] or row["normalized_exact"][TOPIC])],
            "decision": {"min_low_wrong": MIN_LOW_WRONG, "min_full_source_rescues": MIN_SOURCE_RESCUES,
                         "min_full_source_and_exterior_rescues": MIN_SOURCE_AND_OUTSIDE,
                         "low_wrong_supply_met": len(low_wrong) >= MIN_LOW_WRONG,
                         "full_source_rescue_supply_met": len(source_fixes) >= MIN_SOURCE_RESCUES,
                         "strict_exterior_witness_supply_met": len(outside_and_source) >= MIN_SOURCE_AND_OUTSIDE,
                         "advance_feature_route": adequate and len(outside_and_source) >= MIN_SOURCE_AND_OUTSIDE}}


def markdown(report):
    stats, evidence, proof = report["quality"]["all"], report["paths"], report["audit"]
    total, low_wrong = evidence["parents"], evidence["low_wrong_count"]
    outside, strict = evidence["exterior_rescue_count"], evidence["exterior_and_full_source_rescue_count"]
    lines = ["# ST-VQA 更低视觉预算下的自然外围补采", "",
             f"冻结窗口 {proof['window_parents']} 张，盲审通过 {proof['blind_accepted_before_physics']} 张，"
             f"最终 {total} 张通过视觉单元的物理条件。{proof['counts']['qa']} 条正式问答完成，"
             f"{proof['gate_input_output_exact']} 条输入和答案重放逐位匹配。", "",
             "| 输入条件 | ANLS × 100 | 严格边界 ANLS × 100 | 精确答对 | 视觉 token 范围 | 空答 | 达上限 | 截断 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ARMS:
        a = stats["by_arm"][arm]
        lo, hi = a["visual_k_range"]
        lines.append(f"| {LABELS[arm]} | {a['anls_pct']:.2f} | {a['anls_strict_boundary_pct']:.2f} | "
                     f"{a['normalized_exact_correct']}/{total} | {lo}–{hi} | {a['empty']} | {a['cap_reached']} | {a['truncated']} |")
    lines.extend(["", f"只补外围精确救回 {outside}/{total} 张父图，"
                  f"在 {low_wrong} 道低清错答中救回 {outside} 道。完整原图救回 {evidence['full_source_rescue_count']} 道，"
                  f"其中 {strict} 道也由只补外围救回。外围救回而完整原图仍错的有 "
                  f"{len(evidence['partial_arm_repairs_when_full_source_does_not'][OUTSIDE])} 道。", "",
                  "| 补采范围 | 精确救回低清错答 | 使低清正确题变错 |", "| --- | ---: | ---: |"])
    for arm in (SOURCE, INSIDE, OUTSIDE):
        gain, loss = len(evidence["exact_rescue_from_low_by_arm"][arm]), len(evidence["harm_to_already_correct"][arm])
        lines.append(f"| {LABELS[arm]} | {gain} | {loss} |")
    lines.extend(["",
                  "| 配对 ANLS 差值 | 全部父图，95% 配对区间 |", "| --- | --- |"])
    for left, right in ((OUTSIDE, LOW), (INSIDE, LOW), (SOURCE, LOW), (SOURCE, NATIVE), (SOURCE, TOPIC),
                        (OUTSIDE, NATIVE), (OUTSIDE, TOPIC), (INSIDE, OUTSIDE)):
        value = stats["effects"]["anls"][f"{left}_minus_{right}"]
        lo, hi = value["ci95_pp"]
        lines.append(f"| {LABELS[left]} − {LABELS[right]} | {value['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    lines.extend(["", f"位置路径供给的预设目标是至少 {MIN_LOW_WRONG} 道低清错答、{MIN_SOURCE_RESCUES} 道完整原图救回，"
                  f"其中至少 {MIN_SOURCE_AND_OUTSIDE} 道也能靠外围救回。"
                  f"本面板层间诊断供给{'达到' if evidence['decision']['advance_feature_route'] else '未达到'}该目标。", "",
                  "本轮父图分开报告，视觉预算和过去面板不同。位置结果以已知词框、指定视觉输入和自然像素剂量为条件。", "",
                  "[逐题答案、剂量和真实检查](report.json) · [逐条账本](../requests.jsonl)", ""])
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--read-only", action="store_true")
    args = parser.parse_args()
    prep, run = (path.resolve(strict=True) for path in (args.prep_dir, args.run_dir))
    items, qa, metric, proof = audit(prep, run)
    rows = score_rows(items, qa, prep)
    splits = {"all": rows, "low_wrong": [row for row in rows if not row["normalized_exact"][LOW]],
              **{band: [row for row in rows if row["height_band"] == band] for band in BANDS}}
    result = {"scope": "Independent position proof on natural ST-VQA questions at the nominal 96-token original-image setting",
              "training": False, "metric": metric, "audit": proof, "rows": rows, "paths": paths(rows),
              "quality": {label: summarize(cohort) for label, cohort in splits.items()},
              "dose": {label: position.dose_summary(cohort) for label, cohort in splits.items()}}
    if not args.read_only:
        path = run / "analysis/report.json"
        if path.exists() or path.with_suffix(".md").exists():
            raise FileExistsError(f"Preserving existing audited low-budget report at {path}")
        save(path, result)
        path.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps(result["paths"]["decision"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
