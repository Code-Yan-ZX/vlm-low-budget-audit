"""Read-only evidence dashboard for all thirty hypotheses.

Discovery comparisons are exploratory. Confirmation results are labelled
separately; this module never promotes an arm, selects a seed, or modifies raw
predictions. Parent-cluster bootstrap intervals summarize paired differences.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3
from statistics import median
from typing import Mapping

import numpy as np

from .catalog import catalog
from .train_queue import _atomic_json


IMPLEMENTATIONS = {
    1: ("resolution.py", "_fit_once"), 2: ("resolution.py", "choose_grid"),
    3: ("resolution.py", "TinyEvidenceResizer"),
    4: ("resolution.py", "monotone_coordinates"), 5: ("resolution.py", "discernibility_gated_kd"),
    6: ("student.py", "consistency_loss"), 7: ("resolution.py", "detail_loss_features"),
    8: ("runtime.py", "prepare_context"), 9: ("student.py", "alias_teacher"),
    10: ("student.py", "contrastive_objective"), 11: ("student.py", "visual_answer_weights"),
    12: ("student.py", "teacher_reliability"), 13: ("student.py", "soft_membership"),
    14: ("student.py", "consistency_loss"), 15: ("student.py", "ContextualQuestionScorer"),
    16: ("student.py", "RoleQuestionScorer"), 17: ("student.py", "consistency_loss"),
    18: ("student.py", "BudgetConditionalScorer"), 19: ("student.py", "grouped_loss"),
    20: ("student.py", "active_selection"), 21: ("student.py", "select_atomic_groups"),
    22: ("student.py", "select_supported_fields"), 23: ("student.py", "select_connected_paths"),
    24: ("student.py", "select_negative_coverage"), 25: ("systems.py", "build_crop_variants"),
    26: ("systems.py", "allocate_batch_budget"), 27: ("systems.py", "encode_at_depth"),
    28: ("systems.py", "sparse_mlp_context"), 29: ("systems.py", "run_cached_question"),
    30: ("systems.py", "train_router"),
}
IDEA_VARIANTS = {3: ("ordinary_resizer", "discriminative_resizer"),
    5: ("ordinaryKD", "randommaskKD", "visibilityKD"), 6: ("equivariant",), 9: ("alias_consensus",),
    10: ("contrastive_teacher", "contrastive_margin"), 11: ("visual_words",),
    12: ("reliable_teacher",), 13: ("soft_boundary",),
    14: ("irrelevant_edit", "irrelevant_consistency"), 15: ("contextual_question", "frozen_context"),
    16: ("role_options",), 17: ("prompt_consistency",), 18: ("budget_conditioned",),
    19: ("balanced_groups",), 20: ("active_teacher", "active_labels"),
    7: ("failure_base", "failure_edge", "failure_detail"), 30: ("repair_break",)}
P0_ARMS = {1: ("once_bicubic", "once_lanczos"), 2: ("rectangular256",),
           4: ("monotone256",), 8: tuple(f"medium{side}_bag{seed}" for side in (768, 896) for seed in (11, 23, 37))}
STRUCTURE_SERIES = {21: ("structure_atomic", "structure_random_atomic"),
                    22: ("structure_field",), 23: ("structure_paths", "side_paths"),
                    24: ("structure_negative", "side_negative"),
                    16: ("side_role_options", "side_role_options_subset_control")}
PENDING = {
    3: "需要字符敏感训练、自然 QA 和匹配 bilinear identity 对照。",
    5: "需要独立可辨识性标签、真实低清蒸馏和随机筛选 KD 对照。",
    7: "需要独立 fit/val 风险标签及边缘/文字密度对照。",
    14: "需要经完整 QA 验证的无关字段编辑和同子集训练对照。",
    20: "需要等 teacher 成本的随机/主动 fit 名册及共同独立验证集。",
    21: "需要真实 OCR 最小单元和同 K 随机/邻居对照。",
    22: "需要真实字段值与标签支持结构及覆盖匹配对照。",
    23: "需要输入检测的连接路径、对应失败比例及同 K 对照。",
    24: "需要否定问题覆盖 gate、假阳性/假阴性分解及真实 QA。",
    25: "需要独立裁图/halo/global 编码和真实 encoder 成本。",
    26: "需要实测 batch 代价表与统一/逐题预算对照。",
    27: "先验证强 teacher 选集在浅层实际执行的 QA/成本上限。",
    28: "先测完整 attention 下 FFN 可节省上限与实际内核代价。",
    29: "需要同页多问题的公平缓存时延实验与 fresh KV 检查。",
    30: "需要独立修复/破坏标签和包含重复编码成本的真实 QA 路由。",
}


def _json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def _calls(run):
    path = run / "results.sqlite"
    if not path.exists():
        return []
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = connection.execute("SELECT phase,item,arm,cap,block,payload FROM calls").fetchall()
    finally:
        connection.close()
    output = []
    for phase, item, arm, cap, block, payload in rows:
        try:
            parsed = json.loads(payload)
            if not isinstance(parsed, Mapping):
                raise ValueError("payload is not a mapping")
        except (ValueError, TypeError):
            parsed = {"error": "malformed stored JSON payload"}
        # SQL identity wins over any accidental payload key collision.
        output.append({**parsed, "phase": phase, "item": str(item), "arm": arm, "cap": cap, "block": block})
    return output


def record_experiment(run_dir, idea_id, state, evidence_path, *, reason=None,
                      answer_dependent=False, scope=None):
    """Attach concrete extra-system evidence; no unbacked completion marker.

    Call after writing the actual experiment artifact. Pending/stopped/failed
    records require a reason. The record reports the artifact's scope; e.g.
    diagnostic_completed is never treated as trained or deployable QA.
    """
    run = Path(run_dir).resolve(); idea_id = int(idea_id)
    allowed = {"pending_input", "running", "diagnostic_completed", "trained",
               "qa_partial", "qa_completed", "stopped", "failed"}
    if idea_id not in range(1, 31) or state not in allowed:
        raise ValueError("invalid idea id or evidence state")
    if state in ("pending_input", "stopped", "failed") and not reason:
        raise ValueError("pending/stopped/failed evidence requires a specific reason")
    evidence = Path(evidence_path)
    if not evidence.is_absolute():
        evidence = run / evidence
    if not evidence.exists():
        raise ValueError("experiment evidence artifact does not exist")
    path = run / "idea_evidence.json"
    ledger = _json(path, {"format_version": 1, "ideas": {}})
    ledger["ideas"][str(idea_id)] = dict(state=state, evidence_path=str(evidence.resolve()),
        reason=reason, answer_dependent=bool(answer_dependent), scope=scope,
        updated=datetime.now(timezone.utc).isoformat())
    _atomic_json(path, ledger)


def _series_identity(arm, jobs):
    if arm in jobs:
        return jobs[arm]["variant"], int(jobs[arm]["seed"])
    if arm in ("bag11", "bag23", "bag37"):
        return "old_bag", int(arm[3:])
    match = re.fullmatch(r"medium(768|896)_bag(11|23|37)", arm)
    if match:
        return f"medium{match.group(1)}_bag", int(match.group(2))
    match = re.fullmatch(r"(.+)__seed_(\d+)", arm)
    if match:
        return match.group(1), int(match.group(2))
    return arm, None


def _series(calls, jobs, requested_seeds):
    values, expected = {}, {}
    for row in calls:
        if row["phase"] not in ("screen", "confirm", "side") or row["block"] != 0:
            continue
        if not row.get("dataset") or not row.get("parent_id"):
            continue
        series, seed = _series_identity(row["arm"], jobs)
        key = (row["phase"], row["dataset"], series)
        score = row.get("score")
        error = bool(row.get("error") or row.get("failed"))
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            score, error = 0.0, True
        entry = {"score": float(score), "parent": str(row["parent_id"]),
                 "truncated": bool(row.get("truncated")), "error": error}
        item = values.setdefault(key, {}).setdefault(row["item"], {})
        if seed in item:
            raise ValueError(f"duplicate QA for {key}/{row['item']}/seed={seed}; do not mix caps")
        item[seed] = entry
        expected[key] = tuple(requested_seeds) if seed is not None else (None,)
    # Pending seeds in the ledger remain required even before they produce QA.
    for key in expected:
        if key[2] == "old_bag":
            expected[key] = (11, 23, 37)
    return values, expected


def _complete_items(items, seeds):
    missing = sum(len(set(seeds) - set(by_seed)) for by_seed in items.values())
    output = {}
    for item, by_seed in items.items():
        if set(seeds) - set(by_seed):
            continue
        parents = {by_seed[seed]["parent"] for seed in seeds}
        if len(parents) != 1:
            raise ValueError("seed replicas disagree about source parent identity")
        output[item] = dict(score=sum(by_seed[seed]["score"] for seed in seeds) / len(seeds),
                            parent=next(iter(parents)))
    return output, missing


def _paired_bootstrap(delta, parents, samples, seed):
    if samples < 1:
        raise ValueError("positive bootstrap samples required")
    unique = list(dict.fromkeys(parents))
    sums = np.array([sum(d for d, parent in zip(delta, parents) if parent == p) for p in unique])
    counts = np.array([sum(parent == p for parent in parents) for p in unique])
    if not len(unique):
        return None
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(unique), size=(samples, len(unique)))
    estimates = sums[draw].sum(1) / counts[draw].sum(1)
    return (100 * np.quantile(estimates, [.025, .975])).tolist()


def _acquisition_costs(run):
    """Summarize actual cached label-stage wall time without reading tensor pages."""
    index = _json(run / "cache/index.json", {})
    rosters = _json(run / "cache/active_rosters.json", {})
    result = dict(scope="label-count-matched acquisition diagnostic, not teacher-time-matched",
        time_unit="recorded offline label-stage elapsed wall seconds, not GPU kernel time",
        dedicated_acquisition_runs=False, shared_cache_labels_other_fit_rows=True, rosters={})
    if not isinstance(index, Mapping) or not index.get("complete") or not rosters:
        return {**result, "status": "pending_complete_cache_and_rosters"}
    import torch
    stage_times = {}
    for entry in index.get("rows", []):
        if entry.get("role") != "fit":
            continue
        path = Path(entry["path"])
        if not path.is_absolute(): path = run / path
        if not path.exists(): continue
        row = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        times = row.get("teacher_stage_seconds")
        if isinstance(times, Mapping):
            stage_times[str(entry["item_id"])] = {key: float(value) for key, value in times.items()
                if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0}
        del row
    for name in ("random_fit", "active_fit"):
        ids = list(map(str, rosters.get(name, [])))
        sums = {}
        for item in ids:
            for key, value in stage_times.get(item, {}).items():
                sums[key] = sums.get(key, 0.) + value
        result["rosters"][name] = dict(n=len(ids), rows_with_timing=sum(item in stage_times for item in ids),
            stage_seconds=sums, all_cached_label_stage_seconds=sum(sums.values()),
            primary_teacher_alias0_seconds=sums.get("alias_0"),
            missing_timing_items=[item for item in ids if item not in stage_times])
    result["status"] = "complete" if all(not value["missing_timing_items"] for value in result["rosters"].values()) else "partial"
    random_time = result["rosters"]["random_fit"]["primary_teacher_alias0_seconds"]
    active_time = result["rosters"]["active_fit"]["primary_teacher_alias0_seconds"]
    result["active_over_random_primary_teacher_time_ratio"] = active_time / random_time if active_time is not None and random_time else None
    return result


def _compare(values, expected, phase, dataset, candidate, control, samples):
    akey, bkey = (phase, dataset, candidate), (phase, dataset, control)
    if akey not in values or bkey not in values:
        return {"status": "pending_qa", "candidate": candidate, "control": control}
    amap, amiss = _complete_items(values[akey], expected[akey])
    bmap, bmiss = _complete_items(values[bkey], expected[bkey])
    scope = {"screen": "exploratory_discovery", "confirm": "heldout_confirmation",
             "side": "previously_observed_native_task_diagnostic"}[phase]
    result = {"candidate": candidate, "control": control, "missing_seed_cells": amiss + bmiss,
              "scope": scope, "metric": "auxiliary_row_accuracy_not_F1" if dataset == "POPE" else "native_per_item_score",
              "success_threshold": .8, "seed_aggregation": "mean_of_all_preregistered_seeds"}
    if amiss or bmiss:
        return {**result, "status": "pending_all_seeds"}
    if set(amap) != set(bmap):
        return {**result, "status": "pending_paired_items", "candidate_items": len(amap), "control_items": len(bmap)}
    items = sorted(amap)
    if not items:
        return {**result, "status": "pending_paired_items"}
    if any(amap[item]["parent"] != bmap[item]["parent"] for item in items):
        raise ValueError("paired comparison source-parent mismatch")
    delta = [amap[item]["score"] - bmap[item]["score"] for item in items]
    parents = [amap[item]["parent"] for item in items]
    result.update(status="paired", n=len(items), parent_clusters=len(set(parents)),
        delta_pp=100 * sum(delta) / len(delta),
        parent_bootstrap_95ci_pp=_paired_bootstrap(delta, parents, samples, seed=20261115),
        improved_items=sum(d > 1e-12 for d in delta), worsened_items=sum(d < -1e-12 for d in delta))
    seed_counts = {}
    aseeds, bseeds = expected[akey], expected[bkey]
    # Repair/break is measured for each deployed seed, then averaged; it is
    # never a success threshold applied to a fictional seed-ensemble answer.
    if aseeds == bseeds or bseeds == (None,):
        for seed in aseeds:
            bs = seed if seed in bseeds else None
            pairs = [(values[akey][item][seed]["score"], values[bkey][item][bs]["score"]) for item in items]
            seed_counts[str(seed)] = dict(repair=sum(b < .8 <= a for a, b in pairs),
                breakage=sum(a < .8 <= b for a, b in pairs),
                candidate_success=sum(a >= .8 for a, b in pairs), control_success=sum(b >= .8 for a, b in pairs))
        result["per_seed_repair_break"] = seed_counts
        result["mean_repair_count"] = sum(r["repair"] for r in seed_counts.values()) / len(seed_counts)
        result["mean_break_count"] = sum(r["breakage"] for r in seed_counts.values()) / len(seed_counts)
    return result


def build_report(run_dir, write=True, *, bootstrap_samples=2000):
    """Build the full 30-row dashboard from durable raw evidence, without GPU."""
    run = Path(run_dir).resolve()
    training = _json(run / "training/ledger.json", {"jobs": {}})
    jobs = training.get("jobs", {})
    jobs = dict(jobs)
    inputs = _json(run / "input_training/ledger.json", {"jobs": {}})
    input_controls = {"ordinaryKD": "rres512", "randommaskKD": "ordinaryKD", "visibilityKD": "ordinaryKD",
                      "ordinary_resizer": "once_bicubic", "discriminative_resizer": "ordinary_resizer"}
    for key, job in inputs.get("jobs", {}).items():
        jobs[key] = dict(job, variant=job["kind"], matched_control=input_controls[job["kind"]])
        if not jobs[key].get("reason") and isinstance(job.get("summary"), Mapping):
            jobs[key]["reason"] = job["summary"].get("reason", job["summary"].get("status"))
    routing = _json(run / "routing/summary.json", {})
    for job in routing.get("jobs", []):
        match = re.fullmatch(r"(.+)__seed_(\d+)", job["name"])
        if match:
            jobs[job["name"]] = dict(variant=match.group(1), seed=int(match.group(2)), status="trained",
                checkpoint=job["path"], matched_control="failure_edge" if job.get("idea") == 7 else "rres512")
    calls = _calls(run)
    seeds = tuple(training.get("requested_seeds", (11, 23, 37)))
    values, expected = _series(calls, jobs, seeds)
    manifest = _json(run / "manifest.json", {"datasets": {}})
    expected_counts = {(role, dataset): len(splits.get(role, []))
        for dataset, splits in manifest.get("datasets", {}).items() for role in ("screen", "confirm")}
    side_manifest = _json(run / "side_manifest.json", {"datasets": {}})
    expected_counts.update({("side", dataset): len(items) for dataset, items in side_manifest.get("datasets", {}).items()})
    summary = {}
    for key, items in values.items():
        complete, missing = _complete_items(items, expected[key])
        phase, dataset, series = key
        observed = [row for by_seed in items.values() for row in by_seed.values()]
        need = expected_counts.get((phase, dataset))
        summary.setdefault(phase, {}).setdefault(dataset, {})[series] = {
            "n_items_recorded": len(items), "n_items_all_seeds": len(complete),
            "expected_items": need, "required_seeds": list(expected[key]), "missing_seed_cells": missing,
            "score_percent": 100 * sum(r["score"] for r in complete.values()) / len(complete) if complete else None,
            "truncated_outputs": sum(r["truncated"] for r in observed),
            "error_outputs": sum(r["error"] for r in observed),
            "metric": "auxiliary_accuracy_not_F1" if dataset == "POPE" else "native_per_item_score",
            "status": "complete" if not missing and need is not None and len(complete) == need else "partial",
            "score_scope": "all_seed_mean_observed_items_errors_as_zero_truncations_retained"}
    controls = {"once_bicubic": "rres512", "once_lanczos": "rres512", "rectangular256": "rres512",
        "monotone256": "uniform_bilinear256", "medium768_bag": "old_bag", "medium896_bag": "old_bag",
        "old_bag": "b1", "structure_atomic": "structure_random_atomic", "structure_field": "old_bag",
        "structure_paths": "old_bag", "structure_negative": "old_bag", "side_paths": "side_bag",
        "side_negative": "side_bag", "failure_detail": "failure_edge", "failure_edge": "failure_base",
        "repair_break": "rres512", "side_role_options": "side_role_options_subset_control"}
    for job in jobs.values():
        if job.get("matched_control") and job["variant"] != job["matched_control"]:
            controls[job["variant"]] = job["matched_control"]
        elif job["variant"] == "trainfullbag":
            controls["trainfullbag"] = "b1"
    comparisons = []
    for phase, datasets in summary.items():
        for dataset, series in datasets.items():
            for candidate, control in controls.items():
                if candidate in series:
                    comparisons.append(dict(phase=phase, dataset=dataset,
                        **_compare(values, expected, phase, dataset, candidate, control, bootstrap_samples)))
    # Equal-dataset means keep benchmark sizes from setting task importance.
    aggregates = []
    for phase in ("screen", "confirm"):
        for candidate, control in controls.items():
            compared = [r for r in comparisons if r["phase"] == phase and r["candidate"] == candidate and r["control"] == control]
            paired = [r for r in compared if r["status"] == "paired"]
            if paired:
                aggregates.append(dict(phase=phase, candidate=candidate, control=control,
                    datasets=[r["dataset"] for r in paired], equal_dataset_delta_pp=sum(r["delta_pp"] for r in paired) / len(paired),
                    worst_dataset_delta_pp=min(r["delta_pp"] for r in paired),
                    complete_datasets=len(paired) == len(manifest.get("datasets", {})) and all(
                        summary[phase][r["dataset"]].get(candidate, {}).get("status") == "complete" and
                        summary[phase][r["dataset"]].get(control, {}).get("status") == "complete" for r in paired),
                    scope="exploratory_discovery" if phase == "screen" else "heldout_confirmation"))
    timing = {}
    for row in calls:
        if not (row["phase"] == "timing" or row["phase"].endswith("_timing")) or not isinstance(row.get("elapsed_ms"), (int, float)):
            continue
        if not math.isfinite(row["elapsed_ms"]) or row["elapsed_ms"] <= 0:
            continue
        timing.setdefault(row["arm"], {}).setdefault(str(row["cap"]), []).append(row["elapsed_ms"])
    timing = {arm: {cap: {"n": len(samples), "median_ms": median(samples), "includes_input_sha_validation": True} for cap, samples in caps.items()}
              for arm, caps in timing.items()}
    native_side = {}
    if side_manifest.get("datasets"):
        from scripts.student_broad.metrics import aggregate_metrics
        for dataset, items in side_manifest["datasets"].items():
            selected = [r for r in calls if r["phase"] == "side" and r.get("dataset") == dataset]
            for arm in sorted({r["arm"] for r in selected}):
                records = {r["item"]: r for r in selected if r["arm"] == arm}
                try:
                    native_side.setdefault(dataset, {})[arm] = aggregate_metrics(dataset, items, records)
                except (ValueError, KeyError, TypeError) as exc:
                    native_side.setdefault(dataset, {})[arm] = {"status": "metric_error", "reason": str(exc)}
    native_side_means = {}
    for dataset, arms in native_side.items():
        groups = {}
        for arm, metric in arms.items():
            series, seed = _series_identity(arm, jobs)
            groups.setdefault(series, {})[seed] = metric
        for series, metrics in groups.items():
            required = seeds if next(iter(metrics)) is not None else (None,)
            usable = all(seed in metrics and metrics[seed].get("primary_score") is not None for seed in required)
            native_side_means.setdefault(dataset, {})[series] = dict(
                status="complete_all_seeds" if usable else "pending_all_seeds_or_items",
                primary_metric=next(iter(metrics.values())).get("primary_metric"),
                score_percent=100 * sum(metrics[seed]["primary_score"] for seed in required) / len(required) if usable else None,
                required_seeds=list(required), scope="previously_observed_native_task_diagnostic")
    extra = _json(run / "idea_evidence.json", {"ideas": {}}).get("ideas", {})
    acquisition = _acquisition_costs(run)
    rows = []
    here = Path(__file__).resolve().parent
    for idea in catalog():
        number = idea["id"]; source_name, symbol = IMPLEMENTATIONS[number]
        source = here / source_name
        implemented = source.exists() and symbol in source.read_text()
        related_jobs = [dict(key=key, **job) for key, job in jobs.items()
                        if job.get("variant") in IDEA_VARIANTS.get(number, ())]
        arm_names = set(P0_ARMS.get(number, ())) | {job["key"] for job in related_jobs}
        for row in calls:
            series, seed = _series_identity(row["arm"], jobs)
            if series in STRUCTURE_SERIES.get(number, ()):
                arm_names.add(row["arm"])
        qa = [r for r in calls if r["phase"] in ("screen", "confirm", "side") and r["arm"] in arm_names]
        diagnostics = [r for r in calls if r["phase"] == "systems" and r.get("idea") == number]
        reason = None
        if qa:
            observed_roles = sorted({r["phase"] for r in qa})
            state = "confirmation_qa_recorded" if "confirm" in observed_roles else "discovery_qa_recorded"
        elif diagnostics:
            state = "diagnostic_recorded"
            reason = "小面板机制诊断；保留错误、答案依赖与离线 oracle 范围，不计为完整训练/确认 QA。"
        elif any(job.get("status") == "trained" for job in related_jobs):
            state = "trained_no_qa"
            reason = "已训练，尚无该方法的真实 held-out QA。"
        elif any(job.get("status") == "running" for job in related_jobs):
            state = "training_running"
        elif related_jobs:
            state = "pending_input" if all(j.get("status") == "pending_input" for j in related_jobs) else "training_failed"
            reason = "; ".join(dict.fromkeys(j.get("reason", j.get("error", "训练尚未完成")) for j in related_jobs))
        else:
            state = "implemented_no_experiment" if implemented else "not_implemented"
            reason = PENDING.get(number, "需要实际机制检查、匹配训练/控制、全部 seed QA 与端到端成本。")
        evidence = [str(source)]
        if related_jobs and (run / "training/ledger.json").exists(): evidence.append(str(run / "training/ledger.json"))
        if qa: evidence.append(str(run / "results.sqlite"))
        if diagnostics: evidence.append(str(run / "results.sqlite"))
        if number in (7, 30) and routing: evidence.append(str(run / "routing/summary.json"))
        if number in (3, 5) and inputs.get("jobs"): evidence.append(str(run / "input_training/ledger.json"))
        if number in (21, 22, 23, 24) and (run / "structure_summary.json").exists():
            evidence.append(str(run / "structure_summary.json"))
        attached = extra.get(str(number))
        if attached:
            evidence.append(attached["evidence_path"])
            # Extra diagnostics cannot overwrite already observed real QA.
            if not qa:
                state, reason = attached["state"], attached.get("reason")
        rows.append(dict(idea, state=state, evidence=list(dict.fromkeys(evidence)),
            implementation_state="implemented" if implemented else "missing",
            experiment_state=state, pending_reason=reason, evidence_paths=list(dict.fromkeys(evidence)),
            jobs=[{k: j[k] for k in ("key", "seed", "status", "checkpoint", "reason") if k in j} for j in related_jobs],
            qa_outputs=len(qa), truncated_outputs=sum(bool(r.get("truncated")) for r in qa),
            error_outputs=sum(bool(r.get("error") or r.get("failed")) for r in qa),
            diagnostic_calls=len(diagnostics), diagnostic_errors=sum(bool(r.get("error")) for r in diagnostics),
            acquisition_scope=acquisition if number == 20 else None,
            extra_evidence=attached))
    result = dict(format_version=1, updated=datetime.now(timezone.utc).isoformat(),
        scope="TRAIN discovery is exploratory; confirmation is separate; no automatic novelty/effectiveness claim.",
        raw_results=str(run / "results.sqlite"), ideas=rows, qa_summary=summary,
        comparisons=comparisons, equal_dataset_comparisons=aggregates, timing=timing,
        native_side_metrics=native_side, native_side_seed_means=native_side_means,
        side_scope=side_manifest.get("scope"), current_status=_json(run / "status.json", {}),
        acquisition=acquisition,
        timing_scope="Fresh end-to-end calls include the current implementation's input SHA validation, image loading, context/selector and generation; exclude model loading.",
        error_calls=sum(bool(r.get("error") or r.get("failed")) for r in calls),
        unscored_calls=sum("score" not in r for r in calls),
        bootstrap=dict(unit="source_parent_cluster", samples=bootstrap_samples, seed=20261115,
                       scope="paired_difference_CI_not_multiple_comparison_adjusted",
                       seed_uncertainty="all_seed_means_and_per_seed_counts_reported_no_seed_resampling"))
    if write:
        _atomic_json(run / "report.json", result)
        lines = ["# 30 个 idea 实现与实验进度", "", result["scope"], "",
            "实现、训练、真实 QA、确认实验分别记录；缺失输入不计为完成。错误与截断保留在主分母。", "",
            "| ID | Idea | 优先级 | 实现 | 实验状态 | QA 输出 | 待解决原因 |", "|---:|---|---:|---|---|---:|---|"]
        for row in rows:
            reason = (row["pending_reason"] or "").replace("|", "/").replace("\n", " ")
            lines.append(f"| {row['id']} | {row['title']} | {row['priority']} | {row['implementation_state']} | {row['experiment_state']} | {row['qa_outputs']} | {reason[:240]} |")
        lines += ["", "## 配对 QA 差值", "", "screen 为探索，confirm 为独立确认；多 seed 使用预注册全部 seed 均值，不选择最佳 seed。", "",
            "| 阶段 | 数据集 | 指标 | 方法 | 对照 | 配对数 | 差值 pp | 父文档 bootstrap 95% CI | 状态 |", "|---|---|---|---|---|---:|---:|---|---|"]
        for value in comparisons:
            ci = value.get("parent_bootstrap_95ci_pp")
            interval = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
            delta = f"{value['delta_pp']:.3f}" if "delta_pp" in value else ""
            metric = "辅助 accuracy，非 F1" if value.get("metric") == "auxiliary_row_accuracy_not_F1" else "原生逐题分数"
            lines.append(f"| {value['phase']} | {value['dataset']} | {metric} | {value['candidate']} | {value['control']} | {value.get('n','')} | {delta} | {interval} | {value['status']} |")
        if native_side_means:
            lines += ["", "## 原生任务诊断主指标", "", "这些公开图像此前已被项目观察；不参与训练、选点或主确认。POPE 下表使用原生 F1；上表为辅助 accuracy。", "",
                      "| 数据集 | 方法 | 原生主指标 | 全部 seed 均值 (%) | 状态 |", "|---|---|---|---:|---|"]
            for dataset, series in native_side_means.items():
                for name, value in series.items():
                    score = f"{value['score_percent']:.3f}" if value["score_percent"] is not None else ""
                    lines.append(f"| {dataset} | {name} | {value['primary_metric']} | {score} | {value['status']} |")
        lines += ["", "完整每 seed 修复/破坏计数、截断/错误数、计时、证据路径与待处理原因见 report.json。",
                  "当前实测计时包含输入图像 SHA 校验；不宣称排除了该验证开销。主动选样当前匹配标签数量，未匹配 teacher GPU 时间；实际分阶段标签耗时见 acquisition 字段。",
                  "当前快照可以来自仍在写入的 SQLite；最终结论需要完整输出与冻结审计。"]
        (run / "report.md").write_text("\n".join(lines) + "\n")
    return result
