"""CPU-only, paired analysis of the context-substitution diagnostic.

Scores are official native scores on [0, 1]. Domains receive equal weight;
within a domain the estimand is the mean QA score. Bootstrap draws resample
source parents, carrying every QA of a sampled parent together. No output or
model is changed here, and no training is initiated by a ``go`` decision.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from numbers import Real
from statistics import median
from typing import Mapping

import numpy as np


ARMS = ("full1024", "rres256", "dense_keep", "sparse_keep", "lr_context",
        "zero_context", "wrong_context", "mixed_context")
DIAGNOSTIC_ARMS = ("denseV_sparseDS", "sparseV_denseDS")
MECHANISM_ARMS = ("dense_keep", "sparse_keep", "lr_context", "zero_context",
                  "wrong_context", "mixed_context")
COMPARISONS = {
    "dense_keep_vs_sparse_keep": ("dense_keep", "sparse_keep"),
    "lr_context_vs_sparse_keep": ("lr_context", "sparse_keep"),
    "lr_context_vs_zero_context": ("lr_context", "zero_context"),
    "lr_context_vs_wrong_context": ("lr_context", "wrong_context"),
    "lr_context_vs_mixed_context": ("lr_context", "mixed_context"),
    "lr_context_vs_rres256": ("lr_context", "rres256"),
    "dense_keep_vs_full1024": ("dense_keep", "full1024"),
    "denseV_sparseDS_vs_sparse_keep": ("denseV_sparseDS", "sparse_keep"),
    "sparseV_denseDS_vs_sparse_keep": ("sparseV_denseDS", "sparse_keep"),
}


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _hash(value):
    # Used only for JSON input provenance. Invalid scores remain auditable even
    # when their non-finite representation cannot be encoded as a JSON number.
    def clean(item):
        if isinstance(item, Mapping):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        if isinstance(item, Real):
            return float(item) if math.isfinite(item) else str(item)
        if item is None or isinstance(item, (str, bool)):
            return item
        return str(item)
    encoded = json.dumps(clean(value), sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _interval(values, confidence):
    alpha = (1 - confidence) / 2
    return [float(x) for x in np.quantile(values, [alpha, 1 - alpha])]


def _gate(name, passed, value, threshold, **extra):
    return dict(name=name, passed=bool(passed), value=value,
                threshold=threshold, **extra)


def _decision(gates, pending=()):
    if pending:
        return dict(decision="hold", reasons=list(pending), gates=gates)
    failed = [g["name"] for g in gates if not g["passed"]]
    return dict(decision="stop" if failed else "go", reasons=failed, gates=gates)


def _timing_report(records, roster, datasets, summaries, timing_scope):
    """Dev timing medians are summaries, never independent per-QA replicates."""
    result = dict(scope=timing_scope, unit="ms", uncertainty_estimated=False,
                  aggregation="median per domain/arm, then equal-domain mean",
                  provenance="separate dev-panel summaries may be repeated on QA rows; "
                             "QA row count is not a timing sample size",
                  per_dataset={}, macro={}, ratios={})
    missing = []
    if not datasets:
        missing.append("empty_timing_panel")
    for dataset in datasets:
        result["per_dataset"][dataset] = {}
        keys = [key for key in roster if key[0] == dataset]
        for arm in ("dense_keep", "lr_context", "rres256"):
            fields = {"ttft_ms": [], "total_ms": []}
            for key in keys:
                row = records.get((*key, arm))
                timing = row.get("timing") if row else None
                for field in fields:
                    value = timing.get(field) if isinstance(timing, Mapping) else None
                    if _finite(value) and value > 0:
                        fields[field].append(float(value))
            if any(len(values) != len(keys) or not values for values in fields.values()):
                missing.append(f"incomplete_valid_dev_timing:{dataset}:{arm}")
                continue
            result["per_dataset"][dataset][arm] = {
                field: median(values) for field, values in fields.items()}
    for arm in ("dense_keep", "lr_context", "rres256"):
        if datasets and all(arm in result["per_dataset"][d] for d in datasets):
            result["macro"][arm] = {
                field: float(np.mean([result["per_dataset"][d][arm][field] for d in datasets]))
                for field in ("ttft_ms", "total_ms")}
    if timing_scope != "deployment":
        missing.append("timing_scope_is_diagnostic; executable_deployment_cost_not_established")
    if missing:
        return {**result, **_decision([], sorted(set(missing)))}
    lr, dense, rres = (result["macro"][arm] for arm in ("lr_context", "dense_keep", "rres256"))
    for baseline, values in (("dense_keep", dense), ("rres256", rres)):
        result["ratios"][f"lr_context_over_{baseline}"] = {
            field: lr[field] / values[field] for field in ("ttft_ms", "total_ms")}
    dense_ratio = result["ratios"]["lr_context_over_dense_keep"]
    rres_ratio = result["ratios"]["lr_context_over_rres256"]
    accuracy = summaries["lr_context_vs_rres256"]["macro"]
    if accuracy["delta_pp"] is None:
        return {**result, **_decision([], ["incomplete_lr_context_vs_rres256_accuracy"])}
    delta = accuracy["delta_pp"]
    # Tiny epsilon protects exact preregistered inclusive boundaries from
    # binary floating-point representation; it is not an effect-size margin.
    eps = 1e-10
    quality_route = delta + eps >= 2 and rres_ratio["ttft_ms"] <= 1.10 + eps and rres_ratio["total_ms"] <= 1.05 + eps
    speed_route = delta + eps >= 0 and rres_ratio["ttft_ms"] <= .90 + eps and rres_ratio["total_ms"] <= 1.00 + eps
    gates = [
        _gate("lr_at_least_10pct_faster_than_dense_in_both_latencies",
              dense_ratio["ttft_ms"] <= .90 + eps and dense_ratio["total_ms"] <= .90 + eps,
              dense_ratio, {"ttft_ms_max_ratio": .90, "total_ms_max_ratio": .90}),
        _gate("rres_competitive_quality_or_speed_route", quality_route or speed_route,
              {"accuracy_delta_pp": delta, **rres_ratio},
              {"quality_route": {"accuracy_min_pp": 2, "ttft_max_ratio": 1.10, "total_max_ratio": 1.05},
               "speed_route": {"accuracy_min_pp": 0, "ttft_max_ratio": .90, "total_max_ratio": 1.00}},
              quality_route_passed=bool(quality_route), speed_route_passed=bool(speed_route)),
    ]
    dominated = delta <= 0 and rres["ttft_ms"] <= lr["ttft_ms"] and rres["total_ms"] <= lr["total_ms"] and (
        delta < 0 or rres["ttft_ms"] < lr["ttft_ms"] or rres["total_ms"] < lr["total_ms"])
    return {**result, **_decision(gates), "rres_point_estimate_dominates_lr": bool(dominated),
            "accuracy_delta_vs_rres_pp": delta,
            "cost_gate_is_point_estimate_only": True}


def build_report(rows, *, expected_items=None, datasets=None, phase="screen",
                 expected_per_dataset=100, expected_domain_count=3,
                 bootstrap_samples=10000, seed=20261116, confidence=.95,
                 timing_scope="diagnostic"):
    """Return a JSON-serializable evidence and go/stop/hold report.

    ``expected_items`` is the frozen public roster of mappings containing
    ``dataset,item_id,parent_id`` (extra keys are ignored). Supply it whenever
    possible: inferring a roster from predictions cannot identify an entirely
    absent item. ``expected_per_dataset`` counts distinct source parents,
    not questions; set it explicitly to a smaller number in CPU toy tests.

    Error/missing/duplicate predictions invalidate completion and are never
    replaced with zero or removed to obtain a complete-case primary result.
    Truncated predictions retain their official score in every calculation.
    Timing fields are merged dev-panel summaries, not per-QA observations;
    ``total_ms`` must represent the fixed-16-token measurement. Set
    ``timing_scope='deployment'`` only when both measurements include the
    executable public-input pipeline and all context construction costs.
    """
    if not isinstance(bootstrap_samples, int) or bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be a positive integer")
    if not _finite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one")
    if timing_scope not in ("diagnostic", "deployment"):
        raise ValueError("timing_scope must be diagnostic or deployment")
    if expected_per_dataset is not None and (not isinstance(expected_per_dataset, int) or expected_per_dataset < 1):
        raise ValueError("expected_per_dataset must be positive or None")
    if expected_domain_count is not None and (not isinstance(expected_domain_count, int) or expected_domain_count < 1):
        raise ValueError("expected_domain_count must be positive or None")
    rows = list(rows)
    selected = []
    malformed = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            malformed.append(dict(index=index, reason="row_is_not_a_mapping")); continue
        if row.get("phase") != phase:
            continue
        if any(row.get(field) in (None, "") for field in ("dataset", "item_id", "parent_id", "arm")):
            malformed.append(dict(index=index, reason="missing_prediction_identity")); continue
        selected.append({**row, **{field: str(row[field]) for field in ("dataset", "item_id", "parent_id", "arm")}})
    selected.sort(key=lambda r: (r["dataset"], r["item_id"], r["arm"], str(r["parent_id"])))
    roster, roster_problems = {}, []
    source = list(expected_items) if expected_items is not None else selected
    for item in source:
        if not isinstance(item, Mapping) or any(item.get(f) in (None, "") for f in ("dataset", "item_id", "parent_id")):
            roster_problems.append("malformed_expected_item"); continue
        key = (str(item["dataset"]), str(item["item_id"]))
        parent = str(item["parent_id"])
        if key in roster and roster[key] != parent:
            roster_problems.append(f"conflicting_roster_parent:{key}")
        if expected_items is not None and key in roster:
            roster_problems.append(f"duplicate_roster_item:{key}")
        roster[key] = parent
    roster = dict(sorted(roster.items()))
    datasets = tuple(sorted(set(map(str, datasets)))) if datasets is not None else tuple(sorted({k[0] for k in roster}))
    if not datasets:
        roster_problems.append("empty_panel")
    if expected_domain_count is not None and len(datasets) != expected_domain_count:
        roster_problems.append(f"domain_count:{len(datasets)}_expected:{expected_domain_count}")
    if any(key[0] not in datasets for key in roster):
        roster_problems.append("roster_contains_unexpected_dataset")
    roster = {k: v for k, v in roster.items() if k[0] in datasets}
    for dataset in datasets:
        parents = {p for k, p in roster.items() if k[0] == dataset}
        if not parents:
            roster_problems.append(f"empty_dataset:{dataset}")
        if expected_per_dataset is not None and len(parents) != expected_per_dataset:
            roster_problems.append(f"parent_count:{dataset}:{len(parents)}_expected:{expected_per_dataset}")
    by_key, errors, truncated, unexpected = defaultdict(list), [], [], []
    for row in selected:
        key = (row["dataset"], row["item_id"])
        identity = dict(dataset=row["dataset"], item_id=row["item_id"], parent_id=row["parent_id"], arm=row["arm"])
        if key not in roster or row["arm"] not in ARMS + DIAGNOSTIC_ARMS:
            unexpected.append(identity); continue
        if row["parent_id"] != roster[key]:
            errors.append({**identity, "error": "parent_id_disagrees_with_frozen_roster"}); continue
        score = row.get("score")
        invalid = row.get("error") or row.get("failed") or row.get("status") in ("failed", "error")
        if not _finite(score) or not 0 <= score <= 1:
            invalid = invalid or f"invalid_native_score:{score!r}"
        if invalid:
            errors.append({**identity, "error": invalid})
        if row.get("truncated"):
            truncated.append({**identity, "score": float(score) if _finite(score) else None,
                              "retained_in_primary": not bool(invalid)})
        by_key[(*key, row["arm"])].append((row, not bool(invalid)))
    duplicate_keys = [dict(dataset=k[0], item_id=k[1], arm=k[2], count=len(v))
                      for k, v in sorted(by_key.items()) if len(v) > 1]
    records = {key: values[0][0] for key, values in by_key.items() if len(values) == 1 and values[0][1]}
    active_arms = ARMS + tuple(a for a in DIAGNOSTIC_ARMS if any(k[2] == a for k in by_key))
    coverage = dict(expected_items=len(roster), expected_parents=len({(k[0], p) for k, p in roster.items()}),
                    roster_supplied=expected_items is not None,
                    roster_inference_limitation=None if expected_items is not None else
                    "whole missing items cannot be found without the frozen expected roster",
                    malformed_rows=malformed, roster_problems=roster_problems,
                    error_rows=errors, truncated_rows=truncated, duplicate_rows=duplicate_keys,
                    unexpected_rows=unexpected, arms={})
    for arm in active_arms:
        missing = [dict(dataset=k[0], item_id=k[1], parent_id=p) for k, p in roster.items() if (*k, arm) not in records]
        coverage["arms"][arm] = dict(valid_items=len(roster) - len(missing), expected_items=len(roster),
            missing_or_invalid=missing, complete=bool(roster) and not missing,
            truncated=sum(r["arm"] == arm and r["retained_in_primary"] for r in truncated))
    global_problem = bool(malformed or roster_problems or unexpected or duplicate_keys)
    coverage["complete"] = not global_problem and all(coverage["arms"][a]["complete"] for a in ARMS)
    # Shared parent draws couple every contrast and the gap recovery ratio.
    rng = np.random.default_rng(seed)
    draws, domain_stats, arm_scores = {}, {}, {}
    for dataset in datasets:
        keys = [k for k in roster if k[0] == dataset]
        parents = sorted({roster[k] for k in keys})
        domain_stats[dataset] = dict(items=len(keys), parents=len(parents))
        if not parents:
            continue
        draw = rng.integers(0, len(parents), size=(bootstrap_samples, len(parents)))
        counts = np.array([sum(roster[k] == p for k in keys) for p in parents])
        denominators = counts[draw].sum(axis=1)
        for arm in active_arms:
            values = [records.get((*k, arm)) for k in keys]
            if any(v is None for v in values):
                continue
            scores = np.array([float(v["score"]) for v in values])
            sums = np.array([sum(s for s, k in zip(scores, keys) if roster[k] == p) for p in parents])
            draws[(dataset, arm)] = sums[draw].sum(axis=1) / denominators
            arm_scores[(dataset, arm)] = float(scores.mean())
    scores_report = {}
    for arm in active_arms:
        per_dataset = {}
        for dataset in datasets:
            key = (dataset, arm)
            per_dataset[dataset] = {**domain_stats[dataset], "complete": key in draws,
                "score_percent": 100 * arm_scores[key] if key in draws else None,
                "ci_percent": _interval(100 * draws[key], confidence) if key in draws else None}
        complete = bool(datasets) and all((d, arm) in draws for d in datasets)
        scores_report[arm] = dict(per_dataset=per_dataset, complete=complete,
            macro_percent=float(np.mean([arm_scores[(d, arm)] for d in datasets])) * 100 if complete else None,
            macro_ci_percent=_interval(np.mean([draws[(d, arm)] for d in datasets], axis=0) * 100, confidence) if complete else None)
    comparisons, contrast_draws = {}, {}
    for name, (a, b) in COMPARISONS.items():
        if a not in active_arms or b not in active_arms:
            continue
        per_dataset = {}
        for dataset in datasets:
            complete = (dataset, a) in draws and (dataset, b) in draws
            delta = (draws[(dataset, a)] - draws[(dataset, b)]) * 100 if complete else None
            if complete:
                contrast_draws[(dataset, name)] = delta
            per_dataset[dataset] = {**domain_stats[dataset], "complete": complete,
                "delta_pp": (arm_scores[(dataset, a)] - arm_scores[(dataset, b)]) * 100 if complete else None,
                "ci_pp": _interval(delta, confidence) if complete else None}
        complete = bool(datasets) and all(v["complete"] for v in per_dataset.values())
        if complete:
            contrast_draws[("macro", name)] = np.mean([contrast_draws[(d, name)] for d in datasets], axis=0)
        comparisons[name] = dict(arms=[a, b], per_dataset=per_dataset,
            macro=dict(complete=complete,
                delta_pp=float(np.mean([v["delta_pp"] for v in per_dataset.values()])) if complete else None,
                ci_pp=_interval(contrast_draws[("macro", name)], confidence) if complete else None))
    recovery = {}
    for dataset in (*datasets, "macro"):
        gap_name, gain_name = "dense_keep_vs_sparse_keep", "lr_context_vs_sparse_keep"
        stats = (comparisons[gap_name]["macro"], comparisons[gain_name]["macro"]) if dataset == "macro" else (
            comparisons[gap_name]["per_dataset"][dataset], comparisons[gain_name]["per_dataset"][dataset])
        gap, gain = (v["delta_pp"] for v in stats)
        entry = dict(gap_pp=gap, lr_gain_pp=gain, recovery_fraction=None,
                     conditional_positive_gap_ci=None, positive_gap_bootstrap_fraction=None,
                     ci_scope="conditional on bootstrap gap > 0; unstable denominators are disclosed, not clipped")
        if gap is not None and gain is not None and gap > 0:
            entry["recovery_fraction"] = gain / gap
            gap_draws = contrast_draws[(dataset, gap_name)]
            positive = gap_draws > 0
            entry["positive_gap_bootstrap_fraction"] = float(positive.mean())
            if positive.any():
                ratio = contrast_draws[(dataset, gain_name)][positive] / gap_draws[positive]
                entry["conditional_positive_gap_ci"] = _interval(ratio, confidence)
        recovery[dataset] = entry
    mechanism_pending = []
    if global_problem:
        mechanism_pending.append("prediction_identity_or_roster_audit_failed")
    if not all(coverage["arms"][a]["complete"] for a in MECHANISM_ARMS):
        mechanism_pending.append("missing_or_invalid_mechanism_predictions")
    gates = []
    if not mechanism_pending:
        gap = comparisons["dense_keep_vs_sparse_keep"]["macro"]
        gain = comparisons["lr_context_vs_sparse_keep"]["macro"]
        ratio = recovery["macro"]["recovery_fraction"]
        eps = 1e-10
        gates = [
            _gate("dense_sparse_gap_at_least_3pp_with_positive_ci", gap["delta_pp"] + eps >= 3 and gap["ci_pp"][0] > 0,
                  gap, {"delta_min_pp": 3, "ci_lower_strictly_above_pp": 0}),
            _gate("lr_recovers_at_least_half_gap_with_positive_gain_ci", ratio is not None and ratio + eps >= .5 and gain["ci_pp"][0] > 0,
                  dict(recovery_fraction=ratio, **gain), {"recovery_min_fraction": .5, "gain_ci_lower_strictly_above_pp": 0}),
        ]
        domain_gains = {dataset: comparisons["lr_context_vs_sparse_keep"]["per_dataset"][dataset]["delta_pp"]
                        for dataset in datasets}
        gates.append(_gate("lr_worst_domain_vs_sparse_at_least_minus_2pp",
                           min(domain_gains.values()) + eps >= -2,
                           domain_gains, {"worst_domain_delta_min_pp": -2}))
        for baseline, threshold in (("zero_context", 2), ("wrong_context", 2), ("mixed_context", 1)):
            value = comparisons[f"lr_context_vs_{baseline}"]["macro"]["delta_pp"]
            gates.append(_gate(f"lr_beats_{baseline}_by_{threshold}pp", value + eps >= threshold, value, threshold))
    mechanism = {**_decision(gates, mechanism_pending), "scope": "exploratory_mechanism_screen",
                 "multiplicity_corrected": False}
    timing = _timing_report(records, roster, datasets, comparisons, timing_scope)
    pending = []
    if phase != "screen":
        pending.append("decision_rules_are_registered_for_screen_only; independent_confirmation_rules_required")
    if not coverage["complete"]:
        pending.append("incomplete_or_invalid_required_eight_arm_panel")
    if mechanism["decision"] == "hold" or timing["decision"] == "hold":
        pending.append("mechanism_or_executable_cost_evidence_pending")
    if pending:
        decision, reasons = "hold", pending
    else:
        decision = "go" if mechanism["decision"] == timing["decision"] == "go" else "stop"
        reasons = mechanism["reasons"] + timing["reasons"]
    confirmation_summary = None
    if phase == "confirm":
        confirmation_summary = dict(
            scope="descriptive reapplication of preregistered screen thresholds; no new promotion",
            mechanism_thresholds_match=mechanism["decision"] == "go",
            cost_thresholds_match=timing["decision"] == "go",
            complete=coverage["complete"],
            explanation="Confirmation estimates and paired intervals are reported separately. "
                        "The screen thresholds do not create a recursive confirmation or establish a new method claim.")
    return dict(format_version=1, phase=phase, decision=decision, reasons=reasons,
        decision_scope="eligibility for independent confirmation, never a training or paper-success claim",
        bootstrap=dict(method="dataset-stratified paired source-parent cluster percentile bootstrap",
                       samples=bootstrap_samples, seed=seed, confidence=confidence,
                       same_draws_all_arms=True, macro="equal-domain mean of domain QA means"),
        provenance=dict(input_rows_sha256=_hash(rows), selected_rows_sha256=_hash(selected),
                        expected_roster_sha256=_hash([dict(dataset=k[0], item_id=k[1], parent_id=p) for k, p in roster.items()])),
        coverage=coverage, scores=scores_report, paired_comparisons=comparisons,
        gap_recovery=recovery, mechanism=mechanism, deployability=timing,
        confirmation_summary=confirmation_summary,
        next_stage=dict(decision=decision, action="independent_confirmation" if decision == "go" else "none",
                        training_started=False,
                        requires=["independent confirmation before mechanism success claims",
                                  "ordinary feature KD and strong pruning/merging baselines before a method claim",
                                  "a separate preregistered training protocol after confirmation and cost gates"],
                        no_novelty_claim=True),
        limitations=["screen gates are exploratory and are not multiplicity corrected",
                     "native domain scores are different metrics; macro weights domains equally",
                     "parent-cluster intervals do not address previous project exposure or pretrained-data overlap",
                     "dev timing point-estimate gates have no latency confidence interval",
                     "mechanism evidence alone establishes neither a trained method nor deployment superiority"])
