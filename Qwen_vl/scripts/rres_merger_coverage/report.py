"""Audit coverage controls and score the fixed-language-grid merger comparison."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_auto_roi.analyze import exact
from scripts.rres_merger_crossover.report import ARMS as CROSSOVER_ARMS, STRATA, inputs, ledger, reference_rows
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha


ARMS = ("N", "P", "U", "S")
SCORE_ARMS = ("A", "B", *ARMS)
METRICS = ("lexical_exact", "vqa_consensus")
CONTRASTS = (("B", "A"), ("N", "A"), ("P", "A"), ("P", "N"), ("P", "S"), ("P", "U"),
             ("U", "N"), ("S", "N"), ("U", "S"))
EPS = 1e-9
RMS_TOLERANCE = .01
COUNTS = {"gate": 8, "qa": 1220}
MATCHED_BA_FIELDS = (
    "donor_grid_thw", "vision_grid_thw", "receiver_grid_thw", "grid_thw", "visual_k", "donor_k",
    "vision_calls", "image_feature_calls", "image_slots", "donor_source_sha256", "receiver_source_sha256",
    "donor_rgb_sha256", "receiver_rgb_sha256", "donor_packed_sha256", "receiver_packed_sha256",
    "donor_pixel_values_shape", "receiver_pixel_values_shape", "donor_features_sha256", "prompt_sha256",
    "rendered_prompt_sha256", "input_ids_sha256", "prompt_tokens", "text_prompt_tokens",
    "prefill_position_ids_sha256", "prefill_cache_position_sha256", "rope_deltas_sha256",
    "next_decode_position_ids_sha256", "prefill_cache_length_before", "prefill_cache_length", "map_sha256",
)
N_REPLAY_FIELDS = ("answer", "token_ids", "generated_tokens", "truncated", "step_logits_sha256",
                   "first_logits_sha256", "mapped_features_sha256", "consumed_features_sha256",
                   "decode_position_ids_sha256", "final_cache_length")


def json_sha(value, sort_keys=False):
    return sha256(json.dumps(value, sort_keys=sort_keys, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=None)
def overlap_witness(donor_grid, receiver_grid, nearest):
    dh, dw = (n // 2 for n in donor_grid[1:])
    rh, rw = (n // 2 for n in receiver_grid[1:])
    indices, areas = [], []
    occupied = np.zeros(dh * dw, dtype=int)
    nearest_area = np.zeros_like(occupied)
    donor_cols, donor_rows = np.arange(dw), np.arange(dh)
    for y in range(rh):
        fy = np.clip(np.minimum((y + 1) * dh, (donor_rows + 1) * rh) - np.maximum(y * dh, donor_rows * rh), 0, None)
        for x in range(rw):
            fx = np.clip(np.minimum((x + 1) * dw, (donor_cols + 1) * rw) - np.maximum(x * dw, donor_cols * rw), 0, None)
            footprint = np.outer(fy, fx).ravel()
            positive = np.flatnonzero(footprint)
            indices.append(positive.tolist())
            areas.append(footprint[positive].tolist())
            occupied += footprint
            chosen = nearest[y * rw + x]
            nearest_area[chosen] += footprint[chosen]
    full_donor_area = rh * rw
    equal_rows = sum(len(set(row)) == 1 for row in areas)
    geometry = {"donor_grid": list(donor_grid), "receiver_grid": list(receiver_grid), "donor_k": dh * dw,
            "receiver_k": rh * rw, "nearest_unique_donors": len(set(nearest)),
            "weighted_unique_donors": int(np.count_nonzero(occupied)),
            "positive_support_min": min(map(len, indices)), "positive_support_max": max(map(len, indices)),
            "positive_support_histogram": {str(size): n for size, n in Counter(map(len, indices)).items()},
            "overlap_sum_exact": all(sum(row) == dh * dw for row in areas), "p_u_identical_positive_support": True,
            "weighted_source_coverage_complete": bool(np.all(occupied == full_donor_area)),
            "nearest_full_coverage_donors": int(np.count_nonzero(nearest_area == full_donor_area)),
            "nearest_partial_coverage_donors": int(np.count_nonzero((nearest_area > 0) & (nearest_area < full_donor_area))),
            "nearest_zero_coverage_donors": int(np.count_nonzero(nearest_area == 0)),
            "nearest_selected_area_fraction_of_full_image": int(nearest_area.sum()) / (dh * dw * full_donor_area),
            "roll_shift_rc": [rh // 2, rw // 2],
            "p_u_equal_weight_rows": equal_rows, "p_u_equal_weights_all_rows": equal_rows == rh * rw,
            "support_sha256": json_sha([indices, areas, dh * dw])}
    width = geometry["positive_support_max"]
    shape = [rh * rw, width]
    padded_indices = np.array([row + [row[0]] * (width - len(row)) for row in indices], dtype="<i8")
    area = np.array([[x / (dh * dw) for x in row] + [0.] * (width - len(row)) for row in areas], dtype="<f4")
    uniform = np.array([[1 / len(row)] * len(row) + [0.] * (width - len(row)) for row in areas], dtype="<f4")
    applied_indices = sha256(padded_indices.tobytes()).hexdigest()
    weights = {arm: sha256(matrix.tobytes()).hexdigest() for arm, matrix in (("P", area), ("U", uniform), ("S", area))}
    return geometry, shape, applied_indices, weights


def target_coverage(item, geometry, selected):
    """Fraction of the annotated word footprint on explicitly selected B cells."""
    _, height, width = geometry
    h, w = height // 2, width // 2
    x0, y0, x1, y1 = item["bbox_normalized_xyxy"]
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"Invalid frozen word box {item['id']}")
    columns = np.arange(w)
    rows = np.arange(h)
    x_overlap = np.clip(np.minimum(x1, (columns + 1) / w) - np.maximum(x0, columns / w), 0, None)
    y_overlap = np.clip(np.minimum(y1, (rows + 1) / h) - np.maximum(y0, rows / h), 0, None)
    footprint = np.outer(y_overlap, x_overlap).ravel()
    used = np.asarray(selected)
    covered = float(footprint[used].sum() / footprint.sum())
    n_cells = int(np.count_nonzero(footprint))
    n_used = int(np.count_nonzero(footprint[used]))
    group = "full" if n_used == n_cells else "zero" if n_used == 0 else "partial"
    return {"group": group, "area_fraction": covered, "overlapping_donor_cells": n_cells,
            "selected_overlapping_donor_cells": n_used}


def crossover_reference(crossover, manifest, geometry, reference, roster):
    terminal = read(crossover / "status.json")
    cross_hash = sha(crossover / "requests.jsonl")
    if (terminal["stage"] != "complete" or terminal["counts"] != {"gate": 12, "qa": 1220}
            or terminal["completed_parents"] != len(roster) or terminal["manifest_sha256"] != sha(manifest)
            or terminal["geometry_sha256"] != sha(geometry)
            or terminal["reference_requests_sha256"] != sha(reference / "requests.jsonl")
            or not read(crossover / "gpu_gates.json")["passed"]):
        raise ValueError("Previous nearest transport does not bind the same completed roster and stock inputs")
    rows = ledger(crossover / "requests.jsonl", "qa", {(uid, arm) for uid in roster for arm in CROSSOVER_ARMS})
    nearest = {uid: rows[uid, "BA"] for uid in roster}
    if any(row["status"] != "complete" or row["parent"] != roster[uid]["parent"] for uid, row in nearest.items()):
        raise ValueError("Invalid original BA reference in crossover ledger")
    gate_arms = ("AA_stock", "BB_stock", *CROSSOVER_ARMS)
    gates = ledger(crossover / "requests.jsonl", "gate", {(uid, arm) for uid in terminal["gates"] for arm in gate_arms})
    return nearest, {uid: gates[uid, "BA"] for uid in terminal["gates"]}, cross_hash


def check_parent(rows, ba, want_operator, gate):
    uid = ba["id"]
    want_geometry, shape, indices_hash, weights = want_operator
    geometry_errors = {}
    for arm, row in rows.items():
        fields = [key for key in MATCHED_BA_FIELDS if row[key] != ba[key]]
        produced = row["operator_output_sha256"]
        operator = row["operator"]
        if (fields or row["status"] != "complete" or row["parent"] != ba["parent"]
                or row["vision_calls"] != 1 or row["image_feature_calls"] != 1 or row["image_slots"] != 1
                or row["prefill_cache_length_before"] != 0
                or produced != row["mapped_features_sha256"] or produced != row["consumed_features_sha256"]
                or not isinstance(row["answer"], str) or row["truncated"]
                or not 0 < len(row["token_ids"]) == row["generated_tokens"] <= (1 if gate else 2048)
                or len(row["step_logits_sha256"]) != row["generated_tokens"]
                or row["step_logits_sha256"][0] != row["first_logits_sha256"]
                or row["final_cache_length"] != row["prefill_cache_length"] + row["generated_tokens"] - 1
                or row["decode_position_ids_sha256"] != (row["next_decode_position_ids_sha256"] if row["generated_tokens"] > 1 else None)
                or any(not row[name] or not all(row[name].values()) for name in
                       ("runtime_integrity", "reference_checks", "interface_checks", "crossover_checks", "operator_checks"))
                or (gate and row["map_indices"] != ba["map_indices"])):
            raise ValueError(f"{uid}/{arm}: fixed B donor or A language interface mismatch {fields}")
        observed = operator["geometry"]
        mismatch = [key for key, value in want_geometry.items() if observed.get(key) != value]
        if row["operator_geometry_sha256"] != json_sha(want_geometry, sort_keys=True):
            mismatch.append("operator_geometry_sha256")
        applied = (operator["applied_weight_shape"], operator["applied_indices_sha256"], operator["applied_weights_sha256"])
        expected = (None, None, None) if arm == "N" else (shape, indices_hash, weights[arm])
        if applied != expected:
            mismatch.append("applied_weight_or_index_matrix")
        if mismatch:
            geometry_errors[arm] = mismatch
        if operator["arm"] != arm or operator["dtype"] != "bfloat16" or operator["feature_dim"] <= 0:
            raise ValueError(f"{uid}/{arm}: operator identity or dtype mismatch")

    n_replay_errors = [key for key in N_REPLAY_FIELDS if rows["N"][key] != ba[key]]
    p, s = (rows[arm]["operator"] for arm in ("P", "S"))
    doses = [rows[arm]["operator"]["actual_delta_rms"] for arm in ARMS]
    if any(not math.isfinite(value) or value < 0 for value in doses) or doses[0] != 0:
        raise ValueError(f"{uid}: invalid actual BF16 correction dose {doses}")
    p_rms, s_rms = doses[1], doses[3]
    ratio = s_rms / p_rms if p_rms else None
    nominal = s["s_nominal_max_row_relative_error"]
    actual_row_max = s["s_actual_max_row_relative_error"]
    error = abs(ratio - 1) if ratio is not None else None
    dose_errors = []
    filed = rows["S"]["dose_checks"]
    if (error is None or error > RMS_TOLERANCE + EPS or not s["s_actual_global_rms_matched"]
            or not filed["s_bf16_global_within_one_percent"] or not filed["usable_positive_rms"] or s_rms <= 0):
        dose_errors.append("BF16 global relative RMS mismatch")
    if (not math.isfinite(nominal) or nominal < 0 or nominal > 1e-5 or not filed["s_nominal_row_within_tolerance"]
            or not math.isfinite(actual_row_max) or actual_row_max < 0
            or not math.isclose(s["p_actual_delta_rms"], p_rms, abs_tol=EPS, rel_tol=1e-7)
            or (ratio is not None and (s["s_to_p_actual_rms_ratio"] is None
                or not math.isclose(s["s_to_p_actual_rms_ratio"], ratio, abs_tol=EPS, rel_tol=1e-7)))):
        dose_errors.append("S row or recorded dose mismatch")
    return {"geometry_errors": geometry_errors, "N_replay_errors": n_replay_errors, "dose_errors": dose_errors,
            "p_u_equal_weights": want_geometry["p_u_equal_weights_all_rows"],
            "p_u_equal_weight_rows": want_geometry["p_u_equal_weight_rows"],
            "p_u_same_output": rows["P"]["mapped_features_sha256"] == rows["U"]["mapped_features_sha256"],
            "actual_delta_rms": dict(zip(ARMS, doses)), "s_to_p_actual_global_rms_ratio": ratio,
            "s_actual_global_rms_relative_error": error, "s_nominal_max_row_relative_error": nominal,
            "s_actual_max_row_relative_error": actual_row_max, "s_fallback_active_rows": s["s_fallback_active_rows"]}


def audit_run(run, terminal, manifest, geometry, reference, crossover, roster, maps):
    if terminal["counts"] != COUNTS or terminal["completed_parents"] != len(roster):
        raise ValueError("Expected 305 parents, 1,220 complete QA rows and 8 gate rows")
    nearest, historical_gates, crossover_hash = crossover_reference(crossover, manifest, geometry, reference, roster)
    bindings = {"manifest_sha256": sha(manifest), "geometry_sha256": sha(geometry),
                "reference_requests_sha256": sha(reference / "requests.jsonl"), "crossover_requests_sha256": crossover_hash,
                "operator_sha256": sha(Path(__file__).with_name("operator.py")), "expected_counts": COUNTS}
    preflight = read(run / "worker_preflight.json")
    for where, record in (("CPU preflight", preflight), ("GPU terminal", terminal)):
        if (any(record[name] != value for name, value in bindings.items()) or record["arms"] != list(ARMS)
                or record["gate_arms"] != list(ARMS) or record["max_new_tokens"] != 2048):
            raise ValueError(f"{where} failed to bind input, operator or arm identities")
    gate_receipt = read(run / "gpu_gates.json")
    gate_ids = set(gate_receipt["comparisons"])
    if (gate_receipt["passed"] is not True or gate_receipt["expected_count"] != COUNTS["gate"]
            or gate_ids != set(historical_gates) or gate_ids != set(terminal["gates"])
            or gate_ids != set(preflight["gates"]) or any(not all(checks.values())
                for fixture in gate_receipt["comparisons"].values() for checks in fixture.values())):
        raise ValueError("Failed coverage and historical identity gate binding")
    qa = ledger(run / "requests.jsonl", "qa", {(uid, arm) for uid in roster for arm in ARMS})
    gates = ledger(run / "requests.jsonl", "gate", {(uid, arm) for uid in gate_ids for arm in ARMS})
    receipts = {"qa": {}, "gates": {}}
    for uid, item in roster.items():
        native, dense = (tuple(item["views"][side]["grid"]) for side in ("native", "same_pixels"))
        want_operator = overlap_witness(dense, native, tuple(maps[uid]["BA"]))
        if preflight["plan_geometry_sha256"][uid] != json_sha(want_operator[0], sort_keys=True):
            raise ValueError(f"Frozen CPU preflight support does not match independent reconstruction for {uid}")
        receipts["qa"][uid] = check_parent({arm: qa[uid, arm] for arm in ARMS}, nearest[uid], want_operator, gate=False)
        if uid in gate_ids:
            receipts["gates"][uid] = check_parent({arm: gates[uid, arm] for arm in ARMS}, historical_gates[uid],
                                                  want_operator, gate=True)
    errors = {"N_replay_errors": {}, "geometry_errors": {}, "dose_errors": {}}
    for section, records in receipts.items():
        for error, errors_by_section in errors.items():
            errors_by_section[section] = {uid: row[error] for uid, row in records.items() if row[error]}
    controls_passed = not any(errors[error][section] for error in ("geometry_errors", "dose_errors") for section in receipts)
    replay = {"exact": not any(errors["N_replay_errors"].values()), "mismatches": errors["N_replay_errors"],
              "qa_matches": len(roster) - len(errors["N_replay_errors"]["qa"]),
              "gate_matches": len(gate_ids) - len(errors["N_replay_errors"]["gates"])}
    all_qa = receipts["qa"].values()
    control_summary = {"passed": controls_passed, "geometry_errors": errors["geometry_errors"],
                       "dose_errors": errors["dose_errors"], "s_actual_global_rms_tolerance": RMS_TOLERANCE,
                       "s_actual_rms_ratio_bounds": bounds([row["s_to_p_actual_global_rms_ratio"] for row in all_qa]),
                       "s_actual_row_relative_error_bounds": bounds([row["s_actual_max_row_relative_error"] for row in all_qa]),
                       "s_fallback_rows": sum(row["s_fallback_active_rows"] for row in all_qa),
                       "p_u_same_weights_parents": sum(row["p_u_equal_weights"] for row in all_qa),
                       "p_u_same_embedding_parents": sum(row["p_u_same_output"] for row in all_qa)}
    return qa, {**bindings, "requests_sha256": sha(run / "requests.jsonl"), "counts": COUNTS,
                "N_replay": replay, "controls": control_summary, "parents": receipts}


def bounds(values):
    finite = sorted(value for value in values if value is not None and math.isfinite(value))
    return [finite[0], float(np.median(finite)), finite[-1]] if finite else None


def score(roster, geometry, maps, qa, original):
    scorer = official_metrics()
    geometric = {row["id"]: row for row in read(geometry)["rows"]}
    for uid, item in roster.items():
        requests = {"A": original[uid, "A"], "B": original[uid, "B0"],
                    **{arm: qa[uid, arm] for arm in ARMS}}
        answers = {arm: row["answer"] for arm, row in requests.items()}
        target = {"answers": item["answers"]}
        yield {"id": uid, "parent": item["parent"], "stratum": item["stratum"], "gold": item["gold"], "answer": answers,
               "scores": {arm: {"lexical_exact": int(exact(answer) == exact(item["gold"])),
                                "vqa_consensus": scorer.score("TextVQA_VAL", answer, target)["raw_score"]}
                          for arm, answer in answers.items()},
               "coverage": target_coverage(item, geometric[uid]["dense_grid"], maps[uid]["BA"]),
               "truncated": {arm: row["truncated"] for arm, row in requests.items()},
               "visual_k": {arm: row["visual_k"] for arm, row in requests.items()},
               "donor_k": {arm: row["donor_k"] for arm, row in requests.items() if arm in ARMS}}


def summarize(rows):
    summary = {"parents": len(rows), "metrics": {},
               "empty": {arm: sum(not row["answer"][arm].strip() for row in rows) for arm in SCORE_ARMS},
               "truncated": {arm: sum(row["truncated"][arm] for row in rows) for arm in SCORE_ARMS}}
    if not rows:
        return summary
    for metric in METRICS:
        values = {arm: np.array([row["scores"][arm][metric] for row in rows], dtype=float) for arm in SCORE_ARMS}
        contrasts = {}
        for test, control in CONTRASTS:
            a, b = values[test], values[control]
            repair = (a >= 1 - EPS) & (b <= EPS)
            harm = (b >= 1 - EPS) & (a <= EPS)
            contrasts[f"{test}_minus_{control}"] = {**paired(a, b), "strict_repairs": int(repair.sum()),
                "strict_harms": int(harm.sum()), "strict_net": int(repair.sum() - harm.sum())}
        summary["metrics"][metric] = {"sum": {arm: float(s.sum()) for arm, s in values.items()},
                                      "rate": {arm: float(s.mean()) for arm, s in values.items()},
                                      "contrasts": contrasts}
    return summary


def decision(summary, audit):
    results = summary["metrics"]["lexical_exact"]["contrasts"]
    diagonal = results["B_minus_A"]["strict_net"]
    overlap = results["P_minus_A"]["strict_net"]
    checks = {"original_N_replayed": audit["N_replay"]["exact"], "matched_geometry_controls": audit["controls"]["passed"],
              "P_minus_A_ci_positive": results["P_minus_A"]["ci95_pp"][0] > 0,
              "P_preserves_half_diagonal": diagonal > 0 and overlap >= max(7, (diagonal + 1) // 2),
              "P_minus_N_net_at_least_three": results["P_minus_N"]["strict_net"] >= 3,
              "P_minus_S_ci_positive": results["P_minus_S"]["ci95_pp"][0] > 0}
    if not checks["original_N_replayed"]:
        outcome = "hold_nearest_replay_mismatch"
    elif not checks["matched_geometry_controls"]:
        outcome = "hold_control_geometry_or_dose_mismatch"
    elif diagonal <= 0:
        outcome = "hold_no_positive_reference_diagonal"
    elif all(checks.values()):
        outcome = "advance_to_independent_coverage_replication"
    else:
        outcome = "coverage_gate_not_met"
    return {"outcome": outcome, "checks": checks, "reference_diagonal_net": diagonal, "P_minus_A_net": overlap,
            "retained_net_fraction": overlap / diagonal if diagonal > 0 else None}


def analyze(run, manifest, geometry, reference, crossover):
    terminal = read(run / "status.json")
    if terminal["stage"] != "complete":
        return {"decision": {"outcome": "hold_execution_incomplete"}, "terminal": terminal}
    try:
        roster, maps = inputs(manifest, geometry)
        original = reference_rows(reference, manifest, roster)
        qa, audit = audit_run(run, terminal, manifest, geometry, reference, crossover, roster, maps)
    except (ValueError, KeyError, OSError) as exc:
        return {"decision": {"outcome": "hold_interface_audit_failed", "reason": str(exc)}, "terminal": terminal}
    rows = list(score(roster, geometry, maps, qa, original))
    groups = {"all": summarize(rows), **{stratum: summarize([row for row in rows if row["stratum"] == stratum])
                                       for stratum in STRATA}}
    by_coverage = {group: summarize([row for row in rows if row["coverage"]["group"] == group])
                   for group in ("full", "partial", "zero")}
    prior_repairs = [row for row in rows if row["scores"]["B"]["lexical_exact"] and not row["scores"]["A"]["lexical_exact"]]
    p_u_distinct = [row for row in rows if not audit["parents"]["qa"][row["id"]]["p_u_same_output"]]
    return {"decision": decision(groups["all"], audit), "audit": audit, "groups": groups,
            "coverage_groups_exposed": by_coverage,
            "coverage_definition": "Annotated target area over the union of B cells selected by nearest gather. "
                                   "Full, partial or zero is offline geometry on exposed parents.",
            "prior_B_repairs_exposed": {"ids": [row["id"] for row in prior_repairs], "summary": summarize(prior_repairs)},
            "distinct_P_U_embeddings_diagnostic": summarize(p_u_distinct), "rows": rows}


def render(result):
    outcome = result["decision"]["outcome"]
    lines = ["# 固定语言网格的视觉向量覆盖实验", "", f"结论 `{outcome}`。"]
    if "groups" not in result:
        if "reason" in result["decision"]:
            lines.append(result["decision"]["reason"])
        return "\n".join(lines) + "\n"
    lines.extend(["", "305 张已接触 TextVQA TRAIN 父图。A、B 为原先的原生问答对照。N、P、U、S 均执行一次完整 B 视觉编码，"
                  "使用相同的 A 语言网格。分别为最近邻、重叠面积加权、同覆盖均匀加权及剂量匹配的错位残差。",
                  "", "| 字高分组 | 指标 | A | B | N | P | U | S |", "|---|---|---:|---:|---:|---:|---:|---:|"])
    labels = {"all": "全部", "small": "小字", "shoulder": "邻近字高", "guard": "守护"}
    for group, summary in result["groups"].items():
        for metric, name in (("lexical_exact", "TextOCR 字面精确"), ("vqa_consensus", "TextVQA 十票共识")):
            scores = summary["metrics"][metric]
            values = [f"{scores['sum'][arm]:.0f}/{summary['parents']}" if metric == "lexical_exact"
                      else f"{scores['rate'][arm]:.2%}" for arm in SCORE_ARMS]
            lines.append(f"| {labels[group]}（{summary['parents']}） | {name} | " + " | ".join(values) + " |")
    lines.extend(["", "## 字面精确配对比较", "", "| 比较 | 差值（pp） | 95% 父图区间（pp） | 修复／损害 |",
                  "|---|---:|---:|---:|"])
    for name, values in result["groups"]["all"]["metrics"]["lexical_exact"]["contrasts"].items():
        lo, hi = values["ci95_pp"]
        lines.append(f"| {name.replace('_minus_', ' − ')} | {values['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
                     f"{values['strict_repairs']}／{values['strict_harms']} |")
    lines.extend(["", "## 标注词框离线覆盖分组", "", "| N 的覆盖 | 父图 | N−A 修复／损害 | P−A 修复／损害 | P−N 修复／损害 |",
                  "|---|---:|---:|---:|---:|"])
    coverage_labels = {"full": "完整", "partial": "部分", "zero": "零"}
    for group, summary in result["coverage_groups_exposed"].items():
        contrasts = summary["metrics"]["lexical_exact"]["contrasts"]
        values = [f"{contrasts[name]['strict_repairs']}／{contrasts[name]['strict_harms']}"
                  for name in ("N_minus_A", "P_minus_A", "P_minus_N")]
        lines.append(f"| {coverage_labels[group]} | {summary['parents']} | " + " | ".join(values) + " |")
    old = result["prior_B_repairs_exposed"]
    controls = result["audit"]["controls"]
    repairs = old["summary"]["metrics"]["lexical_exact"]["sum"]
    lines.extend(["", f"前序 B 修复的事后分组共 {len(old['ids'])} 张。N、P、U、S 分别保留 "
                  + "／".join(f"{repairs[arm]:.0f}" for arm in ARMS) + " 道。",
                  f"N 逐位重放历史 BA 问答 {result['audit']['N_replay']['qa_matches']}/305。"
                  f"P/U 的完整权重相同有 {controls['p_u_same_weights_parents']} 张，实际 BF16 向量相同有 "
                  f"{controls['p_u_same_embedding_parents']} 张。",
                  "", "[结构化结果和逐父图记录](report.json) · [逐请求账本](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "geometry", "reference", "crossover", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    result = analyze(run, args.manifest.resolve(), args.geometry.resolve(), args.reference.resolve(), args.crossover.resolve())
    output = run / "analysis"
    save(output / "report.json", result)
    (output / "report.md").write_text(render(result), encoding="utf-8")
    print(result["decision"]["outcome"], flush=True)
    return int("groups" not in result)


if __name__ == "__main__":
    raise SystemExit(main())
