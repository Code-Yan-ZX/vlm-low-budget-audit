"""Score the frozen equal-quota OCR-agreement routing policy on all parents."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_auto_roi.analyze import exact
from scripts.rres_natural_boundary.worker import TEXT, VISUAL, condition, verify_factorial
from scripts.rres_natural_readout.report import compare, format_delta
from scripts.rres_repair.common import read, save, sha


ARMS = ("A", "B0", "B1", "B2", "C0")
GATES = (*ARMS, "A_raw", "C0_raw")
POLICIES = ("agreement", "height", "hash")
ROUTED_ARMS = {"C0", "B1"}
STRATA = {"small": 69, "shoulder": 172, "guard": 64}
METRICS = ("lexical_exact", "vqa_consensus")
CONTRASTS = (("agreement", "height"), ("agreement", "hash"), ("B1", "B0"), ("B1", "B2"),
             ("C0", "B0"), ("C0", "A"), ("B0", "A"))
PROMPT_WITNESS_FIELDS = set(TEXT)
EPS = 1e-9


def validate_panel(manifest, candidates, panel):
    roster = {item["id"]: item for item in candidates["items"]}
    assignments = {row["id"]: row for row in panel["items"]}
    if (candidates.get("expanded_grid") is not None or len(roster) != len(candidates["items"])
            or len({item["parent"] for item in roster.values()}) != len(roster)
            or Counter(item["stratum"] for item in roster.values()) != STRATA
            or len(assignments) != len(panel["items"]) or assignments.keys() != roster.keys()
            or panel["study_kind"] != "prediction_policy" or panel["candidate_manifest_sha256"] != sha(manifest)):
        raise ValueError("Expected every parent from the original +18% cohort in one frozen policy panel")
    for uid, selection in assignments.items():
        item = roster[uid]
        if (selection["parent"] != item["parent"] or selection["stratum"] != item["stratum"]
                or selection["group"] != ("guard" if item["stratum"] == "guard" else "unresolved")
                or set(selection["assignments"]) != set(POLICIES)
                or not set(selection["assignments"].values()) <= ROUTED_ARMS
                or item["views"]["same_pixels"]["grid"] != item["views"]["source"]["grid"]
                or len(item["answers"]) != 10 or not exact(item["gold"])):
            raise ValueError(f"Frozen assignment, budget or scoring input differs: {uid}")

    def count_routes(rows):
        tallies = {name: Counter(row["assignments"][name] for row in rows) for name in POLICIES}
        return {name: {arm: counts[arm] for arm in sorted(ROUTED_ARMS)} for name, counts in tallies.items()}

    quota = {"parents": len(roster), "total_by_arm": count_routes(assignments.values()), "by_stratum": {}}
    for stratum, n in STRATA.items():
        counts = count_routes([row for row in assignments.values() if row["stratum"] == stratum])
        q = counts["agreement"]["C0"]
        if any(value != {"C0": q, "B1": n - q} for value in counts.values()):
            raise ValueError(f"The three policies do not share the same C0 quota: {stratum}")
        quota["by_stratum"][stratum] = {"parents": n, "C0_quota": q, "by_assignment": counts}
    if quota != panel["counts"]:
        raise ValueError("Recomputed C0 quotas do not match the selectors' stored receipt")
    return roster, assignments, quota


def audit_ledger(run, manifest, panel_path, roster, assignments):
    terminal, preflight, gates = (read(run / name) for name in
                                  ("status.json", "worker_preflight.json", "gpu_gates.json"))
    expected = {"gate": 2 * len(GATES), "qa": len(ARMS) * len(roster)}
    for receipt in (terminal, preflight):
        if (receipt["candidate_manifest_sha256"] != sha(manifest) or receipt["panel_sha256"] != sha(panel_path)
                or receipt["study_kind"] != "prediction_policy" or receipt["arms"] != list(ARMS)
                or receipt["expected_counts"] != expected):
            raise ValueError("Worker receipt does not bind the frozen parent set and five-arm policy experiment")
    if terminal["stage"] != "complete" or terminal["counts"] != expected or terminal["completed_parents"] != len(roster):
        raise ValueError("Expected a complete five-arm policy experiment")
    fixtures = set(terminal["gates"])
    if (len(fixtures) != 2 or fixtures != set(gates["comparisons"]) or fixtures != set(preflight["gates"])
            or not fixtures <= roster.keys() or gates["passed"] is not True
            or len({assignments[uid]["group"] for uid in fixtures}) != 2):
        raise ValueError("Missing expected stock/raw gate fixtures")
    witnesses = preflight["prompt_witnesses"]
    if witnesses.keys() != roster.keys() or any(not set(ARMS) <= set(row) for row in witnesses.values()):
        raise ValueError("Preflight did not freeze all native prompts in the five measured arms")
    sets = {"qa": {(uid, arm) for uid in roster for arm in ARMS},
            "gate": {(uid, arm) for uid in fixtures for arm in GATES}}
    ledgers = {kind: {} for kind in sets}
    with (run / "requests.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            uid, arm, kind = (row[key] for key in ("id", "arm", "kind"))
            key = (uid, arm)
            if kind not in sets or key not in sets[kind] or key in ledgers[kind]:
                raise ValueError(f"Unexpected or duplicated real request: {uid}/{kind}/{arm}")
            view_name, cue = condition(arm)
            item = roster[uid]
            view = item["views"][view_name]
            file_spec = item["raw"] if arm.endswith("_raw") else view
            grid = view["grid"]
            k = grid[1] * grid[2] // 4
            expected_text = witnesses[uid][arm.removesuffix("_raw")]
            cap = 1 if kind == "gate" else terminal["max_new_tokens"]
            if (row["status"] != "complete" or row["parent"] != item["parent"]
                    or row["view"] != view_name or row["cue"] != cue or row["vision_calls"] != 1 or row["image_slots"] != 1
                    or row["grid_thw"] != [grid] or row["visual_k"] != k or row["image_wh"] != view["wh"]
                    or row["pixel_values_shape"][0] != grid[1] * grid[2] or row["pixel_sha256"] != view["rgb_sha256"]
                    or row["source_sha256"] != file_spec["sha256"] or row["prefill_cache_length_before"] != 0
                    or not row["runtime_integrity"] or not all(row["runtime_integrity"].values())
                    or not isinstance(row["answer"], str) or not 0 < row["generated_tokens"] == len(row["token_ids"]) <= cap
                    or (kind == "gate" and row["generated_tokens"] != 1)
                    or any(len(row[field]) != 64 for field in ("first_logits_sha256", "final_merger_sha256", "packed_pixels_sha256"))
                    or set(expected_text) != PROMPT_WITNESS_FIELDS
                    or any(row[field] != value for field, value in expected_text.items())):
                raise ValueError(f"Request evidence differs from the common image or prompt contract: {uid}/{kind}/{arm}")
            ledgers[kind][key] = row
    if any(ledger.keys() != sets[kind] for kind, ledger in ledgers.items()):
        raise ValueError("Measured ledger is incomplete")

    for uid in roster:
        rows = {arm: ledgers["qa"][uid, arm] for arm in ARMS}
        if not all(all(checks.values()) for checks in verify_factorial(rows).values()):
            raise ValueError(f"Image-grid or matched true/sham prompt identity failed: {uid}")
    gate_audit = {}
    identity_fields = (*VISUAL, *TEXT, "answer", "token_ids", "first_logits_sha256", "runtime", "runtime_integrity")
    for uid in sorted(fixtures):
        rows = {arm: ledgers["gate"][uid, arm] for arm in GATES}
        checks = verify_factorial(rows)
        for arm in ("A", "C0"):
            checks[f"{arm}_vs_raw"] = {key: rows[arm][key] == rows[f"{arm}_raw"][key] for key in identity_fields}
        if checks != gates["comparisons"][uid] or not all(all(sub.values()) for sub in checks.values()):
            raise ValueError(f"Gate audit failed for {uid}")
        gate_audit[uid] = checks
    return ledgers["qa"], expected, gate_audit


def score(roster, assignments, qa, metrics):
    rows = []
    for uid, item in roster.items():
        policy = assignments[uid]["assignments"]
        arms = {arm: qa[uid, arm] for arm in ARMS}
        records = {**arms, **{name: arms[arm] for name, arm in policy.items()}}
        answers = {name: rec["answer"] for name, rec in records.items()}
        gold = item["gold"]
        scores = {arm: {"lexical_exact": exact(answer) == exact(gold),
                        "vqa_consensus": metrics.score("TextVQA_VAL", answer, {"answers": item["answers"]})["raw_score"]}
                  for arm, answer in answers.items() if arm in ARMS}
        scores.update({name: scores[arm] for name, arm in policy.items()})
        rows.append({"id": uid, "parent": item["parent"], "stratum": item["stratum"], "gold": gold,
                     "glyph_height_native": item["glyph_height_native"], "assignments": policy,
                     "selector_agreement": assignments[uid]["a"], "selector_gap": assignments[uid]["g"],
                     "answers": answers, "scores": scores,
                     "truncated": {name: rec["truncated"] for name, rec in records.items()},
                     "visual_k": {name: rec["visual_k"] for name, rec in records.items()},
                     "prompt_tokens": {name: rec["prompt_tokens"] for name, rec in records.items()}})
    return rows


def summarize(rows):
    arms_and_policies = (*ARMS, *POLICIES)
    n = len(rows)
    result = {"parents": n, "empty": {arm: sum(not row["answers"][arm].strip() for row in rows) for arm in arms_and_policies},
              "truncated": {arm: sum(row["truncated"][arm] for row in rows) for arm in arms_and_policies},
              "mean_visual_k": {arm: float(np.mean([row["visual_k"][arm] for row in rows])) if n else None
                                for arm in arms_and_policies},
              "mean_prompt_tokens": {arm: float(np.mean([row["prompt_tokens"][arm] for row in rows])) if n else None
                                     for arm in arms_and_policies}}
    for metric in METRICS:
        totals = {arm: sum(row["scores"][arm][metric] for row in rows) for arm in arms_and_policies}
        result[metric] = {"sum": totals, "score": {arm: value / n if n else None for arm, value in totals.items()},
                          "contrasts": {f"{a}_minus_{b}": compare(rows, metric, a, b) for a, b in CONTRASTS} if n else {}}
    return result


def decide(rows):
    selections = {arm: [row for row in rows if row["assignments"]["agreement"] == arm] for arm in ROUTED_ARMS}
    c0_repairs = {metric: [row["id"] for row in selections["C0"] if row["scores"]["C0"][metric] >= 1 - EPS
                           and all(row["scores"][key][metric] <= EPS for key in ("A", "B0"))] for metric in METRICS}
    controls = {name: compare(rows, "lexical_exact", "agreement", name) for name in ("height", "hash")}
    routed_b1 = {name: compare(selections["B1"], "lexical_exact", "B1", name) for name in ("B0", "B2")} if selections["B1"] else {}
    criteria = {f"agreement_vs_{name}": value["strict_net"] >= 4 and value["ci95_pp"][0] > 0
                for name, value in controls.items()}
    criteria["has_strict_source_repair"] = bool(c0_repairs["lexical_exact"])
    for name in ("B0", "B2"):
        criteria[f"B1_vs_{name}_in_routed_subset"] = bool(routed_b1 and routed_b1[name]["strict_net"] > 0)
    return {"outcome": "advance_independent_policy_replication" if all(criteria.values()) else "policy_gate_not_met",
            "lexical_exact_gate": criteria, "predicted_C0_strict_repair_ids_vs_A_and_B0": c0_repairs}


def render(result):
    labels = {"all": "全部", "small": "小字", "shoulder": "中等字高", "guard": "保护组",
              "routed_B1": "一致度策略分到 B1", "routed_C0": "一致度策略分到 C0"}
    metrics = {"lexical_exact": "TextOCR 精确匹配", "vqa_consensus": "TextVQA 十票共识"}
    lines = ["# 同升清额度的两读者一致度策略", "",
             "305 张自然照片使用原先的 +18% 请求面积。三种分流使用相同分层额度，在同一张图上读取同网格的 B1 或 C0。"
             "位置由词框指定，策略属于机制筛查。", "",
             "| 分组 | 指标 | A | B0 | B1 | B2 | C0 | 一致度 | 字高 | 固定哈希 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group, report in result["groups"].items():
        for metric in METRICS:
            values = report[metric]["score"]
            points = [f"{values[name]:.2%}" if values[name] is not None else "—" for name in (*ARMS, *POLICIES)]
            lines.append(f"| {labels[group]}（{report['parents']}） | {metrics[metric]} | " + " | ".join(points) + " |")
    lines.extend(["", "## 主判定", ""])
    main = result["groups"]["all"]["lexical_exact"]["contrasts"]
    for name, label in (("height", "字高"), ("hash", "固定哈希")):
        lines.append(f"- 一致度策略相对{label}为 {format_delta(main[f'agreement_minus_{name}'])}。")
    routed = result["groups"]["routed_B1"]["lexical_exact"]["contrasts"]
    for name in ("B0", "B2"):
        if routed:
            lines.append(f"- 分到 B1 的图，B1 相对 {name} 为 {format_delta(routed[f'B1_minus_{name}'])}。")
    n_repair = len(result["decision"]["predicted_C0_strict_repair_ids_vs_A_and_B0"]["lexical_exact"])
    lines.extend([f"- 分到 C0 且在 A、B0 均答错后被 C0 修复的有 {n_repair} 道。",
                  f"- 判定为 `{result['decision']['outcome']}`。", "",
                  "[结构化结果](policy_report.json) · [逐父图评分和选择](policy_parents.json) · [逐请求账本](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def analyze(run, manifest, panel_path):
    panel = read(panel_path)
    roster, assignments, quota = validate_panel(manifest, read(manifest), panel)
    qa, counts, gate_audit = audit_ledger(run, manifest, panel_path, roster, assignments)
    metrics = official_metrics()
    rows = score(roster, assignments, qa, metrics)
    groups = {"all": summarize(rows)}
    groups.update({stratum: summarize([row for row in rows if row["stratum"] == stratum]) for stratum in STRATA})
    for arm in sorted(ROUTED_ARMS):
        groups[f"routed_{arm}"] = summarize([row for row in rows if row["assignments"]["agreement"] == arm])
    result = {"counts": counts, "panel_sha256": sha(panel_path), "manifest_sha256": sha(manifest),
              "quotas": quota, "groups": groups, "gate_audit": gate_audit, "decision": decide(rows),
              "scope": "Frozen known-box two-reader assignment, raw Qwen natural answers only, no deployment timing claim",
              "metric_source": metrics.metadata,
              "ledger_sha256": sha(run / "requests.jsonl")}
    out = run / "analysis"
    save(out / "policy_parents.json", rows)
    save(out / "policy_report.json", result)
    (out / "policy_report.md").write_text(render(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run_dir.resolve(), args.candidate_manifest.resolve(), args.panel.resolve())
    print(json.dumps({"counts": result["counts"], "decision": result["decision"]}), flush=True)
