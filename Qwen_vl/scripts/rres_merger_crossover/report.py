"""Audit and score the natural-photo donor merger and language-grid crossover."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_auto_roi.analyze import exact
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha


ARMS = ("AA", "BA", "AB", "BB")
GATE_ARMS = (*ARMS, "AA_stock", "BB_stock")
VIEWS = {"A": "native", "B": "same_pixels"}
STRATA = {"small": 69, "shoulder": 172, "guard": 64}
METRICS = ("lexical_exact", "vqa_consensus")
COUNTS = {"gate": 2 * len(GATE_ARMS), "qa": sum(STRATA.values()) * len(ARMS)}
CONTRASTS = {
    "BA_minus_AA": (("BA",), ("AA",)),
    "BB_minus_AB": (("BB",), ("AB",)),
    "donor_pooled": (("BA", "BB"), ("AA", "AB")),
    "AB_minus_AA": (("AB",), ("AA",)),
    "BB_minus_BA": (("BB",), ("BA",)),
    "layout_pooled": (("AB", "BB"), ("AA", "BA")),
    "interaction": (("BB", "AA"), ("AB", "BA")),
    "BB_minus_AA": (("BB",), ("AA",)),
}
EPS = 1e-9
STOCK_REPLAY = {"answer": "answer", "token_ids": "token_ids", "truncated": "truncated",
                "generated_tokens": "generated_tokens", "final_cache_length": "final_cache_length",
                "first_logits_sha256": "first_logits_sha256", "input_ids_sha256": "input_ids_sha256",
                "donor_features_sha256": "final_merger_sha256", "consumed_features_sha256": "final_merger_sha256"}
DESTINATION_WITNESSES = ("input_ids_sha256", "prefill_position_ids_sha256", "prefill_cache_position_sha256",
                         "prefill_cache_length_before", "prefill_cache_length", "next_decode_position_ids_sha256",
                         "rope_deltas_sha256")
GATE_REPLAY = (*DESTINATION_WITNESSES, "answer", "token_ids", "first_logits_sha256", "step_logits_sha256",
               "decode_position_ids_sha256", "donor_features_sha256", "consumed_features_sha256", "final_cache_length")


def ledger(path, kind, expected):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["kind"] != kind:
                continue
            key = row["id"], row["arm"]
            if key in records:
                raise ValueError(f"Duplicate {kind} request {key} in {path}")
            records[key] = row
    if records.keys() != expected:
        raise ValueError(f"{kind} roster differs in {path}: {len(expected - records.keys())} missing, "
                         f"{len(records.keys() - expected)} unexpected")
    return records


def cell_count(grid):
    return grid[1] * grid[2] // 4


def expected_map(donor_grid, receiver_grid):
    donor_h, donor_w = (n // 2 for n in donor_grid[1:])
    receiver_h, receiver_w = (n // 2 for n in receiver_grid[1:])
    yy = ((2 * np.arange(receiver_h) + 1) * donor_h) // (2 * receiver_h)
    xx = ((2 * np.arange(receiver_w) + 1) * donor_w) // (2 * receiver_w)
    return (yy[:, None] * donor_w + xx).ravel().tolist()


def inputs(manifest, geometry):
    items = read(manifest)["items"]
    roster = {item["id"]: item for item in items}
    n = sum(STRATA.values())
    if (len(items) != len(roster) or len(roster) != len({item["parent"] for item in items})
            or Counter(item["stratum"] for item in items) != STRATA
            or any(len(item["answers"]) != 10 or not exact(item["gold"]) for item in items)):
        raise ValueError("Candidate manifest differs from the full 305-parent roster")
    mapping = read(geometry)
    rows = {row["id"]: row for row in mapping["rows"]}
    if (mapping["manifest_sha256"] != sha(manifest) or mapping["parents"] != n
            or len(mapping["rows"]) != n or rows.keys() != roster.keys()
            or not mapping["identity_and_native_roundtrip_exact"]):
        raise ValueError("Geometry does not bind the input manifest and preflight")
    maps = {}
    for uid, item in roster.items():
        a, b = (item["views"][view]["grid"] for view in VIEWS.values())
        row = rows[uid]
        if (row["parent"] != item["parent"] or row["native_grid"] != a or row["dense_grid"] != b
                or row["native_k"] != cell_count(a) or row["dense_k"] != cell_count(b)
                or any(grid[0] != 1 or any(axis % 2 or axis < 2 for axis in grid[1:]) for grid in (a, b))
                or not all(x < y for x, y in zip(a[1:], b[1:]))):
            raise ValueError(f"Wrong frozen geometry for {uid}")
        grids = {"A": a, "B": b}
        maps[uid] = {arm: expected_map(grids[arm[0]], grids[arm[1]]) for arm in ARMS}
        local = maps[uid]
        if (local["AB"] != row["native_to_dense"] or local["BA"] != row["dense_to_native"]
                or len(set(local["BA"])) != cell_count(a) or set(local["AB"]) != set(local["AA"])
                or [local["AB"][target] for target in local["BA"]] != local["AA"]):
            raise ValueError(f"Geometry index replay failed for {uid}")
    return roster, maps


def reference_rows(reference, manifest, roster):
    receipt = read(reference / "status.json")
    if (receipt["stage"] != "complete" or receipt["completed_parents"] != len(roster)
            or receipt["candidate_manifest_sha256"] != sha(manifest)):
        raise ValueError("Original A and B0 results must come from the terminal matching policy run")
    qa = ledger(reference / "requests.jsonl", "qa", {(uid, arm) for uid in roster
                for arm in ("A", "B0", "B1", "B2", "C0")})
    if any(qa[uid, arm]["parent"] != roster[uid]["parent"] or qa[uid, arm]["status"] != "complete"
           for uid in roster for arm in ("A", "B0")):
        raise ValueError("Original diagonal source contains invalid requests")
    return qa


def map_sha(indices):
    return sha256(struct.pack(f"<{len(indices)}q", *indices)).hexdigest()


def verify_parent(records, item, reference, maps, gate):
    uid = item["id"]
    stock = {"A": reference[uid, "A"], "B": reference[uid, "B0"]}
    for name, row in records.items():
        arm = name.removesuffix("_stock")
        donor, receiver = (stock[view] for view in arm)
        indices = maps[arm]
        witnesses = ("source_sha256", "pixel_sha256", "packed_pixels_sha256", "pixel_values_shape")
        visual_names = ("source_sha256", "rgb_sha256", "packed_sha256", "pixel_values_shape")
        fields = {
            "status": "complete", "parent": item["parent"], "vision_calls": 1, "image_feature_calls": 1,
            "image_slots": 1,
            "grid_thw": receiver["grid_thw"], "receiver_grid_thw": receiver["grid_thw"],
            "donor_grid_thw": donor["grid_thw"], "vision_grid_thw": donor["grid_thw"],
            "visual_k": receiver["visual_k"], "donor_k": donor["visual_k"],
            **{f"{side}_{new}": historical[old] for side, historical in (("donor", donor), ("receiver", receiver))
               for new, old in zip(visual_names, witnesses)},
            "prefill_cache_length_before": 0, "prefill_cache_length": receiver["prefill_cache_length"],
            **{key: receiver[key] for key in ("input_ids_sha256", "prompt_sha256", "rendered_prompt_sha256",
                                             "prompt_tokens", "text_prompt_tokens")},
            "map_sha256": map_sha(indices),
        }
        if gate:
            fields["map_indices"] = indices
        mismatch = [key for key, value in fields.items() if row[key] != value]
        if mismatch:
            raise ValueError(f"{uid}/{name}: input or runtime witness differs for {mismatch}")
        generated = len(row["token_ids"])
        if (any(not row[key] or not all(row[key].values())
                for key in ("runtime_integrity", "interface_checks", "reference_checks"))
                or not isinstance(row["answer"], str) or not 0 < generated == row["generated_tokens"] <= 2048
                or row["truncated"] or len(row["step_logits_sha256"]) != generated
                or (gate and generated != 1) or row["first_logits_sha256"] != row["step_logits_sha256"][0]
                or row["final_cache_length"] != row["prefill_cache_length"] + generated - 1
                or row["decode_position_ids_sha256"] != (row["next_decode_position_ids_sha256"] if generated > 1 else None)
                or row["mapped_features_sha256"] != row["consumed_features_sha256"]
                or any(not isinstance(row[key], str) or len(row[key]) != 64 for key in
                       ("first_logits_sha256", "donor_features_sha256", "consumed_features_sha256",
                        "prefill_position_ids_sha256", "prefill_cache_position_sha256", "next_decode_position_ids_sha256",
                        "rope_deltas_sha256"))):
            raise ValueError(f"{uid}/{name}: incomplete position, feature, or generation witnesses")
        if gate and row["donor_features_sha256"] != donor["final_merger_sha256"]:
            raise ValueError(f"{uid}/{name}: fixture donor differs from the frozen stock merger")
        if arm[0] == arm[1] and row["consumed_features_sha256"] != row["donor_features_sha256"]:
            raise ValueError(f"{uid}/{name}: diagonal did not consume its unmodified stock embeddings")
    for left, right in (("BA", "AA"), ("BB", "AB")):
        got, expected = records[left], records[right]
        fields = [key for key in DESTINATION_WITNESSES if got[key] != expected[key]]
        if fields:
            raise ValueError(f"{uid}/{left},{right}: receiver positions, inputs or cache differ for {fields}")
    for left, right in (("AB", "AA"), ("BA", "BB")):
        if records[left]["donor_features_sha256"] != records[right]["donor_features_sha256"]:
            raise ValueError(f"{uid}/{left},{right}: the live stock donor differed across receivers")
    if gate:
        for arm in ("AA", "BB"):
            hook, stock_row = records[arm], records[f"{arm}_stock"]
            fields = [key for key in GATE_REPLAY if hook[key] != stock_row[key]]
            if fields:
                raise ValueError(f"{uid}/{arm}: transport hook differs from stock for {fields}")


def audit_run(run, terminal, manifest, geometry, reference, roster, maps, old):
    if (terminal["stage"] != "complete" or terminal["counts"] != COUNTS
            or terminal["completed_parents"] != len(roster)):
        raise ValueError("Expected all 305 parents and 12 gate requests before scoring")
    preflight = read(run / "worker_preflight.json")
    bindings = {"manifest_sha256": sha(manifest), "geometry_sha256": sha(geometry),
                "reference_requests_sha256": sha(reference / "requests.jsonl"), "expected_counts": COUNTS,
                "max_new_tokens": 2048, "arms": list(ARMS)}
    for label, record in (("preflight", preflight), ("terminal", terminal)):
        if any(record[key] != value for key, value in bindings.items()):
            raise ValueError(f"The {label} run receipt does not bind the expected inputs")
    gate_receipt = read(run / "gpu_gates.json")
    gate_ids = set(gate_receipt["comparisons"])
    if (gate_receipt["passed"] is not True or gate_receipt["expected_count"] != COUNTS["gate"]
            or len(gate_ids) != 2 or gate_ids - roster.keys()
            or gate_ids != set(preflight["gates"]) or gate_ids != set(terminal["gates"])
            or len({roster[uid]["stratum"] for uid in gate_ids}) != 2
            or not all(checks and all(checks.values()) for per_parent in gate_receipt["comparisons"].values()
                       for checks in per_parent.values())):
        raise ValueError("Expected the two real stock identity gates")
    qa = ledger(run / "requests.jsonl", "qa", {(uid, arm) for uid in roster for arm in ARMS})
    gates = ledger(run / "requests.jsonl", "gate", {(uid, arm) for uid in gate_ids for arm in GATE_ARMS})
    for uid in gate_ids:
        verify_parent({arm: gates[uid, arm] for arm in GATE_ARMS}, roster[uid], old, maps[uid], gate=True)
    for uid, item in roster.items():
        verify_parent({arm: qa[uid, arm] for arm in ARMS}, item, old, maps[uid], gate=False)
    replay = {"exact": True, "by_arm": {}}
    for arm, prior in (("AA", "A"), ("BB", "B0")):
        conflicts = {uid: [current for current, hist in STOCK_REPLAY.items()
                           if qa[uid, arm][current] != old[uid, prior][hist]] for uid in roster}
        conflicts = {uid: fields for uid, fields in conflicts.items() if fields}
        replay["exact"] &= not conflicts
        replay["by_arm"][arm] = {"prior_arm": prior, "match": len(roster) - len(conflicts), "mismatches": conflicts}
    audit = {"counts": COUNTS, "gate_parents": sorted(gate_ids), "replay": replay, **bindings,
             "requests_sha256": sha(run / "requests.jsonl")}
    return qa, audit


def score(roster, qa, reference):
    official = official_metrics()
    for uid, item in roster.items():
        output = {arm: qa[uid, arm]["answer"] for arm in ARMS}
        target = {"answers": item["answers"]}
        old = {arm: exact(reference[uid, name]["answer"]) == exact(item["gold"])
               for arm, name in (("AA", "A"), ("BB", "B0"))}
        yield {"id": uid, "parent": item["parent"], "stratum": item["stratum"], "gold": item["gold"],
               "answer": output, "original_diagonal_exact": old,
               "scores": {arm: {"lexical_exact": int(exact(answer) == exact(item["gold"])),
                                  "vqa_consensus": official.score("TextVQA_VAL", answer, target)["raw_score"]}
                          for arm, answer in output.items()},
               "visual_k": {arm: qa[uid, arm]["visual_k"] for arm in ARMS},
               "donor_k": {arm: qa[uid, arm]["donor_k"] for arm in ARMS},
               "truncated": {arm: qa[uid, arm]["truncated"] for arm in ARMS}}


def summarize(rows):
    result = {"parents": len(rows), "scores": {},
              "empty": {arm: sum(not row["answer"][arm].strip() for row in rows) for arm in ARMS},
              "truncated": {arm: sum(row["truncated"][arm] for row in rows) for arm in ARMS}}
    for metric in METRICS:
        scores = {arm: np.asarray([row["scores"][arm][metric] for row in rows], dtype=float) for arm in ARMS}
        summaries = {}
        for name, (left, right) in CONTRASTS.items():
            scale = 2 if name.endswith("_pooled") else 1
            a, b = (sum(scores[arm] for arm in group) / scale for group in (left, right))
            rec = paired(a, b)
            if len(left) == 1:
                rec["strict_repairs"] = int(np.sum((a >= 1 - EPS) & (b <= EPS)))
                rec["strict_harms"] = int(np.sum((b >= 1 - EPS) & (a <= EPS)))
                rec["strict_net"] = rec["strict_repairs"] - rec["strict_harms"]
            summaries[name] = rec
        result["scores"][metric] = {"sum": {arm: float(values.sum()) for arm, values in scores.items()},
                                    "rate": {arm: float(values.mean()) for arm, values in scores.items()},
                                    "contrasts": summaries}
    return result


def decision(summary, replay):
    controls = summary["scores"]["lexical_exact"]["contrasts"]
    diagonal = controls["BB_minus_AA"]["strict_net"]
    native_resume = controls["BA_minus_AA"]["strict_net"]
    checks = {"original_diagonal_replayed": replay["exact"], "positive_diagonal": diagonal > 0,
              "native_layout_donor_ci_positive": controls["BA_minus_AA"]["ci95_pp"][0] > 0,
              "dense_layout_donor_ci_positive": controls["BB_minus_AB"]["ci95_pp"][0] > 0,
              "native_layout_preserves_half": diagonal > 0 and 2 * native_resume >= diagonal}
    if not checks["original_diagonal_replayed"]:
        outcome = "hold_diagonal_replay_mismatch"
    elif not checks["positive_diagonal"]:
        outcome = "hold_no_positive_diagonal"
    elif all(checks.values()):
        outcome = "advance_to_independent_crossover_replication"
    else:
        outcome = "crossover_donor_gate_not_met"
    return {"outcome": outcome, "checks": checks, "diagonal_net": diagonal, "BA_minus_AA_net": native_resume,
            "retained_net_fraction": native_resume / diagonal if diagonal > 0 else None}


def analyze(run, manifest, geometry, reference):
    terminal = read(run / "status.json")
    if terminal["stage"] != "complete":
        return {"decision": {"outcome": "hold_execution_incomplete"}, "terminal": terminal}
    try:
        roster, maps = inputs(manifest, geometry)
        original = reference_rows(reference, manifest, roster)
        qa, audit = audit_run(run, terminal, manifest, geometry, reference, roster, maps, original)
    except (ValueError, KeyError, OSError) as exc:
        return {"decision": {"outcome": "hold_interface_audit_failed", "reason": str(exc)}, "terminal": terminal}
    rows = list(score(roster, qa, original))
    groups = {"all": summarize(rows)}
    groups.update({stratum: summarize([row for row in rows if row["stratum"] == stratum]) for stratum in STRATA})
    exposed_repairs = [row for row in rows if not row["original_diagonal_exact"]["AA"]
                       and row["original_diagonal_exact"]["BB"]]
    exposure = {"population": "Selected retrospectively from previous A/B0 answers on the same parent roster.",
                "ids": [row["id"] for row in exposed_repairs],
                "summary": summarize(exposed_repairs) if exposed_repairs else None}
    budgets = {arm: {kind: [int(min(values)), float(np.median(values)), int(max(values))]
                     for kind in ("visual_k", "donor_k")
                     for values in [[row[kind][arm] for row in rows]]} for arm in ARMS}
    return {"decision": decision(groups["all"], audit["replay"]), "audit": audit, "groups": groups,
            "budgets_min_median_max": budgets, "prior_B_repairs_exposed": exposure, "rows": rows}


def render(result):
    labels = {"all": "全部", "small": "小字", "shoulder": "邻近字高", "guard": "守护"}
    metrics = {"lexical_exact": "TextOCR 字面精确", "vqa_consensus": "TextVQA 十票共识"}
    outcome = result["decision"]["outcome"]
    lines = ["# 整图 merger 输出与语言侧网格交叉", "", f"结论 `{outcome}`。"]
    if "groups" not in result:
        if "reason" in result["decision"]:
            lines.append(result["decision"]["reason"])
        return "\n".join(lines) + "\n"
    lines.extend(["", "305 张已接触 TextVQA TRAIN 父图各测四个条件。条件名称第一位表示视觉塔供体，第二位表示语言侧目标网格。",
                  "每次真实视觉编码使用供体网格。语言侧 token 减少只反映目标网格，未测端到端时延。", "",
                  "| 分组 | 指标 | AA | BA | AB | BB |", "|---|---|---:|---:|---:|---:|"])
    for group, summary in result["groups"].items():
        for metric in METRICS:
            record = summary["scores"][metric]
            rows = [f"{record['sum'][arm]:.0f}/{summary['parents']}" if metric == "lexical_exact"
                    else f"{record['rate'][arm]:.2%}" for arm in ARMS]
            lines.append(f"| {labels[group]}（{summary['parents']}） | {metrics[metric]} | " + " | ".join(rows) + " |")
    lines.extend(["", "## 全分母字面精确配对比较", "",
                  "| 比较 | 差值（pp） | 95% 父图区间（pp） | 修复／损害 |", "|---|---:|---:|---:|"])
    contrast_labels = {"BA_minus_AA": "BA − AA（固定 A 语言网格）", "BB_minus_AB": "BB − AB（固定 B 语言网格）",
                       "donor_pooled": "两项供体效应均值", "AB_minus_AA": "AB − AA（固定 A 供体）",
                       "BB_minus_BA": "BB − BA（固定 B 供体）", "layout_pooled": "两项网格效应均值",
                       "interaction": "（BB − AB）−（BA − AA）", "BB_minus_AA": "BB − AA（原生对角线）"}
    for name, rec in result["groups"]["all"]["scores"]["lexical_exact"]["contrasts"].items():
        lo, hi = rec["ci95_pp"]
        flips = f"{rec['strict_repairs']}／{rec['strict_harms']}" if "strict_repairs" in rec else "—"
        lines.append(f"| {contrast_labels[name]} | {rec['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {flips} |")
    replay = result["audit"]["replay"]["by_arm"]
    retained = result["decision"]["retained_net_fraction"]
    lines.extend(["", f"AA 和 BB 分别有 {replay['AA']['match']}/305 和 {replay['BB']['match']}/305 张逐位复现历史对角线。"])
    if retained is not None:
        lines.append(f"BA 在 A 网格保留对角线的 {retained:.1%} 净修复。")
    lines.extend([f"前序 B0 严格修复的 {len(result['prior_B_repairs_exposed']['ids'])} 张图在结构化报告中保留事后分组。",
                  "", "[结构化结果与逐父图得分](report.json) · [逐请求账本](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--manifest", "--geometry", "--reference", "--run-dir"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    result = analyze(run, args.manifest.resolve(), args.geometry.resolve(), args.reference.resolve())
    output = run / "analysis"
    save(output / "report.json", result)
    (output / "report.md").write_text(render(result), encoding="utf-8")
    print(result["decision"]["outcome"], flush=True)
    return int("groups" not in result)


if __name__ == "__main__":
    raise SystemExit(main())
