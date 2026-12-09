"""Audit the first-global-block restriction and score its predicted window interaction."""

import argparse
from collections import Counter
from itertools import accumulate
from pathlib import Path

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_auto_roi.analyze import exact
from scripts.rres_merger_crossover.report import ARMS as CROSSOVER_ARMS, STRATA, inputs, ledger, map_sha, reference_rows
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha


LOCAL = ("A_local", "B_local")
GATES = ("A_global", "B_global", *LOCAL)
SCORE_ARMS = ("AB", "BB", *LOCAL)
COUNTS = {"gate": 8, "qa": 610}
WINDOW_COUNTS = {"neither": 100, "native_only": 55, "dense_only": 88, "both": 62}
METRICS = ("lexical_exact", "vqa_consensus")
WINDOW_PX, PATCH_PX, MERGE_SIZE = 112, 14, 2
BLOCK = 7
FIXED_TARGET = ("receiver_grid_thw", "grid_thw", "visual_k", "receiver_source_sha256", "receiver_rgb_sha256",
                "receiver_packed_sha256", "receiver_pixel_values_shape", "prompt_sha256", "rendered_prompt_sha256",
                "input_ids_sha256", "prompt_tokens", "text_prompt_tokens", "image_slots", "prefill_position_ids_sha256",
                "prefill_cache_position_sha256", "rope_deltas_sha256", "next_decode_position_ids_sha256",
                "prefill_cache_length_before", "prefill_cache_length")
FIXED_DONOR = ("donor_grid_thw", "vision_grid_thw", "donor_k", "donor_source_sha256", "donor_rgb_sha256",
               "donor_packed_sha256", "donor_pixel_values_shape", "vision_calls", "image_feature_calls", "map_sha256")


def crosses_window(box, wh):
    x0, y0, x1, y1 = box
    w, h = wh
    return any(x0 * w < boundary < x1 * w for boundary in range(WINDOW_PX, w, WINDOW_PX)) or any(
        y0 * h < boundary < y1 * h for boundary in range(WINDOW_PX, h, WINDOW_PX))


def cohorts_for(manifest, roster, source):
    data = read(source)
    rows = data["items"]
    if (data["manifest_sha256"] != sha(manifest) or data["window_size_px"] != WINDOW_PX
            or [row["id"] for row in rows] != list(roster)):
        raise ValueError("Expected the frozen parent roster and native window size")
    mapping = {(False, False): "neither", (True, False): "native_only", (False, True): "dense_only", (True, True): "both"}
    groups = {}
    for row in rows:
        uid = row["id"]
        ref = roster[uid]
        box = ref["bbox_normalized_xyxy"]
        a, b = (crosses_window(box, ref["views"][view]["wh"]) for view in ("native", "same_pixels"))
        group = mapping[a, b]
        if row["parent"] != ref["parent"] or row["stratum"] != ref["stratum"] or row["group"] != group:
            raise ValueError(f"Frozen window cohort mismatch for {uid}")
        groups[uid] = group
    gates = [next(uid for uid, group in groups.items() if group == name) for name in ("native_only", "dense_only")]
    if Counter(groups.values()) != WINDOW_COUNTS or data["counts"] != WINDOW_COUNTS or data["gates"] != gates:
        raise ValueError("Frozen class totals or gate examples differ from the geometry-only design")
    return groups, gates


def crossover_for(path, manifest, geometry, reference, roster, stock):
    state = read(path / "status.json")
    if (state["stage"] != "complete" or state["counts"] != {"gate": 12, "qa": 1220}
            or state["completed_parents"] != len(roster) or state["manifest_sha256"] != sha(manifest)
            or state["geometry_sha256"] != sha(geometry) or state["reference_requests_sha256"] != sha(reference / "requests.jsonl")
            or read(path / "gpu_gates.json")["passed"] is not True):
        raise ValueError("Completed historical crossover and current inputs do not match")
    rows = ledger(path / "requests.jsonl", "qa", {(uid, arm) for uid in roster for arm in CROSSOVER_ARMS})
    for uid, item in roster.items():
        for arm, donor_label in (("AB", "A"), ("BB", "B0")):
            row = rows[uid, arm]
            donor, receiver = stock[uid, donor_label], stock[uid, "B0"]
            if (row["status"] != "complete" or row["parent"] != item["parent"] or row["truncated"]
                    or row["donor_features_sha256"] != donor["final_merger_sha256"]
                    or row["donor_grid_thw"] != donor["grid_thw"] or row["receiver_grid_thw"] != receiver["grid_thw"]
                    or row["input_ids_sha256"] != receiver["input_ids_sha256"] or row["visual_k"] != receiver["visual_k"]):
                raise ValueError(f"Historical donor/receiver mismatch for {uid}/{arm}")
    return rows


def offsets(grid):
    time, height, width = grid
    if time != 1 or height % MERGE_SIZE or width % MERGE_SIZE:
        raise ValueError(f"Expected one complete image merger lattice, got {grid}")
    units = WINDOW_PX // PATCH_PX // MERGE_SIZE
    h, w = height // MERGE_SIZE, width // MERGE_SIZE
    bands_y = [min(max(h - i, 0), units) for i in range(0, h + 1, units)]
    bands_x = [min(max(w - i, 0), units) for i in range(0, w + 1, units)]
    raw = [0, *accumulate(y * x * MERGE_SIZE**2 for y in bands_y for x in bands_x)]
    return raw, list(dict.fromkeys(raw)), [0, height * width]


def check_row(row, expected, indices, local, gate):
    label = f"{row['id']}/{row['kind']}/{row['arm']}"
    mismatches = [key for key in (*FIXED_TARGET, *FIXED_DONOR) if row[key] != expected[key]]
    if (mismatches or row["status"] != "complete" or row["parent"] != expected["parent"]
            or row["vision_calls"] != 1 or row["image_feature_calls"] != 1 or row["image_slots"] != 1
            or row["prefill_cache_length_before"] != 0 or row["map_sha256"] != map_sha(indices)
            or row["mapped_features_sha256"] != row["consumed_features_sha256"]
            or any(not row[key] or not all(row[key].values()) for key in ("runtime_integrity", "crossover_checks", "attention_checks"))):
        raise ValueError(f"Matched donor, receiver, cache or map check failed for {label}: {mismatches}")
    if gate and row["map_indices"] != indices:
        raise ValueError(f"Fixture map indices changed for {label}")
    geometry = row["donor_grid_thw"][0]
    raw, native, global_ = offsets(geometry)
    att = row["attention"]
    required = {"block_index": BLOCK, "local": local, "window_calls": 1, "block_calls": 1,
                "native_window_offsets": raw, "window_rows": geometry[1] * geometry[2] // MERGE_SIZE**2,
                "stock_global_offsets": global_, "applied_attention_offsets": native if local else global_}
    bad = [key for key, value in required.items() if att[key] != value]
    if bad or len(native) <= 2 or native[-1] != global_[-1]:
        raise ValueError(f"Live block-7 attention window boundaries differ for {label}: {bad}")
    n = len(row["token_ids"])
    if (not isinstance(row["answer"], str) or not 0 < n == row["generated_tokens"] <= 2048
            or row["truncated"] or len(row["step_logits_sha256"]) != n
            or row["first_logits_sha256"] != row["step_logits_sha256"][0]
            or row["final_cache_length"] != row["prefill_cache_length"] + n - 1
            or row["decode_position_ids_sha256"] != (row["next_decode_position_ids_sha256"] if n > 1 else None)):
        raise ValueError(f"Incomplete or altered generation accounting for {label}")
    feature_keys = ("donor_features_sha256", "mapped_features_sha256", "consumed_features_sha256")
    if local:
        if any(row[key] == expected[key] for key in feature_keys):
            raise ValueError(f"Restricted first-global block left a visual feature witness unchanged for {label}")
    else:
        exact_fields = (*feature_keys, "answer", "first_logits_sha256", "step_logits_sha256", "token_ids",
                        "generated_tokens", "truncated", "final_cache_length", "decode_position_ids_sha256")
        if any(row[key] != expected[key] for key in exact_fields):
            raise ValueError(f"Observed global passthrough failed to reproduce the complete stock output for {label}")
    return len(native) - 1


def audit_run(run, terminal, manifest, geometry, reference, crossover, cohorts, roster, maps, fixtures, old):
    if terminal["counts"] != COUNTS or terminal["completed_parents"] != len(roster):
        raise ValueError("Expected 305 complete parents, 610 QA and 8 live gate requests")
    preflight = read(run / "worker_preflight.json")
    bindings = {"manifest_sha256": sha(manifest), "geometry_sha256": sha(geometry), "cohorts_sha256": sha(cohorts),
                "reference_requests_sha256": sha(reference / "requests.jsonl"),
                "crossover_requests_sha256": sha(crossover / "requests.jsonl"), "expected_counts": COUNTS,
                "attention_sha256": sha(Path(__file__).with_name("attention.py")), "group_counts": WINDOW_COUNTS,
                "gates": fixtures, "arms": list(LOCAL), "max_new_tokens": 2048}
    for name, receipt in (("CPU", preflight), ("GPU", terminal)):
        if any(receipt[key] != value for key, value in bindings.items()) or set(receipt["gate_arms"]) != set(GATES):
            raise ValueError(f"{name} receipt does not bind the expected mechanism experiment")
    gate_receipt = read(run / "gpu_gates.json")
    if (gate_receipt["passed"] is not True or gate_receipt["expected_count"] != COUNTS["gate"]
            or set(gate_receipt["comparisons"]) != set(fixtures)
            or any(set(groups) != {*GATES, "fixed_B_layout"} or not all(checks and all(checks.values()) for checks in groups.values())
                   for groups in gate_receipt["comparisons"].values())):
        raise ValueError("Expected eight live gate requests including four full global replays")
    qa = ledger(run / "requests.jsonl", "qa", {(uid, arm) for uid in roster for arm in LOCAL})
    gates = ledger(run / "requests.jsonl", "gate", {(uid, arm) for uid in fixtures for arm in GATES})
    window_counts = dict(A=Counter(), B=Counter())
    for uid in roster:
        for arm in LOCAL:
            donor = arm[0]
            cross = f"{donor}B"
            n = check_row(qa[uid, arm], old[uid, cross], maps[uid][cross], local=True, gate=False)
            window_counts[donor][n] += 1
    for uid in fixtures:
        for arm in GATES:
            cross = f"{arm[0]}B"
            check_row(gates[uid, arm], old[uid, cross], maps[uid][cross], local=arm.endswith("_local"), gate=True)
        if any(gates[uid, arm][key] != gates[uid, GATES[0]][key] for arm in GATES[1:] for key in FIXED_TARGET):
            raise ValueError(f"Fixture receiver differs across attention modes or donors: {uid}")
    for uid in roster:
        left, right = (qa[uid, arm] for arm in LOCAL)
        if any(left[key] != right[key] for key in FIXED_TARGET):
            raise ValueError(f"The two live arms had different complete B receiver layouts: {uid}")
    return qa, {**bindings, "counts": COUNTS, "full_global_gate_replays": 4, "local_feature_changes": COUNTS["qa"] + 4,
                "native_window_counts_by_donor": window_counts, "requests_sha256": sha(run / "requests.jsonl")}


def score(roster, cohorts, qa, old):
    scorer = official_metrics()
    for uid, item in roster.items():
        requests = {**{a: old[uid, a] for a in ("AB", "BB")}, **{a: qa[uid, a] for a in LOCAL}}
        answers = {a: row["answer"] for a, row in requests.items()}
        target = {"answers": item["answers"]}
        yield {"id": uid, "parent": item["parent"], "stratum": item["stratum"], "window_cohort": cohorts[uid],
               "gold": item["gold"], "answers": answers, "truncated": {a: row["truncated"] for a, row in requests.items()},
               "scores": {a: {"lexical_exact": int(exact(text) == exact(item["gold"])),
                              "vqa_consensus": scorer.score("TextVQA_VAL", text, target)["raw_score"]}
                          for a, text in answers.items()}}


def metric_arrays(rows, metric):
    return {arm: np.array([row["scores"][arm][metric] for row in rows], dtype=float) for arm in SCORE_ARMS}


def summarize(rows):
    metrics = {}
    for metric in METRICS:
        values = metric_arrays(rows, metric)
        d_a, d_b = values["AB"] - values["A_local"], values["BB"] - values["B_local"]
        contrasts = {"D_B_minus_D_A": paired(d_b, d_a),
                     "pooled_restriction_loss": paired((values["AB"] + values["BB"]) / 2,
                                                       (values["A_local"] + values["B_local"]) / 2)}
        for name, left, right in (("D_A", "AB", "A_local"), ("D_B", "BB", "B_local"),
                                  ("global_B_minus_A", "BB", "AB"), ("local_B_minus_A", "B_local", "A_local")):
            gain, loss = (values[left] >= 1 - 1e-9) & (values[right] <= 1e-9), (values[right] >= 1 - 1e-9) & (values[left] <= 1e-9)
            contrasts[name] = {**paired(values[left], values[right]), "strict_repairs": int(gain.sum()),
                               "strict_harms": int(loss.sum()), "strict_net": int(gain.sum() - loss.sum())}
        metrics[metric] = {"sum": {a: float(x.sum()) for a, x in values.items()}, "rate": {a: float(x.mean()) for a, x in values.items()},
                           "contrasts": contrasts}
    return {"parents": len(rows), "metrics": metrics,
            "empty": {a: sum(not row["answers"][a].strip() for row in rows) for a in SCORE_ARMS},
            "truncated": {a: sum(row["truncated"][a] for row in rows) for a in SCORE_ARMS}}


def primary_interaction(rows):
    result = {}
    for metric in METRICS:
        contrasts = []
        for group in ("dense_only", "native_only"):
            v = metric_arrays([row for row in rows if row["window_cohort"] == group], metric)
            contrasts.append((v["BB"] - v["B_local"]) - (v["AB"] - v["A_local"]))
        dense, native = contrasts
        rng = np.random.default_rng(20261202)
        dense_boot, native_boot = (v[rng.integers(len(v), size=(20000, len(v)))].mean(axis=1) for v in contrasts)
        result[metric] = {"delta_pp": float((dense.mean() - native.mean()) * 100),
                          "ci95_pp": np.quantile((dense_boot - native_boot) * 100, [.025, .975]).tolist(),
                          "dense_only_delta_pp": float(dense.mean() * 100), "native_only_delta_pp": float(native.mean() * 100),
                          "dense_only_n": len(dense), "native_only_n": len(native), "draws": 20000, "seed": 20261202}
    return result


def decide(results):
    x = results["lexical_exact"]
    checks = {"interaction_at_least_5pp": x["delta_pp"] >= 5, "interaction_ci_positive": x["ci95_pp"][0] > 0,
              "native_only_negative": x["native_only_delta_pp"] < 0, "dense_only_positive": x["dense_only_delta_pp"] > 0}
    return {"outcome": "advance_to_independent_first_global_replication" if all(checks.values()) else "first_global_gate_not_met",
            "checks": checks}


def analyze(run, manifest, geometry, reference, crossover, cohorts):
    state = read(run / "status.json")
    if state["stage"] != "complete":
        return {"decision": {"outcome": "hold_execution_incomplete"}, "terminal": state}
    try:
        roster, maps = inputs(manifest, geometry)
        groups, fixtures = cohorts_for(manifest, roster, cohorts)
        stock = reference_rows(reference, manifest, roster)
        old = crossover_for(crossover, manifest, geometry, reference, roster, stock)
        qa, audit = audit_run(run, state, manifest, geometry, reference, crossover, cohorts, roster, maps, fixtures, old)
    except (ValueError, KeyError, OSError) as exc:
        return {"decision": {"outcome": "hold_interface_audit_failed", "reason": str(exc)}, "terminal": state}
    rows = list(score(roster, groups, qa, old))
    result = primary_interaction(rows)
    return {"decision": decide(result), "primary_interaction": result, "audit": audit, "overall": summarize(rows),
            "window_cohorts": {group: summarize([row for row in rows if row["window_cohort"] == group]) for group in WINDOW_COUNTS},
            "height_strata": {group: summarize([row for row in rows if row["stratum"] == group]) for group in STRATA},
            "scope": "Outcome-exposed natural-photo mechanism study, same B language-side budget and one live vision call.",
            "rows": rows}


def render(result):
    outcome = result["decision"]["outcome"]
    lines = ["# 首个全局视觉块的局部注意力干预", "", f"判定 `{outcome}`。"]
    if "overall" not in result:
        if "reason" in result["decision"]:
            lines.append(result["decision"]["reason"])
        return "\n".join(lines) + "\n"
    lines.extend(["", "305 张已接触父图复用 AB、BB 全局注意力账本。新增两臂仅将供体的第 8 个视觉块改为原生局部窗口，"
                  "四臂的语言侧均使用 B 网格。", "",
                  "| 词框跨窗组 | 样本 | AB | BB | A 局部 | B 局部 | D_A | D_B | D_B−D_A |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    labels = {"all": "全部", "neither": "两者均不跨窗", "native_only": "仅 A 跨窗", "dense_only": "仅 B 跨窗", "both": "两者均跨窗"}
    for group, summary in {"all": result["overall"], **result["window_cohorts"]}.items():
        exact_ = summary["metrics"]["lexical_exact"]
        counts = [f"{exact_['sum'][a]:.0f}" for a in SCORE_ARMS]
        deltas = [f"{exact_['contrasts'][name]['delta_pp']:+.2f} pp" for name in ("D_A", "D_B", "D_B_minus_D_A")]
        lines.append(f"| {labels[group]} | {summary['parents']} | " + " | ".join(counts + deltas) + " |")
    primary = result["primary_interaction"]
    lines.extend(["", "## 预定交互", ""])
    for metric, label in (("lexical_exact", "TextOCR 字面精确"), ("vqa_consensus", "TextVQA 十票共识")):
        rec = primary[metric]
        lo, hi = rec["ci95_pp"]
        lines.append(f"- {label}的跨组交互为 {rec['delta_pp']:+.2f} pp，95% 父图区间 [{lo:+.2f}, {hi:+.2f}]。")
    exact_ = result["overall"]["metrics"]["lexical_exact"]["contrasts"]
    lines.extend([f"- 全局相对局部的净正确数差，A 与 B 供体分别为 {exact_['D_A']['strict_net']:+d} 和 {exact_['D_B']['strict_net']:+d} 题。",
                  f"- 四条全局注意力参考逐位重放。{result['audit']['local_feature_changes']} 条局部请求均核对实际窗口边界与视觉向量变化。",
                  "", "[结构化结果和逐父图得分](report.json) · [新请求账本](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "geometry", "reference", "crossover", "cohorts", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    result = analyze(run, args.manifest.resolve(), args.geometry.resolve(), args.reference.resolve(), args.crossover.resolve(),
                     args.cohorts.resolve())
    output = run / "analysis"
    save(output / "report.json", result)
    (output / "report.md").write_text(render(result), encoding="utf-8")
    print(result["decision"]["outcome"], flush=True)
    return int("overall" not in result)


if __name__ == "__main__":
    raise SystemExit(main())
