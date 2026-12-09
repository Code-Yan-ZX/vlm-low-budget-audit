"""Score frozen factorial answers and the two predeclared reader-group interactions."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_auto_roi.analyze import exact
from scripts.rres_natural_boundary.panel import CONFIRMATION_MINIMUM
from scripts.rres_natural_boundary.worker import ARMS, GATE_ARMS, condition, verify_factorial
from scripts.rres_natural_readout.report import compare, format_delta
from scripts.rres_repair.common import read, save, sha


METRICS = ("lexical_exact", "vqa_consensus")
GROUPS = ("retained", "source", "guard", "unresolved")
CONTRASTS = (("C0", "B0"), ("B1", "B0"), ("B1", "B2"), ("B2", "B0"),
             ("C1", "C0"), ("C1", "C2"), ("C2", "C0"), ("C0", "A"), ("B0", "A"),
             ("C1", "B1"), ("C2", "B2"))
BOOTSTRAPS = 20_000
SEED = 20261202


def audited_requests(run, manifest, panel_path, items, panel):
    status = read(run / "status.json")
    gate_file = read(run / "gpu_gates.json")
    preflight = read(run / "worker_preflight.json")
    planned = {"gate": 2 * len(GATE_ARMS), "qa": len(panel["items"]) * len(ARMS)}
    if (status["stage"] != "complete" or status["counts"] != planned or status["expected_counts"] != planned
            or status["completed_parents"] != len(panel["items"]) or not gate_file["passed"]
            or status["candidate_manifest_sha256"] != sha(manifest) or status["panel_sha256"] != sha(panel_path)
            or preflight["candidate_manifest_sha256"] != sha(manifest) or preflight["panel_sha256"] != sha(panel_path)
            or preflight["expected_counts"] != planned):
        raise ValueError("Expected a complete run on the original frozen roster and tokenized prompts")
    selected = {row["id"] for row in panel["items"]}
    gates = set(status["gates"])
    sets = {"qa": {(uid, arm) for uid in selected for arm in ARMS},
            "gate": {(uid, arm) for uid in gates for arm in GATE_ARMS}}
    if gates != set(gate_file["comparisons"]) or len(gates) != 2 or gates - selected:
        raise ValueError("The gate file does not cover the two declared parent fixtures")
    raw = {kind: {} for kind in sets}
    for line in (run / "requests.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        uid, arm, kind = (row[key] for key in ("id", "arm", "kind"))
        key = (uid, arm)
        if kind not in sets or key not in sets[kind] or key in raw[kind]:
            raise ValueError(f"Unexpected or duplicate request: {uid}/{kind}/{arm}")
        scale, cue = condition(arm)
        view = items[uid]["views"][scale]
        source = items[uid]["raw"] if arm.endswith("_raw") else view
        expected = preflight["prompt_witnesses"][uid][arm.removesuffix("_raw")]
        cap = 1 if kind == "gate" else status["max_new_tokens"]
        k = view["grid"][1] * view["grid"][2] // 4
        required_shas = ("first_logits_sha256", "final_merger_sha256", "packed_pixels_sha256")
        if (row["status"] != "complete" or row["parent"] != items[uid]["parent"]
                or row["view"] != scale or row["cue"] != cue or row["source_sha256"] != source["sha256"]
                or row["vision_calls"] != row["image_slots"] or row["vision_calls"] != 1
                or row["grid_thw"] != [view["grid"]] or row["visual_k"] != k
                or row["pixel_sha256"] != view["rgb_sha256"] or row["image_wh"] != view["wh"]
                or row["prefill_cache_length_before"] != 0 or not row["runtime_integrity"]
                or not all(row["runtime_integrity"].values()) or not isinstance(row["answer"], str)
                or not 0 < row["generated_tokens"] == len(row["token_ids"]) <= cap
                or (kind == "gate" and row["generated_tokens"] != 1)
                or not all(isinstance(row[field], str) and len(row[field]) == 64 for field in required_shas)
                or any(row[field] != value for field, value in expected.items())):
            raise ValueError(f"Identity or model-input audit failed: {uid}/{kind}/{arm}")
        raw[kind][key] = row
    if any(rows.keys() != sets[kind] for kind, rows in raw.items()):
        raise ValueError("Measured ledger is incomplete")
    for uid in selected:
        rows = {arm: raw["qa"][uid, arm] for arm in ARMS}
        if not all(all(receipt.values()) for receipt in verify_factorial(rows).values()):
            raise ValueError(f"The visual or text match differs on the same parent: {uid}")
    return raw["qa"], planned


def score_rows(items, entries, qa, metrics):
    rows = {}
    for entry in entries:
        uid = entry["id"]
        item = items[uid]
        result = {arm: qa[uid, arm] for arm in ARMS}
        answers = {arm: row["answer"] for arm, row in result.items()}
        rows[uid] = {**entry, "parent": item["parent"], "stratum": item["stratum"], "answers": answers,
                     "glyph_height_native": item["glyph_height_native"],
                     "visual_k": {arm: row["visual_k"] for arm, row in result.items()},
                     "truncated": {arm: row["truncated"] for arm, row in result.items()},
                     "scores": {arm: {"lexical_exact": exact(answer) == exact(item["gold"]),
                                      "vqa_consensus": metrics.score("TextVQA_VAL", answer,
                                                                     {"answers": item["answers"]})["raw_score"]}
                                for arm, answer in answers.items()}}
    return rows


def summarize(rows):
    result = {"parents": len(rows), "truncated": {arm: sum(row["truncated"][arm] for row in rows) for arm in ARMS},
              "empty": {arm: sum(not row["answers"][arm].strip() for row in rows) for arm in ARMS}}
    for metric in METRICS:
        result[metric] = {"score": {arm: float(np.mean([row["scores"][arm][metric] for row in rows]))
                                    if rows else None for arm in ARMS},
                          "contrasts": {f"{left}_minus_{right}": compare(rows, metric, left, right)
                                        for left, right in CONTRASTS} if rows else {}}
    return result


def interactions(pairs, rows):
    result = {}
    for metric in METRICS:
        estimates = {}
        for name, left, right, positive in (("source_response", "C0", "B0", "source"),
                                            ("hint_response", "B1", "B0", "retained")):
            negative = "retained" if positive == "source" else "source"
            values = []
            for pair in pairs:
                a, b = (rows[pair[group]]["scores"] for group in (positive, negative))
                values.append(float(a[left][metric]) - float(a[right][metric])
                              - float(b[left][metric]) + float(b[right][metric]))
            differences = np.asarray(values, dtype=float)
            sample = np.random.default_rng(SEED).integers(0, len(values), size=(BOOTSTRAPS, len(values)))
            limits = np.quantile(differences[sample].mean(axis=1), [0.025, 0.975]) * 100
            estimates[name] = {"delta_pp": float(differences.mean() * 100), "ci95_pp": limits.tolist(),
                               "matched_pairs": len(values), "paired_differences": values}
        result[metric] = estimates
    return result


def decide(pairs, estimates, groups):
    primary = estimates["lexical_exact"]
    interaction_gates = {name: value["delta_pp"] >= 10 and value["ci95_pp"][0] > 0
                         for name, value in primary.items()}
    r = groups["retained"]["lexical_exact"]["contrasts"]
    loc = r["B1_minus_B0"]["strict_repairs"] >= 3 and all(r[name]["strict_net"] > 0
                                                        for name in ("B1_minus_B0", "B1_minus_B2"))
    signal = all(interaction_gates.values()) and loc
    decision = ("exploratory_signal" if signal else "exploratory_only") if len(pairs) < CONFIRMATION_MINIMUM else (
        "advance_independent_replication" if signal else "mechanism_gate_not_met")
    return {"outcome": decision, "interaction_gates": interaction_gates, "retained_repairs_and_sham_gate": loc}


def render(result):
    groups = result["groups"]
    lines = ["# 自然照片中像素来源与位置提示的鉴别试验", "",
             "独立 CPU 词框转写在 Qwen 运行前固定两类样本。B、C 使用同一实际视觉网格。", "",
             "| 分组 | 父图 | A | B0 | B1 | B2 | C0 | C1 | C2 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group, record in groups.items():
        scores = record["lexical_exact"]["score"]
        lines.append(f"| {group} | {record['parents']} | " + " | ".join(
            f"{scores[arm]:.1%}" if scores[arm] is not None else "—" for arm in ARMS) + " |")
    lines.extend(["", "## 预定交互", ""])
    for name, row in result["interactions"]["lexical_exact"].items():
        low, high = row["ci95_pp"]
        lines.append(f"- {name} 为 {row['delta_pp']:+.2f} pp（95% 区间 {low:+.2f} 至 {high:+.2f}，{row['matched_pairs']} 对）。")
    for label, arm in (("正确位置对原题", "B1_minus_B0"), ("正确位置对错位", "B1_minus_B2")):
        lines.append(f"- 低清可辨组{label}为 {format_delta(groups['retained']['lexical_exact']['contrasts'][arm])}。")
    lines.extend([f"- 分流结果为 `{result['decision']['outcome']}`。", "",
                  "[完整指标](report.json) · [逐父图评分](parents.json) · [逐请求账本](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def analyze(run, manifest, panel_path):
    source = read(manifest)
    items = {item["id"]: item for item in source["items"]}
    panel = read(panel_path)
    pairs = panel["pairs"]
    if not pairs or panel["candidate_manifest_sha256"] != sha(manifest):
        raise ValueError("The Qwen panel is missing matched parents or an exact manifest binding")
    expected = {(pair[group], group, pair["pair_id"]) for pair in pairs for group in ("source", "retained")}
    if expected != {(row["id"], row["group"], row["pair_id"]) for row in panel["items"] if row["pair_id"]}:
        raise ValueError("Matched parent labels differ from the frozen study panel")
    qa, planned = audited_requests(run, manifest, panel_path, items, panel)
    metrics = official_metrics()
    rows = score_rows(items, panel["items"], qa, metrics)
    groups = {group: summarize([row for row in rows.values() if row["group"] == group]) for group in GROUPS}
    estimates = interactions(pairs, rows)
    result = {"counts": planned, "panel_sha256": sha(panel_path), "manifest_sha256": sha(manifest),
              "expanded_grid": source.get("expanded_grid"), "groups": groups, "interactions": estimates,
              "candidate_reader_labels_by_height": panel["candidate_reader_labels_by_height"],
              "decision": decide(pairs, estimates, groups), "metric_source": metrics.metadata}
    out = run / "analysis"
    save(out / "parents.json", rows)
    save(out / "report.json", result)
    (out / "report.md").write_text(render(result), encoding="utf-8")
    return result["decision"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    args = parser.parse_args()
    print(analyze(args.run_dir.resolve(), args.candidate_manifest.resolve(), args.panel.resolve()), flush=True)
