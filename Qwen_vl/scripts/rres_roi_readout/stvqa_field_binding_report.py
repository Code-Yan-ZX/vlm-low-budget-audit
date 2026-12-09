"""Audit the six-arm same-carrier ST-VQA field intervention."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import operational_report as pilot
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.stvqa_receiver_confirm_report import boot_means, bootstrap_cells, delta_stats
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source


ARMS = ("native", "question_uniform118", "target_low", "target_source", "decoy_low", "decoy_source")
TIMED = ARMS[:4]
QA_COUNTS = {40: 240, 48: 288}
PAIRS = (("target_source", "decoy_source"), ("target_low", "decoy_low"),
         ("target_source", "target_low"), ("decoy_source", "decoy_low"),
         ("target_source", "native"), ("target_source", "question_uniform118"))
LABELS = dict(zip(ARMS, ("原生整图", "统一整图升清", "正确框低清", "正确框原图", "干扰框低清", "干扰框原图"), strict=True))


def quality_rows(items, qa):
    rows = []
    for uid, item in items.items():
        outputs = {arm: qa[uid, arm]["answer"] for arm in ARMS}
        aliases = item["answers"]
        truths = {normalized_vote(answer) for answer in aliases}
        decoy = item["field_pair"]["decoy_label"]
        wrong = normalized_vote(decoy)
        if not wrong or wrong in truths:
            raise ValueError(f"The supplied distractor must have its own incompatible word at {uid}")
        rows.append({"id": uid, "parent": item["parent"], "height_band": item["height_band"],
                     "field_layout": item.get("field_pair_layout", "same_line"),
                     "answers": aliases, "decoy_label": decoy, "prediction": outputs,
                     "anls": {arm: anls(value, aliases) for arm, value in outputs.items()},
                     "anls_strict": {arm: anls(value, aliases, include_half=False) for arm, value in outputs.items()},
                     "target_exact": {arm: normalized_vote(value) in truths for arm, value in outputs.items()},
                     "decoy_exact": {arm: normalized_vote(value) == wrong for arm, value in outputs.items()},
                     "visual_k": {arm: qa[uid, arm]["visual_k"] for arm in ARMS}})
    return rows


def compare(rows):
    cells = bootstrap_cells(rows)
    metrics = ("anls", "anls_strict", "target_exact", "decoy_exact")
    arrays = {score: {arm: np.asarray([row[score][arm] for row in rows], dtype=float) for arm in ARMS} for score in metrics}

    def stats(delta):
        return delta_stats(delta, boot_means(delta, cells))

    comparisons = {}
    for metric, scores in arrays.items():
        ordered = [(right, left) for left, right in PAIRS] if metric == "decoy_exact" else PAIRS
        comparisons[metric] = {f"{left}_minus_{right}": stats(scores[left] - scores[right]) for left, right in ordered}
        position_at_source = scores["target_source"] - scores["decoy_source"]
        position_at_low = scores["target_low"] - scores["decoy_low"]
        comparisons[metric]["position_by_source_interaction"] = stats(position_at_source - position_at_low)
    position = comparisons["anls"]["target_source_minus_decoy_source"]
    adoption = comparisons["decoy_exact"]["decoy_source_minus_target_source"]
    return {"n": len(rows), "by_arm": {arm: {metric: float(100 * arrays[metric][arm].mean()) for metric in metrics} for arm in ARMS},
            "comparisons": comparisons, "decision": {"position_gate_passed": position["delta_pp"] >= 10 and position["ci95_pp"][0] > 0,
            "decoy_adoption_gate_passed": adoption["delta_pp"] >= 5 and adoption["ci95_pp"][0] > 0}}


def audit(run, manifest, panel):
    from scripts.rres_roi_readout import stvqa_field_binding_worker as worker

    items, gate_ids, timing_ids = worker.load_roster(manifest, panel)
    counts = {"qa": QA_COUNTS[len(items)], "gate": 12, "timing": 96}
    state, gates, cpu = (read(run / name) for name in ("status.json", "gpu_gates.json", "worker_preflight.json"))
    if (state["stage"] != "complete" or state["counts"] != counts or state["expected_counts"] != counts
            or state["manifest_sha256"] != sha(manifest) or state["panel_sha256"] != sha(panel)
            or gates["passed"] is not True or len(gate_ids) != 2 or len(timing_ids) != 12
            or not all(all(checks.values()) for checks in gates["comparisons"].values())):
        raise ValueError("Terminal counts, freeze and actual six-arm identity gates must all verify")
    ledger = run / "requests.jsonl"
    records = pilot.load_rows(ledger)
    expected = {(kind, uid, arm, None) for kind, ids in (("qa", items), ("gate", gate_ids)) for uid in ids for arm in ARMS}
    expected.update(("timing", uid, arm, rep) for uid in timing_ids for arm in TIMED for rep in pilot.REPEATS)
    if set(records) != expected or Counter(key[0] for key in records) != counts:
        raise ValueError("All condition, timing and gate pairs must exist exactly once")
    qa, fixed = {}, {}
    for (kind, uid, arm, repeat), row in records.items():
        pilot.check_ingress(row, items[uid], arm)
        if (row["force_length"] is not (kind == "timing") or
                (kind == "timing" and (row["generated_tokens"] != 16 or row.get("resource_competed") is not False
                                       or not 0 < 1000 * row["first_token_seconds"] <= row["elapsed_ms"]))):
            raise ValueError(f"Unexpected decode or resource condition at {kind}/{uid}/{arm}")
        if kind == "qa":
            qa[uid, arm] = row
        elif kind == "timing":
            fixed[uid, arm, repeat] = row
    resolved = cpu["resolved_arms"]
    for kind, ids in (("qa", items), ("gate", gate_ids)):
        for uid in ids:
            comparisons = worker.verify_crop_matches({arm: records[kind, uid, arm, None] for arm in ARMS}, resolved[uid], capture=True)
            if not comparisons or not all(comparisons.values()):
                raise ValueError(f"Real context, mask, mRoPE, crop or receiving slots varied outside the intervention at {kind}/{uid}")
    return items, qa, fixed, {"counts": counts, "parents": len(items), "freeze_sha256": verify_freeze(run),
                              "ledger_sha256": sha(ledger), "manifest_sha256": sha(manifest), "panel_sha256": sha(panel),
                              "actual_gate_passed": True, "exact_six_way_ledger_verified": True}


def report(run, manifest, panel, metric):
    official = load_metric_source(metric, read(run / "freeze.json")["files"])
    items, qa, fixed, proof = audit(run, manifest, panel)
    rows = quality_rows(items, qa)
    quality = compare(rows)
    by_band = {name: compare([row for row in rows if row["height_band"] == name]) for name in sorted({r["height_band"] for r in rows})}
    by_layout = {name: compare([row for row in rows if row["field_layout"] == name]) for name in sorted({r["field_layout"] for r in rows})}
    timing = {arm: median(median(row["elapsed_ms"] for (key, group, _), row in fixed.items() if key == uid and group == arm)
                          for uid in {ident for ident, _, _ in fixed}) for arm in TIMED}
    result = {"scope": "Known target and distractor on a shared physical carrier; location supplied; no training",
              "quality": quality, "by_height_band": by_band, "by_field_layout": by_layout, "timing_e2e_median_ms": timing,
              "metric": {"source_url": official["source_url"], "sha256": sha(metric)}, "audit": proof, "rows": rows}
    path = run / "analysis/report.json"
    if path.exists():
        raise FileExistsError(f"Preserving {path}")
    save(path, result)
    markdown = ["# ST-VQA 同一载体的字段干预", "", f"{len(rows)} 道原题，六臂逐题保存。固定模型和实际接收预算，正确框和干扰框来自同一承载物。", "",
                "| 条件 | ANLS ×100 | 正确词准确率 % | 指定干扰词准确率 % | 定长端到端中位数 ms |",
                "| --- | ---: | ---: | ---: | ---: |"]
    for arm, stats in quality["by_arm"].items():
        elapsed = f"{timing[arm]:.2f}" if arm in timing else "—"
        markdown.append(f"| {LABELS[arm]} | {stats['anls']:.2f} | {stats['target_exact']:.2f} | {stats['decoy_exact']:.2f} | {elapsed} |")
    markdown.extend(["", "| 预定比较 | 差值 pp | 95% 父图区间 |", "| --- | ---: | ---: |"])
    pairs = (("原图正确框减干扰框的 ANLS", "anls", "target_source_minus_decoy_source"),
             ("原图干扰框减正确框的干扰词准确率", "decoy_exact", "decoy_source_minus_target_source"),
             ("正确框原图减低清的 ANLS", "anls", "target_source_minus_target_low"),
             ("正确字段位置与像素源交互", "anls", "position_by_source_interaction"))
    for title, metric_name, key in pairs:
        stat = quality["comparisons"][metric_name][key]
        lower, upper = stat["ci95_pp"]
        markdown.append(f"| {title} | {stat['delta_pp']:+.2f} | {lower:+.2f} 至 {upper:+.2f} |")
    if "adjacent_line" in by_layout:
        markdown.extend(["", "相邻行只用于最大字高档。下表为各类图的配对诊断。", "",
                         "| 布局 | 图数 | 原图正确框 ANLS 差 | 原图干扰词准确率差 |",
                         "| --- | ---: | ---: | ---: |"])
        for name, stats in by_layout.items():
            results = stats["comparisons"]
            position = results["anls"]["target_source_minus_decoy_source"]["delta_pp"]
            adoption = results["decoy_exact"]["decoy_source_minus_target_source"]["delta_pp"]
            label = "同行" if name == "same_line" else "相邻行"
            markdown.append(f"| {label} | {stats['n']} | {position:+.2f} | {adoption:+.2f} |")
    markdown.extend(["", "[完整配对评分与审计](report.json) · [逐请求记录](../requests.jsonl)"])
    path.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(quality["decision"], path, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("run-dir", "manifest", "panel", "metric-source"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    opts = parser.parse_args()
    report(*(p.resolve(strict=True) for p in (opts.run_dir, opts.manifest, opts.panel, opts.metric_source)))


if __name__ == "__main__":
    main()
