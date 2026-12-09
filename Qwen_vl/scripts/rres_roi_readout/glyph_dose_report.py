"""Audit and score the fixed within-parent TextVQA crop sampling diagnostic."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from statistics import median

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_auto_roi.analyze import exact
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.glyph_dose_worker import (
    ARMS, COHORT, COUNTS, GLYPH4, GLYPH8, GLYPH16, PARENTS, SECONDS, SOURCE, STUDY,
    compare, crop_changed, load_roster, read_preflight,
)
from scripts.rres_roi_readout.operational_report import check_ingress, load_rows, require


PRIMARY = (GLYPH16, GLYPH4)
MIN_EFFECT_PP = 5.0
CONTRASTS = (PRIMARY, (GLYPH8, GLYPH4), (GLYPH16, GLYPH8), (SOURCE, GLYPH16), (SOURCE, GLYPH4))


def audit(run, manifest, panel):
    items, gates = load_roster(manifest, panel)
    expected = read_preflight(run, manifest, panel, items, gates)
    frozen = verify_freeze(run)
    state, gate_receipt = read(run / "status.json"), read(run / "gpu_gates.json")
    elapsed = state["post_load_seconds"]
    preflight_sha = sha(run / "worker_preflight.json")
    require(state["stage"] == "complete" and state["counts"] == state["expected_counts"] == COUNTS
            and state["study_kind"] == STUDY and state["cohort"] == COHORT
            and state["parents"] == PARENTS and state["arms"] == list(ARMS) and state["gate_ids"] == gates
            and state["manifest_sha256"] == sha(manifest) and state["panel_sha256"] == sha(panel)
            and state["worker_preflight_sha256"] == preflight_sha
            and isfinite(elapsed) and 0 < elapsed <= SECONDS
            and gate_receipt["passed"] is True and gate_receipt["expected_count"] == COUNTS["gate"]
            and gate_receipt["comparisons"].keys() == set(gates),
            "The terminal ledger, registered exposure or actual GPU gate is incomplete")

    ledger_path = run / "requests.jsonl"
    records = load_rows(ledger_path)
    required = {(kind, uid, arm, None) for kind, roster in (("gate", gates), ("qa", items))
                for uid in roster for arm in ARMS}
    require(records.keys() == required, "Run must contain all four arms for 24 QA and two gate parents")

    qa = {}
    for kind, roster in (("gate", gates), ("qa", items)):
        for uid in roster:
            rows = {arm: records[kind, uid, arm, None] for arm in ARMS}
            for arm, row in rows.items():
                check_ingress(row, items[uid], arm)
                require(row["force_length"] is False and row["visual_k"] <= items[uid]["native_visual_k"],
                        f"Natural generation or native budget check failed at {uid}/{arm}")
            checks = compare(rows, expected[uid])
            if kind == "gate":
                checks["primary_crop_changed"] = crop_changed(rows, *PRIMARY)
                require(checks == gate_receipt["comparisons"][uid], f"Actual gate receipt differs at {uid}")
            require(all(value is True for value in checks.values()),
                    f"Actual input identities or layout differ at {uid}/{kind}")
            if kind == "qa":
                qa[uid] = rows
    proof = {"actual_gate_passed": True, "counts": COUNTS, "qa_parents": len(qa), "gpu_gate_parents": len(gates),
             "all_programmed_processor_hashes_match": True, "all_four_crop_hashes_distinct_per_parent": True,
             "identical_context_language_mask_and_mrope_per_parent": True, "vision_forwards_per_request": 1,
             "roi_visual_k": 16, "post_load_seconds": elapsed, "freeze_sha256": frozen,
             "manifest_sha256": sha(manifest), "panel_sha256": sha(panel), "ledger_sha256": sha(ledger_path),
             "worker_preflight_sha256": preflight_sha, "processor_audit_sha256": sha(manifest.parent / "processor_audit.json")}
    return items, qa, proof


def spread(values):
    return {"median": median(values), "range": [min(values), max(values)]}


def measure(items, qa):
    metric = official_metrics()
    rows = []
    for uid, item in items.items():
        answers = {arm: qa[uid][arm]["answer"] for arm in ARMS}
        rows.append({"id": uid, "parent": item["parent"], "question": item["question"], "gold": item["gold"],
                     "native_visual_k": item["native_visual_k"], "visual_k": qa[uid][SOURCE]["visual_k"],
                     "source_word_height_px": item["word_source_height_px"],
                     "receiver_word_height_px": item["word_receiver_height_px"],
                     "original_votes": item["answers"], "predictions": answers,
                     "source_word_samples": {arm: item["arms"][arm]["sampling"]["realized_vertical_word_samples"]
                                             for arm in ARMS},
                     "consensus": {arm: metric.score("TextVQA_VAL", pred, {"answers": item["answers"]})["raw_score"]
                                   for arm, pred in answers.items()},
                     "literal": {arm: exact(pred) == exact(item["gold"]) for arm, pred in answers.items()},
                     "truncated": {arm: qa[uid][arm]["truncated"] for arm in ARMS}})
    comparisons = {
        name: {f"{left}_minus_{right}": paired([row[name][left] for row in rows], [row[name][right] for row in rows])
               for left, right in CONTRASTS}
        for name in ("consensus", "literal")
    }
    primary_comparison = f"{PRIMARY[0]}_minus_{PRIMARY[1]}"
    effect = comparisons["consensus"][primary_comparison]
    return {"parents": len(rows), "official_metric_sources": metric.metadata, "bootstrap_replicates": 20_000,
            "primary_comparison": primary_comparison, "primary_minimum_pp": MIN_EFFECT_PP,
            "decision_passed": effect["delta_pp"] >= MIN_EFFECT_PP - 1e-9 and effect["ci95_pp"][0] > 0,
            "by_arm": {
                arm: {"consensus_pct": 100 * sum(row["consensus"][arm] for row in rows) / len(rows),
                      "literal_correct": sum(row["literal"][arm] for row in rows),
                      "realized_source_word_samples": spread([row["source_word_samples"][arm] for row in rows]),
                      "truncated": sum(row["truncated"][arm] is True for row in rows),
                      "empty": sum(not row["predictions"][arm].strip() for row in rows)}
                for arm in ARMS
            },
            "source_word_height_px": spread([row["source_word_height_px"] for row in rows]),
            "receiver_word_height_px": spread([row["receiver_word_height_px"] for row in rows]),
            "receiver_heights_below_16": sum(row["receiver_word_height_px"] < 16 for row in rows),
            "actual_visual_k": spread([row["visual_k"] for row in rows]),
            "native_visual_k": spread([row["native_visual_k"] for row in rows]),
            "comparisons": comparisons, "rows": rows}


def markdown(report):
    q, proof = report["quality"], report["audit"]
    verdict = "通过" if q["decision_passed"] else "未通过"
    lines = [
        "# 同题裁框采样量诊断", "",
        f"固定使用 {q['parents']} 张已接触的 TextVQA 父图和原问题，沿用已知词框、完整上下文、位置及 112×112 局部图布局。",
        f"每道题四臂共用同样的总视觉预算，范围 {q['actual_visual_k']['range'][0]}–{q['actual_visual_k']['range'][1]} token。"
        f"局部图占 {proof['roi_visual_k']} token，实际请求均执行一次视觉编码。", "",
        "| 条件 | 原图词框垂直样本范围 | 十票共识分 | 字面正确数 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, result in q["by_arm"].items():
        lo, hi = result["realized_source_word_samples"]["range"]
        lines.append(f"| `{label}` | {lo:.2f}–{hi:.2f} | {result['consensus_pct']:.2f}% | {result['literal_correct']}/{q['parents']} |")
    lines.extend(["", "| 共识分配对对照 | 差值 pp | 95% 父图区间 pp | 提分／损分 |",
                  "| --- | ---: | ---: | ---: |"])
    for label, result in q["comparisons"]["consensus"].items():
        lo, hi = result["ci95_pp"]
        lines.append(f"| `{label}` | {result['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {result['gain']}／{result['loss']} |")
    lines.extend(["",
                  f"16 样本减 4 样本{verdict}预定门槛（差值至少 +5 pp 且 95% 父图配对区间下界大于零）。",
                  f"其中 {q['receiver_heights_below_16']}/{q['parents']} 个词框在最终接收图上垂直投影不足 16 像素。"
                  "原图样本数表示局部重采样的中间步骤，最终投影高度由原定裁框布局决定。",
                  "全部预定请求通过图像、张量、词位和注意力掩码核验。该实验回答给定坐标时的采样敏感性，适用范围为这组已接触父图。", "",
                  "[逐题评分与审计](report.json) · [实际请求](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("manifest", "panel", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run, manifest, panel = (path.resolve(strict=True) for path in (args.run_dir, args.manifest, args.panel))
    items, qa, proof = audit(run, manifest, panel)
    result = {"scope": "Same-parent crop sampling mechanism on previously answered TextVQA photos",
              "study_kind": STUDY, "cohort": COHORT, "training": False,
              "audit": proof, "quality": measure(items, qa)}
    path = run / "analysis/report.json"
    save(path, result)
    path.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(result["quality"]["decision_passed"], path, flush=True)


if __name__ == "__main__":
    main()
