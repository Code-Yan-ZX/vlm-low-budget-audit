"""Audit the sealed low-resolution questions and score paired full-source recovery."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.operational_report import ARMS, LOW, NATIVE, SOURCE, UNIFORM as TOPIC, load_rows, require
from scripts.rres_roi_readout.stroke_ring_report import OLD_INPUT
from scripts.rres_roi_readout.stvqa_paired_field_worker import MODEL_IDENTITY
from scripts.rres_roi_readout.stvqa_receiver_confirm_report import (RESAMPLES, SEED, boot_means, bootstrap_cells,
                                                                      delta_stats)
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source
from scripts.rres_roi_readout.stvqa_transfer_worker import has_reference_aliases


LABELS = {NATIVE: "原生整图", TOPIC: "题面触发升清", LOW: "同框实际低清", SOURCE: "同框完整原图"}
HEIGHTS = {"h06_09": "6–9 px", "h09_12": "9–12 px"}
METRICS = ("anls", "normalized_exact", "anls_strict_boundary")
PAIRS = ((SOURCE, LOW), (SOURCE, NATIVE), (SOURCE, TOPIC), (LOW, NATIVE), (LOW, TOPIC), (TOPIC, NATIVE))


def answers(item):
    require(has_reference_aliases(item) and item["answers"] == item["original_answer_aliases"],
            f"Frozen official ST-VQA answer aliases are missing or changed at {item['id']}")
    return item["answers"]


def exact(answer, aliases):
    return normalized_vote(answer) in set(map(normalized_vote, aliases))


def verify_anchor_seal(path, seal_path, items, panel, state, anchor_order, records):
    frozen_account = read(seal_path)
    require(state["anchor_seal_sha256"] == sha(seal_path), "Terminal status does not bind the anchor seal")
    lines = path.read_bytes().splitlines(keepends=True)
    require(len(lines) == len(records) and all(line.endswith(b"\n") for line in lines),
            "The ledger is not a complete line-delimited record")
    prefix = b"".join(lines[:len(anchor_order)])
    wrong_ids = [uid for uid, item in items.items()
                 if not exact(records["qa", uid, LOW, None]["answer"], answers(item))]
    counts = Counter(kind for kind, _, _ in anchor_order)
    expected = {"anchor_requests_bytes": len(prefix), "anchor_requests_sha256": sha256(prefix).hexdigest(),
                "anchor_qa_count": counts["qa"], "anchor_gate_count": counts["gate"],
                "lowcrop_wrong_ids": wrong_ids, "manifest_sha256": panel["manifest_sha256"],
                "study_kind": panel["study_kind"], "source_requests_at_seal": 0}
    require(all(frozen_account[key] == value for key, value in expected.items()),
            "The low-resolution failure IDs or preceding request bytes differ from the sealed anchors")
    return wrong_ids, {**expected, "sha256": state["anchor_seal_sha256"]}


def audit(prep, run, metric_path=None):
    from scripts.rres_roi_readout import source_lowfail_worker as worker

    items, panel, expected = worker.load_inputs(prep, run)
    gate_ids, counts = panel["gate_ids"], panel["counts"]
    run_pin = verify_freeze(run)
    binds = read(run / "freeze.json")["files"]
    bound = {Path(row["path"]).resolve(): row.get("sha256") for row in binds}
    manifest, panel_path = prep / "manifest.json", run / "panel.json"
    preflight, reference_path = run / "preflight.json", run / "snapshot/runtime_reference.json"
    stage_path, ledger = run / "stage.json", run / "requests.jsonl"
    state, stage, runtime, reference = (read(path) for path in (run / "status.json", stage_path,
                                                               run / "runtime.json", reference_path))
    deps = (manifest, prep / "freeze.json", panel_path, preflight, stage_path, reference_path)
    require(all(bound.get(path) == sha(path) for path in deps), "Run freeze omits an input or protocol dependency")
    metric_path = metric_path or run / "snapshot/metric/source.json"
    metric = load_metric_source(metric_path, binds)
    require(len(items) == len({item["parent"] for item in items.values()})
            and set(panel["arms"]) == set(ARMS) and tuple(panel["anchor_arms"]) == tuple(worker.ANCHOR_ARMS)
            and panel["source_arm"] == SOURCE and len(gate_ids) == len(set(gate_ids)) == len(HEIGHTS)
            and Counter(items[uid]["height_band"] for uid in gate_ids) == Counter(HEIGHTS.keys())
            and counts == {"gate": len(gate_ids) * len(ARMS), "qa": len(items) * len(ARMS), "timing": 0},
            "Admitted roster, stages or gate parent assignments changed")
    require(state["stage"] == "complete" and state["counts"] == state["expected_counts"] == stage["expected_counts"] == counts
            and state["freeze_sha256"] == run_pin and state["gate_ids"] == gate_ids and read(panel_path) == panel
            and state["panel_sha256"] == stage["panel_sha256"] == sha(panel_path)
            and panel["study_kind"] == state["study_kind"] == runtime["study_kind"] == worker.STUDY
            and stage["training"] is False and runtime["training"] is False
            and isfinite(state["post_load_seconds"]) and 0 < state["post_load_seconds"] <= worker.SECONDS
            and read(run / "gpu_gates.json") == {"passed": True, "gate_ids": gate_ids, "count": counts["gate"]},
            "The frozen run or actual generation replay did not finish as registered")
    require(stage["preflight_sha256"] == runtime["worker_preflight_sha256"] == sha(preflight)
            and stage["runtime_reference_sha256"] == runtime["reference_runtime_sha256"] == sha(reference_path)
            and stage["source_freeze_sha256"] == panel["source_freeze_sha256"] == verify_freeze(prep)
            and all(runtime[key] == reference[key] for key in MODEL_IDENTITY),
            "Live checkpoint or runtime differs from the frozen reference")

    records = load_rows(ledger)
    anchor_order = tuple(worker.request_schedule(items, panel))
    source_order = tuple(worker.request_schedule(items, panel, source=True))
    order = anchor_order + source_order
    require(list(records) == [(kind, uid, arm, None) for kind, uid, arm in order]
            and len(order) == len(set(order)) == counts["qa"] + counts["gate"]
            and Counter(kind for kind, _, _ in order) == {"qa": counts["qa"], "gate": counts["gate"]},
            "Ledger missing staged requests, duplicated or written out of order")
    require({(uid, arm) for kind, uid, arm in order if kind == "gate"}
            == {(uid, arm) for uid in gate_ids for arm in ARMS}
            and {(uid, arm) for kind, uid, arm in order if kind == "qa"} == {(uid, arm) for uid in items for arm in ARMS},
            "Each admitted parent needs all four QA arms and each gate parent four replays")
    for phase, scheduled in (("anchor", anchor_order), ("source", source_order)):
        require(all((arm == SOURCE) == (phase == "source") for _, _, arm in scheduled),
                "Source arm or guards crossed the anchor seal")
        for kind, uid, arm in scheduled:
            row = records[kind, uid, arm, None]
            require(row["phase"] == phase, f"Wrong sequential phase at {uid}/{arm}")
            worker.audit_row(items[uid], row, expected[uid][arm], kind, arm)
    qa_anchors = [arm for kind, _, arm in anchor_order if kind == "qa"]
    require(qa_anchors[:len(items)] == [LOW] * len(items) and LOW not in qa_anchors[len(items):],
            "The low-crop questions must precede all whole-image guard QA")
    wrong_ids, anchor_detail = verify_anchor_seal(ledger, run / "anchor_seal.json", items, panel, state,
                                                  anchor_order, records)

    qa = {uid: {arm: records["qa", uid, arm, None] for arm in ARMS} for uid in items}
    identical_inputs = []
    for uid, phases in qa.items():
        low, source, native, topic = (phases[arm] for arm in (LOW, SOURCE, NATIVE, TOPIC))
        worker.audit_pair(low, source)
        require(0 <= native["visual_k"] - low["visual_k"] <= 3, f"Paired ROI budget differs by more than 3 at {uid}")
        if low["crop_patch_sha256"] == source["crop_patch_sha256"]:
            require(all(low[key] == source[key] for key in worker.GENERATED),
                    f"Identical paired input generated different outputs at {uid}")
            identical_inputs.append(uid)
        if not items[uid]["topic_upsampled"]:
            require(all(native[key] == topic[key] for key in (*OLD_INPUT, *worker.GENERATED)),
                    f"A non-triggered topic request differs from native at {uid}")
        if uid in gate_ids:
            for arm in ARMS:
                live, replay = phases[arm], records["gate", uid, arm, None]
                require(all(live[key] == replay[key] for key in (*OLD_INPUT, *worker.GENERATED)),
                        f"Actual gate replay differs at {uid}/{arm}")

    audit_data = {"run_freeze_sha256": run_pin, "manifest_sha256": sha(manifest), "panel_sha256": sha(panel_path),
                  "ledger_sha256": sha(ledger), "runtime_seconds": state["post_load_seconds"], "counts": counts,
                  "gate_exact_replays": counts["gate"], "source_bf16_equal_to_low_ids": identical_inputs,
                  "anchor_seal": anchor_detail}
    return items, qa, wrong_ids, metric, audit_data, worker.GATES_MIN


def score_rows(items, qa):
    report_rows = []
    for uid, item in items.items():
        aliases = answers(item)
        observed = qa[uid]
        guesses = {arm: observed[arm]["answer"] for arm in ARMS}
        report_rows.append({"id": uid, "parent": item["parent"], "question": item["question"],
                            "reference_aliases": aliases, "word_annotation": item["gold"],
                            "height_band": item["height_band"], "topic_upsampled": item["topic_upsampled"],
                            "predictions": guesses,
                            "anls": {arm: anls(output, aliases) for arm, output in guesses.items()},
                            "anls_strict_boundary": {arm: anls(output, aliases, include_half=False)
                                                     for arm, output in guesses.items()},
                            "normalized_exact": {arm: exact(output, aliases) for arm, output in guesses.items()},
                            "visual_k": {arm: observed[arm]["visual_k"] for arm in ARMS},
                            "requested_pixels": {arm: observed[arm]["requested_pixels"] for arm in ARMS},
                            "truncated": {arm: observed[arm]["truncated"] for arm in ARMS}})
    return report_rows


def summarize(rows):
    if not rows:
        return {"parents": 0, "by_arm": {}, "comparisons": {}}
    cells = bootstrap_cells(rows)
    comparisons = {}
    for metric in METRICS:
        vectors = {arm: np.asarray([row[metric][arm] for row in rows], dtype=float) for arm in ARMS}
        comparisons[metric] = {}
        for left, right in PAIRS:
            values = vectors[left] - vectors[right]
            comparisons[metric][f"{left}_minus_{right}"] = delta_stats(values, boot_means(values, cells))
    arms = {}
    for arm in ARMS:
        tokens = [row["visual_k"][arm] for row in rows]
        arms[arm] = {"anls_pct": 100 * mean(row["anls"][arm] for row in rows),
                     "anls_strict_boundary_pct": 100 * mean(row["anls_strict_boundary"][arm] for row in rows),
                     "normalized_exact_correct": sum(row["normalized_exact"][arm] for row in rows),
                     "mean_visual_k": mean(tokens), "visual_k_range": [min(tokens), max(tokens)],
                     "empty": sum(not row["predictions"][arm].strip() for row in rows),
                     "truncated": sum(row["truncated"][arm] is True for row in rows)}
    return {"parents": len(rows), "by_arm": arms, "comparisons": comparisons}


def decision(rows, anchor_wrong_ids, minima):
    wrong = [row for row in rows if not row["normalized_exact"][LOW]]
    require([row["id"] for row in wrong] == anchor_wrong_ids, "Post-source scoring changed the sealed failure cohort")
    repaired = [row for row in wrong if row["normalized_exact"][SOURCE]]
    harmed = [row for row in rows if row["normalized_exact"][LOW] and not row["normalized_exact"][SOURCE]]
    both_whole_wrong = [row for row in wrong if not (row["normalized_exact"][NATIVE] or row["normalized_exact"][TOPIC])]
    repairs_without_whole = [row for row in both_whole_wrong if row["normalized_exact"][SOURCE]]
    n_wrong_min, n_repaired_min = minima
    return {"advance_position_comparison": len(wrong) >= n_wrong_min and len(repaired) >= n_repaired_min,
            "low_wrong_min": n_wrong_min, "full_source_exact_repairs_min": n_repaired_min,
            "low_wrong_count": len(wrong), "full_source_exact_repairs_count": len(repaired),
            "full_source_exact_harms_count": len(harmed), "both_whole_also_wrong_count": len(both_whole_wrong),
            "repairs_when_all_three_wrong_count": len(repairs_without_whole),
            "full_source_exact_repair_ids": [row["id"] for row in repaired],
            "full_source_exact_harm_ids": [row["id"] for row in harmed],
            "repairs_when_all_three_wrong_ids": [row["id"] for row in repairs_without_whole]}


def markdown(report):
    quality, decision_result = report["quality"], report["decision"]
    total, audit_proof = quality["all"], report["audit"]
    lines = ["# ST-VQA 小字实际低清错答与原图救回", "",
             f"{total['parents']} 张通过原题指代和输入审计的独立 ST-VQA 父图各完成四臂问答。"
             f"逐题低清结果先封存，再执行完整原图条件。真实门禁重放 {audit_proof['gate_exact_replays']} 条。"
             f" [ST-VQA 评测协议]({report['metric']['source_url']})", "",
             "| 条件 | ANLS ×100 | 归一化精确匹配 | 实际视觉 token 均值（范围） |",
             "| --- | ---: | ---: | ---: |"]
    for arm, row in total["by_arm"].items():
        lo, hi = row["visual_k_range"]
        lines.append(f"| {LABELS[arm]} | {row['anls_pct']:.2f} | {row['normalized_exact_correct']}/{total['parents']} | "
                     f"{row['mean_visual_k']:.2f}（{lo}–{hi}） |")
    lines.extend(["", "| 全面板配对 ANLS 比较 | 差值 pp | 95% 父图区间 pp | 提分／损分／持平 |",
                  "| --- | ---: | ---: | ---: |"])
    for left, right in PAIRS:
        stat = total["comparisons"]["anls"][f"{left}_minus_{right}"]
        lo, hi = stat["ci95_pp"]
        lines.append(f"| {LABELS[left]} − {LABELS[right]} | {stat['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
                     f"{stat['gain']}／{stat['loss']}／{stat['tie']} |")
    passed = "达到" if decision_result["advance_position_comparison"] else "未达到"
    wrong_count = decision_result["low_wrong_count"]
    lines.extend(["", f"实际低清精确错答 {wrong_count}/{total['parents']}。"
                  f"完整原图精确救回 {decision_result['full_source_exact_repairs_count']} 题，"
                  f"使 {decision_result['full_source_exact_harms_count']} 道低清已答对题损害。原生整图与题面升清都答错的低清错答为 "
                  f"{decision_result['both_whole_also_wrong_count']} 题，其中由原图裁框救回 "
                  f"{decision_result['repairs_when_all_three_wrong_count']} 题。", "",
                  f"本轮{passed}位置干预的病例供给门槛（至少 {decision_result['low_wrong_min']} 道低清错答，"
                  f"至少 {decision_result['full_source_exact_repairs_min']} 道同框原图精确救回）。"
                  "该判断用于决定后续实验是否有足够病例。", "",
                  "[逐题答复、字高分层与完整审计](report.json) · [低清封存](../anchor_seal.json) · [逐请求账本](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--metric-source", type=Path)
    args = parser.parse_args()
    prep, run = (path.resolve(strict=True) for path in (args.prep_dir, args.run_dir))
    items, qa, wrong, metric, proof, minima = audit(prep, run, args.metric_source)
    rows = score_rows(items, qa)
    verdict = decision(rows, wrong, minima)
    report = {"scope": "prospective_model_low_crop_failures_in_stvqa_cohort", "training": False,
              "metric": metric, "audit": proof, "decision": verdict,
              "quality": {"all": summarize(rows),
                          "by_height_band": {band: summarize([row for row in rows if row["height_band"] == band])
                                             for band in HEIGHTS},
                          "by_topic_rule": {"triggered": summarize([row for row in rows if row["topic_upsampled"]]),
                                            "not_triggered": summarize([row for row in rows if not row["topic_upsampled"]])},
                          "actual_low_wrong": summarize([row for row in rows if not row["normalized_exact"][LOW]]),
                          "actual_low_exact": summarize([row for row in rows if row["normalized_exact"][LOW]]),
                          "bootstrap": {"seed": SEED, "replicates": RESAMPLES, "unit": "parent within frozen height band"}},
              "rows": rows}
    result = run / "analysis/report.json"
    save(result, report)
    result.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print({key: value for key, value in verdict.items() if not key.endswith("_ids")}, str(result), flush=True)


if __name__ == "__main__":
    main()
