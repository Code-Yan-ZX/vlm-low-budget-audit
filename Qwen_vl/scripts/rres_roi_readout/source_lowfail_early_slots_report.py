"""Score target-group transplants at the first vision block and merger input."""

from argparse import ArgumentParser
from pathlib import Path

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_slots_report as final
from scripts.rres_roi_readout.operational_report import load_rows, require
from scripts.rres_roi_readout.source_lowfail_report import exact
from scripts.rres_roi_readout.stroke_ring_report import OLD_INPUT, OLD_METRIC
from scripts.rres_roi_readout.stvqa_paired_field_worker import MODEL_IDENTITY
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source


BLOCK0, PRE_MERGER = "outside_target_block0", "outside_target_prem"
STAGES = {BLOCK0: "block_0", PRE_MERGER: "prem"}
BASE_KEYS = (*OLD_INPUT, *OLD_METRIC, "feature_slot_audit", "target_trace_sha256")


def exact_keys(left, right, keys):
    return all(left[key] == right[key] for key in keys)


def audit_splice(row, control, prior, arm, expected_stage, *, allow_unchanged=False):
    uid = prior["id"]
    metadata = row["intermediate_splice"]
    traces = prior["target_trace"]["hashes"]
    want_low, want_outside = (traces[origin][expected_stage] for origin in (final.LOW, final.OUTSIDE))
    require(metadata["stage"] == expected_stage and (allow_unchanged or want_low != want_outside)
            and metadata["receiver_target_sha256"] == want_low
            and metadata["delivered_target_sha256"] == metadata["donor_target_sha256"] == want_outside
            and metadata["receiver_rest_sha256"] == metadata["delivered_rest_sha256"],
            f"The {expected_stage} splice changed the donor region or receiving remainder at {uid}")
    hashes, low_hashes = (state["feature_slot_audit"] for state in (row, control))
    fixed = ("closure_slot_ids", "total_local_slots", "delivered_context_sha256", "raw_target_sha256",
             "window_index_sha256", "window_offsets_sha256")
    require(exact_keys(hashes, low_hashes, fixed) and hashes["consumer_matches_delivery"] is True
            and hashes["vision_calls"] == row["vision_calls"] == 1,
            f"Early splice changed whole context, target ingress, window or actual language input at {uid}/{arm}")
    return {"stage": expected_stage, "intermediate_splice": metadata,
            "final_target_changed_vs_low": hashes["delivered_target_sha256"] != low_hashes["delivered_target_sha256"],
            "final_exterior_changed_vs_low": hashes["delivered_exterior_sha256"] != low_hashes["delivered_exterior_sha256"]}


def score_case(item, family, prior, stages=STAGES):
    uid = prior["id"]
    controls = family[final.LOW]
    evidence = {arm: audit_splice(family[arm], controls, prior, arm, stage) for arm, stage in stages.items()}
    fields = tuple(f"delivered_{region}_sha256" for region in final.REGIONS)
    before, after = (family[arm] for arm in (PRE_MERGER, final.TARGET))
    require(exact_keys(before["feature_slot_audit"], after["feature_slot_audit"], fields)
            and exact_keys(before, after, OLD_METRIC),
            f"Full group transfer before merger did not replay final target-only features and generation at {uid}")
    aliases = prior["reference_aliases"]
    predictions = {arm: family[arm]["answer"] for arm in (*final.ARMS, *stages)}
    normalized_exact = {arm: exact(answer, aliases) for arm, answer in predictions.items()}
    block_arms = sorted((arm for arm, stage in stages.items() if stage.startswith("block_")),
                        key=lambda arm: int(stages[arm].split("_")[-1]))
    first_exact = next((stages[arm] for arm in block_arms if normalized_exact[arm]), None)
    return {"id": uid, "question": item["question"], "word_annotation": prior["word_annotation"],
            "reference_aliases": aliases, "exterior_pixel_rescue": prior["exterior_pixel_rescue"],
            "predictions": predictions, "anls": {arm: anls(answer, aliases) for arm, answer in predictions.items()},
            "normalized_exact": normalized_exact, "first_tested_block_with_exact_answer": first_exact,
            "anls_strict_boundary": {arm: anls(answer, aliases, include_half=False) for arm, answer in predictions.items()},
            "prem_matches_postmerger_delivery_and_output": True, "splices": evidence}


def audit(run):
    from scripts.rres_roi_readout import source_lowfail_slots_worker as worker

    items, panel, expected, _ = worker.load_inputs(run)
    pin = verify_freeze(run)
    stamps = read(run / "freeze.json")["files"]
    bound = {Path(row["path"]).resolve(): row.get("sha256") for row in stamps}
    stage_path, reference_path = run / "stage.json", run / "snapshot/runtime_reference.json"
    stage, state, runtime, reference = map(read, (stage_path, run / "status.json", run / "runtime.json", reference_path))
    metric = load_metric_source(run / "snapshot/metric/source.json", stamps)
    prior = Path(stage["prior_slots_run"]).resolve(strict=True)
    old_report, old_ledger, old_freeze = prior / "analysis/report.json", prior / "requests.jsonl", prior / "freeze.json"
    require(all(bound.get(path) == sha(path) for path in (stage_path, reference_path, old_report, old_ledger, old_freeze))
            and stage["early_swaps"] is True and stage["training"] is False and runtime["training"] is False,
            "Early slots freeze is missing prior complete evidence or evaluation scope")
    earlier = read(old_report)
    before_rows = {row["id"]: row for row in earlier["rows"]}
    old = load_rows(old_ledger)
    require(earlier["audit"]["run_freeze_sha256"] == verify_freeze(prior)
            and earlier["audit"]["ledger_sha256"] == sha(old_ledger)
            and earlier["audit"]["archive_requests_sha256"] == stage["archive_requests_sha256"]
            and earlier["audit"]["archive_report_sha256"] == stage["archive_report_sha256"]
            and state["stage"] == read(prior / "status.json")["stage"] == "complete"
            and runtime["reference_runtime_sha256"] == sha(reference_path)
            and all(runtime[key] == reference[key] for key in MODEL_IDENTITY),
            "Earlier visual routes, source material or live checkpoint changed")
    gates, counts = panel["gate_ids"], panel["counts"]
    arms = panel["arms"]
    stages = {arm: worker.ALL_EARLY_STAGES[arm] for arm in arms if arm not in final.ARMS}
    require(list(items) == list(before_rows) and list(arms) == [*final.ARMS, *stages]
            and all(stages.get(arm) == name for arm, name in STAGES.items())
            and state["freeze_sha256"] == pin and state["counts"] == state["expected_counts"] == counts
            and counts == {"gate": len(gates) * len(arms), "qa": len(items) * len(arms), "timing": 0}
            and read(run / "gpu_gates.json") == {"passed": True, "gate_ids": gates, "count": counts["gate"]},
            "The three-case extension did not complete its original roster and gates")

    ledger = run / "requests.jsonl"
    new = load_rows(ledger)
    schedule = tuple(worker.request_schedule(items, panel))
    require(list(new) == [(kind, uid, arm, None) for kind, uid, arm in schedule]
            and len(new) == counts["qa"] + counts["gate"], "Requests missing or reordered")
    output = []
    for kind, roster in (("gate", gates), ("qa", items)):
        for uid in roster:
            family = {arm: new[kind, uid, arm, None] for arm in arms}
            before = before_rows[uid]
            for arm, row in family.items():
                worker.audit_identity(row, items[uid], expected[uid])
                if arm in final.ARMS:
                    require(exact_keys(row, old["qa", uid, arm, None], BASE_KEYS), f"Earlier slot evidence changed at {uid}/{arm}")
                else:
                    require(row["receiver_arm"] == final.LOW and exact_keys(row, family[final.LOW], OLD_INPUT),
                            f"Raw low receiver changed at {uid}/{arm}")
                if kind == "qa" and uid in gates:
                    keys = (*BASE_KEYS, "intermediate_splice") if arm in stages else BASE_KEYS
                    require(exact_keys(row, new["gate", uid, arm, None], keys), f"True early gate failed at {uid}/{arm}")
            scored = score_case(items[uid], family, before, stages)
            if kind == "qa":
                output.append(scored)
    proof = {"counts": counts, "run_freeze_sha256": pin, "ledger_sha256": sha(ledger),
             "prior_slots_run_freeze_sha256": sha(old_freeze), "prior_slots_ledger_sha256": sha(old_ledger),
             "saved_base_rows_replayed_exact": len(final.ARMS) * (len(items) + len(gates)),
             "intermediate_stages": stages, "pre_post_replay_qa": len(items), "gate_input_output_exact": counts["gate"]}
    return output, metric, proof


def markdown(report):
    proof, rows = report["audit"], report["rows"]
    lines = ["# 外围补采影响目标特征的中间层检验", "",
             f"三道已观察原题完成 {proof['counts']['qa']} 条问答与 {proof['gate_input_output_exact']} 条身份门禁。"
             "同一题的整图上下文、接收低清像素和提示保持固定。", "",
             "| 目标词 | 实际低清 | 只补外围像素 | 第一视觉块后换入目标特征 | merger 前换入目标特征 | merger 后换入目标特征 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        arms = (final.LOW, final.OUTSIDE, BLOCK0, PRE_MERGER, final.TARGET)
        cells = [row["predictions"][arm].replace("|", "\\|").replace("\n", " ") or "∅" for arm in arms]
        lines.append(f"| {row['word_annotation']} | " + " | ".join(cells) + " |")
    stages = proof["intermediate_stages"]
    blocks = sorted((arm for arm, name in stages.items() if name.startswith("block_")),
                    key=lambda arm: int(stages[arm].split("_")[-1]))
    if len(blocks) > 1:
        lines.extend(["", "| 交换发生在视觉块之后（从 0 编号） | " + " | ".join(row["word_annotation"] for row in rows) + " |",
                      "| --- | " + " | ".join("---" for _ in rows) + " |"])
        for arm in blocks:
            answers = [row["predictions"][arm].replace("|", "\\|").replace("\n", " ") or "∅" for row in rows]
            lines.append(f"| {stages[arm]} | " + " | ".join(answers) + " |")
        lines.extend(["", "逐行保留所试视觉块的答案。某个测点答对提供该处交换的充分性证据，测点之间的状态尚未检验。"])
    lines.extend(["", f"merger 前后交换完整目标组在 {proof['pre_post_replay_qa']}/3 题送入语言模型的视觉特征和生成逐位一致。"
                  "第一视觉块后交换检验的是早期目标特征能否经后续冻结网络改变答复。"
                  "该操作之后，后续视觉层仍可在目标与外围间传播特征。", "",
                  "[逐题精确匹配、ANLS 与特征校验](report.json) · [原始账本](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve(strict=True)
    rows, metric, proof = audit(run)
    rescues = [row for row in rows if row["exterior_pixel_rescue"]]
    report = {"scope": "outcome_exposed_case_diagnostic", "training": False, "metric": metric, "audit": proof,
              "exterior_pixel_rescue_denominator": len(rescues),
              "early_splice_exact_on_exterior_rescue": {arm: sum(row["normalized_exact"][arm] for row in rescues)
                                                       for arm in proof["intermediate_stages"]},
              "rows": rows}
    path = run / "analysis/report.json"
    save(path, report)
    path.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(report["early_splice_exact_on_exterior_rescue"], path, flush=True)


if __name__ == "__main__":
    main()
