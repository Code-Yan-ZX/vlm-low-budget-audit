"""Audit same-layout transfer of post-merger visual slots in fixed ST-VQA cases."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_report as first
from scripts.rres_roi_readout.operational_report import LOW, load_rows, require
from scripts.rres_roi_readout.source_lowfail_positions_report import OUTSIDE
from scripts.rres_roi_readout.stroke_ring_report import OLD_INPUT, OLD_METRIC
from scripts.rres_roi_readout.stvqa_paired_field_worker import MODEL_IDENTITY
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source


FULL, TARGET, EXTERIOR = "outside_full_transfer", "outside_target_slots", "outside_exterior_slots"
ARMS = (LOW, OUTSIDE, FULL, TARGET, EXTERIOR)
LABEL = {LOW: "实际低清 L", OUTSIDE: "只补外围像素 O", FULL: "O 的全部局部槽位",
         TARGET: "O 的目标闭包槽位", EXTERIOR: "O 的外围槽位"}
REGIONS = ("context", "target", "exterior")
SIDES = ("receiver", "donor", "delivered")
METRICS = ("anls", "anls_strict_boundary", "normalized_exact")
PATHS = {(True, True): "either_region_suffices", (True, False): "target_slots_only",
         (False, True): "exterior_slots_only", (False, False): "neither_partial_transfer_suffices"}
PATH_LABEL = {"either_region_suffices": "两组各自可恢复", "target_slots_only": "目标槽位恢复",
              "exterior_slots_only": "外围槽位恢复", "neither_partial_transfer_suffices": "局部交换均未恢复",
              "pixel_exterior_negative_control": "外围像素对照"}


def slot_ids(archive_case):
    patches = set(archive_case["pixel_support"]["closure_patch_rows_zero_based"])
    slots = sorted({patch // 4 for patch in patches})
    require(0 < len(slots) < 16 and all(0 <= index < 16 for index in slots)
            and patches == {index * 4 + row for index in slots for row in range(4)},
            f"Historical closure is not a union of full merger groups at {archive_case['id']}")
    return slots


def slot_evidence(case_rows, archive_case):
    uid = archive_case["id"]
    target_ids = slot_ids(archive_case)
    stamps = {arm: case_rows[arm]["feature_slot_audit"] for arm in ARMS}
    for arm, stamp in stamps.items():
        require(stamp["closure_slot_ids"] == target_ids and stamp["total_local_slots"] == 16
                and stamp["vision_calls"] == case_rows[arm]["vision_calls"] == 1
                and stamp["consumer_matches_delivery"] is True
                and all(isinstance(h := stamp[f"{side}_{region}_sha256"], str) and len(h) == 64
                        for side in SIDES for region in REGIONS),
                f"Missing slot geometry or receiver/donor/delivery hashes at {uid}/{arm}")
    fixed = ("raw_target_sha256", "window_index_sha256", "window_offsets_sha256")
    require(all(len({stamp[key] for stamp in stamps.values()}) == 1 for key in fixed),
            f"Raw target patch ingress or canonical window map changed at {uid}")
    stock = {arm: {region: stamps[arm][f"receiver_{region}_sha256"] for region in REGIONS} for arm in (LOW, OUTSIDE)}
    require(stock[LOW]["context"] == stock[OUTSIDE]["context"], f"Whole-image context representation drifted at {uid}")

    for arm, stamp in stamps.items():
        receiver = OUTSIDE if arm == OUTSIDE else LOW
        donor = LOW if arm == LOW else OUTSIDE
        use_donor = {LOW: (), OUTSIDE: (), FULL: ("target", "exterior"), TARGET: ("target",), EXTERIOR: ("exterior",)}[arm]
        for region in REGIONS:
            expected = {"receiver": stock[receiver][region], "donor": stock[donor][region],
                        "delivered": stock[donor if region in use_donor else receiver][region]}
            require(all(stamp[f"{side}_{region}_sha256"] == h for side, h in expected.items()),
                    f"Feature source or consumed region differs at {uid}/{arm}/{region}")
    return {"closure_slot_ids": target_ids, "exterior_slot_ids": sorted(set(range(16)) - set(target_ids)),
            "shared_context_hash": stock[LOW]["context"],
            **{key: stamps[LOW][key] for key in fixed},
            "outside_target_feature_differs": stock[LOW]["target"] != stock[OUTSIDE]["target"],
            "outside_exterior_feature_differs": stock[LOW]["exterior"] != stock[OUTSIDE]["exterior"],
            "arithmetic_identity_all_local_transfer": all(stamps[FULL][f"delivered_{region}_sha256"] == stock[OUTSIDE][region]
                                                          for region in REGIONS)}


def layer_trace(low, outside, uid):
    base, acquired = (row.get("target_trace_sha256", {}) for row in (low, outside))
    if not base and not acquired:
        return None
    require(base.keys() == acquired.keys() and "patch_embed" in base
            and all(isinstance(h, str) and len(h) == 64 for trace in (base, acquired) for h in trace.values()),
            f"Asymmetric stock target feature trace at {uid}")
    require(base["patch_embed"] == acquired["patch_embed"],
            f"Target patch embeddings changed despite identical closure ingress at {uid}")
    blocks = sorted((key for key in base if key.startswith("block_")), key=lambda key: int(key.split("_")[-1]))
    differences = [key for key in blocks if base[key] != acquired[key]]
    return {"hashes": {LOW: base, OUTSIDE: acquired}, "first_differing_observed_encoder_block": differences[0] if differences else None,
            "encoder_blocks_traced": blocks, "number_of_differing_traced_blocks": len(differences),
            "patch_embed_exact": True, "pre_merger_equal": base["prem"] == acquired["prem"] if "prem" in base else None,
            "post_merger_equal": base["postm"] == acquired["postm"] if "postm" in base else None}


def score_case(item, case_rows, archived_case, slots):
    uid = item["id"]
    references = first.answers(item)
    guesses = {arm: case_rows[arm]["answer"] for arm in ARMS}
    metrics = {"anls": {arm: anls(ans, references) for arm, ans in guesses.items()},
               "anls_strict_boundary": {arm: anls(ans, references, include_half=False) for arm, ans in guesses.items()},
               "normalized_exact": {arm: first.exact(ans, references) for arm, ans in guesses.items()}}
    exact = metrics["normalized_exact"]
    exterior_rescue = exact[OUTSIDE] and not exact[LOW]
    matched_category = (PATHS[exact[TARGET], exact[EXTERIOR]] if exterior_rescue else "pixel_exterior_negative_control")
    return {"id": uid, "question": item["question"], "word_annotation": item["gold"],
            "reference_aliases": references, "height_band": item["height_band"], "predictions": guesses,
            **metrics, "visual_k": {arm: case_rows[arm]["visual_k"] for arm in ARMS},
            "truncated": {arm: case_rows[arm]["truncated"] for arm in ARMS},
            "exterior_pixel_rescue": exterior_rescue, "conditional_feature_path": matched_category,
            "anls_gain_over_actual_low_pp": {arm: 100 * (score - metrics["anls"][LOW])
                                             for arm, score in metrics["anls"].items() if arm != LOW},
            "stage2_pixel_support": archived_case["pixel_support"], **slots,
            "target_trace": layer_trace(case_rows[LOW], case_rows[OUTSIDE], uid),
            "feature_slot_audit": {arm: case_rows[arm]["feature_slot_audit"] for arm in ARMS}}


def audit(run):
    from scripts.rres_roi_readout import source_lowfail_slots_worker as worker

    items, panel, expected, _ = worker.load_inputs(run)
    run_freeze = verify_freeze(run)
    stamps = read(run / "freeze.json")["files"]
    bound = {Path(stamp["path"]).resolve(): stamp.get("sha256") for stamp in stamps}
    status_path, runtime_path, stage_path = (run / name for name in ("status.json", "runtime.json", "stage.json"))
    reference_path = run / "snapshot/runtime_reference.json"
    state, runtime, stage, reference = map(read, (status_path, runtime_path, stage_path, reference_path))
    metric = load_metric_source(run / "snapshot/metric/source.json", stamps)
    archive, prep = (Path(stage[key]).resolve(strict=True) for key in ("archive_run", "prep_dir"))
    archive_report, archive_ledger = archive / "analysis/report.json", archive / "requests.jsonl"
    required = (stage_path, reference_path, archive_report, archive_ledger, archive / "freeze.json", prep / "freeze.json")
    require(all(bound.get(path) == sha(path) for path in required), "Feature run freeze omits archive or geometry evidence")
    archived = read(archive_report)
    require(stage["archive_freeze_sha256"] == archived["audit"]["run_freeze_sha256"] == verify_freeze(archive)
            and stage["archive_requests_sha256"] == archived["audit"]["ledger_sha256"] == sha(archive_ledger)
            and stage["archive_report_sha256"] == sha(archive_report)
            and stage["prep_freeze_sha256"] == verify_freeze(prep) and read(archive / "status.json")["stage"] == "complete",
            "The completed position evidence or frozen geometry changed")
    require(runtime["reference_runtime_sha256"] == sha(reference_path) and reference == read(archive / "runtime.json")
            and all(runtime[key] == reference[key] for key in MODEL_IDENTITY),
            "Live visual features came from a different model or runtime")
    gates, counts = panel["gate_ids"], panel["counts"]
    require(set(panel["arms"]) == set(ARMS) == set(worker.ARMS)
            and len(items) == len({item["parent"] for item in items.values()}) == 3
            and len(gates) == 1 and set(gates) <= items.keys()
            and counts == {"gate": len(gates) * len(ARMS), "qa": len(items) * len(ARMS), "timing": 0}
            and state["stage"] == "complete" and state["counts"] == state["expected_counts"] == counts
            and state["freeze_sha256"] == run_freeze and state["gate_ids"] == gates
            and panel["study_kind"] == state["study_kind"] == runtime["study_kind"] == worker.STUDY
            and stage["training"] is False and runtime["training"] is False
            and isfinite(state["post_load_seconds"]) and state["post_load_seconds"] > 0
            and read(run / "gpu_gates.json") == {"passed": True, "gate_ids": gates, "count": counts["gate"]},
            "The fixed three-case run or exact replay gate is incomplete")

    ledger = run / "requests.jsonl"
    records = load_rows(ledger)
    schedule = tuple(worker.request_schedule(items, panel))
    require(list(records) == [(kind, uid, arm, None) for kind, uid, arm in schedule]
            and len(records) == counts["qa"] + counts["gate"], "Feature ledger differs from the staged request order")
    archive_rows = load_rows(archive_ledger)
    archive_cases = {row["id"]: row for row in archived["rows"]}
    original_paths = archived["paths"]["canonical_exact_paths"]
    both = original_paths["either_suffices"]
    controls = original_paths["target_only"]
    control = min(controls, key=lambda uid: sha256(f"{worker.STUDY}/control/{uid}".encode()).digest())
    require(len(both) == 2 and len(controls) == 3 and list(items) == [*both, control] and gates == both[:1],
            "The selected feature cases differ from the intended observed cases")
    out = []
    for kind, roster in (("gate", gates), ("qa", items)):
        for uid in roster:
            item, old = items[uid], archive_cases[uid]
            family = {arm: records[kind, uid, arm, None] for arm in ARMS}
            require(item["question"] == old["question"] and first.answers(item) == old["reference_aliases"],
                    f"Question or official answer aliases changed at {uid}")
            for arm, row in family.items():
                receiver = OUTSIDE if arm == OUTSIDE else LOW
                require(row["receiver_arm"] == receiver and row["arm"] == arm, f"Wrong raw receiver at {uid}/{arm}")
                worker.audit_identity(row, item, expected[uid])
                historic = archive_rows["qa", uid, receiver, None]
                require(all(row[key] == historic[key] for key in OLD_INPUT), f"Raw receiver differed at {uid}/{arm}")
                if arm in (LOW, OUTSIDE):
                    require(all(row[key] == historic[key] for key in OLD_METRIC), f"Stock anchor did not replay at {uid}/{arm}")
                if kind == "qa" and uid in gates:
                    prior = records["gate", uid, arm, None]
                    fields = (*OLD_INPUT, *OLD_METRIC, "feature_slot_audit", "target_trace_sha256")
                    require(all(row.get(key) == prior.get(key) for key in fields), f"Exact gate replay failed at {uid}/{arm}")
            require(all(family[FULL][key] == family[OUTSIDE][key] for key in OLD_METRIC),
                    f"Delivery of all local O features did not replay O generation at {uid}")
            details = slot_evidence(family, old)
            if kind == "qa":
                out.append(score_case(item, family, old, details))
    require({row["id"] for row in out if row["exterior_pixel_rescue"]} == set(both),
            "The analysis changed the post-outcome observed exterior rescue set")
    proof = {"counts": counts, "run_freeze_sha256": run_freeze, "ledger_sha256": sha(ledger),
             "runtime_seconds": state["post_load_seconds"], "archive_requests_sha256": stage["archive_requests_sha256"],
             "archive_report_sha256": stage["archive_report_sha256"], "prep_freeze_sha256": stage["prep_freeze_sha256"],
             "archive_stock_anchor_input_output_exact": 2 * (len(items) + len(gates)),
             "all_local_transfer_replays_qa": len(items), "gate_input_output_exact": counts["gate"]}
    return out, metric, proof


def markdown(report):
    rows, proof = report["rows"], report["audit"]
    labels = [LABEL[arm] for arm in ARMS]
    lines = ["# 外围原图恢复后的视觉槽位诊断", "",
             f"两道已观察到外围补采修复的原题和一道外围未修复的对照共完成 {proof['counts']['qa']} 条问答。"
             f"全部局部槽位交换逐题复现外围原图的生成，另有 {proof['gate_input_output_exact']} 条真实身份门禁。", "",
             "| 目标词 | " + " | ".join(labels) + " | 恢复路径 |",
             "| --- | " + " | ".join("---" for _ in labels) + " | --- |"]
    for row in rows:
        predictions = [row["predictions"][arm].replace("|", "\\|").replace("\n", " ") or "∅" for arm in ARMS]
        path = PATH_LABEL[row["conditional_feature_path"]]
        lines.append(f"| {row['word_annotation']} | " + " | ".join(predictions) + f" | {path} |")
    lines.extend(["", "两种局部交换都以实际低清为接收输入，整图上下文与提示固定。"
                  "交换的对象是视觉编码器交给语言模型的槽位。目标槽位交换改答支持外围像素经过视觉编码影响目标位置的表示。"
                  "外围槽位交换改答支持该表示可由语言模型在目标位置之外读出。", "",
                  "| 目标词 | 目标 patch embedding 逐位相同 | 首个观测到目标特征差异的视觉块 | merger 前／后目标特征相同 |",
                  "| --- | --- | --- | --- |"])
    for row in rows:
        trace = row["target_trace"]
        if not trace:
            lines.append(f"| {row['word_annotation']} | 未记录 | 未记录 | 未记录 |")
            continue
        before, after = ("相同" if trace[key] else "不同" if trace[key] is False else "未记录"
                         for key in ("pre_merger_equal", "post_merger_equal"))
        first_layer = trace["first_differing_observed_encoder_block"] or "未观测到"
        lines.append(f"| {row['word_annotation']} | 是 | {first_layer} | {before}／{after} |")
    lines.extend(["", "视觉块哈希描述固定样本上最早观测到的差异。因果比较来自槽位交换。这三个样本按已有答复选择，"
                  "解释限定在本轮观察到的特征路由。", "", "[逐题评分与特征校验](report.json) · [原始账本](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve(strict=True)
    rows, metric, proof = audit(run)
    paths = Counter(row["conditional_feature_path"] for row in rows if row["exterior_pixel_rescue"])
    report = {"scope": "outcome_exposed_case_diagnostic", "training": False, "metric": metric,
              "audit": proof, "conditional_paths_of_exterior_pixel_rescues": dict(paths), "rows": rows}
    path = run / "analysis/report.json"
    save(path, report)
    path.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(dict(paths), path, flush=True)


if __name__ == "__main__":
    main()
