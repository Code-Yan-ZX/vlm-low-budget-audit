"""Audit and score the four-arm same-photo ST-VQA transfer to GLM-4.1V."""

from argparse import ArgumentParser
from collections import Counter
import json
from math import isfinite, prod
from pathlib import Path
from statistics import mean

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import stvqa_receiver_glm_worker as glm
from scripts.rres_roi_readout.operational_report import require
from scripts.rres_roi_readout.source_lowfail_report import answers, exact
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source


LOW, SOURCE, INSIDE, OUTSIDE = ARMS = ("context_lowcrop", "context_sourcecrop", "source_inside_merge_closure",
                                      "source_outside_merge_closure")
LABELS = {LOW: "实际低清", SOURCE: "完整原图", INSIDE: "仅补目标单元", OUTSIDE: "仅补外围"}
RESCUE_PATHS = {(True, False): "target_only", (False, True): "exterior_only",
                (True, True): "either_suffices", (False, False): "both_required"}
PATH_LABELS = {"target_only": "仅目标单元", "exterior_only": "仅外围", "either_suffices": "两种单独补采均正确",
               "both_required": "两个单独补采臂均错误"}
TENSOR_FIELDS = (*glm.LAYOUT_FIELDS, "roi_bf16_sha256")
INTEGRITY = {"one_actual_vision_forward", "actual_vision_grid_matches_frozen", "actual_packed_vision_rows_match_frozen",
             "actual_prefill_begins_at_zero", "actual_full_context_roi_mask_and_mrope_match", "generation_nonempty"}
REPLAY_FIELDS = ("id", "parent", "height_band", "arm", "seed", "cap_tokens", "answer", "raw_generation_text",
                 "generated_token_ids", "generated_tokens", "visible_answer_tokens", "matched_answer_tag", "answer_absent",
                 "partial_visible_answer", "eos_reached", "truncated", "cap_reached", "vision_calls", "grids", "visual_k",
                 "actual_layout", "rgb_sha256", "rendered_prompt_sha256", "runtime_integrity")


def verify_family(item, archived, proof):
    """Bind the archived answer and GLM closure to the shared four-arm rasters."""
    uid = item["id"]
    aliases = answers(item)
    require(archived["reference_aliases"] == aliases and archived["question"] == item["question"]
            and archived["parent"] == item["parent"] == proof["parent"]
            and archived["height_band"] == item["height_band"] == proof["height_band"], f"Parent or answers changed at {uid}")
    closure = proof["closed_roi_patch_rows_zero_based"]
    position = item["stroke_ring_grid"]["closure_audit"]["merge"]
    require(proof["physics_qualified"] is True and item["stroke_ring_grid"]["physics_qualified"] is True
            and proof["matching_context_language_layout"] is True and proof["complementary_roi_bf16_patch_rows_exact"] is True
            and closure == position["closure_patch_rows_zero_based"] == archived["pixel_support"]["closure_patch_rows_zero_based"]
            and 0 < len(closure) < 64 and closure == sorted({4 * (row // 4) + k for row in closure for k in range(4)})
            and all(0 <= row < 64 for row in closure)
            and 0 < proof["actual_bf16_delta_inside_rows"] <= len(closure)
            and 0 < proof["actual_bf16_delta_outside_rows"] <= 64 - len(closure), f"Invalid CPU GLM closure at {uid}")
    arm_proofs = proof["arms"]
    fixed = (*glm.LAYOUT_FIELDS, "grid_thw", "visual_k", "packed_vision_rows", "rendered_prompt_sha256")
    require(set(arm_proofs) == set(item["arms"]) == set(ARMS)
            and all(arm_proofs[arm][key] == arm_proofs[LOW][key] for arm in ARMS for key in fixed),
            f"GLM context or token layout differs across arms at {uid}")
    for arm in ARMS:
        observed, expected = arm_proofs[arm], item["arms"][arm]
        require(observed["grid_thw"] == expected["grid_thw"] and len(observed["grid_thw"]) == 2
                and observed["grid_thw"][1] == [1, 8, 8]
                and observed["visual_k"] == expected["actual_visual_k"] == sum(prod(grid) for grid in observed["grid_thw"]) // 4
                and observed["packed_vision_rows"] == expected["packed_vision_rows"] == 4 * observed["visual_k"]
                and observed["rgb_sha256"] == [view["rgb_sha256"] for view in expected["views"]],
                f"GLM proof does not bind the recorded four-arm raster at {uid}/{arm}")


def verify_row(row, kind, item, expected, seed, generation):
    uid, arm = item["id"], row["arm"]
    require(row["status"] == "complete" and row["kind"] == kind and row["id"] == uid
            and row["parent"] == item["parent"] and row["height_band"] == item["height_band"]
            and row["seed"] == seed and row["cap_tokens"] == generation["max_new_tokens"],
            f"Unexpected GLM ledger identity at {kind}/{uid}/{arm}")
    runtime = row["runtime_integrity"]
    require(INTEGRITY <= runtime.keys() and all(check is True for check in runtime.values())
            and row["vision_calls"] == 1 and row["grids"] == expected["grid_thw"]
            and row["visual_k"] == expected["visual_k"] and row["rgb_sha256"] == expected["rgb_sha256"]
            and row["rendered_prompt_sha256"] == expected["rendered_prompt_sha256"]
            and all(row["actual_layout"].get(key) == expected[key] for key in TENSOR_FIELDS),
            f"GLM live ingress or language positions differ from the frozen CPU input at {kind}/{uid}/{arm}")
    tokens = row["generated_token_ids"]
    eos = bool(tokens and tokens[-1] in generation["native_decode"]["eos_token_id"])
    cap = len(tokens) == generation["max_new_tokens"]
    require(row["generated_tokens"] == len(tokens) and 0 < len(tokens) <= generation["max_new_tokens"]
            and row["eos_reached"] is eos and row["cap_reached"] is cap and row["truncated"] is (cap and not eos)
            and isinstance(row["answer"], str) and row["answer_absent"] is (not bool(row["answer"].strip()))
            and isinstance(row["raw_generation_text"], str)
            and (row["visible_answer_tokens"] == 0 if row["answer_absent"] else row["visible_answer_tokens"] > 0),
            f"GLM termination or answer accounting changed at {kind}/{uid}/{arm}")


def result_row(item, group, archived, physical, role):
    aliases = answers(item)
    predictions = {arm: group[arm]["answer"] for arm in ARMS}
    return {"id": item["id"], "parent": item["parent"], "question": item["question"], "height_band": item["height_band"],
            "word_annotation": item["gold"], "reference_aliases": aliases, "qwen_role": role,
            "predictions": predictions, "anls": {arm: anls(pred, aliases) for arm, pred in predictions.items()},
            "anls_strict_boundary": {arm: anls(pred, aliases, include_half=False) for arm, pred in predictions.items()},
            "normalized_exact": {arm: exact(pred, aliases) for arm, pred in predictions.items()},
            "termination": {arm: {key: group[arm][key] for key in ("answer_absent", "truncated", "cap_reached", "eos_reached",
                                                                    "generated_tokens", "visible_answer_tokens")}
                            for arm in ARMS},
            "visual_k": physical["arms"][LOW]["visual_k"], "archived_qwen_predictions": archived["predictions"],
            "archived_qwen_normalized_exact": archived["normalized_exact"],
            "closed_roi_patch_rows_zero_based": physical["closed_roi_patch_rows_zero_based"],
            "actual_glm_bf16_delta_rows": {region: physical[f"actual_bf16_delta_{region}_rows"] for region in ("inside", "outside")},
            "pixel_support": archived["pixel_support"]}


def quality(rows):
    if not rows:
        return {"parents": 0, "by_arm": {}, "paired": {}}
    terms = ("answer_absent", "truncated", "cap_reached")
    arms = {arm: {"anls_pct": 100 * mean(row["anls"][arm] for row in rows),
                  "anls_strict_boundary_pct": 100 * mean(row["anls_strict_boundary"][arm] for row in rows),
                  "normalized_exact_correct": sum(row["normalized_exact"][arm] for row in rows),
                  **{term: sum(row["termination"][arm][term] for row in rows) for term in terms}}
            for arm in ARMS}
    pairs = {}
    for left, right in ((SOURCE, LOW), (INSIDE, LOW), (OUTSIDE, LOW), (INSIDE, OUTSIDE)):
        pairs[f"{left}_minus_{right}"] = {
            "anls_pp": 100 * mean(row["anls"][left] - row["anls"][right] for row in rows),
            "strict_anls_pp": 100 * mean(row["anls_strict_boundary"][left] - row["anls_strict_boundary"][right] for row in rows),
            "exact_gains": sum(row["normalized_exact"][left] and not row["normalized_exact"][right] for row in rows),
            "exact_losses": sum(not row["normalized_exact"][left] and row["normalized_exact"][right] for row in rows),
        }
    return {"parents": len(rows), "by_arm": arms, "paired": pairs}


def paths(rows):
    """Use GLM's L and S to condition pathways and retain partial-only recoveries."""
    failure = [row for row in rows if not row["normalized_exact"][LOW]]
    repairs = [row for row in failure if row["normalized_exact"][SOURCE]]
    routes = {key: [] for key in RESCUE_PATHS.values()}
    for row in repairs:
        grades = row["normalized_exact"]
        routes[RESCUE_PATHS[grades[INSIDE], grades[OUTSIDE]]].append(row["id"])
    qwen_witnesses = [row for row in rows if row["qwen_role"] == "either_suffices"]
    require(len(qwen_witnesses) == 2 and all(not row["archived_qwen_normalized_exact"][LOW]
            and row["archived_qwen_normalized_exact"][OUTSIDE] for row in qwen_witnesses), "The two Qwen exterior cases changed")
    return {"glm_low_wrong_ids": [row["id"] for row in failure],
            "glm_full_source_rescue_ids": [row["id"] for row in repairs],
            "glm_full_source_rescue_denominator": len(repairs), "glm_canonical_exact_paths": routes,
            "glm_exact_rescue_from_low_by_arm": {arm: [row["id"] for row in failure if row["normalized_exact"][arm]]
                                                for arm in (SOURCE, INSIDE, OUTSIDE)},
            "glm_exact_harm_to_low_correct_by_arm": {arm: [row["id"] for row in rows if row["normalized_exact"][LOW]
                                                                              and not row["normalized_exact"][arm]]
                                                     for arm in (SOURCE, INSIDE, OUTSIDE)},
            "glm_partial_rescue_when_full_source_wrong": {arm: [row["id"] for row in failure if not row["normalized_exact"][SOURCE]
                                                                                 and row["normalized_exact"][arm]]
                                                          for arm in (INSIDE, OUTSIDE)},
            "qwen_exterior_witness_ids": [row["id"] for row in qwen_witnesses],
            "qwen_exterior_witness_glm_low_wrong_ids": [row["id"] for row in qwen_witnesses if not row["normalized_exact"][LOW]],
            "qwen_exterior_witness_glm_exterior_rescue_ids": [row["id"] for row in qwen_witnesses if not row["normalized_exact"][LOW]
                                                                                                  and row["normalized_exact"][OUTSIDE]]}


def audit(run):
    from scripts.rres_roi_readout import source_lowfail_glm_worker as worker

    run_freeze = verify_freeze(run)
    files = read(run / "freeze.json")["files"]
    bound = {Path(entry["path"]).resolve(): entry.get("sha256") for entry in files}
    stage_path, panel_path, preflight_path = (run / name for name in ("stage.json", "panel.json", "worker_preflight.json"))
    stage, frozen_panel, preflight = map(read, (stage_path, panel_path, preflight_path))
    window, glm_proof, positions, qwen = (Path(stage[key]).resolve(strict=True) for key in ("window_dir", "proof_dir", "positions_dir", "position_run"))
    manifest, qwen_report, qwen_ledger = positions / "manifest.json", qwen / "analysis/report.json", qwen / "requests.jsonl"
    worker_path = run / "snapshot/Qwen_vl/scripts/rres_roi_readout/source_lowfail_glm_worker.py"
    inputs = (stage_path, panel_path, preflight_path, window / "window.json", window / "freeze.json", glm_proof / "report.json",
              glm_proof / "freeze.json", manifest, positions / "freeze.json", qwen_report, qwen_ledger, qwen / "freeze.json", worker_path)
    require(all(bound.get(path) == sha(path) for path in inputs), "The GLM freeze omits a registered roster, code or physical identity dependency")
    items, panel, proof = worker.load_inputs(run)
    counts, gates = panel["counts"], panel["gate_ids"]
    expected_counts = {"qa": len(items) * len(ARMS), "gate": len(gates) * len(ARMS)}
    require(panel == frozen_panel and stage["panel_sha256"] == sha(panel_path) and counts == expected_counts
            and list(panel["roles"]) == list(items) == list(preflight["rows"]) and len(items) == 10 and len(gates) == 1
            and panel["roles"][gates[0]] == "qwen_all_four_correct" and list(ARMS) == panel["arms"]
            and all(preflight[key] == value for key, value in panel.items())
            and preflight["passed"] is True and preflight["gpu_requests"] == 0,
            "The GLM four-arm roster, run schedule or selected CPU replay changed")
    state, runtime, gate_receipt = map(read, (run / "status.json", run / "runtime.json", run / "gpu_gates.json"))
    generation = panel["generation"]
    require(state["stage"] == "complete" and state["counts"] == state["expected_counts"] == counts
            and state["freeze_sha256"] == run_freeze and state["panel_sha256"] == sha(panel_path)
            and state["preflight_sha256"] == runtime["preflight_sha256"] == sha(preflight_path)
            and state["study_kind"] == stage["study_kind"] == runtime["study_kind"] == panel["study_kind"]
            and state["gate_ids"] == gates and state["arms"] == list(ARMS)
            and gate_receipt == {"passed": True, "count": counts["gate"], "gate_ids": gates}
            and 0 < state["post_load_seconds"] <= worker.SECONDS and isfinite(state["post_load_seconds"])
            and stage["training"] is False and runtime["training"] is False
            and runtime["worker_sha256"] == sha(worker_path) and runtime["proof_freeze_sha256"] == panel["proof_freeze_sha256"],
            "Expected complete frozen-weight inference and four actual gate replays")
    require(runtime["model_path"] == str(glm.MODEL) and runtime["torch"] == glm.TORCH_VERSION
            and runtime["transformers"] == glm.HF_VERSION and runtime["dtype"] == "bfloat16"
            and runtime["attn_implementation"] == "sdpa" and generation == worker.GENERATION
            and all(runtime[key] == value for key, value in generation.items()), "GLM checkpoint, runtime or decoding changed")
    metric = load_metric_source(Path(stage["metric_path"]).resolve(strict=True),
                                [entry for entry in files if "sha256" in entry])
    archived = {row["id"]: row for row in read(qwen_report)["rows"]}
    for uid, item in items.items():
        verify_family(item, archived[uid], proof[uid])
        qwen_exact = archived[uid]["normalized_exact"]
        if not qwen_exact[LOW]:
            role = RESCUE_PATHS[qwen_exact[INSIDE], qwen_exact[OUTSIDE]] if qwen_exact[SOURCE] else "qwen_low_and_source_wrong"
        else:
            role = "qwen_all_four_correct" if all(qwen_exact[arm] for arm in ARMS) else None
        require(role == panel["roles"][uid], f"Frozen Qwen exposure stratum differs from its archived result at {uid}")
        require(preflight["rows"][uid] == {"seed": worker.frozen_seed(item["parent"]), "arms": proof[uid]["arms"]},
                f"Selected CPU replay and original GLM closure proof diverged at {uid}")

    ledger = run / "requests.jsonl"
    with ledger.open(encoding="utf-8") as stream:
        lines = [json.loads(line) for line in stream]
    schedule = tuple(worker.schedule(items, panel))
    records = {(row["kind"], row["id"], row["arm"]): row for row in lines}
    require(len(lines) == len(records) == sum(counts.values()) and tuple(records) == schedule
            and Counter(kind for kind, _, _ in records) == counts, "GLM ledger differs from the parent and arm schedule")
    for key, row in records.items():
        kind, uid, arm = key
        verify_row(row, kind, items[uid], proof[uid]["arms"][arm], preflight["rows"][uid]["seed"], generation)
        if kind == "gate":
            qa = records["qa", uid, arm]
            require(all(row[field] == qa[field] for field in set(REPLAY_FIELDS) | set(worker.REPLAY_FIELDS)),
                    f"GLM gate differs from the recorded generation and ingress at {uid}/{arm}")
    out = [result_row(item, {arm: records["qa", uid, arm] for arm in ARMS}, archived[uid], proof[uid], panel["roles"][uid])
           for uid, item in items.items()]
    return {"scope": "Ten same-photo Qwen-outcome-enriched ST-VQA cases, frozen GLM-4.1V four-arm position comparison",
            "training": False, "metric": metric, "rows": out, "paths": paths(out),
            "quality": {"all": quality(out), "glm_low_wrong": quality([row for row in out if not row["normalized_exact"][LOW]]),
                        "by_qwen_role": {role: quality([row for row in out if row["qwen_role"] == role])
                                         for role in dict.fromkeys(panel["roles"].values())}},
            "audit": {"counts": counts, "gate_input_and_output_exact": counts["gate"], "gate_ids": gates,
                      "run_freeze_sha256": run_freeze, "ledger_sha256": sha(ledger), "window_freeze_sha256": panel["window_freeze_sha256"],
                      "glm_processor_proof_freeze_sha256": panel["proof_freeze_sha256"], "raster_freeze_sha256": panel["position_freeze_sha256"],
                      "qwen_position_run_freeze_sha256": sha(qwen / "freeze.json"), "qwen_position_ledger_sha256": sha(qwen_ledger),
                      "runtime_seconds": state["post_load_seconds"], "rechecked_live_cpu_input_arms": len(lines),
                      "four_arm_exact_bf16_closure_parents": len(out), "decoding": generation}}


def markdown(report, ledger_link="../requests.jsonl"):
    rows, stats, route, proof = report["rows"], report["quality"]["all"], report["paths"], report["audit"]
    witnesses = route["qwen_exterior_witness_ids"]
    glmlow = len(route["glm_low_wrong_ids"])
    rescued = route["glm_exact_rescue_from_low_by_arm"]
    harmed = route["glm_exact_harm_to_low_correct_by_arm"]
    lines = ["# GLM‑4.1V 的同图补采位置复验", "",
             f"10 个按已观察 Qwen 结果分层的父图完成 {proof['counts']['qa']} 条正式问答。"
             f"{proof['gate_input_and_output_exact']} 条同种子重放的输入和生成完全一致。四臂共享逐图相同的视觉 token 数与原生位置。", "",
             "| 图像条件 | ANLS × 100 | 严格边界 ANLS × 100 | 精确答对 | 空答 | 达到生成上限 | 截断 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ARMS:
        result = stats["by_arm"][arm]
        lines.append(f"| {LABELS[arm]} | {result['anls_pct']:.2f} | {result['anls_strict_boundary_pct']:.2f} | "
                     f"{result['normalized_exact_correct']}/{len(rows)} | {result['answer_absent']} | "
                     f"{result['cap_reached']} | {result['truncated']} |")
    lines.extend(["", f"GLM 的实际低清答错 {glmlow}/{len(rows)} 题。"
                  f"其中完整原图、仅补目标和仅补外围分别精确救回 {len(rescued[SOURCE])}、{len(rescued[INSIDE])}、{len(rescued[OUTSIDE])} 题。"
                  f"三臂分别使 {len(harmed[SOURCE])}、{len(harmed[INSIDE])}、{len(harmed[OUTSIDE])} 道原先答对的题失分。", "",
                  f"以下路径以 GLM 完整原图救回的 {route['glm_full_source_rescue_denominator']} 题为分母。", "",
                  "| 精确恢复的条件 | 题数 |", "| --- | ---: |"])
    for name, ids in route["glm_canonical_exact_paths"].items():
        lines.append(f"| {PATH_LABELS[name]} | {len(ids)} |")
    lines.extend(["", f"两道 Qwen 外围救回题中，{len(route['qwen_exterior_witness_glm_low_wrong_ids'])} 道在 GLM 的实际低清也答错，"
                  f"{len(route['qwen_exterior_witness_glm_exterior_rescue_ids'])} 道在 GLM 的外围臂恢复精确正确。", "",
                  "| Qwen 外围救回题 | GLM 实际低清 | GLM 完整原图 | GLM 仅补目标 | GLM 仅补外围 |",
                  "| --- | --- | --- | --- | --- |"])
    for row in rows:
        if row["id"] in witnesses:
            preds = [row["predictions"][arm].replace("|", "\\|").replace("\n", " ") or "（空答）" for arm in ARMS]
            lines.append("| " + " | ".join([row["word_annotation"], *preds]) + " |")
    lines.extend(["", "分数保留全部预定父图和空答。该队列用于估计所选同图案例的跨模型复现情况。", "",
                  f"[逐题答案、配对差与完整审计](report.json) · [真实请求账本]({ledger_link})", ""])
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--read-only", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve(strict=True)
    result = audit(run)
    if not args.read_only:
        output = run / "analysis/report.json"
        if output.exists() or output.with_suffix(".md").exists():
            raise FileExistsError(f"Preserving existing report at {output}")
        save(output, result)
        output.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps(result["paths"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
