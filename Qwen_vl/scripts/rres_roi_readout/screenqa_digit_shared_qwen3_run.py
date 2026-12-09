"""Run author QA and field-free ordinal readout on the same one-number ScreenQA inputs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import partial
from itertools import product
from math import prod
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

import numpy as np

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import screenqa_native_connected_qwen3_run as screen
from scripts.rres_roi_readout import selective_digit_context_run as digit
from scripts.rres_roi_readout import tatdqa_native_connected_fields_qwen3_run as native
from scripts.rres_roi_readout.source_lowfail_residual_prepare import vector_multiset
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = screen.ROOT
OUT = ROOT / "screenqa_numeric_shared_qwen3_20261203"
OLD = ROOT / "screenqa_numeric_shared_qwen3_old_smoke_20261203"
HANDOFF = ROOT / "cpu_screenqa_validation32_digit_handoff_20261203"
BLIND = ROOT / "cpu_screenqa_validation32_digit_blind_20261203"
COUNTRY_CODE_SENSITIVITY = "TN-60F4DC145E76"
MODULE = "scripts.rres_roi_readout.screenqa_digit_shared_qwen3_run"
STUDY = "screenqa_shared_one_digit_original_qa_and_ordinal_100k"
stock, rules = screen.WORKER, screen.RULES
LOW, REAL, SHAM = ARMS = digit.ARMS
ORDERS = digit.ORDERS
MODES = ("qa", "ordinal")
LOCAL, K = (14, 14), 100
PROMPT = native.PROMPT
VISUAL = native.EXACT_VISUAL
FEATURES = (*VISUAL, "donor_streams_sha256", "consumed_streams_sha256", "deepstack_injections_sha256")
CONTRACT = {
    "schema": 1, "content": "Frozen optical shared_exact_inputs.json with one record per parent, two original question "
                            "records {id,question,answers,printed_number}, four assignments [selected number × two named orders], "
                            "and each assignment storing three stock image spec arrays indexed by anchor_low,digit_real,digit_sham.",
    "geometry": "Each assignment names the selected guard or binds the ordered per-field input_optical_receipts with guard_xyxy. "
                "Native budget is 72+14+14; true and signed per-patch sham edit only the selected guard. Whole context and the "
                "other local crop are exact. A positive independent original-role/full-screen repeat review is bound for fresh data.",
    "prompts": "Both original questions and a field-free two-numeral positional transcription share exactly the same images and "
               "all four consumed streams within each selected field/order/arm. Reversal exchanges only the local crop chunks.",
    "analysis": "Separate previously correct → exact competitor, already wrong (different value) → exact competitor, and target "
                "repair. Report low and sham independently. Capped results remain incomplete. Page is replication denominator.",
}


def old_geometry(out):
    """Package one explicitly exposed source for the stock CPU interface smoke test."""
    fields, panel = screen.inputs()
    report = read(screen.source.OUT / "report.json")
    row = next(item for item in report["screens"] if item["parent"] == panel["parent"])
    raw, context = read_rgb(fields[0]["raw"]), read_rgb(panel["context"])
    renderer = digit.native.frozen_renderer()
    fit = renderer.fitted_size(*raw.size, context.size)
    reproduced, offset = renderer.canvas(raw, context.size, fit)
    if reproduced.tobytes() != context.tobytes():
        raise ValueError("The known old ScreenQA context must replay")
    recog, dep = digit.ocr.model_files()
    reader = digit.ocr.recognizer(recog)
    out.mkdir(exist_ok=False)
    items, local, receipts = [], [], []
    for index, (question, witness, registered) in enumerate(zip(fields, row["optical"], panel["fields"], strict=True)):
        candidate = next(item for item in witness["attempts"] if item["eligible"]
                         and item["digit_support_xyxy"] == registered["numeric_keep_xyxy"])
        origin = candidate["canvas_origin_xy"]
        projected = candidate["digit_xyxy"]
        layout = {"source_box": candidate["source_box_xyxy"], "canvas_wh": candidate["canvas_wh"],
                  "fitted_wh": candidate["fitted_wh"], "origin_xy": origin, "guard_xyxy": candidate["digit_support_xyxy"],
                  "content_xyxy": [*origin, origin[0] + candidate["fitted_wh"][0], origin[1] + candidate["fitted_wh"][1]],
                  "projected_boxes": projected}
        printed = question["value"]["text"]
        states, proof, _ = digit.canvas(raw, context, fit, offset, layout, reader, printed, renderer)
        local.append({arm: digit.native.view_spec(image, f"old_local_{index}", out / f"{index}_{arm}.png", 16)
                      for arm, image in states.items()})
        receipts.append(proof)
        items.append({**{key: question[key] for key in ("id", "question", "answers")}, "printed_number": printed})
    assignments = [{"selected_original_question_index": s, "order": order, "original_question_indices": [0, 1],
                    "guard_xyxy": receipts[s]["guard_xyxy"],
                    "arms": {arm: [panel["context"], *(local[i][arm if i == s else LOW] for i in permutation)]
                             for arm in ARMS}} for s, (order, permutation) in product(range(2), ORDERS.items())]
    shared, report_out = (out / name for name in ("shared_exact_inputs.json", "report.json"))
    save(shared, {"scope": "Previously answered ScreenQA TEST RICO 2978, CPU interface smoke only; visible repeated value.",
                  "outcomes_used_for_admission": False, "model_requests": 0,
                  "items": [{"parent": panel["parent"], "original_questions": items, "fixed_visual_k": [72, 14, 14],
                             "shared_question_input_assignments": assignments, "input_optical_receipts": receipts}]})
    save(report_out, {"parent": panel["parent"], "input_optical_receipts": receipts, "old_smoke_only": True,
                      "original_answered_input_freeze_sha256": verify_freeze(screen.RUNS["qa"]), "model_requests": 0})
    paths = (shared, report_out, screen.source.OUT / "freeze.json", screen.RUNS["qa"] / "freeze.json",
             Path(fields[0]["raw"]["path"]), Path(panel["context"]["path"]), *out.glob("*.png"), *dep)
    save(out / "freeze.json", {"files": [pin(path) for path in paths]})


def count_sources(blind, handoff, parents):
    review = read(blind / "merged_review.json")
    optical = Path(handoff["optical_dir"]).resolve(strict=True)
    optical_sha = verify_freeze(optical)
    pair_index = optical / "review/pair_index.json"
    if (handoff["optical_freeze_sha256"] != optical_sha or review["intake_freeze_sha256"] != optical_sha
            or review["pair_index_sha256"] != sha(pair_index) or review["vlm_requests"] or review["model_outcomes_consulted"]
            or review["private_answer_or_optical_arms_consulted"] or not review["repeat_review_performed"]):
        raise ValueError("The independent prospective role/repeat judgment must bind this optical source freeze")
    verdicts = {row["blind_id"]: row for row in review["decisions"]}
    registered = {row["blind_parent_id"]: row for row in read(pair_index)["pairs"]}
    verified = {row["blind_parent_id"]: row for row in review["pairs"] if row["status"] == "accept"}
    if set(verified) != set(review["accepted_pairs"]) or len(verified) != review["accepted_pair_parents"]:
        raise ValueError("The exact independent repeat and referent roster changed")
    allowed = set()
    for row in parents:
        blind_id = row["blind_parent_id"]
        if blind_id not in verified:
            continue
        blind_fields = [item["blind_id"] for item in row["original_questions"]]
        accepted, official = verified[blind_id], registered[blind_id]
        if (set(accepted["blind_ids"]) != set(blind_fields) or set(official["blind_ids"]) != set(blind_fields)
                or accepted["blind_pair_id"] != row["blind_pair_id"] or official["blind_pair_id"] != row["blind_pair_id"]
                or any(verdicts[uid]["direct_unique_role"] != "yes" or verdicts[uid]["repeated_printed_location"] != "no"
                       or verdicts[uid]["status"] != "accept" for uid in blind_fields)):
            raise ValueError("One field was not independently accepted for a unique visible printed referent")
        allowed.add(row["parent"])
    if len(allowed) != len(verified) or not allowed:
        raise ValueError("Each accepted fresh ScreenQA parent must have one exact input handoff")
    return allowed, optical


def gold(question):
    value = question.get("printed_number", question.get("registered_text"))
    answers = question.get("answers", question.get("official_aliases"))
    identity = question.get("id", question.get("original_id"))
    if not identity or not value or not answers or not question["question"]:
        raise ValueError("Need original question, official answers, printed value and stable field identity")
    return {"id": identity, "question": question["question"], "answers": answers, "printed_number": value}


def audit_raster(families, selected_slot, guard, smoke):
    x0, y0, x1, y1 = guard
    for position in range(3):
        images = [families[arm][position] for arm in ARMS]
        if len({image.size for image in images}) != 1:
            raise ValueError("Visual edit changed shapes")
        base, real, sham = (np.asarray(image, dtype=np.int16) for image in images)
        if position != selected_slot:
            if np.any(base != real) or np.any(base != sham):
                raise ValueError("Selected edit affected the fixed context or other number crop")
            continue
        if not 0 <= x0 < x1 <= images[0].width or not 0 <= y0 < y1 <= images[0].height:
            raise ValueError("The selected guard is outside the native crop")
        first, control = real - base, sham - base
        keep = np.ones(base.shape[:2], dtype=bool)
        keep[y0:y1, x0:x1] = False
        if (np.any(first[keep]) or np.any(control[keep]) or not np.any(first) or not np.any(control)
                or not smoke and np.array_equal(first, control)):
            raise ValueError("The true/sham edit is not contained, nonzero and scope-appropriate")
        for y, x in product(range(0, images[0].height, 16), range(0, images[0].width, 16)):
            tile = np.s_[y:y + 16, x:x + 16]
            if not np.array_equal(vector_multiset(first[tile].reshape(-1, 3)), vector_multiset(control[tile].reshape(-1, 3))):
                raise ValueError("Native patch signed vectors differ for real and sham")


def pack_family(images, prompt, cfg, selected_slot, guard):
    torch = cfg[-1]
    packed, proofs = {}, {}
    for arm in ARMS:
        batch, receipt = stock.stock_pack_images(images[arm], prompt, *cfg, local_visual_k=LOCAL)
        packed[arm], proofs[arm] = batch.pixel_values.bfloat16(), receipt
    base = proofs[LOW]
    sizes = [prod(item) for item in base["image_grid_thw"]]
    labels = screen.previous.preflight.LAYOUT
    if (sizes != [288, 56, 56] or base["actual_visual_k"] != K
            or any(proofs[arm][key] != base[key] for arm in ARMS for key in labels)):
        raise ValueError("Fixed budgets or native prompt positions changed within a physical assignment")
    image = images[LOW][selected_slot]
    start = sum(sizes[:selected_slot])
    allowance = {start + idx for idx, (_, _, bounds) in enumerate(digit.block_rows(image.height // 16, image.width // 16, 16, 2))
                 if digit.intersects(bounds, guard)}
    changed = {arm: torch.nonzero((packed[arm] != packed[LOW]).any(dim=1)).flatten().tolist() for arm in (REAL, SHAM)}
    if any(not rows or not set(rows) <= allowance for rows in changed.values()):
        raise ValueError("The exact stock BF16 changed outside the selected numeric native patches")
    visual = {arm: [stock.tensor_sha(chunk, torch) for chunk in packed[arm].split(sizes)] for arm in ARMS}
    return proofs, visual, sorted(allowance), changed


def make_parent(parent, cfg, smoke):
    fields = [gold(question) for question in parent["original_questions"]]
    inputs = parent["shared_question_input_assignments"]
    if (len(fields) != 2 or len({field["id"] for field in fields}) != 2 or fields[0]["printed_number"] == fields[1]["printed_number"]
            or parent["fixed_visual_k"] != [72, 14, 14]
            or {(case["selected_original_question_index"], case["order"]) for case in inputs} != set(product(range(2), ORDERS))
            or len(inputs) != 4):
        raise ValueError("Both authentic field directions and crop orders are required")
    records, receipts = {mode: [] for mode in MODES}, {mode: [] for mode in MODES}
    reversed_check = {}
    for case in inputs:
        selected, order = case["selected_original_question_index"], case["order"]
        perm = ORDERS[order]
        slot = 1 + perm.index(selected)
        if (case["original_question_indices"] != [0, 1]
                or case.get("selected_original_id", fields[selected]["id"]) != fields[selected]["id"]):
            raise ValueError("The physical digit selection and original question pair must remain fixed")
        guard = case.get("guard_xyxy") or parent["input_optical_receipts"][selected]["guard_xyxy"]
        family = {arm: [read_rgb(view) for view in case["arms"][arm]] for arm in ARMS}
        audit_raster(family, slot, guard, smoke)
        shared = {"parent": parent["parent"], "selected_original_id": fields[selected]["id"], "image_order": order,
                  "selected_physical_crop_slot": slot, "armed_field_order": [fields[idx]["id"] for idx in perm],
                  "optical_stratum": parent.get("optical_stratum", "old_smoke" if smoke else "accepted"),
                  "possible_country_code_prior_knowledge_sensitivity": parent.get("blind_parent_id") == COUNTRY_CODE_SENSITIVITY,
                  "case_key": f"{parent['parent']}/digit/{selected}/{order}"}
        prompts = [(f"qa:{i}", f"{rules.FIXTURE_PROMPT}\n{question['question']}\nAnswer the question using a single word or phrase.")
                   for i, question in enumerate(fields)] + [("ordinal", PROMPT)]
        anchor = None
        for key, prompt in prompts:
            proof, array_hash, allowed, changed = pack_family(family, prompt, cfg, slot, guard)
            identity = {arm: {**{name: proof[arm][name] for name in VISUAL}, "view_bf16": array_hash[arm]} for arm in ARMS}
            if anchor is None:
                anchor = identity
            if anchor != identity:
                raise ValueError("The two original questions and ordinal do not share exact ordered native visual inputs")
            uid = f"{shared['case_key']}/{key}"
            meta = {**shared, "id": uid, "prompt": prompt,
                    "arms": {arm: {"views": case["arms"][arm], "grid_thw": proof[arm]["image_grid_thw"], "actual_visual_k": K}
                             for arm in ARMS}}
            mode = "qa" if key.startswith("qa:") else "ordinal"
            if mode == "qa":
                index = int(key[-1])
                own, rival = fields[index], fields[1 - index]
                meta.update(question=own["question"], original_id=own["id"], answers=own["answers"],
                            printed_number=own["printed_number"], other_printed=rival["printed_number"],
                            rival_official_aliases=rival["answers"], role="own" if selected == index else "rival")
                if screen.classify(meta, own["printed_number"]) != "correct" or screen.classify(meta, rival["printed_number"]) != "other_field":
                    raise ValueError("The original numeric and rival surface forms must be distinct")
            else:
                meta["ordered_printed_values"] = [fields[idx]["printed_number"] for idx in perm]
            records[mode].append(meta)
            receipts[mode].append({"id": uid, "arms": proof, "view_bf16": array_hash,
                                   "allowed_digit_patch_rows": allowed, "changed_digit_patch_rows": changed})
        reversed_check[selected, order] = (array_hash, case["arms"])
    for selected in range(2):
        original, inverse = (reversed_check[selected, order] for order in ORDERS)
        for base, reverse in zip(original, inverse, strict=True):
            if any(reverse[arm] != [base[arm][0], base[arm][2], base[arm][1]] for arm in ARMS):
                raise ValueError("Crop order reversal did more than exchange the two frozen physical views")
    if any(reversed_check[0, order][0][LOW] != reversed_check[1, order][0][LOW] for order in ORDERS):
        raise ValueError("The unedited low anchor must be shared between both selected-number directions")
    return records, receipts


def fixtures(items):
    return [[items[0]["id"], LOW], [items[-1]["id"], REAL]]


def panel(run):
    digest = verify_freeze(run)
    mp, pp, st = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    data, cpu, stage = map(read, (mp, pp, st))
    items, mode = data["items"], data["mode"]
    counts = {"qa": len(items) * 3, "gate": 4}
    if (data["study_kind"] != STUDY or mode not in MODES or data["training"] or data["outcomes_used_for_admission"]
            or stage["study_kind"] != STUDY or stage["mode"] != mode or tuple(stage["arms"]) != ARMS
            or stage["expected_counts"] != counts or stage["image_slots"] != 3 or tuple(stage["local_visual_k"]) != LOCAL
            or stage["max_new_tokens"] != stock.qwen3.CAP or stage["gate_fixtures"] != fixtures(items)
            or stage["manifest_sha256"] != sha(mp) or cpu["manifest_sha256"] != sha(mp)
            or stage["processor_report_sha256"] != sha(pp) or cpu["gpu_requests"] or cpu["model_weights_loaded"]
            or cpu["cpu_packs"] != counts["qa"] or [row["id"] for row in items] != [row["id"] for row in cpu["rows"]]
            or set(Counter(row["parent"] for row in items).values()) != {8 if mode == "qa" else 4}):
        raise ValueError("The stock CPU question/ordinal panel changed")
    return digest, stage, items, cpu, ()


def command(run, action):
    return [str(stock.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(root, optical, blind, smoke):
    if smoke:
        root.mkdir(exist_ok=False)
        optical = root / "old_geometry"
        old_geometry(optical)
    else:
        if optical is None or blind is None:
            raise ValueError("Provide both the frozen optical geometry and matching independent blind review")
    digest = verify_freeze(optical)
    source = read(optical / "shared_exact_inputs.json")
    parents = source["items"]
    allowed, evidence = ({row["parent"] for row in parents}, optical) if smoke else count_sources(blind, source, parents)
    if (source.get("model_requests", source.get("vlm_requests", 0)) or source.get("outcomes_used_for_admission", False)
            or source.get("outcomes_consulted", False)):
        raise ValueError("Optical input cannot use model outcomes for admission")
    if not smoke:
        root.mkdir(exist_ok=False)
    ref = screen.RUNS["qa"]
    _, _, _, original_cpu, _ = screen.panel_loader(ref)
    proc, config, cls, torch, runtime = stock.initialize(original_cpu)
    torch.set_num_threads(2)
    records, proof = {mode: [] for mode in MODES}, {mode: [] for mode in MODES}
    for parent in parents:
        if parent["parent"] not in allowed:
            continue
        rows, receipts = make_parent(parent, (proc, config, cls, torch), smoke)
        for mode in MODES:
            records[mode].extend(rows[mode])
            proof[mode].extend(receipts[mode])
    if torch.cuda.is_initialized():
        raise ValueError("CPU ScreenQA stage unexpectedly initialized CUDA")
    required = {optical / "freeze.json", optical / "shared_exact_inputs.json", ref / "freeze.json"}
    if blind is not None:
        verify_freeze(blind)
        required.update((blind / "freeze.json", blind / "merged_review.json", evidence / "freeze.json"))
    bases = (optical, ref) if smoke else (optical, ref, evidence, blind)
    deps = {entry["path"]: entry for base in bases for entry in read(base / "freeze.json")["files"]}
    for mode in MODES:
        run = root / mode
        run.mkdir()
        mp, pp, st = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
        items = records[mode]
        cpu_packs = len(items) * 3
        save(mp, {"study_kind": STUDY, "mode": mode, "items": items, "training": False,
                  "outcomes_used_for_admission": False, "smoke_only": smoke, "handoff_freeze_sha256": digest,
                  "optical_freeze_sha256": sha(evidence / "freeze.json"), "prior_knowledge_sensitivity_blind_parent": COUNTRY_CODE_SENSITIVITY,
                  "blind_freeze_sha256": sha(blind / "freeze.json") if blind else None, "contract": CONTRACT})
        save(pp, {"rows": proof[mode], "runtime": runtime, "cpu_packs": cpu_packs, "gpu_requests": 0,
                  "model_weights_loaded": False, "manifest_sha256": sha(mp),
                  "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes})
        save(st, {"study_kind": STUDY, "mode": mode, "arms": ARMS, "training": False, "image_slots": 3, "local_visual_k": LOCAL,
                  "expected_counts": {"qa": cpu_packs, "gate": 4}, "gate_fixtures": fixtures(items),
                  "max_new_tokens": stock.qwen3.CAP, "post_load_seconds": max(200, 8 * (cpu_packs + 4)),
                  "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp), "preparation_freeze_sha256": digest})
        snap, entry = run / "snapshot", Path(__file__).resolve()
        copytree(ref / "snapshot", snap)
        current = entry.parents[2]
        for f in local_sources([entry]):
            dst = snap / "Qwen_vl" / f.relative_to(current)
            if not dst.exists() or f == Path(stock.qwen3.__file__).resolve():
                dst.parent.mkdir(parents=True, exist_ok=True)
                copy2(f, dst)
        assets = {Path(view["path"]) for row in items for arm in ARMS for view in row["arms"][arm]["views"]}
        pins = {**deps, **{str(path): pin(path) for path in {*required, mp, pp, st, *assets,
                                                            *(p for p in snap.rglob("*") if p.is_file())}}}
        save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
        subprocess.run(command(run, "cpu-entrance"), cwd=snap / "Qwen_vl",
                       env=dict(environment(snap / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
        print(mode, cpu_packs, verify_freeze(run), flush=True)


def score(item, row, mode):
    if row["truncated"] or not row["answer"].strip():
        return "incomplete"
    return screen.classify(item, row["answer"]) if mode == "qa" else rules.transcription_class(item, row["answer"])


def changes(item, classes):
    baseline, real = classes[LOW], classes[REAL]
    clean = "incomplete" not in (baseline, real)
    return {"previously_correct_to_competing": clean and item["role"] == "rival" and baseline == "correct" and real == "other_field",
            "existing_error_reoriented_to_competing": clean and item["role"] == "rival" and baseline == "other" and real == "other_field",
            "persistent_competing": clean and item["role"] == "rival" and baseline == real == "other_field",
            "target_repaired": clean and item["role"] == "own" and baseline != "correct" and real == "correct",
            "sham_emits_selected_numeric": classes[SHAM] == ("correct" if item["role"] == "own" else "other_field")}


def terminal(run):
    _, stage, *_ = panel(run)
    items, rows, _, _, audit = screen.previous.audit.audit(run, panel_loader=panel, require_untruncated=False,
                                                          layout_reference_arm=LOW)
    return items, rows, stage["mode"], audit


def report(run):
    items, rows, mode, audit = terminal(run)
    output = []
    for item in items:
        family = rows[item["id"]]
        classes = {arm: score(item, row, mode) for arm, row in family.items()}
        output.append({"id": item["id"], "classes": classes, "responses": {arm: {"answer": row["answer"],
                       "truncated": row["truncated"]} for arm, row in family.items()}})
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError(target)
    save(target, {"study_kind": STUDY, "mode": mode, "audit": audit, "rows": output})


def paired_report(root):
    semantic, qa, _, qa_audit = terminal(root / "qa")
    transcribe, ordinal, _, ordinal_audit = terminal(root / "ordinal")
    by_case = {row["case_key"]: row for row in transcribe}
    results, groups = defaultdict(list), defaultdict(list)
    for item in semantic:
        reference = by_case[item["case_key"]]
        responses, reading = qa[item["id"]], ordinal[reference["id"]]
        if (item["armed_field_order"] != reference["armed_field_order"] or item["arms"] != reference["arms"]
                or any(responses[arm][key] != reading[arm][key] for arm in ARMS for key in FEATURES)):
            raise ValueError("The native shared QA/ordinal case did not use identical pixels, slots and four streams")
        classes = {arm: score(item, row, "qa") for arm, row in responses.items()}
        routes = changes(item, classes)
        result = {key: item[key] for key in ("id", "selected_original_id", "original_id", "role", "image_order", "question",
                  "possible_country_code_prior_knowledge_sensitivity")}
        result.update(classes=classes, ordinary_low_transitions=routes,
                      ordinal_classes={arm: score(reference, row, "ordinal") for arm, row in reading.items()},
                      every_native_stream_equal=True,
                      responses={arm: {"qa": responses[arm]["answer"], "ordinal": reading[arm]["answer"],
                                       "qa_capped": responses[arm]["truncated"], "ordinal_capped": reading[arm]["truncated"]}
                                 for arm in ARMS})
        results[item["parent"]].append(result)
        groups[item["parent"], item["selected_original_id"], item["original_id"]].append(result)
    both_orders = {}
    for parent_selected_original, cases in groups.items():
        if {row["image_order"] for row in cases} != set(ORDERS) or len(cases) != 2:
            raise ValueError("Missing original/reversed paired question")
        both_orders["|".join(parent_selected_original)] = {
            key: all(row["ordinary_low_transitions"][key] for row in cases) for key in cases[0]["ordinary_low_transitions"]}
    target = root / "paired_analysis.json"
    if target.exists():
        raise FileExistsError(target)
    save(target, {"study_kind": STUDY, "qa_audit": qa_audit, "ordinal_audit": ordinal_audit,
                  "independent_pages": len(results), "pages": results, "both_order_routes": both_orders,
                  "possible_country_code_prior_knowledge_parent": [parent for parent, group in results.items()
                      if any(row["possible_country_code_prior_knowledge_sensitivity"] for row in group)]})
    print("Same visual all-four-stream ordinal/QA audit complete", sha(target), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path)
    cli.add_argument("--optical", type=Path, default=HANDOFF, help="Frozen launcher handoff, linked to optical intake")
    cli.add_argument("--blind", type=Path, default=BLIND)
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ("smoke-old", "freeze-only", "cpu-entrance", "start-frozen", "worker", "report", "paired-report"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = cli.parse_args()
    root = (args.run_dir or (OLD if args.smoke_old else OUT)).resolve()
    if args.smoke_old or args.freeze_only:
        freeze(root, args.optical.resolve(), None if args.smoke_old else args.blind.resolve(), args.smoke_old)
    elif args.cpu_entrance:
        stock.cpu_entrance(root, panel_loader=panel)
    elif args.worker:
        with patch.object(stock.qwen3, "generate", new=partial(stock.qwen3.generate, allow_truncated=True)):
            stock.execute(root, panel_loader=panel)
    elif args.report:
        report(root)
    elif args.paired_report:
        paired_report(root)
    else:
        digest, stage, *_ = panel(root)
        if read(root / "manifest.json")["smoke_only"]:
            raise ValueError("Discard this explicitly old, repeated-value CPU smoke panel before GPU admission")
        execute_bound(root, digest, command(root, "worker"), command(root, "report"), f"ScreenQA native digit {stage['mode']}",
                      post_load_seconds=stage["post_load_seconds"])
