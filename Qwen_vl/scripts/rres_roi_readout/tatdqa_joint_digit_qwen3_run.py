"""Compose both original digit-only views to test joint field assignment."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import prod
from pathlib import Path
from shutil import copy2, copytree
import subprocess

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham_run as digit
from scripts.rres_roi_readout import selective_digit_context_run as original
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as standard
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = original.native.ROOT
SOURCE = ROOT / "tatdqa_selective_digit_confirmation_qwen3_20261203"
RUN = ROOT / "tatdqa_joint_digit_confirmation_qwen3_20261203"
SOURCE_PIN = "733b543255855705bca89ef000a4a2eb89039137bccc8faf92dc0fd452381b25"
MODULE = "scripts.rres_roi_readout.tatdqa_joint_digit_qwen3_run"
STUDY = "tatdqa_qwen3_both_numerals_readable_fixed_whole_page"
LOW, REAL, SHAM = ARMS = ("anchor_low", "both_digit_real", "both_digit_sham")
SOURCE_LOW, SOURCE_REAL, SOURCE_SHAM = original.ARMS
DONORS = {REAL: SOURCE_REAL, SHAM: SOURCE_SHAM}
ORDERS = tuple(original.ORDERS)
COUNTS = {"qa": 144, "gate": 4}
SECONDS = 420
FIXED = (*worker.qwen3.TEXT_LAYOUT, "cpu_mrope_position_ids_sha256", "cpu_mrope_deltas_sha256",
         "context_bf16_sha256", "image_wh", "pixel_values_shape")
VISION = ("rgb_sha256", "packed_pixels_sha256", "donor_streams_sha256", "consumed_streams_sha256",
          "deepstack_injections_sha256")


def pack(views, prompt, cfg):
    *_, torch = cfg
    tensor, proof = worker.stock_pack_images([read_rgb(view) for view in views], prompt, *cfg, local_visual_k=(8, 8))
    dims = [prod(grid) for grid in proof["image_grid_thw"]]
    chunks = tensor.pixel_values.bfloat16().split(dims)
    return proof, [worker.tensor_sha(chunk, torch) for chunk in chunks]


def make_case(singletons, old_proof, cfg):
    first, second = singletons
    anchor = first["arms"][SOURCE_LOW]
    if anchor != second["arms"][SOURCE_LOW] or first["prompt"] != second["prompt"]:
        raise ValueError("The two separately restored numerals use different no-op anchors")
    baseline = anchor["views"]
    cpu, chunks = pack(baseline, first["prompt"], cfg)
    if any(cpu != old_proof[item["id"]][SOURCE_LOW] for item in singletons):
        raise ValueError("The new no-op does not replay the two exact original inputs")
    views = {arm: list(baseline) for arm in ARMS}
    packet = {LOW: cpu}
    hashes = {LOW: chunks}
    slot_by_field, originals_by_arm = {}, {arm: {} for arm in DONORS}
    for item in singletons:
        for arm, donor in DONORS.items():
            prior = item["arms"][donor]["views"]
            changes = [index for index, images in enumerate(zip(baseline, prior, strict=True)) if images[0] != images[1]]
            if len(changes) != 1 or changes[0] not in (1, 2):
                raise ValueError("A registered donor changed the page context or more than one local view")
            slot = changes[0]
            field = item["selected_original_id"]
            if slot_by_field.setdefault(field, slot) != slot or slot in originals_by_arm[arm]:
                raise ValueError("Numeric identities or real/sham roles are physically inconsistent")
            witness, donor_chunks = pack(prior, item["prompt"], cfg)
            if (witness != old_proof[item["id"]][donor] or donor_chunks[slot] == chunks[slot]
                    or any(before != after for i, (before, after) in enumerate(zip(chunks, donor_chunks, strict=True)) if i != slot)):
                raise ValueError("An original donor does not replay exactly one restored local BF16 input")
            views[arm][slot] = prior[slot]
            originals_by_arm[arm][slot] = donor_chunks[slot]
    if set(slot_by_field.values()) != {1, 2}:
        raise ValueError("Both physical local slots must be represented")
    for arm in DONORS:
        packet[arm], hashes[arm] = pack(views[arm], first["prompt"], cfg)
        expected = [chunks[0], originals_by_arm[arm][1], originals_by_arm[arm][2]]
        if hashes[arm] != expected or any(packet[arm][name] != cpu[name] for name in FIXED):
            raise ValueError("Joint restoration altered context, donor tensors, budget, question tokens or mRoPE")
    ordered = sorted(slot_by_field, key=slot_by_field.__getitem__)
    arms = {arm: {"views": views[arm], "grid_thw": packet[arm]["image_grid_thw"],
                  "actual_visual_k": packet[arm]["actual_visual_k"]} for arm in ARMS}
    item = {key: first[key] for key in ("parent", "original_id", "image_order", "question", "prompt",
                                      "printed_number", "other_printed", "answers")}
    uid = f"{item['original_id']}/joint/{item['image_order']}"
    return ({**item, "id": uid, "armed_field_order": ordered, "arms": arms,
             "source_low_ids": [source["id"] for source in singletons]},
            {"id": uid, "arms": packet, "local_and_context_bf16_sha256": hashes, "exact_original_no_op": True})


def verify_ocr(items, qualifications, reader):
    seen = set()
    references = {row["original_id"]: row["printed_number"] for row in items}
    audited = []
    for item in items:
        parent = item["parent"]
        if parent in seen or item["image_order"] != ORDERS[0]:
            continue
        seen.add(parent)
        checks = qualifications[parent]["numeric_checks"]
        for slot, (field, frozen) in enumerate(zip(item["armed_field_order"], checks, strict=True), start=1):
            probes = {}
            for arm, old in zip(ARMS, original.ARMS, strict=True):
                raster = read_rgb(item["arms"][arm]["views"][slot])
                probes[arm] = ocr.witness.transcribe(*reader, raster.crop(frozen["tight_ocr_xyxy"]))
                if probes[arm] != frozen["ocr"][old]:
                    raise ValueError("The independent OCR replay differs on the unchanged donor image")
            number = references[field]
            if not ocr.trusted(number, probes[REAL]) or ocr.exact(number, probes[SHAM]):
                raise ValueError("Joint case is missing genuine numeral readability or masked sham at either slot")
            audited.append({"parent": parent, "field": field, "registered_slot": slot, "printed": number,
                            "moved_energy_fraction": frozen["moved_energy_fraction"], "guard_xyxy": frozen["guard_xyxy"],
                            "original_closed_crop_ocr_replayed": True, "recognition": probes})
    return audited


def prepare(source):
    run_pin, _, old_items, old_proof, _ = original.panel(source)
    if run_pin != SOURCE_PIN or read(source / "status.json")["stage"] != "complete":
        raise ValueError("Expected the frozen 12-page original training-split confirmation study")
    parent_rows = read(source / "qualification.json")["parents"]
    qualifications = {row["parent"]: row for row in parent_rows if row["eligible"]}
    if len(qualifications) != 12 or set(qualifications) != {row["parent"] for row in old_items}:
        raise ValueError("The earlier outcome-free admissions roster changed")
    cpu = {row["id"]: row["arms"] for row in old_proof["rows"]}
    p, c, cls, torch, versions = worker.initialize(old_proof)
    torch.set_num_threads(4)
    cfg = p, c, cls, torch
    grouped = defaultdict(list)
    for row in old_items:
        grouped[row["parent"], row["original_id"], row["image_order"]].append(row)
    items, proofs = [], []
    views, peers = {}, {}
    for key, pair in grouped.items():
        item, proof = make_case(pair, cpu, cfg)
        parent, uid, order = key
        images = proof["local_and_context_bf16_sha256"]
        if peers.setdefault((parent, order), images) != images:
            raise ValueError("Both questions do not share the exact composed views")
        views[parent, uid, order] = images
        items.append(item)
        proofs.append(proof)
    for (parent, uid, order), images in views.items():
        if order == ORDERS[0]:
            inverse = views[parent, uid, ORDERS[1]]
            if any(inverse[arm] != [vals[0], vals[2], vals[1]] for arm, vals in images.items()):
                raise ValueError("Physical order reversal did more than swap the two original local tensors")
    model, dependencies = ocr.model_files()
    optical = verify_ocr(items, qualifications, ocr.recognizer(model))
    if len(items) != 48 or len(optical) != 24 or torch.cuda.is_initialized():
        raise ValueError("Original scope incomplete or CPU preflight unexpectedly initialized CUDA")
    return items, proofs, optical, versions, c.vision_config.deepstack_visual_indexes, dependencies


def gates(items):
    return [[items[0]["id"], LOW], [items[-1]["id"], REAL]]


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or manifest["source_freeze_sha256"] != SOURCE_PIN or manifest["outcomes_used_for_admission"]
            or set(Counter(item["parent"] for item in items).values()) != {4} or len(items) != 48
            or len({item["id"] for item in items}) != 48 or tuple(stage["arms"]) != ARMS
            or stage["expected_counts"] != COUNTS or stage["gate_fixtures"] != gates(items) or stage["image_slots"] != 3
            or stage["local_visual_k"] != [8, 8] or stage["max_new_tokens"] != worker.qwen3.CAP or stage["post_load_seconds"] != SECONDS
            or stage["manifest_sha256"] != sha(mp) or proof["manifest_sha256"] != sha(mp)
            or stage["processor_report_sha256"] != sha(pp) or stage["preparation_freeze_sha256"] != SOURCE_PIN
            or proof["cpu_packs"] != COUNTS["qa"] or proof["gpu_requests"] or proof["model_weights_loaded"]
            or [item["id"] for item in items] != [row["id"] for row in proof["rows"]]):
        raise ValueError("Joint digit restoration input census or stage changed")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, source):
    items, rows, optical, versions, indexes, ocr_dependencies = prepare(source)
    run.mkdir(exist_ok=False)
    mp, pp, sp, op = (run / name for name in ("manifest.json", "processor.json", "stage.json", "optical.json"))
    save(mp, {"study_kind": STUDY, "source": str(source), "source_freeze_sha256": SOURCE_PIN,
              "outcomes_used_for_admission": False, "scope": "All 12 prior outcome-free admissions, now exposed; both local digits restored",
              "items": items, "training": False})
    save(pp, {"rows": rows, "runtime": versions, "cpu_packs": 144, "gpu_requests": 0, "model_weights_loaded": False,
              "qwen3_deepstack_visual_indexes": indexes, "manifest_sha256": sha(mp)})
    save(op, {"registered_parent_count": 12, "restored_readable_digits": len(optical), "audits": optical,
              "annotation_input_to_vlm": False, "gpu_requests": 0})
    save(sp, {"study_kind": STUDY, "training": False, "arms": ARMS, "gate_fixtures": gates(items),
              "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp), "preparation_freeze_sha256": SOURCE_PIN,
              "image_slots": 3, "local_visual_k": [8, 8], "expected_counts": COUNTS, "max_new_tokens": worker.qwen3.CAP,
              "post_load_seconds": SECONDS})
    snap = run / "snapshot"
    copytree(source / "snapshot", snap)
    script = snap / "Qwen_vl/scripts/rres_roi_readout" / Path(__file__).name
    copy2(__file__, script)
    files = {mp, pp, sp, op, *ocr_dependencies, *(source / name for name in
              ("freeze.json", "status.json", "requests.jsonl", "processor.json", "qualification.json", "manifest.json")),
             *(file for file in snap.rglob("*") if file.is_file())}
    pins = {row["path"]: row for row in read(source / "freeze.json")["files"]}
    pins.update({str(file): pin(file) for file in files})
    save(run / "freeze.json", {"files": [pins[path] for path in sorted(pins)]})
    checksum, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snap / "Qwen_vl",
                   env=dict(environment(snap / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen 12-page Qwen3 joint digit assay {checksum}: 144 QA, four gates and 24 OCR checks", flush=True)


def evaluate_direction(rows):
    pairs = defaultdict(dict)
    responses = defaultdict(dict)
    for row in rows:
        pairs[row["parent"]].setdefault(row["image_order"], []).append(row)
        responses[row["parent"], row["original_id"]][row["image_order"]] = row
    result = []
    for parent, by_order in pairs.items():
        arms = {}
        for arm in ARMS:
            orders = {}
            for order, questions in by_order.items():
                classes = [q["classes"][arm] for q in questions]
                if len(classes) != 2:
                    raise ValueError("A page/order needs both original questions")
                common_field = None
                if sorted(classes) == ["correct", "other_field"]:
                    common_field = next(q["original_id"] for q in questions if q["classes"][arm] == "correct")
                common_slot = questions[0]["armed_field_order"].index(common_field) + 1 if common_field else None
                orders[order] = {"both_correct": classes == ["correct", "correct"],
                                 "both_exactly_swapped": classes == ["other_field", "other_field"],
                                 "both_follow_one_numeral": common_field is not None,
                                 "shared_answer_field": common_field, "shared_physical_crop_slot": common_slot,
                                 "complete_finals": "incomplete" not in classes}
            changes = []
            for (pid, uid), cross in responses.items():
                if pid == parent:
                    a, b = (cross[order]["classes"][arm] for order in ORDERS)
                    if a != b:
                        changes.append({"original_id": uid, ORDERS[0]: a, ORDERS[1]: b})
            same_slot = len({x["shared_physical_crop_slot"] for x in orders.values()}) == 1
            arms[arm] = {"orders": orders, "both_correct_in_both_orders": all(x["both_correct"] for x in orders.values()),
                         "swapped_both_orders": all(x["both_exactly_swapped"] for x in orders.values()),
                         "both_default_to_same_physical_slot_in_both_orders": same_slot and all(
                             x["both_follow_one_numeral"] for x in orders.values()), "order_sensitive_questions": changes}
        result.append({"parent": parent, "arms": arms})
    return result


def report(run):
    items, qa, _, _, audit = standard.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=LOW)
    source = Path(read(run / "manifest.json")["source"])
    old = load_rows(source / "requests.jsonl")
    peers, rows = {}, []
    for item in items:
        answers = qa[item["id"]]
        for uid in item["source_low_ids"]:
            if not all(worker.qwen3.equal_fields(answers[LOW], old["qa", uid, SOURCE_LOW, None], worker.REPLAY).values()):
                raise ValueError("The exact live no-op did not reproduce both original model outputs")
        identity = {arm: {name: answers[arm][name] for name in VISION} for arm in ARMS}
        if peers.setdefault((item["parent"], item["image_order"]), identity) != identity:
            raise ValueError("Two original questions did not consume the same four vision streams")
        raw = {arm: row["answer"] for arm, row in answers.items()}
        classes = {arm: "incomplete" if answers[arm]["truncated"] or not prediction.strip() else digit.classify(item, prediction)
                   for arm, prediction in raw.items()}
        fields = ("id", "parent", "original_id", "image_order", "question", "printed_number", "other_printed", "armed_field_order")
        rows.append({**{key: item[key] for key in fields}, "answers": raw, "classes": classes,
                     "truncated": {arm: row["truncated"] for arm, row in answers.items()}})
    parents = evaluate_direction(rows)
    score = {arm: {"class_counts": dict(Counter(row["classes"][arm] for row in rows)),
                   "both_questions_correct_in_both_orders": sum(p["arms"][arm]["both_correct_in_both_orders"] for p in parents),
                   "both_questions_swapped_in_both_orders": sum(p["arms"][arm]["swapped_both_orders"] for p in parents),
                   "both_default_to_same_physical_slot_in_both_orders": sum(
                       p["arms"][arm]["both_default_to_same_physical_slot_in_both_orders"] for p in parents),
                   "order_sensitive_questions": sum(len(p["arms"][arm]["order_sensitive_questions"]) for p in parents),
                   "both_questions_correct_by_order": {order: sum(p["arms"][arm]["orders"][order]["both_correct"] for p in parents)
                                                       for order in ORDERS},
                   "both_follow_one_numeral_by_order": {order: sum(p["arms"][arm]["orders"][order]["both_follow_one_numeral"] for p in parents)
                                                       for order in ORDERS}} for arm in ARMS}
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError("Preserving prior joint digit analysis")
    save(target, {"study_kind": STUDY, "audit": audit, "parents": parents, "rows": rows, "summary": score,
                  "no_op_requests_replayed": len(items), "prior_no_op_anchors_matched": 2 * len(items), "training": False})
    print("Qwen3 joint digit summary", score, flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    cli.add_argument("--source", type=Path, default=SOURCE)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.source.resolve(strict=True))
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "Qwen3 joint real-digit restoration", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
