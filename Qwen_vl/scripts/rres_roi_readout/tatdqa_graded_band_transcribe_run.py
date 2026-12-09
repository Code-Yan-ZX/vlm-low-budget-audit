"""Freeze a symmetric ordinal readout of two unequal source-numeral doses."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import tatdqa_native_cue_band_qwen3_run as native
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


root, worker = native.joint.ROOT, native.worker
OUT = root / "tatdqa_native_cue_grading_transcribe_qwen3_20261203"
BASE = native.TRANSCRIBE_RUN
OPTICS = root / "cpu_tatdqa_graded_digit_optics_20261203"
BASE_SHA = "ab149cc8222cad3f4b286ebe5b8bc55b32e1249a0285db48a831ec4add00cd5f"
OPTICS_SHA = "3fb7b48939cf09385b3d527bf0d56f08367ce869aa0a51f092a5194bcc4a889d"
ARMS, ORDERS = native.ARMS, native.joint.ORDERS
COUNTS = {"qa": 48, "gate": 4}
STUDY = "tatdqa_qwen3_fixed_98k_ordinal_transcription_100_vs_25_source_residual"


def check_fraction(field):
    refs = field["doses"]
    views = [refs[k]["view"] for k in ("0", "2", "8")]
    if len({tuple(view["grid"]) for view in views}) != 1 or any(not refs[k]["trusted"] for k in ("2", "8")):
        raise ValueError("Both pre-admitted independent OCR bands and the native physical grid must agree")
    low, quarter, full = [np.asarray(read_rgb(view), dtype=np.int16) for view in views]
    expected = low + np.rint((full - low) * .25).astype(np.int16)
    x0, y0, x1, y1 = field["numeric_guard"]
    delta = (full - low).copy()
    delta[y0:y1, x0:x1] = 0
    if (refs["2"]["source_residual_fraction"] != .25 or refs["8"]["source_residual_fraction"] != 1.
            or not np.array_equal(expected, quarter) or np.any(delta)
            or np.array_equal(full, quarter) or np.array_equal(low, quarter)):
        raise ValueError("The saved physical field did not replay its exact quarter-dose restoration")


def pack_item(item, field_map, favored, reference, cfg):
    order = item["armed_field_order"]
    selected = {field: field_map[field]["doses"]["8" if field == favored else "2"]["view"] for field in order}
    old_hashes, old_proofs = reference["four_bf16_view_hashes"], reference["arms"]
    arms, receipts, bf16 = {}, {}, {}
    for arm in ARMS:
        frozen = item["arms"][arm]
        base = frozen["views"]
        for idx, field in enumerate(order, 1):
            original = field_map[field]["doses"]["8"]["view"]
            if any(base[idx][key] != original[key] for key in ("sha256", "rgb_sha256", "grid", "wh")):
                raise ValueError("Registered screen and both-full baseline disagree on the physical field")
        # Use the destination slot label while retaining the field-bound dose bytes.
        new = [base[0], *({**selected[field], "role": base[idx]["role"]} for idx, field in enumerate(order, 1)), base[3]]
        proof, hashes = native.pack(new, native.TRANSCRIBE, cfg)
        flavor = order.index(favored) + 1
        less = 3 - flavor
        shared = (0, flavor, 3)
        if (proof["actual_visual_k"] != 98 or proof["image_slots"] != 4
                or proof["image_grid_thw"] != frozen["grid_thw"]
                or any(proof[key] != old_proofs[arm][key] for key in native.LAYOUT)
                or any(hashes[slot] != old_hashes[arm][slot] for slot in shared)
                or hashes[less] == old_hashes[arm][less]
                or proof["rgb_sha256"][less] != new[less]["rgb_sha256"]):
            raise ValueError("Only the designated physical quarter-dose field may differ from its original both-full array")
        arms[arm] = {"views": new, "grid_thw": proof["image_grid_thw"], "actual_visual_k": 98}
        receipts[arm], bf16[arm] = proof, hashes
    first = bf16[native.LOW][:3]
    if (any(hashes[:3] != first for hashes in bf16.values()) or len({hashes[3] for hashes in bf16.values()}) != 3
            or any(proof[key] != receipts[native.LOW][key] for proof in receipts.values() for key in native.LAYOUT)):
        raise ValueError("Label-band factor must alter just its own BF16 image chunk, not positions, context or either digit")
    return arms, receipts, bf16


def source_items(source, optics):
    digest, _, native_items, reference, _ = native.panel(source)
    if digest != BASE_SHA or verify_freeze(optics) != OPTICS_SHA:
        raise ValueError("Expected the exact result-independent four-image and independent OCR inputs")
    grading = read(optics / "report.json")
    if grading["joint_source_freeze_sha256"] != native.JOINT_SHA or grading["gpu_requests"] or grading["training"]:
        raise ValueError("The independently measured graded source does not match the earlier physical digits")
    parents = {row["parent"] for row in native_items}
    admitted = parents & set(grading["both_trusted_by_eighths"]["2"]) & set(grading["both_trusted_by_eighths"]["8"])
    if len(parents) != 5 or len(admitted) != 4:
        raise ValueError("Must retain every one of the four independently pre-admitted parents")
    proof_lookup = {row["id"]: row for row in reference["rows"]}
    processor, config, cls, torch, versions = worker.initialize(reference)
    torch.set_num_threads(4)
    cfg = (processor, config, cls, torch)
    groups = {}
    for parent in admitted:
        fields = grading["parents"][parent]
        groups[parent] = {field["original_id"]: field for field in fields}
        if len(groups[parent]) != 2:
            raise ValueError("Expected two distinct physical fields per parent")
        for field in fields:
            check_fraction(field)
    items, records, placements = [], [], {}
    for original in native_items:
        parent, order = original["parent"], original["image_order"]
        if parent not in admitted:
            continue
        field_map = groups[parent]
        if original["prompt"] != native.TRANSCRIBE or original["ordered_printed_values"] != [
                field_map[field]["printed_number"] for field in original["armed_field_order"]]:
            raise ValueError("Ordinal-only prompt or physical digit references changed")
        for favored in sorted(field_map):
            arms, cpu, hashes = pack_item(original, field_map, favored, proof_lookup[original["id"]], cfg)
            basis = {field: 1. if field == favored else .25 for field in field_map}
            uid = f"{original['id']}/favored/{favored.rsplit(':', 1)[-1]}"
            items.append({**original, "id": uid, "arms": arms, "favored_physical_field": favored,
                          "field_source_residual_fraction": basis, "both_full_ordinal_parent_id": original["id"]})
            records.append({"id": uid, "arms": cpu, "four_bf16_view_hashes": hashes,
                            "proof_scope": "Original first, favored and fourth image BF16 unchanged; the nonfavored slot alone has 25% dose."})
            placements[parent, order, favored] = hashes
    for parent, group in groups.items():
        for favored in group:
            a, b = (placements[parent, order, favored] for order in ORDERS)
            if any(b[arm] != [a[arm][0], a[arm][2], a[arm][1], a[arm][3]] for arm in ARMS):
                raise ValueError("Reversing native crop order must permute only the two physical digit image chunks")
    if torch.cuda.is_initialized() or len(items) * len(ARMS) != COUNTS["qa"]:
        raise ValueError("Unexpected roster or CUDA initialization on CPU input preparation")
    return items, records, versions, config.vision_config.deepstack_visual_indexes, sorted(admitted)


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or manifest["admission_reads_model_outcomes"] or manifest["both_full_input_freeze_sha256"] != BASE_SHA
            or manifest["graded_ocr_freeze_sha256"] != OPTICS_SHA or len(manifest["admitted_parents"]) != 4
            or set(Counter(row["parent"] for row in items).values()) != {4} or len({row["id"] for row in items}) != 16
            or set(manifest["admitted_parents"]) != {row["parent"] for row in items} or stage["expected_counts"] != COUNTS
            or stage["gate_fixtures"] != native.gates(items) or stage["local_visual_k"] != list(native.LOCAL_K)
            or stage["image_slots"] != 4 or tuple(stage["arms"]) != ARMS or stage["max_new_tokens"] != worker.qwen3.CAP
            or stage["manifest_sha256"] != sha(mp) or proof["manifest_sha256"] != sha(mp)
            or stage["processor_report_sha256"] != sha(pp) or proof["cpu_packs"] != 48 or proof["model_weights_loaded"]
            or proof["gpu_requests"] or [row["id"] for row in proof["rows"]] != [row["id"] for row in items]):
        raise ValueError("The fixed four-parent 98-token ordinal graded probe changed")
    return digest, stage, items, proof, ()


def freeze(run, source, optics):
    items, records, versions, indexes, parents = source_items(source, optics)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"study_kind": STUDY, "items": items, "training": False, "prompt": native.TRANSCRIBE,
              "admitted_parents": parents, "admission_reads_model_outcomes": False,
              "scope": "All four prior role-distinct source parents passing independent 25% and 100% OCR for both fields. "
                       "Ordinal-only diagnostic, with model readability pending and no new holdout claims.",
              "both_full_input_freeze_sha256": BASE_SHA, "graded_ocr_freeze_sha256": OPTICS_SHA})
    save(pp, {"rows": records, "runtime": versions, "cpu_packs": 48, "gpu_requests": 0,
              "model_weights_loaded": False, "manifest_sha256": sha(mp), "qwen3_deepstack_visual_indexes": indexes})
    save(sp, {"study_kind": STUDY, "training": False, "arms": ARMS, "gate_fixtures": native.gates(items),
              "image_slots": 4, "local_visual_k": native.LOCAL_K, "expected_counts": COUNTS,
              "preparation_freeze_sha256": OPTICS_SHA, "max_new_tokens": worker.qwen3.CAP,
              "post_load_seconds": native.SECONDS, "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp)})
    snap = run / "snapshot"
    copytree(source / "snapshot", snap)
    snapshot = Path(copy2(__file__, snap / "Qwen_vl/scripts/rres_roi_readout" / Path(__file__).name))
    added = {mp, pp, sp, snapshot, source / "freeze.json", optics / "freeze.json", *(p for p in snap.rglob("*") if p.is_file())}
    pins = {row["path"]: row for root in (source, optics) for row in read(root / "freeze.json")["files"]}
    pins.update({str(path): pin(path) for path in added})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    worker.cpu_entrance(run, panel_loader=panel)
    print("Frozen graded ordinal-only source-band probe", COUNTS, verify_freeze(run), flush=True)


def report(run):
    items, qa, _, _, evidence = audit.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=native.LOW)
    rows = []
    for item in items:
        replies = qa[item["id"]]
        classes = {arm: "incomplete" if row["truncated"] or not row["answer"].strip()
                   else native.transcription_class(item, row["answer"]) for arm, row in replies.items()}
        rows.append({"parent": item["parent"], "id": item["id"], "favored_physical_field": item["favored_physical_field"],
                     "image_order": item["image_order"], "classes": classes,
                     "both_readable_all_band_arms": all(value == "both_correct_in_order" for value in classes.values())})
    parents = sorted({row["parent"] for row in rows})
    by_parent = {parent: all(row["both_readable_all_band_arms"] for row in rows if row["parent"] == parent) for parent in parents}
    save(run / "analysis/report.json", {"scope": "Ordinal stock readout; no graded QA inferred", "input_checks": evidence,
                                        "both_readable_by_parent_all_doses_orders_arms": by_parent, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUT)
    parser.add_argument("--source", type=Path, default=BASE)
    parser.add_argument("--optics", type=Path, default=OPTICS)
    action = parser.add_mutually_exclusive_group(required=True)
    for option in ("freeze-only", "cpu-entrance", "worker", "report"):
        action.add_argument(f"--{option}", action="store_true")
    opts = parser.parse_args()
    run_dir = opts.run_dir.resolve()
    if opts.freeze_only:
        freeze(run_dir, opts.source.resolve(strict=True), opts.optics.resolve(strict=True))
    elif opts.cpu_entrance:
        worker.cpu_entrance(run_dir, panel_loader=panel)
    elif opts.worker:
        worker.execute(run_dir, panel_loader=panel)
    else:
        report(run_dir)
