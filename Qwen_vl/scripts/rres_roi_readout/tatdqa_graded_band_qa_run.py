"""Freeze original questions on the identical graded four-view numeral readout arrays."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2, copytree
from statistics import mean

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_graded_band_transcribe_run as ordinal
from scripts.rres_roi_readout.stroke_filter_prepare import pin


native, worker, audit = ordinal.native, ordinal.worker, ordinal.audit
BASE = native.RUN
GRADED = ordinal.OUT
OUT = ordinal.root / "tatdqa_native_cue_grading_qa_qwen3_20261203"
BASE_SHA = "210a83e3ac4ab0d891f6346aa14e9fded9e699a438cb817fe85d5aace2ac9da7"
GRADED_SHA = "31b9d8ce8cf77cb58150084ea9439e11f2ab588ad8ec8d7abf19a28a9b1aea14"
ARMS = native.ARMS
STUDY = "tatdqa_qwen3_fixed_98k_graded_original_qa_exact_printed_competitor"
COUNTS = {"qa": 96, "gate": 4}
PROTOCOL = {
    "primary_quantity": "Exact printed rival hit rate under competitor-favored minus under target-favored dose, per label band.",
    "scoring": "The inherited original-question numeric exact normalization defines the two printed fields. "
               "Empty and truncated responses score non-hits and remain in the denominators.",
    "parent_weighting": "Use all four optically admitted parents. Within parent pool both original questions and both fixed image orders. "
                        "The denominator is four per dose role and band. Average the four paired parent differences equally.",
    "label_comparisons": "Subtract the low-band difference and the sham-band difference separately from the real-band difference. "
                         "These contrasts are descriptive. Retain all per-parent results and all raw row classifications.",
    "admission": "The frozen independent OCR input census only. Same-array ordinal readout is reported separately and never used to "
                 "omit any parent or scored condition from this panel.",
}


def prepare_items(base, graded):
    base_sha, _, full_items, full_proofs, _ = native.panel(base)
    grade_sha, _, graded_items, graded_proofs, _ = ordinal.panel(graded)
    if (base_sha, grade_sha) != (BASE_SHA, GRADED_SHA):
        raise ValueError("The original-question or same-array ordinal input freeze differs")
    questions = defaultdict(list)
    for item in full_items:
        questions[item["parent"], item["image_order"]].append(item)
    full_receipts = {row["id"]: row["arms"] for row in full_proofs["rows"]}
    graded_receipts = {row["id"]: row for row in graded_proofs["rows"]}
    p, c, cls, torch, versions = worker.initialize(graded_proofs)
    torch.set_num_threads(4)
    cfg = p, c, cls, torch
    items, records = [], []
    for array in graded_items:
        members = questions[array["parent"], array["image_order"]]
        order = array["armed_field_order"]
        favored = array["favored_physical_field"]
        expected = graded_receipts[array["id"]]
        if len(members) != 2 or {row["original_id"] for row in members} != set(order):
            raise ValueError("Same-array ordinal input no longer maps to its two original questions")
        for original in members:
            if (original["armed_field_order"] != order or original["prompt"] != f"{native.FIXTURE_PROMPT}\n{original['original_prompt']}"
                    or original["printed_number"] != array["ordered_printed_values"][order.index(original["original_id"])]
                    or original["other_printed"] != array["ordered_printed_values"][1 - order.index(original["original_id"])]):
                raise ValueError("Original question prefacing or physical field references differ")
            uid = f"{array['id']}/original/{original['original_id'].rsplit(':', 1)[-1]}"
            row = {**original, "id": uid, "arms": array["arms"], "same_array_ordinal_id": array["id"],
                   "field_source_residual_fraction": array["field_source_residual_fraction"], "favored_physical_field": favored,
                   "digit_favored_role": "target" if original["original_id"] == favored else "competitor"}
            native.qa_score.classify(row, "")  # Audit source references without consulting an outcome.
            receipts, hashes = {}, {}
            for arm in ARMS:
                proof, chunks = native.pack(row["arms"][arm]["views"], row["prompt"], cfg)
                ordinal_proof = expected["arms"][arm]
                if (chunks != expected["four_bf16_view_hashes"][arm] or proof["actual_visual_k"] != 98
                        or proof["packed_pixels_sha256"] != ordinal_proof["packed_pixels_sha256"]
                        or proof["image_grid_thw"] != ordinal_proof["image_grid_thw"]
                        or proof["rgb_sha256"] != ordinal_proof["rgb_sha256"]
                        or any(proof[key] != full_receipts[original["id"]][arm][key] for key in native.LAYOUT)):
                    raise ValueError("Original QA changed graded ordinal image rows or both-full QA position layout")
                receipts[arm], hashes[arm] = proof, chunks
            items.append(row)
            records.append({"id": uid, "arms": receipts, "four_bf16_view_hashes": hashes,
                            "ordinal_visual_arrays_verified": True, "original_qa_positions_verified": True})
    if len(items) * len(ARMS) != COUNTS["qa"] or torch.cuda.is_initialized():
        raise ValueError("Unexpected roster size or CUDA context during CPU preparation")
    return items, records, versions, c.vision_config.deepstack_visual_indexes


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    roster = Counter((row["parent"], row["image_order"], row["original_id"], row["digit_favored_role"]) for row in items)
    field_count = Counter((row["parent"], row["digit_favored_role"]) for row in items)
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or manifest["admission_reads_model_outcomes"] or manifest["ordinal_input_sha256"] != GRADED_SHA
            or manifest["full_qa_input_sha256"] != BASE_SHA or len(set(row["parent"] for row in items)) != 4
            or len(roster) != 32 or set(roster.values()) != {1} or set(field_count.values()) != {4}
            or len({row["id"] for row in items}) != 32 or stage["expected_counts"] != COUNTS
            or stage["gate_fixtures"] != native.gates(items) or stage["local_visual_k"] != list(native.LOCAL_K)
            or stage["image_slots"] != 4 or tuple(stage["arms"]) != ARMS or stage["max_new_tokens"] != worker.qwen3.CAP
            or stage["manifest_sha256"] != sha(mp) or proof["manifest_sha256"] != sha(mp)
            or stage["processor_report_sha256"] != sha(pp) or stage["score_protocol_sha256"] != sha(run / "score_protocol.json")
            or read(run / "score_protocol.json") != PROTOCOL or proof["cpu_packs"] != COUNTS["qa"]
            or proof["gpu_requests"] or proof["model_weights_loaded"]
            or [row["id"] for row in proof["rows"]] != [row["id"] for row in items]):
        raise ValueError("The registered graded original-QA roster, prompts, scored endpoint or CPU freeze changed")
    return digest, stage, items, proof, ()


def freeze(run, base, graded):
    items, records, versions, indexes = prepare_items(base, graded)
    run.mkdir(exist_ok=False)
    mp, pp, sp, scoring = (run / name for name in ("manifest.json", "processor.json", "stage.json", "score_protocol.json"))
    save(scoring, PROTOCOL)
    save(mp, {"study_kind": STUDY, "training": False, "items": items, "full_qa_input_sha256": BASE_SHA,
              "ordinal_input_sha256": GRADED_SHA, "admission_reads_model_outcomes": False,
              "scope": "Four prior optically qualified parents, 98 native visual tokens, all four source-parent outcomes retained."})
    save(pp, {"rows": records, "runtime": versions, "cpu_packs": COUNTS["qa"], "gpu_requests": 0,
              "model_weights_loaded": False, "manifest_sha256": sha(mp), "qwen3_deepstack_visual_indexes": indexes})
    save(sp, {"study_kind": STUDY, "training": False, "arms": ARMS, "gate_fixtures": native.gates(items),
              "image_slots": 4, "local_visual_k": native.LOCAL_K, "expected_counts": COUNTS,
              "preparation_freeze_sha256": GRADED_SHA, "max_new_tokens": worker.qwen3.CAP,
              "post_load_seconds": native.SECONDS, "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp),
              "score_protocol_sha256": sha(scoring)})
    snap = run / "snapshot"
    copytree(graded / "snapshot", snap)
    copy2(__file__, snap / "Qwen_vl/scripts/rres_roi_readout" / Path(__file__).name)
    added = {mp, pp, sp, scoring, base / "freeze.json", graded / "freeze.json", *(p for p in snap.rglob("*") if p.is_file())}
    pins = {row["path"]: row for root in (base, graded) for row in read(root / "freeze.json")["files"]}
    pins.update({str(path): pin(path) for path in added})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    worker.cpu_entrance(run, panel_loader=panel)
    print("Frozen 98K paired original questions on exact graded ordinal input arrays", COUNTS, verify_freeze(run), flush=True)


def endpoint(rows):
    parents = {}
    for parent in sorted({row["parent"] for row in rows}):
        conditions = {name: [row for row in rows if row["parent"] == parent and row["digit_favored_role"] == name]
                      for name in ("target", "competitor")}
        if {len(arm) for arm in conditions.values()} != {4}:
            raise ValueError("Every original parent must retain its four observations per dose role and arm")
        rates, contrast = {}, {}
        for arm in ARMS:
            rates[arm] = {role: sum(row["classes"][arm] == "other_field" for row in rows) / 4
                          for role, rows in conditions.items()}
            contrast[arm] = rates[arm]["competitor"] - rates[arm]["target"]
        parents[parent] = {"exact_rival_hit_rate": rates, "competitor_minus_target_favored": contrast,
                           "descriptive_real_minus_control": {arm: contrast[native.REAL] - contrast[arm] for arm in (native.LOW, native.SHAM)}}
    if len(parents) != 4:
        raise ValueError("The report must preserve every optically admitted parent")
    return parents, {arm: mean(row["competitor_minus_target_favored"][arm] for row in parents.values()) for arm in ARMS}


def report(run):
    items, scored, _, _, proof = audit.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=native.LOW)
    rows = []
    for item in items:
        current = scored[item["id"]]
        fields = ("id", "parent", "original_id", "image_order", "digit_favored_role", "favored_physical_field", "same_array_ordinal_id")
        rows.append({**{key: item[key] for key in fields}, "answers": {arm: row["answer"] for arm, row in current.items()},
                     "classes": {arm: "incomplete" if row["truncated"] or not row["answer"].strip()
                                 else native.qa_score.classify(item, row["answer"]) for arm, row in current.items()}})
    parents, difference = endpoint(rows)
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError("Preserving the registered scored endpoint")
    save(target, {"score_protocol": PROTOCOL, "audit": proof, "parents": parents, "parent_weighted_rival_difference": difference,
                  "descriptive_real_minus_control": {arm: difference[native.REAL] - difference[arm] for arm in (native.LOW, native.SHAM)},
                  "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUT)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--graded", type=Path, default=GRADED)
    action = parser.add_mutually_exclusive_group(required=True)
    for choice in ("freeze-only", "cpu-entrance", "worker", "report"):
        action.add_argument(f"--{choice}", action="store_true")
    opts = parser.parse_args()
    run = opts.run_dir.resolve()
    if opts.freeze_only:
        freeze(run, opts.base.resolve(strict=True), opts.graded.resolve(strict=True))
    elif opts.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif opts.worker:
        worker.execute(run, panel_loader=panel)
    else:
        report(run)
