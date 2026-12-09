"""Audit stock CPU input consistency for the Cardinals descriptive 79-token page."""

from pathlib import Path
from shutil import copy2
from types import SimpleNamespace

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import dude_cardinals79_optics as source
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import tatdqa_selective_digit_single_slot_qwen3_run as single
from scripts.rres_roi_readout.stroke_filter_prepare import read_rgb


OUT = source.PROCESSOR.with_name("cpu_dude_cardinals79_sensitivity_stock_qwen3_reviewed_20261203")
BLIND = source.ROOT / "cpu_dude_cardinals79_sensitivity_blind_20261203"
BLIND_SHA = "c9dec7cd85da0e8a7e59b49cc31b734ee62eefdd2ff1bba5bbc2b43c127cbbe0"
INITIAL_CPU_SHA = "2ad640adc7a6cb0ae55522799dccdecf7515818eb1251983226179fe8d682bcc"
OPTICS_SHA = "923d954f10b1f5fb21042cfbe017e0b410a65a75399a81a14a13f37d196e6360"
FIXED = ("image_grid_thw", "actual_visual_k", "image_slots", "crop_visual_mrope_sha256", "visual_token_positions_sha256")
VISUAL = (*FIXED, "packed_pixels_sha256", "context_bf16_sha256", "roi_bf16_sha256", "rgb_sha256")


def visual_receipt(batch, processor, config, model_class, torch):
    ids = batch.input_ids
    coords, _ = model_class.get_rope_index(SimpleNamespace(config=config), ids, batch.image_grid_thw, attention_mask=batch.attention_mask)
    visual = ids[0] == processor.image_token_id
    return worker.tensor_sha(coords[:, 0, visual].contiguous(), torch)


def check():
    import torch
    import transformers

    optical_pin, blind_pin, initial_pin = (verify_freeze(path) for path in (source.OPTICS, BLIND, source.PROCESSOR))
    original = read(source.OPTICS / "manifest.json")
    if (optical_pin, blind_pin, initial_pin) != (OPTICS_SHA, BLIND_SHA, INITIAL_CPU_SHA) or not original["optically_eligible_cpu_packs"] or original["vlm_requests"]:
        raise ValueError("Expected the descriptive native source optics and independently bound source-review receipts")
    items = original["items"]
    reviewed = read(BLIND / "merged_review.json")
    public_batch = source.OPTICS / "review" / "batch_01"
    public = public_batch / "stimuli.json"
    verify_freeze(public_batch)
    pair, = read(source.OPTICS / "review/pair_index.json")["pairs"]
    if (reviewed["stimuli_sha256"] != sha(public) or reviewed["accepted_pairs"] != [pair["blind_parent_id"]]
            or reviewed["accepted_question_count"] != 2 or reviewed["vlm_requests"] != 0 or reviewed["model_outcomes_consulted"]
            or reviewed["private_answer_or_optical_arms_consulted"] or [row["blind_id"] for row in items] != pair["blind_ids"]):
        raise ValueError("The independent source blind review no longer refers to the exact original question pair")
    claims = {row["blind_id"]: row for row in reviewed["decisions"]}
    images_public = {row["blind_id"]: row for row in read(public)["items"]}
    parse = source.NUMERIC.DIGIT.old.factorial.numeric
    for i, field in enumerate(items):
        uid, question, printed = field["blind_id"], field["question"], field["value"]["text"]
        scorer = parse(printed, question)
        other = parse(items[1 - i]["value"]["text"], question)
        aliases = {parse(v, question) for v in field["answers"]}
        if (question != images_public[uid]["question"] or claims[uid]["status"] != "accept"
                or claims[uid]["observed_printed_number"] != printed or scorer is None or other is None or other in aliases or scorer not in aliases):
            raise ValueError("Independent printed-role approval or exact numeric alias scoring changed")
    native = source.NUMERIC.DIGIT.native
    processor, config, model_class = native.load_processor("qwen3")
    torch.set_num_threads(4)
    cfg = processor, config, model_class, torch
    prompts = [("original_question", i, field["question"] + native.factorial.PROMPT_SUFFIX) for i, field in enumerate(items)]
    prompts.extend(("single_position", i, single.PROMPTS[i + 2]) for i in range(2))
    manifest, rows = [], []
    for assigned in original["shared_exact_inputs"]:
        images = {arm: [read_rgb(view) for view in assigned["arms"][arm]] for arm in source.ARMS}
        selected, order = assigned["selected_index"], assigned["original_order"]
        changed_slot = 1 + order.index(selected)
        allowed = set(assigned["allowed_input_patch_rows"])
        if not allowed or not allowed.issubset(range((63 + 8 * (changed_slot - 1)) * 4, (63 + 8 * changed_slot) * 4)):
            raise ValueError("The preregistered numeric guard lies outside the selected local visual stream")
        outside = [i for i in range(4 * 79) if i not in allowed]
        reference = {}
        for mode, index, prompt in prompts:
            records, packets = {}, {}
            for arm in source.ARMS:
                batch, record = worker.stock_pack_images(images[arm], prompt, *cfg, local_visual_k=(8, 8))
                record["crop_visual_mrope_sha256"] = visual_receipt(batch, *cfg)
                if reference and any(record[key] != reference[arm][key] for key in VISUAL):
                    raise ValueError("Changing the original question or asked slot changed packed pixels or visual positions")
                records[arm] = record
                packets[arm] = batch.pixel_values.bfloat16()
            low = records[source.ARMS[0]]
            base = packets[source.ARMS[0]]
            if low["image_grid_thw"] != [[1, 18, 14], [1, 4, 8], [1, 4, 8]] or low["actual_visual_k"] != 79:
                raise ValueError("Stock processor did not reproduce the fixed 63+8+8 native grid")
            for arm in source.ARMS[1:]:
                record = records[arm]
                if (any(record[key] != low[key] for key in (*FIXED, "input_ids_sha256", "attention_mask_sha256", "context_bf16_sha256"))
                        or not torch.equal(packets[arm][outside], base[outside]) or torch.equal(packets[arm], base)):
                    raise ValueError("Semantic and matched-dose conditions changed unrelated BF16 rows or prompt positions")
            if not reference:
                reference = records
            asked_field = index if mode == "original_question" else order[index]
            uid = f"{original['parent']}/{selected}/{assigned['order']}/{mode}/{index}"
            manifest.append({"id": uid, "parent": original["parent"], "prompt_kind": mode, "prompt": prompt,
                             "asked_field_index": asked_field, "selected_field_index": selected, "order": assigned["order"],
                             "asked_crop_slot_if_single": index + 2 if mode == "single_position" else None,
                             "selected_crop_slot": changed_slot + 1, "original_question_id": items[asked_field]["id"],
                             "asked_printed": items[asked_field]["value"]["text"], "foil_printed": items[1 - asked_field]["value"]["text"],
                             "original_aliases": items[asked_field]["answers"],
                             "arms": {arm: {"views": assigned["arms"][arm], "grid_thw": records[arm]["image_grid_thw"],
                                           "actual_visual_k": 79} for arm in source.ARMS}})
            rows.append({"id": uid, "arms": records, "allowed_input_patch_rows": sorted(allowed)})
    if torch.cuda.is_initialized() or len(rows) != 16 or len({row["id"] for row in rows}) != 16:
        raise ValueError("Expected all 48 stock CPU inputs for the one descriptive page and no GPU initialization")
    if rows != read(source.PROCESSOR / "processor.json")["rows"] or manifest != read(source.PROCESSOR / "manifest.json")["items"]:
        raise ValueError("Stock CPU processor or exact shared rasters did not replay byte-for-byte after blind approval")
    OUT.mkdir(exist_ok=False)
    scripts = {Path(copy2(path, OUT / Path(path).name)) for path in (__file__, source.__file__)}
    save(OUT / "manifest.json", {"items": manifest, "scope": "Native 79K one-parent descriptive sensitivity, prior 86K exclusion retained",
              "optics_freeze_sha256": optical_pin, "blind_freeze_sha256": blind_pin, "independent_review_accepted_original_questions": 2,
              "generation_requests": 0})
    save(OUT / "processor.json", {"rows": rows, "cpu_packs": 48, "image_slots": 3, "fixed_visual_k": [63, 8, 8],
              "torch": torch.__version__, "transformers": transformers.__version__, "model_checkpoint_loaded": False,
              "pixel_guards_and_visual_mrope_exact": True, "gpu_initialized": torch.cuda.is_initialized(), "generation_requests": 0})
    model_path = Path(worker.qwen3.MODEL)
    metadata = {path for path in model_path.iterdir() if path.suffix in (".json", ".txt", ".jinja") and not path.name.endswith(".index.json")}
    result = OUT / "report.json"
    save(result, {"original_question_packs": 24, "single_position_packs": 24, "physical_inputs": 12, "generation_requests": 0,
                  "proof": "For each selected digit × crop order × three arms, stock CPU BF16 input, absolute visual token slots, "
                           "and visual mRoPE are identical across both original questions and both independent slot prompts. "
                           "Between arms only registered numeric input patch rows may change.",
                  "strict_prior_86k_still_ineligible": True, "optics_freeze_sha256": optical_pin,
                  "blind_freeze_sha256": blind_pin, "initial_cpu_preflight_replayed": initial_pin})
    deps = {source.OPTICS / "freeze.json", source.PREREG / "freeze.json", source.PROCESSOR / "freeze.json", BLIND / "freeze.json",
            BLIND / "merged_review.json", public, public_batch / "freeze.json", *scripts,
            Path(worker.__file__), Path(native.__file__), Path(single.__file__), *metadata}
    digest = source.source.freeze(OUT, result, deps)
    print("DUDE Cardinals native 79K stock CPU receipt", 48, digest, flush=True)


if __name__ == "__main__":
    check()
