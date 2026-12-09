"""Verify the original DUDE reserve on the native stock Qwen3 processor, without inference."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import dude_native_connected_fields as earlier
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import tatdqa_native_connected_field_preflight as stock
from scripts.rres_roi_readout import tatdqa_native_cue_band_qwen3_run as prompt_rules
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


SOURCE = earlier.ROOT / "cpu_dude_native_connected_reserve_20261203_v2"
SOURCE_SHA = "1b3f608229254b506087301f2c8824b8d6b1029b08a33fe2fdfcf4168e9e6b6f"
OUT = earlier.ROOT / "cpu_dude_native_connected_reserve_qwen3_preflight_20261203"
LOCAL_K = (14, 14)
ARMS = prompt_rules.ARMS
ORDERS = {"as_registered": (0, 1), "reversed": (1, 0)}
LAYOUT = (*prompt_rules.LAYOUT, "cpu_mrope_deltas_sha256")


def run(out):
    if (verify_freeze(SOURCE), verify_freeze(earlier.STOCK)) != (SOURCE_SHA, earlier.STOCK_SHA):
        raise ValueError("An outcome-blind connected optical or stock runtime snapshot changed")
    views, originals = (read(SOURCE / name) for name in ("views.json", "manifest.json"))
    by_id = {row["id"]: row for row in originals["items"]}
    if (views["strict_parents"] != 1 or len(views["items"]) != 1 or len(by_id) != 2
            or tuple(views["local_visual_k"]) != LOCAL_K or views["expected_total_visual_k"] != 98):
        raise ValueError("Expected the one prospectively screened strict connected page")
    (panel,) = views["items"]
    original = [by_id[field["original_id"]] for field in panel["fields"]]
    if not panel["no_extra_printed_numbers"] or len({row["parent"] for row in original}) != 1:
        raise ValueError("Two direct same-page source fields must be present")
    cpu = read(earlier.STOCK / "processor.json")
    processor, config, model_class, torch, runtime = worker.initialize(cpu)
    torch.set_num_threads(4)
    packed_cases, records, grouped = [], [], defaultdict(list)
    context_hashes = set()
    for order, slots in ORDERS.items():
        ordered = [panel["fields"][index] for index in slots]
        for i, (question, rival) in enumerate((original, original[::-1])):
            prompt = f"{prompt_rules.FIXTURE_PROMPT}\n{question['question']}{earlier.admission.stock.native.factorial.PROMPT_SUFFIX}"
            item = {"id": f"{question['id']}/connected/{order}", "original_id": question["id"], "parent": panel["parent"],
                    "image_order": order, "question": question["question"], "prompt": prompt, "answers": question["answers"],
                    "printed_number": question["value"]["text"], "other_printed": rival["value"]["text"],
                    "strict_two_numbers_only": True, "armed_field_order": [field["original_id"] for field in ordered]}
            classify = earlier.admission.stock.old.classify
            if classify(item, item["printed_number"]) != "correct" or classify(item, item["other_printed"]) != "other_field":
                raise ValueError("Official aliases do not distinguish the original two printed values")
            arrays, proofs, specs = {}, {}, {}
            for arm in ARMS:
                images = [panel["context"], *(field["arms"][arm] for field in ordered)]
                pixels = [read_rgb(view) for view in images]
                packet, proof = worker.stock_pack_images(pixels, prompt, processor, config, model_class, torch,
                                                         local_visual_k=LOCAL_K)
                arrays[arm], proofs[arm] = packet.pixel_values.bfloat16(), proof
                specs[arm] = {"views": images, "grid_thw": proof["image_grid_thw"], "actual_visual_k": proof["actual_visual_k"]}
                context_hashes.add(proof["context_bf16_sha256"])
            baseline = proofs["low"]
            if any(p["actual_visual_k"] != 98 or p["image_slots"] != 3 or any(p[k] != baseline[k] for k in LAYOUT)
                   for p in proofs.values()):
                raise ValueError("A matched connected arm changed its prompt, context or budget")
            labels, digits = stock.patch_rows(pixels[0], pixels[1:], ordered)
            unchanged = sorted(set(range(len(arrays["low"]))) - labels)
            for arm in ("real", "sham"):
                if (not torch.equal(arrays[arm][unchanged], arrays["low"][unchanged])
                        or torch.equal(arrays[arm][sorted(labels)], arrays["low"][sorted(labels)])):
                    raise ValueError("A label edit changed nonlabel BF16 or failed to act")
            packed_cases.append({**item, "arms": specs})
            records.append({"id": item["id"], "arms": proofs, "allowed_label_patch_rows": sorted(labels),
                            "protected_numeric_patch_rows": sorted(digits),
                            "numeric_patch_bf16_sha256": worker.tensor_sha(arrays["low"][sorted(digits)], torch)})
            grouped[order].append((specs, {arm: proof["packed_pixels_sha256"] for arm, proof in proofs.items()}))
    if (len(context_hashes) != 1 or len(packed_cases) != 4 or any(x != y for x, y in grouped.values())
            or torch.cuda.is_initialized()):
        raise ValueError("Both original questions must consume identical fixed images per order, with no CUDA")
    out.mkdir(exist_ok=False)
    manifest, proof = out / "manifest.json", out / "processor.json"
    save(manifest, {"items": packed_cases, "vlm_requests": 0, "actual_visual_k": 98, "parent_count": 1,
                    "strict_parent_count": 1, "connected_raster_freeze_sha256": SOURCE_SHA,
                    "native_source_dataset": "DUDE original TRAIN", "requires_independent_blind_receipt_before_gpu": True})
    save(proof, {"rows": records, "cpu_packs": 12, "runtime": runtime, "gpu_requests": 0, "model_weights_loaded": False,
                 "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes,
                 "visual_packets_identical_across_original_questions": True, "global_context_bf16_sha256": next(iter(context_hashes))})
    pinned = {row["path"]: row for src in (SOURCE, earlier.STOCK) for row in read(src / "freeze.json")["files"]}
    paths = {manifest, proof, SOURCE / "freeze.json", earlier.STOCK / "freeze.json",
             Path(copy2(__file__, out / Path(__file__).name)), Path(stock.__file__), Path(prompt_rules.__file__)}
    pinned.update({str(path): pin(path) for path in paths})
    save(out / "freeze.json", {"files": [pinned[key] for key in sorted(pinned)]})
    print("DUDE reserve 12 stock connected-field CPU packs", verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out.resolve())
