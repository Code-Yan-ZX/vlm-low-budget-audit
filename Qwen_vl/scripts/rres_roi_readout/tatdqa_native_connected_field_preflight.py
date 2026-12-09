"""Verify the connected native TAT-DQA fields through the stock CPU processor."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import tatdqa_joint_digit_qwen3_run as joint
from scripts.rres_roi_readout import tatdqa_native_cue_band_qwen3_run as prior
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb
from scripts.rres_roi_readout.stroke_ring_grid_support import block_rows, intersects


CONNECTED = joint.ROOT / "cpu_tatdqa_native_connected_fields_20261203_v2"
CONNECTED_SHA = "9d17ee2c1e1b0274f4575635843792df8ebd664989311257620be6e05443856f"
OUT = joint.ROOT / "cpu_tatdqa_native_connected_fields_qwen3_preflight_20261203"
LOCAL_K = (14, 14)


def patch_rows(context, views, slots):
    position = (context.height // 16) * (context.width // 16)
    labels, digits = set(), set()
    for image, field in zip(views, slots, strict=True):
        for idx, (_, _, bounds) in enumerate(block_rows(image.height // 16, image.width // 16, 16, 2)):
            if intersects(bounds, field["label_support_xyxy"]):
                labels.add(position + idx)
            if intersects(bounds, field["numeric_keep_xyxy"]):
                digits.add(position + idx)
        position += 4 * LOCAL_K[0]
    if not labels or not digits or labels & digits:
        raise ValueError("The numeric guard and permitted label patches are not separate")
    return labels, digits


def run(connected, source, out):
    if verify_freeze(connected) != CONNECTED_SHA or out.exists():
        raise ValueError("Expected the fixed connected-geometry roster and a new output path")
    source_hash, _, original, stock, _ = joint.panel(source)
    if source_hash != prior.JOINT_SHA:
        raise ValueError("Expected the previous frozen TAT-DQA original question panel")
    geometry = read(connected / "views.json")
    panels = {case["parent"]: case for case in geometry["items"]}
    if (len(panels) != 5 or geometry["strict_parents"] != 4 or geometry["expected_total_visual_k"] != 98
            or tuple(geometry["local_visual_k"]) != LOCAL_K):
        raise ValueError("Expected the physical five-page, two 14-token closeup panels")

    processor, config, cls, torch, versions = worker.initialize(stock)
    torch.set_num_threads(4)
    old_proofs = {row["id"]: row for row in stock["rows"]}
    receipts, items = [], []
    for item in original:
        if item["parent"] not in panels:
            continue
        case = panels[item["parent"]]
        lookup = {field["original_id"]: field for field in case["fields"]}
        fields = [lookup[uid] for uid in item["armed_field_order"]]
        prompt = f"{prior.FIXTURE_PROMPT}\n{item['prompt']}"
        specs, arrays, proof = {}, {}, {}
        for arm in prior.ARMS:
            images = [case["context"], *(field["arms"][arm] for field in fields)]
            loaded = [read_rgb(spec) for spec in images]
            packed, witness = worker.stock_pack_images(loaded, prompt, processor, config, cls, torch,
                                                       local_visual_k=LOCAL_K)
            specs[arm] = {"views": images, "grid_thw": witness["image_grid_thw"], "actual_visual_k": witness["actual_visual_k"]}
            arrays[arm] = packed.pixel_values.bfloat16()
            proof[arm] = witness
        baseline = proof[prior.LOW]
        original_proof = old_proofs[item["id"]]["arms"][joint.REAL]
        if (baseline["actual_visual_k"] != 98 or baseline["context_bf16_sha256"] != original_proof["context_bf16_sha256"]
                or baseline["image_grid_thw"][0] != original_proof["image_grid_thw"][0]
                or any(receipt[key] != baseline[key] for receipt in proof.values() for key in prior.LAYOUT)):
            raise ValueError("A context image, visual budget, or matched prompt position changed")
        allowed, numeric = patch_rows(loaded[0], loaded[1:], fields)
        unchanged = sorted(set(range(len(arrays[prior.LOW]))) - allowed)
        for arm in (prior.REAL, prior.SHAM):
            if (not torch.equal(arrays[arm][unchanged], arrays[prior.LOW][unchanged])
                    or torch.equal(arrays[arm][sorted(allowed)], arrays[prior.LOW][sorted(allowed)])):
                raise ValueError("An intervention altered a protected stock BF16 patch or was a no-op")
        items.append({**item, "prompt": prompt, "arms": specs, "strict_two_numbers_only": case["no_extra_printed_numbers"]})
        receipts.append({"id": item["id"], "arms": proof, "allowed_label_patch_rows": sorted(allowed),
                         "protected_numeric_patch_rows": sorted(numeric),
                         "numeric_patch_bf16_sha256": worker.tensor_sha(arrays[prior.LOW][sorted(numeric)], torch)})
    if len(items) != 20 or torch.cuda.is_initialized():
        raise ValueError("Unexpected CPU roster or CUDA initialization")
    out.mkdir(exist_ok=False)
    files = (out / "manifest.json", out / "processor.json")
    save(files[0], {"items": items, "vlm_requests": 0, "actual_visual_k": 98, "parent_count": 5,
                    "strict_parent_count": 4, "connected_raster_freeze_sha256": CONNECTED_SHA,
                    "source_joint_freeze_sha256": source_hash})
    save(files[1], {"rows": receipts, "cpu_packs": len(items) * len(prior.ARMS), "runtime": versions,
                    "gpu_requests": 0, "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes})
    added = (*files, Path(copy2(__file__, out / Path(__file__).name)), connected / "freeze.json", source / "freeze.json")
    hashes = {row["path"]: row for base in (source, connected) for row in read(base / "freeze.json")["files"]}
    hashes.update({str(path): pin(path) for path in added})
    save(out / "freeze.json", {"files": [hashes[key] for key in sorted(hashes)]})
    print("60 connected 98-token stock CPU packs", verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--connected", type=Path, default=CONNECTED)
    cli.add_argument("--source", type=Path, default=joint.RUN)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    run(args.connected.resolve(strict=True), args.source.resolve(strict=True), args.out.resolve())
