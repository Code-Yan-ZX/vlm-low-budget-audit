"""Verify the frozen four-arm ST-VQA position rasters with the local GLM processor."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from inspect import getfile
from math import prod
from pathlib import Path
from shutil import copy2
import sys
from types import SimpleNamespace

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import stvqa_receiver_glm_worker as glm
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb
from scripts.rres_roi_readout.stroke_ring_fresh_prepare import INSIDE_MERGE, OUTSIDE_MERGE
from scripts.rres_roi_readout.stroke_ring_prepare import LOW, SOURCE_ARM, input_dependencies


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
MANIFEST = ROOT / "cpu_source_lowfail_positions_20261202/manifest.json"
OUTPUT = ROOT / "cpu_source_lowfail_positions_glm_preflight_20261202"
ARCHIVE = ROOT / "cpu_stvqa_receiver_glm_feasibility_20261202/report_cu126_environment.json"
PYTHON = Path("/home/dell/miniconda3/envs/qwen3vl/bin/python")
ARMS = LOW, SOURCE_ARM, INSIDE_MERGE, OUTSIDE_MERGE


def verify_checkpoint_receipt(archive=ARCHIVE):
    if sha(archive) != glm.PROOF_SHA256 or Path(sys.executable).resolve() != PYTHON.resolve():
        raise ValueError("The archived GLM processor proof or exact runtime interpreter changed")
    document = read(archive)
    checkpoint = [entry for entry in document["inputs"] if Path(entry["path"]).is_relative_to(glm.MODEL)]
    expected = {"config.json", "preprocessor_config.json", "video_preprocessor_config.json",
                "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                "model.safetensors.index.json"}
    if {Path(entry["path"]).name for entry in checkpoint} != expected:
        raise ValueError("The old receipt does not bind all GLM configuration assets")
    for entry in checkpoint:
        path = Path(entry["path"])
        if sha(path) != entry["sha256"]:
            raise ValueError(f"An archived GLM configuration asset changed: {path}")
    shards = document["model_checkpoint_shard_stats"]
    referenced = set(read(glm.MODEL / "model.safetensors.index.json")["weight_map"].values())
    if len(shards) != 4 or {Path(entry["path"]).name for entry in shards} != referenced:
        raise ValueError("The manifest does not list the four expected weight shards")
    for entry in shards:
        path = Path(entry["path"])
        stats = path.stat()
        if path.parent != glm.MODEL or (stats.st_size, stats.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
            raise ValueError(f"The archived checkpoint stat changed: {path}")
    return checkpoint, [{**entry, "verified_weight_stat": True} for entry in shards]


def validate_parent(item, processor, config, torch, model_class):
    specs = item["arms"]
    first = specs[LOW]
    context = read_rgb(first["views"][0])
    grids = first["grid_thw"]
    context_rows = prod(grids[0])
    content = [{"type": "image"}, {"type": "image"}, {"type": "text", "text": item["prompt"]}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}],
                                           tokenize=False, add_generation_prompt=True)
    receipts, local_packs = {}, {}
    for name in ARMS:
        arm = specs[name]
        if arm["views"][0] != first["views"][0] or len(arm["views"]) != 2 or arm["grid_thw"] != grids:
            raise ValueError(f"Unexpected physical context or grid at {item['id']}/{name}")
        roi = read_rgb(arm["views"][1])
        batch = processor(images=[context, roi], text=prompt, return_tensors="pt")
        positions, delta = model_class.get_rope_index(SimpleNamespace(config=config), input_ids=batch.input_ids,
                                                       image_grid_thw=batch.image_grid_thw,
                                                       attention_mask=batch.attention_mask)
        packed = batch.pixel_values.bfloat16()
        visual_k = int((batch.input_ids == config.image_token_id).sum())
        if (batch.image_grid_thw.tolist() != grids or grids[1] != [1, 8, 8]
                or visual_k != arm["actual_visual_k"] or len(packed) != context_rows + 64
                or len(packed) != arm["packed_vision_rows"]):
            raise ValueError(f"GLM and frozen physical receiver differ on {item['id']}/{name}")
        local_packs[name] = packed[context_rows:]
        receipts[name] = {"grid_thw": grids, "visual_k": visual_k, "packed_vision_rows": len(packed),
                          "rgb_sha256": [view["rgb_sha256"] for view in arm["views"]],
                          "rendered_prompt_sha256": sha256(prompt.encode()).hexdigest(),
                          **glm.tensor_identities(batch, positions, delta, torch)}

    common = (*glm.LAYOUT_FIELDS, "rendered_prompt_sha256", "grid_thw", "visual_k", "packed_vision_rows")
    if any(any(receipts[name][key] != receipts[LOW][key] for key in common) for name in ARMS[1:]):
        raise ValueError(f"GLM context, prompt or mRoPE changed on the four-arm contrast at {item['id']}")
    positions = item["stroke_ring_grid"]["closure_audit"]["merge"]["closure_patch_rows_zero_based"]
    if positions != sorted(set(positions)) or not positions or any(not 0 <= index < 64 for index in positions):
        raise ValueError(f"Malformed target closure rows at {item['id']}")
    closed = torch.zeros(64, dtype=torch.bool)
    closed[positions] = True
    low, original, inside, outside = (local_packs[name] for name in ARMS)
    if (not torch.equal(inside[closed], original[closed]) or not torch.equal(inside[~closed], low[~closed])
            or not torch.equal(outside[closed], low[closed]) or not torch.equal(outside[~closed], original[~closed])):
        raise ValueError(f"GLM has a non-complementary merger row at {item['id']}")
    delta_inside = int((low[closed] != original[closed]).any(dim=1).sum())
    delta_outside = int((low[~closed] != original[~closed]).any(dim=1).sum())
    return {"id": item["id"], "parent": item["parent"], "height_band": item["height_band"],
            "physics_qualified": item["stroke_ring_grid"]["physics_qualified"],
            "closed_roi_patch_rows_zero_based": positions, "matching_context_language_layout": True,
            "complementary_roi_bf16_patch_rows_exact": True, "actual_bf16_delta_inside_rows": delta_inside,
            "actual_bf16_delta_outside_rows": delta_outside, "arms": receipts}


def preflight(source, out):
    checkpoint, shards = verify_checkpoint_receipt()
    source_freeze, dependencies = input_dependencies(source)
    manifest = read(source)
    if (manifest["study_kind"] != "stvqa_source_lowfail_positions_20261202" or manifest["vlm_requests"]
            or manifest["training"] or manifest["arms"] != list(ARMS)):
        raise ValueError("Expected the outcome-blind four-arm position-raster manifest")
    if out.exists():
        raise FileExistsError(f"Preserving the original GLM preflight at {out}")
    roster = manifest["items"]
    assets = {Path(view["path"]): view["sha256"] for item in roster for arm in item["arms"].values()
              for view in arm["views"]}
    if len(roster) != len({item["parent"] for item in roster}) or not roster or any(
            not path.is_absolute() or dependencies.get(path) != digest for path, digest in assets.items()):
        raise ValueError("The source contains duplicate parents or unbound image assets")

    processor, config, torch, model_class = glm.make_processor(glm.MODEL)
    torch.set_num_threads(4)
    image_processor = processor.image_processor
    lattice = (image_processor.patch_size, image_processor.merge_size, image_processor.temporal_patch_size)
    if lattice != (14, 2, 2):
        raise ValueError("Stock GLM processor uses a different receiving lattice")
    rows = [validate_parent(item, processor, config, torch, model_class) for item in roster]
    if torch.cuda.is_initialized():
        raise RuntimeError("The processor-only probe unexpectedly initialized CUDA")

    processor_files = {Path(getfile(class_)).resolve() for class_ in (type(processor), type(image_processor), model_class)}
    archived_files = {Path(entry["path"]): entry["sha256"] for entry in read(ARCHIVE)["inputs"]}
    if any(archived_files.get(path) != sha(path) for path in processor_files):
        raise ValueError("An installed GLM processor or architecture source file differs from the original receipt")
    runtime = {"python": sys.executable, "python_version": sys.version.split()[0], "torch": torch.__version__,
               "torch_cuda_build": torch.version.cuda, "transformers": version("transformers"),
               "pillow": version("Pillow"), "torchvision": version("torchvision"),
               "processor": type(processor).__name__, "image_processor": type(image_processor).__name__,
               "model_class": model_class.__name__, "source_sha256": {str(path): sha(path) for path in sorted(processor_files)},
               "stock_patch_merge_temporal": lattice}
    out.mkdir(parents=True, exist_ok=False)
    report = out / "report.json"
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    implementation = Path(copy2(getfile(glm), out / "stvqa_receiver_glm_worker.py"))
    by_height = Counter(row["height_band"] for row in rows)
    save(report, {"scope": "CPU processor transfer for all four matched ST-VQA input arms",
                  "source_manifest_path": str(source), "source_manifest_sha256": sha(source), "source_freeze_sha256": source_freeze,
                  "archive_identity_receipt_sha256": glm.PROOF_SHA256, "checkpoint": str(glm.MODEL),
                  "checkpoint_configuration_files": checkpoint, "checkpoint_shard_stat_pins": shards,
                  "runtime": runtime, "passed": True, "parents": len(rows), "parents_by_height_band": by_height,
                  "cpu_packs": len(rows) * len(ARMS), "closed_and_complementary_roi_bf16_parents": len(rows),
                  "parents_with_glm_bf16_delta_in_both_regions": sum(bool(row["actual_bf16_delta_inside_rows"]
                                                                       and row["actual_bf16_delta_outside_rows"]) for row in rows),
                  "qa_results_accessed": False, "gpu_requests": 0, "training": False, "weight_tensors_loaded": False,
                  "arms": ARMS, "rows": rows})
    files = {source, source.parent / "freeze.json", ARCHIVE, PYTHON.resolve(), report, snapshot, implementation,
             *processor_files, *assets}
    pins = {entry["path"]: entry for entry in (*checkpoint, *shards)}
    pins.update({str(path): pin(path) for path in files})
    save(out / "freeze.json", {"files": [pins[name] for name in sorted(pins)]})
    print("GLM CPU freeze", verify_freeze(out), len(rows) * len(ARMS), "verified packs", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    preflight(args.source.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
