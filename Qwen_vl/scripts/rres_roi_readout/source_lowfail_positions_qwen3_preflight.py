"""Verify a two-image, four-arm Qwen3 position panel at the same visual K."""

from argparse import ArgumentParser
from inspect import getfile
from math import prod
from pathlib import Path
from shutil import copy2
from types import SimpleNamespace

import numpy as np
from PIL import Image

from scripts.rres_budget_boundary import qwen3_collision as qwen3
from scripts.rres_budget_boundary.qwen3_launch import RUNTIME, SITE, WEIGHTS
from scripts.rres_patch_alignment.worker import tensor_sha
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb, rgb_sha
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure
from scripts.rres_roi_readout.stroke_ring_grid_support import block_rows, intersects
from scripts.rres_roi_readout.stroke_ring_prepare import input_dependencies, rect_mask, verify_partition


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
SOURCE = ROOT / "cpu_source_lowfail_positions_20261202/manifest.json"
WINDOW = ROOT / "cpu_source_lowfail_glm_window_20261202/window.json"
OUTPUT = ROOT / "cpu_source_lowfail_positions_qwen3_preflight_20261202"
ARMS = ("context_lowcrop", "context_sourcecrop", "source_inside_merge_closure", "source_outside_merge_closure")
LOW, HIGH, INSIDE, OUTSIDE = ARMS
PATCH_SIDE, MERGE_SIDE = 16, 32
BASE_WH, LOCAL_WH = (112, 112), (128, 128)
PACKED_FIELDS = (*qwen3.TEXT_LAYOUT, "image_wh", "pixel_values_shape", "context_bf16_sha256",
                 "cpu_mrope_position_ids_sha256", "cpu_mrope_deltas_sha256")


def scale_box(box):
    """Conservatively cover the same physical half-open rectangle."""
    return [int(box[0]) * 8 // 7, int(box[1]) * 8 // 7,
            (int(box[2]) * 8 + 6) // 7, (int(box[3]) * 8 + 6) // 7]


def resized(image, wh):
    return image.resize(wh, Image.Resampling.BICUBIC)


def stock_pack(context, local, text, processor, config, model_class, torch):
    """Use the native processor and mRoPE with two explicit physical images."""
    content = [{"type": "image", "image": image} for image in (context, local)]
    content.append({"type": "text", "text": text})
    rendered = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                              add_generation_prompt=True)
    batch = processor(text=[rendered], images=[context, local], images_kwargs={"do_resize": False}, return_tensors="pt")
    ids, mask = batch.input_ids, batch.attention_mask
    grids = [[1, image.height // PATCH_SIDE, image.width // PATCH_SIDE] for image in (context, local)]
    context_rows, local_rows = map(prod, grids)
    cells = (context_rows + local_rows) // 4
    slots = torch.nonzero(ids[0] == processor.image_token_id).flatten()
    if (batch.image_grid_thw.tolist() != grids or list(batch.pixel_values.shape) != [4 * cells, 1536]
            or grids[1] != [1, 8, 8] or ids.shape[0] != 1 or slots.numel() != cells
            or int((ids == config.vision_start_token_id).sum()) != 2 or not bool((mask == 1).all())
            or rendered.count(processor.image_token) != 2):
        raise ValueError("The two physical images did not produce the expected stock Qwen3 packet")
    mrope, delta = model_class.get_rope_index(SimpleNamespace(config=config), ids, batch.image_grid_thw,
                                              attention_mask=mask)
    bf16 = batch.pixel_values.bfloat16()
    receipt = {"image_grid_thw": grids, "actual_visual_k": cells, "image_slots": 2,
               "image_wh": [list(context.size), list(local.size)], "pixel_values_shape": list(bf16.shape),
               "packed_pixels_sha256": tensor_sha(bf16, torch), "roi_bf16_sha256": tensor_sha(bf16[context_rows:], torch),
               "context_bf16_sha256": tensor_sha(bf16[:context_rows], torch), "input_ids_sha256": tensor_sha(ids, torch),
               "attention_mask_sha256": tensor_sha(mask, torch), "prompt_sha256": qwen3.source.crossover.digest_text(text),
               "rendered_prompt_sha256": qwen3.source.crossover.digest_text(rendered), "same_prompt_tokens": int(ids.shape[1]),
               "text_prompt_tokens": int(ids.shape[1]) - cells, "visual_token_positions_sha256": tensor_sha(slots, torch),
               "cpu_mrope_position_ids_sha256": tensor_sha(mrope, torch), "cpu_mrope_deltas_sha256": tensor_sha(delta, torch),
               "rgb_sha256": [rgb_sha(context), rgb_sha(local)]}
    return batch, receipt


def differences(a, b):
    return np.any(a != b, axis=2)


def source_ancestry(low, source, box, closed):
    source_only = np.where(rect_mask(BASE_WH, box)[..., None], source, low)
    changed = differences(np.asarray(resized(Image.fromarray(source_only), LOCAL_WH)),
                          np.asarray(resized(Image.fromarray(low), LOCAL_WH)))
    return int(np.count_nonzero(changed & ~closed))


def verify_checkpoint():
    weights = read(WEIGHTS)
    index = qwen3.MODEL / "model.safetensors.index.json"
    files = {p for p in qwen3.MODEL.iterdir() if p.is_file() and p.suffix != ".safetensors"}
    shards = weights["weight_verification"]
    indexed_shards = set(read(index)["weight_map"].values())
    if (weights["model_snapshot"] != str(qwen3.MODEL) or weights["index_sha256"] != sha(index)
            or len(shards) != 4 or indexed_shards != {Path(row["path"]).name for row in shards}):
        raise ValueError("Qwen3 checkpoint differs from the archived four-shard identity")
    for row in shards:
        path = Path(row["path"])
        stat = path.stat()
        if (path.parent != qwen3.MODEL or path.resolve() != Path(row["resolved"])
                or (stat.st_size, stat.st_mtime_ns) != (row["size"], row["mtime_ns"]) or not row["verified_weight_stat"]):
            raise ValueError(f"Qwen3 weight stat differs from the verified shard at {path}")
    return files, shards


def write_view(image, destination, role):
    image.save(destination)
    return {**pin(destination), "wh": list(image.size), "rgb_sha256": rgb_sha(image), "role": role,
            "grid": [1, image.height // PATCH_SIDE, image.width // PATCH_SIDE]}


def check_parent(item, output, processor, config, model_class, torch):
    views = {key: [read_rgb(spec) for spec in item["arms"][key]["views"]] for key in ARMS}
    old_context, old_low = views[LOW]
    old_high = views[HIGH][1]
    if (any(image.size != BASE_WH for _, image in views.values())
            or any(item["arms"][key]["views"][0] != item["arms"][LOW]["views"][0] for key in ARMS)):
        raise ValueError(f"The position source does not have shared context and 112px anchor crops: {item['id']}")
    original_grids = item["arms"][LOW]["grid_thw"]
    context_wh = tuple(dimension * 8 // 7 for dimension in old_context.size)
    if any(dimension % MERGE_SIDE for dimension in context_wh):
        raise ValueError(f"The whole-context scaling changed the merger lattice at {item['id']}")
    context = resized(old_context, context_wh)
    low, high = (np.asarray(resized(image, LOCAL_WH)) for image in (old_low, old_high))
    layout = item["layout"]
    core, r4, content = (scale_box(layout[key]) for key in ("target_xyxy", "expanded_target_xyxy", "content_bounds_xyxy"))
    closure = lattice_closure(r4, MERGE_SIDE)
    closed = rect_mask(LOCAL_WH, closure)
    original_closure = item["stroke_ring_grid"]["closure_roi_xyxy"]["merge"]
    collision_ids = [row["id"] for row in layout["projected_neighbors"]
                     if intersection_area(closure, scale_box(row["protected_roi_xyxy"])) > 0]
    if closure != scale_box(original_closure) or collision_ids:
        raise ValueError(f"Normalized target cell cover or annotation isolation changed at {item['id']}")
    closed_rows = [index for index, (_, _, box) in enumerate(block_rows(8, 8, PATCH_SIDE, 2)) if intersects(closure, box)]
    if closed_rows != item["stroke_ring_grid"]["closure_audit"]["merge"]["closure_patch_rows_zero_based"]:
        raise ValueError(f"The exact physical Qwen3 closure map differs at {item['id']}")
    local = {LOW: low, HIGH: high, INSIDE: np.where(closed[..., None], high, low),
             OUTSIDE: np.where(closed[..., None], low, high)}
    if (not verify_partition(local[INSIDE], high, low, closed)
            or not verify_partition(local[OUTSIDE], high, low, ~closed)
            or not np.array_equal(local[INSIDE].astype(np.int16) + local[OUTSIDE], low.astype(np.int16) + high)):
        raise ValueError(f"Receiving-side complement changed at {item['id']}")

    directory = output / "images" / item["id"]
    directory.mkdir(parents=True)
    context_view = write_view(context, directory / "whole_context.png", "whole_context")
    receipts, packs, arms = {}, {}, {}
    for name, pixels in local.items():
        raster = Image.fromarray(pixels)
        local_view = write_view(raster, directory / f"{name}.png", name)
        batch, receipt = stock_pack(context, raster, item["prompt"], processor, config, model_class, torch)
        expected = item["arms"][LOW]["actual_visual_k"]
        if (receipt["image_grid_thw"] != original_grids or receipt["actual_visual_k"] != expected
                or receipt["rgb_sha256"] != [context_view["rgb_sha256"], local_view["rgb_sha256"]]):
            raise ValueError(f"The stock packet broke original visual K or view identity at {item['id']}/{name}")
        arms[name] = {"views": [context_view, local_view], "grid_thw": original_grids, "actual_visual_k": expected,
                      "packed_vision_rows": receipt["pixel_values_shape"][0], "image_slots": 2}
        packs[name] = batch.pixel_values[-64:].bfloat16()
        receipts[name] = receipt
    if any(any(receipts[LOW][key] != receipts[name][key] for key in PACKED_FIELDS) for name in ARMS[1:]):
        raise ValueError(f"Stock packed context or language geometry differed at {item['id']}")

    selector = torch.zeros(64, dtype=torch.bool)
    selector[closed_rows] = True
    if (not torch.equal(packs[INSIDE][selector], packs[HIGH][selector])
            or not torch.equal(packs[INSIDE][~selector], packs[LOW][~selector])
            or not torch.equal(packs[OUTSIDE][selector], packs[LOW][selector])
            or not torch.equal(packs[OUTSIDE][~selector], packs[HIGH][~selector])):
        raise ValueError(f"The native processor mixes target and exterior rows at {item['id']}")
    delta_rows = (packs[LOW] != packs[HIGH]).any(dim=1)
    changes = differences(low, high)
    naive_outside = np.asarray(resized(views[OUTSIDE][1], LOCAL_WH))
    naive_inside = np.asarray(resized(views[INSIDE][1], LOCAL_WH))
    squared = np.square(high.astype(np.int32) - low).sum(axis=2)
    attribution = {"naive_resized_exterior_pixels_changed_inside": int(np.count_nonzero(differences(naive_outside, low) & closed)),
                   "naive_resized_target_pixels_changed_outside": int(np.count_nonzero(differences(naive_inside, low) & ~closed)),
                   "direct_old_target_influence_pixels_outside": source_ancestry(np.asarray(old_low), np.asarray(old_high),
                                                                                 layout["target_xyxy"], closed),
                   "direct_old_r4_influence_pixels_outside": source_ancestry(np.asarray(old_low), np.asarray(old_high),
                                                                             layout["expanded_target_xyxy"], closed),
                   "anchor_differing_pixels_outside_scaled_content": int(np.count_nonzero(changes & ~rect_mask(LOCAL_WH, content))),
                   "source_low_squared_rgb_inside": int(squared[closed].sum()),
                   "source_low_squared_rgb_outside": int(squared[~closed].sum())}
    geometry = {"target_xyxy": core, "expanded_target_xyxy": r4, "scaled_content_xyxy": content,
                "closure_roi_xyxy": closure, "overlapping_protected_annotation_ids": collision_ids,
                "original_physical_merger_closure_xyxy": original_closure, "closed_roi_patch_rows_zero_based": closed_rows,
                "actual_bf16_delta_inside_rows": int(delta_rows[selector].sum()),
                "actual_bf16_delta_outside_rows": int(delta_rows[~selector].sum()),
                "complementary_roi_bf16_patch_rows_exact": True, "matching_context_language_layout": True, **attribution}
    roster = {key: item[key] for key in ("id", "parent", "prompt", "question", "answers", "gold", "height_band")}
    return {**roster, "layout": geometry, "arms": arms}, {"id": item["id"], **geometry, "arms": receipts}


def run(source, window, output):
    source_pin, dependencies = input_dependencies(source)
    window_pin, _ = input_dependencies(window)
    frozen_window = read(window)
    original = read(source)
    ids = [row["id"] for row in frozen_window["rows"]]
    lookup = {row["id"]: row for row in original["items"]}
    if (tuple(original["arms"]) != ARMS or original["training"] or original["vlm_requests"] or len(ids) != 10
            or len(set(ids)) != len(ids) or any(not lookup[key]["stroke_ring_grid"]["physics_qualified"] for key in ids)):
        raise ValueError("The frozen same-photo window and geometry-qualified four-arm source changed")
    base_paths = {Path(view["path"]): view["sha256"] for key in ids for arm in lookup[key]["arms"].values() for view in arm["views"]}
    if any(dependencies.get(path) != digest for path, digest in base_paths.items()):
        raise ValueError("Some parent rasters are absent from the source freeze")
    configurations, shards = verify_checkpoint()

    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    torch.set_num_threads(4)
    processor = qwen3.load_processor()
    config = AutoConfig.from_pretrained(qwen3.MODEL, local_files_only=True)
    output.mkdir(parents=True, exist_ok=False)
    prepared = [check_parent(lookup[key], output, processor, config, Qwen3VLModel, torch) for key in ids]
    roster, rows = map(list, zip(*prepared))
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preprocessing must not initialize CUDA")
    if any(row["direct_old_target_influence_pixels_outside"] or not row["actual_bf16_delta_inside_rows"]
           or not row["actual_bf16_delta_outside_rows"] for row in rows):
        raise ValueError("At least one parent loses the clean nonzero target/exterior contrast after the resize")

    manifest, report = output / "manifest.json", output / "report.json"
    lineage = {"study_kind": "stvqa_source_lowfail_qwen3_position_preflight_20261202", "source_manifest_sha256": sha(source),
               "source_freeze_sha256": source_pin, "window_sha256": sha(window), "window_freeze_sha256": window_pin,
               "outcome_exposure": "same Qwen2.5-exposed roster from the frozen GLM window, no Qwen3 generation",
               "training": False, "gpu_requests": 0, "weight_tensors_loaded": False, "arms": ARMS}
    save(manifest, {**lineage, "items": roster})
    processor_files = {Path(getfile(cls)).resolve() for cls in (type(processor), type(processor.image_processor), Qwen3VLModel)}
    save(report, {**lineage, "manifest_sha256": sha(manifest), "runtime": qwen3.versions(processor),
                  "processor_sha256": {str(path): sha(path) for path in sorted(processor_files)},
                  "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes,
                  "resize": "Bicubic 8/7 on whole context and L/S anchors separately. Recompose at the 32px target closure.",
                  "replay_exact_parent_visual_k": [item["arms"][LOW]["actual_visual_k"] for item in roster],
                  "roi_visual_k": 16, "cpu_packs": len(rows) * len(ARMS), "parents": len(rows),
                  "closed_and_complementary_roi_bf16_parents": len(rows), "rows": rows})
    script = Path(copy2(__file__, output / Path(__file__).name))
    files = {source, source.parent / "freeze.json", window, window.parent / "freeze.json", WEIGHTS,
             qwen3.PYTHON.resolve(), manifest, report, script, *configurations, *processor_files, *base_paths,
             *(SITE / name for name in RUNTIME),
             *(Path(view["path"]) for item in roster for arm in item["arms"].values() for view in arm["views"])}
    pins = {row["path"]: row for row in shards}
    pins.update({str(path): pin(path) for path in files})
    save(output / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    print(f"Qwen3 CPU freeze {verify_freeze(output)} for {len(rows) * len(ARMS)} exact two-image packets", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--window", type=Path, default=WINDOW)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    run(options.source.resolve(strict=True), options.window.resolve(strict=True), options.output.resolve())


if __name__ == "__main__":
    main()
