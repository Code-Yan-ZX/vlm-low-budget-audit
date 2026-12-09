"""Verify the existing ST-VQA source crop and an exact centered half-size receiver."""

from argparse import ArgumentParser
from collections import Counter
from math import prod
from pathlib import Path
from shutil import copy2
from types import SimpleNamespace

from PIL import Image

from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout.operational_worker import GRAY, digest, inside, make_pair, tensor_digest


SALT = "rres-stvqa-receiver-size-20261202"
SOURCE_ARMS = {"low": "context_lowcrop", "source": "context_sourcecrop"}
BANDS = ("h00_06", "h06_09", "h09_12", "h12_24", "h24_64")
BOX = (28, 28, 84, 84)
ROI_WH = (112, 112)


def select(rows):
    return sorted(rows, key=lambda row: (digest(f"{SALT}/{row['parent']}".encode()), row["parent"]))


def geometry(original, n):
    if n == 112:
        return original, [0, 0, 112, 112]
    small = original.resize((n, n), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", ROI_WH, GRAY)
    canvas.paste(small, BOX[:2])
    if canvas.crop(BOX).tobytes() != small.tobytes():
        raise ValueError("Unexpected inset canvas geometry")
    return canvas, list(BOX)


def region_hashes(image):
    center = image.crop(BOX)
    borders = [image.crop(bounds).tobytes() for bounds in (
        (0, 0, 112, 28), (0, 84, 112, 112), (0, 28, 28, 84), (84, 28, 112, 84),
    )]
    outside = b"".join(borders)
    return {"center_rgb_sha256": digest(center.tobytes()), "border_rgb_sha256": digest(outside),
            "border_is_uniform_gray": outside == bytes(GRAY) * (112**2 - 56**2)}


def bind(path):
    return {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)}


def replay(manifest, out):
    prep = manifest.parent
    source_freeze = verify_freeze(prep)
    data = read(manifest)
    if (data["source_kind"] != "independent_STVQA_COCO_Text_TRAIN"
            or data["outcome_exposure"] != "previously_unanswered_in_project"
            or not len(data["items"]) == len({row["parent"] for row in data["items"]}) == 64):
        raise ValueError("Expected the frozen 64-parent ST-VQA preparation")
    items = [row for band in BANDS for row in select(
        [item for item in data["items"] if item["height_band"] == band])[:2]]
    if Counter(item["height_band"] for item in items) != dict.fromkeys(BANDS, 2):
        raise ValueError("Expected two metadata-selected parents per height band")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "selection.json", {"salt": SALT, "manifest_sha256": sha(manifest),
                                 "source_freeze_sha256": source_freeze, "model_outcomes_accessed": False,
                                 "items": [{key: item[key] for key in ("id", "parent", "height_band", "glyph_height_native")}
                                           for item in items]})

    processor = load_cpu_processor(MODEL, UPSTREAM)
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel
    from qwen_vl_utils import process_vision_info

    config = AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
    summaries = []
    for item in items:
        uid, prompt = item["id"], item["prompt"]
        item["raw_path"] = str(inside(prep, item["raw"]["path"]))
        if sha(item["raw_path"]) != item["raw"]["sha256"]:
            raise ValueError(f"Source bytes differ at {uid}")
        parts = {}
        for source, old_arm in SOURCE_ARMS.items():
            spec = item["arms"][old_arm]
            context, roi = make_pair(item, old_arm)
            if [digest(image.tobytes()) for image in (context, roi)] != [view["rgb_sha256"] for view in spec["views"]]:
                raise ValueError(f"Original matched image replay differs at {uid}/{old_arm}")
            parts[source] = (context, roi, spec)

        common = set()
        arms = {}
        native_k = item["arms"]["native"]["actual_visual_k"]
        for source, (context, roi, spec) in parts.items():
            for size in (112, 56):
                name = f"{source}_{size}"
                local, content_box = geometry(roi, size)
                messages = [{"role": "user", "content": [
                    {"type": "image", "image": image, "min_pixels": prod(image.size), "max_pixels": prod(image.size)}
                    for image in (context, local)
                ] + [{"type": "text", "text": prompt}]}]
                rendered = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
                images, videos = process_vision_info([messages])
                batch = processor(text=rendered, images=images, videos=videos, padding=True, return_tensors="pt")
                pos, delta = Qwen2_5_VLModel.get_rope_index(SimpleNamespace(config=config),
                    input_ids=batch.input_ids, image_grid_thw=batch.image_grid_thw, attention_mask=batch.attention_mask)
                packed, grids = batch.pixel_values.bfloat16(), batch.image_grid_thw.tolist()
                limit = prod(grids[0])
                slots = int((batch.input_ids == config.image_token_id).sum())
                if (len(grids) != 2 or grids != spec["grid_thw"] or grids[1] != [1, 8, 8]
                        or slots != spec["actual_visual_k"] or not 0 <= native_k - slots <= 3
                        or len(packed) != 4 * slots
                        or [digest(image.tobytes()) for image in images] != [digest(context.tobytes()), digest(local.tobytes())]
                        or prompt not in rendered[0]):
                    raise ValueError(f"Unexpected live CPU image or prompt intake at {uid}/{name}")
                common.add(tuple(tensor_digest(tensor, torch) for tensor in (
                    batch.input_ids, batch.attention_mask, pos, delta, packed[:limit])))
                regions = region_hashes(local)
                if size == 56 and not regions["border_is_uniform_gray"]:
                    raise ValueError(f"Undefined 56px border at {uid}/{name}")
                path = out / "images" / uid / f"{name}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                local.save(path)
                arms[name] = {"grid_thw": grids, "actual_total_visual_k": slots, "actual_roi_visual_k": prod(grids[1]) // 4,
                              "packed_vision_rows": len(packed), "content_canvas_xyxy": content_box,
                              "context_rgb_sha256": digest(context.tobytes()), "roi_rgb_sha256": digest(local.tobytes()),
                              "roi_bf16_sha256": tensor_digest(packed[limit:], torch), **regions,
                              "png": str(path.relative_to(out)), "png_sha256": sha(path)}
        if (len(common) != 1 or len({row["context_rgb_sha256"] for row in arms.values()}) != 1
                or len({row["roi_bf16_sha256"] for row in arms.values()}) != 4
                or len({row["roi_rgb_sha256"] for row in arms.values()}) != 4
                or arms["low_56"]["center_rgb_sha256"] == arms["source_56"]["center_rgb_sha256"]
                or arms["low_56"]["border_rgb_sha256"] != arms["source_56"]["border_rgb_sha256"]):
            raise ValueError(f"Confounded or duplicate intervention at {uid}")
        fields = ("input_ids_sha256", "attention_mask_sha256", "mrope_sha256", "rope_delta_sha256", "context_bf16_sha256")
        summaries.append({"id": uid, "height_band": item["height_band"], "native_visual_k": native_k,
                          "common": dict(zip(fields, next(iter(common)), strict=True)), "arms": arms})

    result = {"scope": "CPU physical and processor feasibility for source by receiving spatial support",
              "parents": len(items), "processor_requests": 4 * len(items), "gpu_requests": 0,
              "no_training": True, "model_outcomes_accessed": False,
              "receiving_layout": "112px square canvas, source crop unchanged or entire crop bicubic resized to 56px and centered on RGB128",
              "pixel_interpretation": "56px content aligns with the center 2x2 spatial cells of the unchanged 4x4 decoder-facing ROI. Border still consumes the remaining cells.",
              "scope_limits": "The size intervention jointly changes resampling and spatial support at fixed tokens. No model accuracy or latency was measured.",
              "all_checks_passed": True, "input_manifest_sha256": sha(manifest), "source_freeze_sha256": source_freeze,
              "items": summaries}
    save(out / "report.json", result)
    snapshot = out / "snapshot" / Path(__file__).name
    snapshot.parent.mkdir()
    copy2(Path(__file__), snapshot)
    files = [manifest, prep / "freeze.json", *[path for path in sorted(out.rglob("*")) if path.is_file()]]
    save(out / "freeze.json", {"files": [bind(path) for path in files]})
    print(out / "report.json", verify_freeze(out), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay(args.manifest.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
