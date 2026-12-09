"""Prepare a fixed receiver and source-sampling dose series without model answers."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import isclose, prod
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from PIL import Image, ImageChops

from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze

ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
SOURCE = ROOT / "cpu_operational_confirm_20261202/manifest.json"
SOURCE_SHA = "224594c0dd6a6289786d635742b5d5d9d91f998270338f22cb76e74c18de7674"
SOURCE_FREEZE_SHA = "126743c4f98171aa4a36cca3aa004752e93ee48ca67f61fd9a99931ff1b205c9"
RUN = ROOT / "cpu_glyph_dose_20261202"
SALT = "rres-glyph-dose-20261202"
DOSES = {"glyph4": 4, "glyph8": 8, "glyph16": 16, "source_unchanged": None}
GRAY = (128, 128, 128)
CROP_WH = (112, 112)


def rgb_sha(image):
    return sha256(image.tobytes()).hexdigest()


def case_geometry(row):
    geometry = row["crop_status"]
    word_height = (row["bbox_normalized_xyxy"][3] - row["bbox_normalized_xyxy"][1]) * row["raw"]["wh"][1]
    if not isclose(word_height, row["ocr_bbox_xywh"][3], rel_tol=0, abs_tol=1e-7):
        raise ValueError(f"Official word and projected word heights differ: {row['id']}")
    left, top, right, bottom = geometry["source_box"]
    span_w, span_h = right - left, bottom - top
    samples = {}
    for name, dose in DOSES.items():
        if dose is None:
            size, actual = None, word_height
        else:
            factor = dose / word_height
            size = [max(1, round(side * factor)) for side in (span_w, span_h)]
            actual = size[1] * word_height / span_h
            if abs(actual - dose) > .5 + 1e-10:
                raise ValueError(f"Intermediate word dose falls outside raster rounding: {row['id']}/{name}")
        samples[name] = {"requested_vertical_word_samples": dose, "realized_vertical_word_samples": actual,
                         "intermediate_wh": size, "from_original_rgb": True,
                         "lowpass": "Pillow Lanczos" if dose is not None else None}
    return {"word_source_height_px": word_height, "word_receiver_height_px": geometry["crop_fit_wh"][1] * word_height / span_h,
            "sampling": samples}


def source_items():
    if sha(SOURCE) != SOURCE_SHA or sha(SOURCE.parent / "freeze.json") != SOURCE_FREEZE_SHA:
        raise ValueError("The frozen exposed operational panel changed")
    items = read(SOURCE)["items"]
    if len(items) != 160 or len({row["parent"] for row in items}) != 160:
        raise ValueError("Expected 160 already exposed original questions and parents")
    return items


def plan(out):
    items = source_items()
    eligible = []
    for row in items:
        if row["ocr_bbox_xywh"][3] < 16:
            continue
        eligible.append({"id": row["id"], "parent": row["parent"], "height_band": row["height_band"],
                         "rank": sha256(f"{SALT}/{row['parent']}".encode()).hexdigest(), **case_geometry(row)})
    eligible.sort(key=lambda row: (row["rank"], row["id"]))
    selected = eligible[:24]
    if len(selected) != 24:
        raise ValueError("Fewer than 24 source words meet the frozen 16-pixel threshold")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "roster.json", {"schema": 1, "source_manifest": str(SOURCE), "source_sha256": SOURCE_SHA,
                               "generator_sha256": sha(Path(__file__)), "eligible": len(eligible),
                               "selection": "first 24 fixed SHA-256 parent ranks with official raw word height at least 16 px",
                               "rank_salt": SALT, "model_outcomes_opened": False, "items": selected})
    save(out / "stage.json", {"stage": "metadata_roster_frozen", "parents": 24, "eligible": len(eligible),
                              "roster_sha256": sha(out / "roster.json"), "gpu_requests": 0})
    print(out / "roster.json", len(eligible), Counter(row["height_band"] for row in selected), flush=True)


def copy_checked(record, source_root, dest_root):
    old = (source_root / record["path"]).resolve(strict=True)
    if not old.is_relative_to(source_root) or sha(old) != record["sha256"]:
        raise ValueError(f"Frozen input bytes changed or escaped the panel: {old}")
    new = dest_root / record["path"]
    new.parent.mkdir(parents=True, exist_ok=True)
    copyfile(old, new)
    return new


def open_rgb(path, entry):
    with Image.open(path) as original:
        image = original.convert("RGB")
    if list(image.size) != entry["wh"] or rgb_sha(image) != entry["rgb_sha256"]:
        raise ValueError(f"Frozen RGB identity differs: {path}")
    return image


def crop_raster(raw, geometry, intermediate):
    box, fit, origin = (tuple(geometry[key]) for key in ("source_box", "crop_fit_wh", "crop_origin_xy"))
    if intermediate is None:
        content = raw.resize(fit, Image.Resampling.BICUBIC, box=box)
    else:
        low = raw.resize(tuple(intermediate), Image.Resampling.LANCZOS, box=box)
        content = low.resize(fit, Image.Resampling.BICUBIC)
    crop = Image.new("RGB", CROP_WH, GRAY)
    crop.paste(content, origin)
    diff = ImageChops.difference(crop, Image.new("RGB", CROP_WH, GRAY)).getbbox()
    if diff is None or not (origin[0] <= diff[0] < diff[2] <= origin[0] + fit[0]
                            and origin[1] <= diff[1] < diff[3] <= origin[1] + fit[1]):
        raise ValueError("An intervention changed the crop margins or produced uniform padding")
    return crop


def render_one(row, planned, tmp):
    old_spec = row["arms"]["context_sourcecrop"]
    context, unchanged = old_spec["views"]
    raw_path = copy_checked(row["raw"], SOURCE.parent, tmp)
    raw = open_rgb(raw_path, row["raw"])
    context_path = copy_checked(context, SOURCE.parent, tmp)
    context_rgb = open_rgb(context_path, context)
    original_crop = copy_checked(unchanged, SOURCE.parent, tmp)
    open_rgb(original_crop, unchanged)
    native_k = row["arms"]["native"]["actual_visual_k"]
    if unchanged["wh"] != list(CROP_WH) or unchanged["grid"] != [1, 8, 8] or not 0 <= native_k - old_spec["actual_visual_k"] <= 3:
        raise ValueError(f"Genuine native budget condition failed for {row['id']}")
    observed = set()
    arms = {}
    for arm, sampling in planned["sampling"].items():
        crop = crop_raster(raw, row["crop_status"], sampling["intermediate_wh"])
        crop_hash = rgb_sha(crop)
        observed.add(crop_hash)
        if arm == "source_unchanged":
            if crop_hash != unchanged["rgb_sha256"]:
                raise ValueError(f"Original-source control did not replay prior RGB: {row['id']}")
            view = unchanged
        else:
            path = Path(unchanged["path"]).with_name(f"roi_{arm}.png")
            crop.save(tmp / path)
            view = {**unchanged, "path": str(path), "role": "roi_from_resampled_original",
                    "sha256": sha(tmp / path), "rgb_sha256": crop_hash}
        arms[arm] = {**old_spec, "views": [context, view], "sampling": sampling}
    if len(observed) != len(DOSES):
        raise ValueError(f"Indistinguishable output RGB doses for {row['id']}")
    fields = ("id", "parent", "source_image_id", "question", "prompt", "answers", "gold", "ocr_annotation_id",
              "ocr_bbox_xywh", "bbox_normalized_xyxy", "glyph_height_native", "stratum", "height_band",
              "matched_votes", "raw", "crop_normalized_xyxy", "crop_status")
    item = {**{key: row[key] for key in fields}, "selection_rank_sha256": planned["rank"],
            "word_source_height_px": planned["word_source_height_px"],
            "word_receiver_height_px": planned["word_receiver_height_px"],
            "native_visual_k": native_k, "arms": arms}
    return item, context_rgb


def tensor_sha(tensor, torch):
    return sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def verify_processor(tmp, items, context_images):
    from scripts.rres_natural_boundary.worker import load_cpu_processor

    processor = load_cpu_processor(MODEL, UPSTREAM)
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel
    from qwen_vl_utils import process_vision_info

    config = AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
    torch.set_num_threads(2)
    reports = []
    for item, context in zip(items, context_images, strict=True):
        common_inputs = set()
        crop_hashes = set()
        arms = {}
        for name, arm in item["arms"].items():
            local = open_rgb(tmp / arm["views"][1]["path"], arm["views"][1])
            content = [{"type": "image", "image": image, "min_pixels": prod(image.size), "max_pixels": prod(image.size)}
                       for image in (context, local)]
            messages = [{"role": "user", "content": [*content, {"type": "text", "text": item["prompt"]}]}]
            rendered = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
            if item["prompt"] not in rendered[0]:
                raise ValueError(f"Original question or suffix changed: {item['id']}")
            images, videos = process_vision_info([messages])
            batch = processor(text=rendered, images=images, videos=videos, padding=True, return_tensors="pt")
            pos, delta = Qwen2_5_VLModel.get_rope_index(SimpleNamespace(config=config),
                input_ids=batch.input_ids, image_grid_thw=batch.image_grid_thw, attention_mask=batch.attention_mask)
            grid = batch.image_grid_thw.tolist()
            actual_k = int((batch.input_ids == config.image_token_id).sum())
            if grid != arm["grid_thw"] or actual_k != arm["actual_visual_k"] or len(batch.pixel_values) != arm["packed_vision_rows"]:
                raise ValueError(f"Stock Qwen pixel packing changed receiving geometry: {item['id']}/{name}")
            packed = batch.pixel_values.to(torch.bfloat16)
            context_count = prod(grid[0])
            core = (tensor_sha(batch.input_ids, torch), tensor_sha(batch.attention_mask, torch),
                    tensor_sha(pos, torch), tensor_sha(delta, torch), tensor_sha(packed[:context_count], torch))
            local_sha = tensor_sha(packed[context_count:], torch)
            common_inputs.add(core)
            crop_hashes.add(local_sha)
            arms[name] = {"grid_thw": grid, "actual_visual_k": actual_k, "roi_bf16_sha256": local_sha}
        if len(common_inputs) != 1 or len(crop_hashes) != len(DOSES):
            raise ValueError(f"Actual input confounds or indistinguishable dose pair: {item['id']}")
        fields = ("input_ids_sha256", "attention_mask_sha256", "mrope_sha256", "mrope_delta_sha256", "context_bf16_sha256")
        reports.append({"id": item["id"], **dict(zip(fields, next(iter(common_inputs)), strict=True)), "arms": arms})
    return reports


def materialize(out):
    if (out / "manifest.json").exists() or (out / "images").exists():
        raise FileExistsError(f"Preserving existing dose inputs: {out}")
    roster_path = out / "roster.json"
    roster = read(roster_path)
    if roster["source_sha256"] != SOURCE_SHA or roster["generator_sha256"] != sha(Path(__file__)):
        raise ValueError("Frozen roster no longer binds the source and renderer")
    source = {row["id"]: row for row in source_items()}
    with TemporaryDirectory(dir=out, prefix=".glyph-dose-") as scratch:
        tmp = Path(scratch)
        pairs = [render_one(source[row["id"]], row, tmp) for row in roster["items"]]
        items = [row for row, _ in pairs]
        processor = verify_processor(tmp, items, [image for _, image in pairs])
        counts = dict(Counter(row["height_band"] for row in items))
        dose_ranges = {name: [min(row["arms"][name]["sampling"]["realized_vertical_word_samples"] for row in items),
                             max(row["arms"][name]["sampling"]["realized_vertical_word_samples"] for row in items)]
                       for name in DOSES}
        save(tmp / "manifest.json", {"schema": 1, "study_kind": "operational_glyph_sampling_dose",
            "source_kind": "exposed_TextVQA_TRAIN-confirmation", "cohort": "exposed_within_item",
            "source_manifest_sha256": SOURCE_SHA, "source_freeze_sha256": SOURCE_FREEZE_SHA,
            "roster_sha256": sha(roster_path), "arm_names": list(DOSES),
            "intervention": "Same source ROI, integer aspect-matched intermediate sampling with Lanczos, resize with bicubic to fixed rendered content and margins. Source unchanged replays official operational-crop RGB.",
            "interpretation": "Within-parent sampling comparison. Final receiver may have fewer than 16 projected pixels even when the intermediate ROI has 16 source samples per word.",
            "items": items})
        save(tmp / "processor_audit.json", {"schema": 1, "manifest_sha256": sha(tmp / "manifest.json"),
            "checked_parents": len(items), "checked_requests": len(items) * len(DOSES), "image_model_weights_loaded": False,
            "dose_vertical_source_sample_ranges": dose_ranges, "receiver_height_under_16": [
                row["id"] for row in items if row["word_receiver_height_px"] < 16],
            "context_text_mrope_equal_per_parent": True, "roi_bf16_distinct_per_parent": True, "items": processor})
        files = [{"path": str(out / p.relative_to(tmp)), "sha256": sha(p), "size": p.stat().st_size}
                 for p in sorted(tmp.rglob("*")) if p.is_file()]
        files.extend({"path": str(p), "sha256": sha(p), "size": p.stat().st_size}
                     for p in (roster_path, SOURCE, SOURCE.parent / "freeze.json", Path(__file__).resolve()))
        save(tmp / "freeze.json", {"schema": 1, "files": files})
        for name in ("images", "manifest.json", "processor_audit.json", "freeze.json"):
            (tmp / name).rename(out / name)
    pin = verify_freeze(out)
    save(out / "stage.json", {"stage": "cpu_frozen", "gpu_requests": 0, "parents": len(items), "height_bands": counts,
                              "manifest_sha256": sha(out / "manifest.json"), "freeze_sha256": pin})
    print(out / "manifest.json", dose_ranges, counts, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "materialize"))
    parser.add_argument("--out-dir", type=Path, default=RUN)
    args = parser.parse_args()
    (plan if args.mode == "plan" else materialize)(args.out_dir.resolve())
