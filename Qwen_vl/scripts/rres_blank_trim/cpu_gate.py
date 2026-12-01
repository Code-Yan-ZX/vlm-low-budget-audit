"""Verify real CPU processor packets for in-memory crops and lossless PNGs."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.rres_repair.common import MODEL, UPSTREAM

from .geometry import plan_geometry


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _packet(processor, process_vision_info, image, prompt: str, pixels: int):
    message = [{"role": "user", "content": [
        {"type": "image", "image": image, "min_pixels": pixels, "max_pixels": pixels},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template([message], tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info([message])
    if len(images) != 1 or videos:
        raise ValueError("Blank trim requires one stock image and no video")
    packet = processor(text=text, images=images, videos=videos, padding=True, return_tensors="pt")
    return text, images[0], packet


def check(run, items, plans, gate_crops) -> dict:
    """Use the same frozen processor and native request format as the worker."""
    runtime = (UPSTREAM / ".runtime/python").resolve()
    sys.path.insert(0, str(runtime))
    import torch
    import transformers
    import qwen_vl_utils
    from transformers import AutoProcessor
    from qwen_vl_utils import process_vision_info, smart_resize
    from qwen_vl_utils.vision_process import to_rgb

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU crop gate must run before CUDA initialization")
    for library in (transformers, qwen_vl_utils):
        if not Path(library.__file__).resolve().is_relative_to(runtime):
            raise RuntimeError(f"CPU crop gate imported a non-frozen runtime: {library.__file__}")

    requests = [tuple(pair) for pair in gate_crops]
    if len(set(requests)) != len(requests):
        raise ValueError("Repeated item and action in CPU crop gate roster")
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    image_token_id = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    cases = []
    with TemporaryDirectory(prefix="cpu_crop_gate_", dir=run) as temp:
        for index, (identity, arm) in enumerate(requests):
            item, frozen = items[identity], plans[identity]
            action = frozen["actions"][arm]
            if arm not in ("trim106", "trim85") or not action["trim_applied"]:
                raise ValueError(f"CPU crop gate must use a real crop: {identity}/{arm}")
            with Image.open(item["image_path"]) as source:
                source_rgb = to_rgb(source)
            if list(source_rgb.size) != list(item["source_wh"]):
                raise ValueError(f"Frozen source geometry changed: {identity}")
            if plan_geometry(smart_resize, source_rgb) != frozen:
                raise ValueError(f"Recomputed blank trim plan differs: {identity}")

            crop = source_rgb.crop(action["bbox"])
            png = Path(temp) / f"crop_{index}.png"
            crop.save(png, format="PNG")
            crop_sha = _digest(crop.tobytes())
            with Image.open(png) as stored:
                if stored.format != "PNG" or stored.mode != crop.mode or stored.size != crop.size:
                    raise ValueError(f"Lossless crop format changed: {identity}/{arm}")
                if stored.tobytes() != crop.tobytes():
                    raise ValueError(f"Lossless crop altered source pixels: {identity}/{arm}")

            original = _packet(processor, process_vision_info, crop, item["prompt"], action["pixels"])
            saved = _packet(processor, process_vision_info, png.as_uri(), item["prompt"], action["pixels"])
            in_text, in_image, in_inputs = original
            disk_text, disk_image, disk_inputs = saved
            width, height = action["wh"]
            if in_text != disk_text or in_image.size != (width, height) or disk_image.size != in_image.size:
                raise ValueError(f"Crop routes produced different prompt or native dimensions: {identity}/{arm}")
            if in_image.tobytes() != disk_image.tobytes():
                raise ValueError(f"Crop routes produced different native RGB: {identity}/{arm}")
            grid = [1, height // 14, width // 14]
            if in_inputs.image_grid_thw.tolist() != [grid]:
                raise ValueError(f"Crop packet has incorrect frozen grid: {identity}/{arm}")
            visual_k = int((in_inputs.input_ids == image_token_id).sum())
            if visual_k != action["actual_k"] or in_inputs.pixel_values.shape[0] != visual_k * 4:
                raise ValueError(f"Crop packet has incorrect frozen visual token count: {identity}/{arm}")
            if set(in_inputs.keys()) != set(disk_inputs.keys()):
                raise ValueError(f"Crop routes returned different processor fields: {identity}/{arm}")
            packet_hashes = {}
            for key, tensor in in_inputs.items():
                other = disk_inputs[key]
                if tensor.device.type != "cpu" or other.device.type != "cpu":
                    raise RuntimeError("CPU gate unexpectedly moved a processor packet to an accelerator")
                if tensor.dtype != other.dtype or not torch.equal(tensor, other):
                    raise ValueError(f"Crop routes differ in {key}: {identity}/{arm}")
                packet_hashes[key] = _digest(tensor.contiguous().view(torch.uint8).numpy().tobytes())
            cases.append({
                "id": identity, "arm": arm, "bbox": action["bbox"], "source_wh": list(source_rgb.size),
                "crop_wh": list(crop.size), "native_wh": list(in_image.size), "image_grid_thw": grid,
                "actual_visual_tokens": visual_k, "cropped_source_rgb_sha256": crop_sha,
                "lossless_png_sha256": _digest(png.read_bytes()),
                "native_resized_rgb_sha256": _digest(in_image.tobytes()),
                "rendered_prompt_sha256": _digest(in_text[0].encode("utf-8")),
                "processor_packet_sha256": packet_hashes,
            })
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU crop gate unexpectedly initialized CUDA")
    return {"passed": True, "case_count": len(cases), "cases": cases, "cuda_initialized": False,
            "processor_class": type(processor).__name__, "model": str(MODEL),
            "transformers_origin": transformers.__file__, "vision_loader_origin": qwen_vl_utils.__file__}
