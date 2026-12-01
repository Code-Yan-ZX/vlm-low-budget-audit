"""Single-image adapter for unchanged, fixed official Q-Zoom Qwen3 code.

This module never starts a run, downloads weights, or falls back to stock code.
The caller owns scheduling, synchronization before timing, durable results,
and validation against the official evaluator. Image opening and processing
are inside answer(). The official recipe's system-prompt asymmetry is explicit.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
UPSTREAM = REPO_ROOT / "Qwen_vl/outputs/research_reassessment/run_20261117/upstream/Q-Zoom"
UPSTREAM_COMMIT = "ff84b1188933a75b8b49b3dc4a7c8cffdf602329"
ANSWER_SUFFIX = "Answer the question using a single word or phrase."


def official_modules(upstream_dir: str | Path = UPSTREAM):
    """Import the author's exact implementation, without editable installation."""
    upstream = Path(upstream_dir).resolve()
    sys.dont_write_bytecode = True
    for path in (upstream, upstream / "qwen-vl-utils/src"):
        if not path.is_dir():
            raise FileNotFoundError(path)
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from qwen_src.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info
    import qwen_src.qwen3_vl.modeling_qwen3_vl as modeling
    import qwen_vl_utils

    if not Path(modeling.__file__).resolve().is_relative_to(upstream):
        raise RuntimeError(f"Unexpected Q-Zoom model source: {modeling.__file__}")
    if not Path(qwen_vl_utils.__file__).resolve().is_relative_to(upstream):
        raise RuntimeError(f"Unexpected vision utils source: {qwen_vl_utils.__file__}")
    return Qwen3VLForConditionalGeneration, process_vision_info


def build_messages(image: Any, question: str, two_stage_roi: bool,
                   system_prompt: str | None = None) -> list[dict[str, Any]]:
    """Mirror official chat/qwen3_vl.py after task doc_to_messages().

    A supplied system_prompt is a declared override applied to both ROI states;
    None preserves the author's ROI-on-only insertion. Pixel limits stay on
    the processor, exactly as the official chat path does for still images.
    """
    if ANSWER_SUFFIX not in question:
        question += "\n" + ANSWER_SUFFIX
    messages: list[dict[str, Any]] = [{
        "role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": question},
        ],
    }]
    if system_prompt is not None or two_stage_roi:
        messages.insert(0, {"role": "system", "content": system_prompt or "You are a helpful assistant."})
    return messages


def _json_value(value: Any):
    if value is None:
        return None
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return [_json_value(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class Engine:
    def __init__(self, model_path: str | Path, processor_path: str | Path, *,
                 upstream_dir: str | Path = UPSTREAM, device: str = "cuda:0",
                 min_pixels: int = 256 * 32 * 32, max_pixels: int = 576 * 32 * 32,
                 two_stage_roi: bool = True, roi_conf_thresh: float = 0.15,
                 high_res_thresh: float = 0.10, stock: bool = False,
                 attn_implementation: str = "flash_attention_2",
                 system_prompt: str | None = None, local_files_only: bool = True,
                 loading_info_path: str | Path | None = None):
        import torch
        from transformers import AutoProcessor, AutoTokenizer

        custom_class, self.process_vision_info = official_modules(upstream_dir)
        if stock:
            from transformers import Qwen3VLForConditionalGeneration as model_class
        else:
            model_class = custom_class
        if stock and two_stage_roi:
            raise ValueError("Stock model cannot enable the author's ROI branch")
        self.device = torch.device(device)
        self.model_path = str(Path(model_path).resolve())
        self.processor_path = str(Path(processor_path).resolve())
        self.upstream_dir = str(Path(upstream_dir).resolve())
        self.stock = stock
        self.two_stage_roi = two_stage_roi
        self.roi_conf_thresh = roi_conf_thresh
        self.high_res_thresh = high_res_thresh
        self.min_pixels, self.max_pixels = min_pixels, max_pixels
        self.system_prompt = system_prompt
        self.local_files_only = local_files_only
        self._AutoProcessor = AutoProcessor
        self._processors: dict[tuple[int, int], Any] = {}
        self.processor = self._processor_for(min_pixels, max_pixels)
        self.tokenizer = AutoTokenizer.from_pretrained(self.processor_path, local_files_only=local_files_only)
        # Author's class and loading flags, single explicit local device.
        self.model, self.loading_info = model_class.from_pretrained(
            self.model_path, torch_dtype=torch.bfloat16, device_map=str(self.device),
            attn_implementation=attn_implementation, local_files_only=local_files_only,
            output_loading_info=True,
        )
        self.model.eval()
        if loading_info_path is not None:
            import json
            loading_path = Path(loading_info_path)
            loading_path.parent.mkdir(parents=True, exist_ok=True)
            loading_path.write_text(json.dumps(_json_value(self.loading_info), indent=2) + "\n")
        critical_missing = [name for name in self.loading_info.get("missing_keys", [])
                            if any(tag in name.lower() for tag in ("twig", "high_res", "roi"))]
        if critical_missing:
            raise RuntimeError(f"Official checkpoint has uninitialized critical ROI weights: {critical_missing}; "
                               f"loading_info={self.loading_info}")
        self.language_model = self.model.model.language_model
        self._set_roi(two_stage_roi)

    def _processor_for(self, min_pixels: int, max_pixels: int):
        key = (int(min_pixels), int(max_pixels))
        if key[0] <= 0 or key[1] < key[0]:
            raise ValueError(f"Invalid pixel budget: {key}")
        if key not in self._processors:
            self._processors[key] = self._AutoProcessor.from_pretrained(
                self.processor_path, min_pixels=key[0], max_pixels=key[1],
                use_fast=True, local_files_only=self.local_files_only,
            )
        return self._processors[key]

    def _set_roi(self, enabled: bool):
        if self.stock:
            if enabled:
                raise ValueError("Stock model has no ROI branch")
            return
        self.language_model.enable_twig = bool(enabled)
        self.language_model.roi_enable2stage = bool(enabled)
        self.language_model.roi_conf_thresh = self.roi_conf_thresh
        self.language_model.high_res_threshold = self.high_res_thresh
        self.language_model.is_debug = False

    def answer(self, image_path: str | Path, question: str, max_new_tokens: int = 128,
               *, min_pixels: int | None = None, max_pixels: int | None = None,
               two_stage_roi: bool | None = None, force_length: bool = False,
               return_input_token_ids: bool = False, stopping_criteria=None) -> dict[str, Any]:
        import time
        import torch
        from PIL import Image

        started = time.perf_counter()
        enabled = self.two_stage_roi if two_stage_roi is None else bool(two_stage_roi)
        self._set_roi(enabled)
        processor = self._processor_for(min_pixels or self.min_pixels, max_pixels or self.max_pixels)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        messages = build_messages(image, question, enabled, self.system_prompt)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # Exact still-image chat recipe: utils first, processor second (no do_resize=False).
        image_inputs, video_inputs = self.process_vision_info([messages])
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt")
        input_token_ids = inputs.input_ids[0].tolist()
        initial_grid = inputs.image_grid_thw.tolist()
        initial_visual_tokens = int((inputs.image_grid_thw.prod(dim=1) // 4).sum())
        inputs = inputs.to(self.device)
        # Every request starts without prefix/KV or positional state from a prior QA.
        if hasattr(self.model.model, "rope_deltas"):
            self.model.model.rope_deltas = None
        if not self.stock:
            inputs.data["src_images"] = [image]
            inputs.data["processor"] = processor
            # Clear only observation fields; do not change the algorithm or prior KV.
            for name in ("high_res_pred", "bbox_image_grid_thw", "roi_surrounding_bbox",
                         "visual_token_num", "bbox_img", "generation_attention_mask",
                         "last_pos_id", "last_position_ids", "input_ids_updated", "roi_new_hs_mask"):
                setattr(self.language_model, name, None)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        preprocessed = time.perf_counter()
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                      top_p=None, top_k=None, num_beams=1, use_cache=True,
                      eos_token_id=self.tokenizer.eos_token_id,
                      pad_token_id=self.tokenizer.pad_token_id)
        if force_length:
            kwargs["min_new_tokens"] = max_new_tokens
        if stopping_criteria is not None:
            kwargs["stopping_criteria"] = stopping_criteria
        with torch.inference_mode():
            generated = self.model.generate(**inputs, **kwargs)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        generated_at = time.perf_counter()
        output_ids = generated[0, len(input_token_ids):].detach().cpu().tolist()
        eos = self.tokenizer.eos_token_id
        eos_ids = list(eos) if isinstance(eos, (list, tuple)) else ([] if eos is None else [int(eos)])
        stopped_on_eos = bool(output_ids and output_ids[-1] in eos_ids)
        if force_length and len(output_ids) != max_new_tokens:
            raise RuntimeError(f"Fixed-length generation returned {len(output_ids)} != {max_new_tokens}")
        result = {
            "text": processor.batch_decode([output_ids], skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0],
            "output_token_ids": output_ids, "generated_tokens": len(output_ids),
            "input_tokens": len(input_token_ids), "visual_tokens": initial_visual_tokens,
            "initial_visual_tokens": initial_visual_tokens, "image_grid_thw": initial_grid,
            "source_image_size": list(image.size), "prompt_text": text,
            "two_stage_roi": enabled, "stock": self.stock,
            "min_pixels": min_pixels or self.min_pixels,
            "max_pixels": max_pixels or self.max_pixels,
            "force_length": force_length,
            "eos_token_ids": eos_ids, "stopped_on_eos": stopped_on_eos,
            "truncated": bool(not force_length and len(output_ids) >= max_new_tokens and not stopped_on_eos),
            "preprocess_wall_seconds": preprocessed - started,
            "generate_wall_seconds": generated_at - preprocessed,
        }
        if not self.stock:
            for name in ("high_res_pred", "bbox_image_grid_thw", "roi_surrounding_bbox", "visual_token_num"):
                result[name] = _json_value(getattr(self.language_model, name, None))
            result["post_roi_visual_tokens"] = result["visual_token_num"]
            final_count = result["post_roi_visual_tokens"]
            result["roi_added_visual_tokens"] = (max(0, int(final_count) - initial_visual_tokens)
                                                   if final_count is not None else 0)
            result["roi_bbox_units"] = "source LLM feature-grid cells (not source RGB pixels)"
            result["roi_inserted"] = bool(result["roi_added_visual_tokens"] > 0)
        if return_input_token_ids:
            result["input_token_ids"] = input_token_ids
        return result

    def metadata(self):
        import torch
        import transformers
        source = Path(self.upstream_dir) / "qwen_src/qwen3_vl/modeling_qwen3_vl.py"
        return {"upstream_commit": UPSTREAM_COMMIT, "model_path": self.model_path,
                "processor_path": self.processor_path, "stock": self.stock,
                "modeling_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "torch": torch.__version__, "transformers": transformers.__version__,
                "loading_info": _json_value(self.loading_info),
                "system_prompt_override": self.system_prompt,
                "model_class": self.model.__class__.__module__ + "." + self.model.__class__.__name__}
