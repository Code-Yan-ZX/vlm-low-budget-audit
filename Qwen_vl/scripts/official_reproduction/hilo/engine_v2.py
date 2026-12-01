"""Single-request engine for the recorded minimal-causal Hi-Lo adaptation.

The parent worker owns GPU scheduling, durable output and request timing.
Importing this module never downloads weights or starts a model/run.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
from typing import Any

from . import adapter as original_fix
from . import adapter_v2 as fixed


class Engine:
    def __init__(self, model_path: str | Path, processor_path: str | Path, *,
                 upstream_dir: str | Path = fixed.DEFAULT_UPSTREAM,
                 stock: bool = False, device: str = "cuda:0",
                 attn_implementation: str = "eager",
                 min_pixels: int = 256 * 32 * 32,
                 max_pixels: int = 2304 * 32 * 32,
                 keep_ratio: float = 0.1, candidate_ratio: float = 0.3,
                 prune_layer: int = 2, fusion: bool = True,
                 local_files_only: bool = True,
                 loading_info_path: str | Path | None = None):
        import torch
        from transformers import AutoConfig, AutoProcessor, AutoTokenizer
        import qwen_vl_utils

        if attn_implementation != "eager":
            raise ValueError("Only explicit eager is qualified for the causal v2 reproduction")
        version = importlib.metadata.version("qwen-vl-utils")
        expected_utils = Path(importlib.metadata.distribution("qwen-vl-utils").locate_file("qwen_vl_utils/__init__.py")).resolve()
        if version != "0.0.14" or Path(qwen_vl_utils.__file__).resolve() != expected_utils:
            raise RuntimeError("Hi-Lo requires installed qwen-vl-utils0.0.14, not another repository's vendored module")
        self.device = torch.device(device)
        self.stock = bool(stock)
        self.model_path = str(Path(model_path).resolve())
        self.processor_path = str(Path(processor_path).resolve())
        self.upstream_dir = str(Path(upstream_dir).resolve())
        self.attn_implementation = attn_implementation
        self.min_pixels, self.max_pixels = int(min_pixels), int(max_pixels)
        self.keep_ratio = float(keep_ratio)
        self.candidate_ratio, self.prune_layer = float(candidate_ratio), int(prune_layer)
        self.fusion = bool(fusion)
        self.local_files_only = local_files_only
        self._AutoProcessor = AutoProcessor
        self._processors = {}
        self.process_vision_info = qwen_vl_utils.process_vision_info
        self.vision_utils_file = str(expected_utils)
        self.processor = self._processor_for(self.min_pixels, self.max_pixels)
        self.tokenizer = AutoTokenizer.from_pretrained(self.processor_path, local_files_only=local_files_only)
        # Import the frozen helpers for both branches; the stock branch does
        # not build a patch-selection tensor or invoke the custom model.
        module = fixed.model_module(self.upstream_dir)
        from hilo_prune.patches import image_to_merged_patch_features
        self.patch_features = image_to_merged_patch_features
        if stock:
            from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
            cls = Qwen3VLForConditionalGeneration
            config = AutoConfig.from_pretrained(self.model_path, local_files_only=local_files_only)
        else:
            cls = module.Qwen3VLForConditionalGeneration
            config = AutoConfig.from_pretrained(self.model_path, local_files_only=local_files_only)
            fixed.configure(config, keep_ratio=keep_ratio, candidate_ratio=candidate_ratio,
                            prune_layer=prune_layer, fusion=fusion)
        self.model, self.loading_info = cls.from_pretrained(
            self.model_path, config=config, dtype=torch.bfloat16,
            device_map=str(self.device), attn_implementation=attn_implementation,
            local_files_only=local_files_only, output_loading_info=True,
        )
        self.model.eval()
        if loading_info_path is not None:
            path = Path(loading_info_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.loading_info, indent=2) + "\n")
        if any(self.loading_info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Unqualified weight loading: {self.loading_info}")

    def _processor_for(self, min_pixels, max_pixels):
        key = int(min_pixels), int(max_pixels)
        if key[0] <= 0 or key[1] < key[0]:
            raise ValueError(f"Invalid pixel budget {key}")
        if key not in self._processors:
            self._processors[key] = self._AutoProcessor.from_pretrained(
                self.processor_path, local_files_only=self.local_files_only,
                min_pixels=key[0], max_pixels=key[1],
            )
        return self._processors[key]

    def _prepare(self, image_path, question, min_pixels, max_pixels):
        from PIL import Image

        processor = self._processor_for(min_pixels, max_pixels)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        # Exact single-image example's message structure and installed vision
        # utils defaults; the registered processor pixel cap is an adaptation.
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": question},
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = self.process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt")
        if not self.stock:
            inputs["image_tensor"] = self.patch_features(
                image, inputs["image_grid_thw"][0].cpu(),
                patch_size=processor.image_processor.patch_size,
                merge_size=processor.image_processor.merge_size,
            )
        return processor, inputs, text, image.size

    def answer(self, image_path: str | Path, question: str, max_new_tokens: int = 128,
               *, min_pixels: int | None = None, max_pixels: int | None = None,
               keep_ratio: float | None = None, fusion: bool | None = None,
               force_length: bool = False, return_input_token_ids: bool = False,
               stopping_criteria=None) -> dict[str, Any]:
        import torch

        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        ratio = self.keep_ratio if keep_ratio is None else float(keep_ratio)
        if not 0 < ratio <= 1:
            raise ValueError("keep_ratio must be in (0, 1]")
        enabled = self.fusion if fusion is None else bool(fusion)
        lo = self.min_pixels if min_pixels is None else int(min_pixels)
        hi = self.max_pixels if max_pixels is None else int(max_pixels)
        started = time.perf_counter()
        processor, inputs, prompt, source_size = self._prepare(image_path, question, lo, hi)
        input_ids = inputs["input_ids"][0].tolist()
        grid = inputs["image_grid_thw"].tolist()
        visual_tokens = int((inputs["image_grid_thw"].prod(dim=1) // 4).sum())
        if len(grid) != 1 or visual_tokens <= 0:
            raise ValueError("Hi-Lo panel requires exactly one nonempty image")
        if not self.stock and inputs["image_tensor"].shape[0] != visual_tokens:
            raise ValueError("Patch features do not align with native merged visual tokens")
        inputs = inputs.to(self.device)
        if hasattr(self.model.model, "rope_deltas"):
            self.model.model.rope_deltas = None
        language = self.model.model.language_model
        saved_ratio = getattr(language.config, "hilo_keep_ratio", None)
        saved_fusion = []
        if not self.stock:
            language.config.hilo_keep_ratio = ratio
            for layer in language.layers:
                attn = layer.self_attn
                saved_fusion.append((attn, attn.use_pre_prune_fusion))
                attn.use_pre_prune_fusion = enabled
        observed_lengths = []

        def observed_last_layer(module, args):
            if not observed_lengths and args and args[0].shape[1] > 1:
                observed_lengths.append(int(args[0].shape[1]))

        hook = language.layers[-1].register_forward_pre_hook(observed_last_layer)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        preprocessed = time.perf_counter()
        # Match the registered deterministic task recipe. This deliberately
        # overrides the base checkpoint's sampling defaults, and is recorded.
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False,
                      temperature=None, top_p=None, top_k=None, num_beams=1,
                      use_cache=True, eos_token_id=self.tokenizer.eos_token_id,
                      pad_token_id=self.tokenizer.pad_token_id)
        if force_length:
            kwargs["min_new_tokens"] = max_new_tokens
        if stopping_criteria is not None:
            kwargs["stopping_criteria"] = stopping_criteria
        try:
            with torch.inference_mode():
                generated = self.model.generate(**inputs, **kwargs)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            finished = time.perf_counter()
        finally:
            hook.remove()
            if not self.stock:
                language.config.hilo_keep_ratio = saved_ratio
                for attn, previous in saved_fusion:
                    attn.use_pre_prune_fusion = previous
        if not observed_lengths:
            raise RuntimeError("Could not observe the final layer's prefill length")
        actual_keep = observed_lengths[0] - (len(input_ids) - visual_tokens)
        expected = visual_tokens if self.stock else max(1, min(visual_tokens, round(visual_tokens * ratio)))
        if actual_keep != expected:
            raise RuntimeError(f"Observed visual keep count {actual_keep} != configured {expected}")
        output_ids = generated[0, len(input_ids):].detach().cpu().tolist()
        eos = self.tokenizer.eos_token_id
        eos_ids = list(eos) if isinstance(eos, (list, tuple)) else ([] if eos is None else [int(eos)])
        stopped_on_eos = bool(output_ids and output_ids[-1] in eos_ids)
        if force_length and len(output_ids) != max_new_tokens:
            raise RuntimeError(f"Fixed generation length {len(output_ids)} != {max_new_tokens}")
        result = {
            "text": processor.batch_decode([output_ids], skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)[0],
            "output_token_ids": output_ids, "generated_tokens": len(output_ids),
            "input_tokens": len(input_ids), "visual_tokens": visual_tokens,
            "initial_visual_tokens": visual_tokens, "keep_tokens": actual_keep,
            "actual_keep_tokens": actual_keep, "image_grid_thw": grid,
            "final_layer_prefill_tokens": observed_lengths[0],
            "source_image_size": list(source_size), "prompt_text": prompt,
            "stock": self.stock, "keep_ratio": 1.0 if self.stock else ratio,
            "candidate_ratio": None if self.stock else self.candidate_ratio,
            "fusion": False if self.stock else enabled,
            "min_pixels": lo, "max_pixels": hi, "force_length": force_length,
            "eos_token_ids": eos_ids, "stopped_on_eos": stopped_on_eos,
            "eos": stopped_on_eos,
            "truncated": bool(not force_length and len(output_ids) >= max_new_tokens and not stopped_on_eos),
            "preprocess_wall_seconds": preprocessed - started,
            "generate_wall_seconds": finished - preprocessed,
            "fresh_kv": True, "sampling_policy": "registered greedy task adaptation",
        }
        if return_input_token_ids:
            result["input_token_ids"] = input_ids
        return result

    def metadata(self):
        import torch
        import transformers

        source = Path(self.upstream_dir) / original_fix.MODEL_RELATIVE
        return {
            "upstream_commit": original_fix.UPSTREAM_COMMIT,
            "model_path": self.model_path, "processor_path": self.processor_path,
            "model_class": type(self.model).__module__ + "." + type(self.model).__name__,
            "stock": self.stock, "attn_implementation": self.attn_implementation,
            "upstream_model_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "patched_model_sha256": hashlib.sha256(fixed.patched_source(self.upstream_dir)[1].encode()).hexdigest(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "transformers_path": transformers.__file__,
            "qwen_vl_utils_version": importlib.metadata.version("qwen-vl-utils"),
            "qwen_vl_utils_path": self.vision_utils_file,
            "loading_info": self.loading_info,
            "variant": "stock eager" if self.stock else "author implementation with minimal causal repair v2",
            "torch_recipe_deviation": "host2.10 instead of author2.6",
            "evaluation_adaptation": "registered task prompts/caps, greedy and resource pixel cap; not exact paper tables",
            "fusion_boost": "Only strictly future contributions deleted; legal-key weights unchanged",
        }
