"""Independent seven-arm wrapper reusing the frozen author's HAWK runtime.

The original arms call the frozen author's ``hawk`` package exactly; explicitly
named experimental arms activate the local single-request hooks in variants.py.
All arms use the author's patched Transformers 4.52.0 runtime. The natural
generation recipe follows ``scripts/evaluate_vlmeval.sh`` and ms-vlmeval
0.0.18's Qwen2VLChat, rather than the author's separate demo script.

``deadline`` is an absolute ``time.perf_counter()`` deadline. A stopping
criterion can interrupt decoding only after a generated token; image processing
and a running prefill cannot be preempted. A budget stop is never normal EOS.
No model, CUDA context, or third-party package is loaded at module import.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

try:
    from .variants import (VARIANTS, Request, StageTimer, install_hooks,
                           load_eadp, request_context, ACTIVE)
except ImportError:
    from variants import (VARIANTS, Request, StageTimer, install_hooks,
                          load_eadp, request_context, ACTIVE)


UPSTREAM_COMMIT = "3af20714738cb339f687fd9d110a39b257418104"
DEFAULT_UPSTREAM = (
    Path(__file__).resolve().parents[2]
    / "outputs/cvpr2026_reproduction/run_20261118/upstream/HAWK"
)
AUTHOR_GENERATION_KWARGS = {
    "top_p": 0.001,
    "top_k": 1,
    "temperature": 0.01,
    "repetition_penalty": 1.0,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Engine:
    """Load one BF16/SDPA model; reuse its weights, never an image or KV cache."""

    def __init__(self, model_path: str | Path, device: str = "cuda:0",
                 upstream_path: str | Path | None = None) -> None:
        setup_started = time.perf_counter()
        self.upstream = Path(upstream_path or os.environ.get("HAWK_UPSTREAM_ROOT", DEFAULT_UPSTREAM)).resolve()
        self.model_path = Path(model_path).expanduser().resolve()
        self.device = str(device)
        if not self.device.startswith("cuda"):
            raise ValueError("This bounded inference engine requires a CUDA device")
        revision = subprocess.check_output(
            ["git", "-C", str(self.upstream), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != UPSTREAM_COMMIT:
            raise RuntimeError(f"Unexpected HAWK revision: {revision}")
        for directory in (self.upstream / ".runtime/python", self.upstream / "src"):
            if not directory.is_dir():
                raise FileNotFoundError(f"Official runtime has not been prepared: {directory}")
            sys.path.insert(0, str(directory))

        import torch
        import transformers
        from PIL import Image
        from qwen_vl_utils import process_vision_info, smart_resize
        from transformers import (
            AutoProcessor,
            Qwen2_5_VLForConditionalGeneration,
            StoppingCriteria,
            StoppingCriteriaList,
        )
        from transformers.generation import utils as generation_utils
        from hawk import HawkConfig, configure_model, get_last_pruning_stats
        import hawk.pruning

        if transformers.__version__ != "4.52.0":
            raise RuntimeError(f"Expected Transformers 4.52.0, got {transformers.__version__}")
        model_source = Path(inspect.getfile(Qwen2_5_VLForConditionalGeneration)).resolve()
        generation_source = Path(generation_utils.__file__).resolve()
        runtime_root = (self.upstream / ".runtime/python").resolve()
        for source, marker in (
            (model_source, "# HAWK_PATCH_MODEL_BEGIN"),
            (generation_source, "# HAWK_PATCH_GENERATION_V3_BEGIN"),
        ):
            if not source.is_relative_to(runtime_root) or marker not in source.read_text():
                raise RuntimeError(f"Expected author's local patched runtime: {source}")
        pruning_source = Path(inspect.getfile(hawk.pruning)).resolve()
        if not pruning_source.is_relative_to(self.upstream / "src"):
            raise RuntimeError(f"Unexpected HAWK import: {pruning_source}")
        self.torch = torch
        self.Image = Image
        self.process_vision_info = process_vision_info
        self.smart_resize = smart_resize
        self.HawkConfig = HawkConfig
        self.configure_model = configure_model
        self.get_last_pruning_stats = get_last_pruning_stats
        self.StoppingCriteria = StoppingCriteria
        self.StoppingCriteriaList = StoppingCriteriaList
        self.setup_seconds = time.perf_counter() - setup_started

        load_started = time.perf_counter()
        self.model, loading_info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(self.model_path), torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", low_cpu_mem_usage=True,
            local_files_only=True, output_loading_info=True,
        )
        bad_loading = {name: loading_info.get(name) for name in (
            "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs",
        ) if loading_info.get(name)}
        if bad_loading:
            raise RuntimeError(f"Checkpoint did not load exactly: {bad_loading}")
        self.model.to(self.device).eval().requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(str(self.model_path), local_files_only=True)
        self._sync()
        self.model_load_seconds = time.perf_counter() - load_started
        if self.model.generation_config.do_sample is not True:
            raise RuntimeError("Author evaluation inherits do_sample=True; check the frozen model revision")
        self.configure_model(self.model, self.HawkConfig(keep_ratio=1.0))
        self.eadp_source = Path(__file__).resolve().parents[2] / "model/pruner.py"
        self.eadp = load_eadp(self.eadp_source)
        self.hook_metadata = install_hooks(hawk.pruning, self.eadp)
        dependency_metadata = {}
        for distribution, module_name in (
            ("torchvision", "torchvision"), ("Pillow", "PIL"),
            ("numpy", "numpy"), ("qwen-vl-utils", "qwen_vl_utils"),
        ):
            module = importlib.import_module(module_name)
            dependency_metadata[distribution] = {
                "version": importlib.metadata.version(distribution),
                "module_path": str(Path(module.__file__).resolve()),
            }
        processor_config = {
            "processor_class": type(self.processor).__name__,
            "processor": self.processor.to_dict(),
            "image_processor": self.processor.image_processor.to_dict(),
            "tokenizer_class": type(self.processor.tokenizer).__name__,
            "tokenizer_init_kwargs": self.processor.tokenizer.init_kwargs,
            "tokenizer_special_tokens_map": self.processor.tokenizer.special_tokens_map,
            "processor_chat_template": getattr(self.processor, "chat_template", None),
            "tokenizer_chat_template": getattr(self.processor.tokenizer, "chat_template", None),
        }
        # Some tokenizer metadata contains AddedToken objects; preserve their
        # text representation so the metadata remains directly JSON writable.
        processor_config = json.loads(json.dumps(processor_config, default=str))
        self.metadata = {
            "method": "HAWK full benchmark: original release and explicitly defined local combinations",
            "upstream": str(self.upstream), "upstream_commit": revision,
            "model_path": str(self.model_path), "device": self.device,
            "torch_version": torch.__version__, "transformers_version": transformers.__version__,
            "qwen_vl_utils_version": importlib.metadata.version("qwen-vl-utils"),
            "dtype": "bfloat16", "attn_implementation": "sdpa",
            "setup_seconds": self.setup_seconds, "model_load_seconds": self.model_load_seconds,
            "base_generation_config": self.model.generation_config.to_dict(),
            "checkpoint_loading_info": loading_info,
            "local_files_only": True, "processor_config": processor_config,
            "dependency_metadata": dependency_metadata,
            "author_generation_kwargs": dict(AUTHOR_GENERATION_KWARGS),
            "source_sha256": {str(p): _sha256(p) for p in (
                model_source, generation_source, pruning_source,
                self.upstream / "src/hawk/config.py",
                self.upstream / "scripts/evaluate_vlmeval.sh",
            )},
            "timing_scope": (
                "source image open/geometry, author vision preparation, processor, host-to-device, "
                "HAWK scoring/selection, full vision encoder, prefill, decode and text decoding; "
                "post-generation tensor hashes/serialization excluded; model loading separate"
            ),
            "memory_scope": "peak CUDA allocated/reserved includes resident model; reserved depends on allocator history",
            "model_metadata_sha256": {str(self.model_path / name): _sha256(self.model_path / name)
                for name in ("config.json", "generation_config.json", "preprocessor_config.json",
                             "processor_config.json", "tokenizer_config.json", "chat_template.json",
                             "chat_template.jinja", "special_tokens_map.json")
                if (self.model_path / name).is_file()},
            "fixed_length_implementation": (
                "min_new_tokens=max_new_tokens plus eos_token_id=None; author's V3 max-length "
                "compaction fix unchanged; actual cap1/cap16 output length must pass a separate gate"
            ),
            "variants": {key: value for key, value in self.hook_metadata.items()
                         if key != "original_functions"},
            "eadp_source_sha256": _sha256(self.eadp_source),
            "eadp_reference_scope": (
                "same Qwen2.5 checkpoint/native image recipe; original helpers alpha=.5 beta=2; "
                "text-alone task prompt with add_special_tokens; K=ceil(.2N); not paper-number reproduction"
            ),
            "instrumentation": {
                "request_wall": "image open through synchronized generation and decoded text",
                "stage_costs": "CUDA events; scorer/entropy/kernel/facility and vision; overlapping stages must not be summed blindly",
                "first_logits": "wall to synchronized first lm_head output, before token sampling",
                "first_token": "wall to synchronized first stopping-criterion call, after token sampling/concatenation",
                "ordinary_runtime": "cache lengths/counters only; no per-token position tensor copies",
                "gate_runtime": "full source IDs, mRoPE, cache slots, selected prefix and optional first logits",
            },
        }

    def _sync(self) -> None:
        self.torch.cuda.synchronize(self.device)

    @staticmethod
    def _cpu(tensor: Any) -> Any:
        return tensor.detach().cpu().contiguous() if tensor is not None else None

    def _tensor_record(self, tensor: Any) -> dict[str, Any] | None:
        if tensor is None:
            return None
        value = self._cpu(tensor)
        return {"shape": list(value.shape), "dtype": str(value.dtype),
                "sha256": hashlib.sha256(value.numpy().tobytes()).hexdigest(),
                "values": value.tolist()}

    def answer(
        self, image_path: str | Path, prompt: str, keep_ratio: float = .2,
        min_pixels: int = 1280 * 784, max_pixels: int = 16384 * 784,
        max_new_tokens: int = 2048, force_length: bool = False,
        deadline: float | None = None, return_first_logits: bool = False,
        *, seed: int = 20261118, hawk_enabled: bool = True,
        downsample_ratio: float | None = None,
        variant: str = "hawk20", gate_mode: bool = False,
    ) -> dict[str, Any]:
        """Return raw IDs, native answer, geometry, runtime traces and full cost.

        ``hawk_enabled=False`` is for a separately labelled stock identity gate.
        Normal unpruned evaluation uses keep_ratio=1 with HAWK enabled, exactly
        as the author evaluator does. Configuration clears both runtime states
        before every call, preventing stale pruning stats from affecting slicing.
        ``first_logits_cpu`` is a CPU tensor present only when requested; remove
        it before JSON serialization. All other returned fields are JSON-safe.
        ``downsample_ratio`` adds a separately labelled resolution reference:
        native H/W are computed without encoding, k=ceil(ratio*native_N), then
        min=max=k*28**2. Native grid rounding can make actual N differ from k.
        """
        if variant not in VARIANTS:
            raise ValueError(f"Unknown registered variant: {variant}")
        if variant in {"full", "rres20"}:
            keep_ratio = 1.0
        elif keep_ratio not in (.2, 1.0):
            raise ValueError("Pruned arms are fixed at .2; keep1 is reserved for identity gates")
        if variant == "rres20":
            if downsample_ratio not in (None, .2):
                raise ValueError("rres20 is frozen at .2")
            downsample_ratio = .2
        elif downsample_ratio is not None:
            raise ValueError("Only rres20 may change resolution")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be nonempty, without answer access")
        if not 0 < float(keep_ratio) <= 1 or not 0 < min_pixels <= max_pixels:
            raise ValueError("Invalid native image/token budget")
        if max_new_tokens < 1 or (force_length and max_new_tokens not in (1, 16)):
            raise ValueError("Only the registered cap1/cap16 timing calls may force length")
        if downsample_ratio is not None and not 0 < downsample_ratio <= 1:
            raise ValueError("downsample_ratio must be in (0, 1]")
        if downsample_ratio is not None and (keep_ratio != 1.0 or not hawk_enabled):
            raise ValueError("Resolution reference uses the official keep-all path")
        torch = self.torch
        path = Path(image_path).expanduser().resolve()
        self.configure_model(self.model, self.HawkConfig(
            keep_ratio=float(keep_ratio), enabled=bool(hawk_enabled),
        ))
        # This resets the actual sampling path even though top_k=1 leaves one
        # candidate. The public release does not label this path greedy.
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        generation_kwargs = dict(AUTHOR_GENERATION_KWARGS, max_new_tokens=int(max_new_tokens))
        if force_length:
            generation_kwargs.update(min_new_tokens=int(max_new_tokens), eos_token_id=None)
        effective_config = copy.deepcopy(self.model.generation_config)
        unused = effective_config.update(**generation_kwargs)
        if unused:
            raise RuntimeError(f"Unknown generation configuration: {unused}")
        budget = {"interrupted": False, "stage": None}
        first_token = {"seconds": None}

        class BudgetCriteria(self.StoppingCriteria):
            def __call__(criterion_self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                del criterion_self, input_ids, scores, kwargs
                if first_token["seconds"] is None:
                    self._sync()
                    first_token["seconds"] = time.perf_counter() - started
                hit = deadline is not None and time.perf_counter() >= deadline
                if hit:
                    budget.update(interrupted=True, stage="decode_stopping_criterion")
                return hit

        def budget_check(stage: str) -> bool:
            if deadline is not None and time.perf_counter() >= deadline:
                budget.update(interrupted=True, stage=stage)
                return False
            return True

        trace: dict[str, Any] = {"decode": [], "decode_count": 0, "prefill": None,
                                "cache": None, "decode_cache_lengths_consecutive": True}
        first: dict[str, Any] = {"seconds": None, "logits": None}
        hooks = []
        started: float = 0.0

        def language_pre_hook(module: Any, args: Any, kwargs: Any) -> None:
            del module, args
            past = kwargs.get("past_key_values")
            cache_before = int(past.get_seq_length()) if past is not None else 0
            record = {
                "position_ids": kwargs.get("position_ids") if gate_mode else None,
                "cache_position": kwargs.get("cache_position") if gate_mode else None,
                "attention_mask_shape": list(kwargs["attention_mask"].shape)
                    if kwargs.get("attention_mask") is not None else None,
                "inputs_embeds_shape": list(kwargs["inputs_embeds"].shape)
                    if kwargs.get("inputs_embeds") is not None else None,
                "cache_length_before": cache_before,
            }
            if trace["prefill"] is None:
                trace["prefill"] = record
            else:
                expected = trace.get("prefill_cache_length", 0) + trace["decode_count"]
                trace["decode_cache_lengths_consecutive"] &= cache_before == expected
                trace["decode_count"] += 1
                if gate_mode:
                    trace["decode"].append(record)

        def language_post_hook(module: Any, args: Any, kwargs: Any, output: Any) -> None:
            del module, args, kwargs
            cache = getattr(output, "past_key_values", None)
            if cache is not None:
                trace["cache"] = cache
                if "prefill_cache_length" not in trace:
                    trace["prefill_cache_length"] = int(cache.get_seq_length())

        def first_logits_hook(module: Any, args: Any, output: Any) -> None:
            del module, args
            if first["seconds"] is None:
                if return_first_logits:
                    first["logits"] = output[0, -1].detach().clone()
                self._sync()
                first["seconds"] = time.perf_counter() - started

        self._sync()
        torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        inputs = None
        generated = None
        stats = None
        rendered = None
        source_size = None
        source_mode = None
        resolution_reference = None
        response = ""
        kept_total = None
        new_ids: list[int] = []
        timer = StageTimer(torch, self.device)
        request = Request(variant=variant, torch=torch, timer=timer, deadline=deadline)
        vision_clock = {"context": None}

        def vision_start(module, args):
            del module, args
            clock = timer.stage("vision_encoder")
            clock.__enter__()
            vision_clock["context"] = clock

        def vision_end(module, args, output):
            del module, args, output
            clock = vision_clock.pop("context", None)
            if clock is not None:
                clock.__exit__(None, None, None)
        if budget_check("before_image_open"):
            with self.Image.open(path) as source:
                source_size, source_mode = list(source.size), source.mode
            if downsample_ratio is not None:
                native_h, native_w = self.smart_resize(
                    source_size[1], source_size[0], factor=28,
                    min_pixels=int(min_pixels), max_pixels=int(max_pixels),
                )
                native_n = native_h * native_w // (28 * 28)
                requested_k = max(1, math.ceil(native_n * downsample_ratio))
                resolution_reference = {
                    "ratio": float(downsample_ratio),
                    "native_source_min_pixels": int(min_pixels),
                    "native_source_max_pixels": int(max_pixels),
                    "native_resized_height": native_h, "native_resized_width": native_w,
                    "native_visual_tokens_without_encoding": native_n,
                    "requested_k": requested_k,
                    "interpretation": "resolution reference; actual N subject to native grid rounding",
                }
                min_pixels = max_pixels = requested_k * 28 * 28
            # Match Qwen2VLChat._prepare_content and its nested batch template.
            messages = [{"role": "user", "content": [
                {"type": "image", "image": "file://" + str(path),
                 "min_pixels": int(min_pixels), "max_pixels": int(max_pixels)},
                {"type": "text", "text": prompt},
            ]}]
            rendered = self.processor.apply_chat_template(
                [messages], tokenize=False, add_generation_prompt=True,
            )
            image_inputs, video_inputs = self.process_vision_info([messages])
            inputs = self.processor(
                text=rendered, images=image_inputs, videos=video_inputs,
                padding=True, return_tensors="pt",
            ).to(self.device)
            request.image_grid_thw = inputs.image_grid_thw
            if variant == "eadp20" and keep_ratio < 1:
                with timer.stage("eadp_text_embeddings"):
                    text_ids = self.processor.tokenizer(
                        prompt, return_tensors="pt", add_special_tokens=True,
                        padding=True, truncation=True,
                        max_length=self.processor.tokenizer.model_max_length,
                    ).input_ids.to(self.device)
                    request.text_alone_embeddings = self.model.get_input_embeddings()(text_ids)
            if budget_check("after_processor_before_generation"):
                language_model = self.model.model.language_model
                hooks = [
                    language_model.register_forward_pre_hook(language_pre_hook, with_kwargs=True),
                    language_model.register_forward_hook(language_post_hook, with_kwargs=True),
                    self.model.lm_head.register_forward_hook(first_logits_hook),
                    self.model.model.visual.register_forward_pre_hook(vision_start),
                    self.model.model.visual.register_forward_hook(vision_end),
                ]
                try:
                    with torch.inference_mode(), request_context(request):
                        generated = self.model.generate(
                            **inputs, **generation_kwargs,
                            stopping_criteria=self.StoppingCriteriaList([BudgetCriteria()]),
                        )
                finally:
                    for hook in hooks:
                        hook.remove()
                    clock = vision_clock.pop("context", None)
                    if clock is not None:
                        clock.__exit__(None, None, None)
                self._sync()
                stats = self.get_last_pruning_stats(self.model)
                kept_total = int(stats["kept_total_tokens"]) if stats else int(inputs.input_ids.shape[1])
                new_tensor = generated[0, kept_total:]
                new_ids = new_tensor.detach().cpu().tolist()
                response = self.processor.tokenizer.batch_decode(
                    [new_ids], skip_special_tokens=True, clean_up_tokenization_spaces=False,
                )[0]
        self._sync()
        ready = time.perf_counter()
        allocated = int(torch.cuda.max_memory_allocated(self.device))
        reserved = int(torch.cuda.max_memory_reserved(self.device))
        elapsed = ready - started

        # Hashing and value serialization occur after the request clock. Tensor
        # references are captured by observation hooks without changing inputs.
        source_input_ids = self._cpu(inputs.input_ids) if inputs is not None else None
        eos = effective_config.eos_token_id
        eos_ids = ([int(eos)] if isinstance(eos, int) else list(eos or []))
        stopped_on_eos = bool(
            new_ids and new_ids[-1] in eos_ids and not force_length and not budget["interrupted"]
        )
        cap_reached = len(new_ids) >= max_new_tokens
        state = getattr(self.model.model, "_hawk_generation_state", None)
        cache = trace["cache"]
        initial_visual = (
            int((source_input_ids == int(self.model.config.image_token_id)).sum())
            if source_input_ids is not None else None
        )
        runtime = {
            "prefill": None,
            "prefill_cache_length": trace.get("prefill_cache_length"),
            "cache_sequence_length": int(cache.get_seq_length()) if cache is not None else None,
            "cache_layers": len(cache) if cache is not None else None,
            "decode_forward_count": trace["decode_count"],
            "decode_cache_lengths_consecutive": bool(trace["decode_cache_lengths_consecutive"]),
            "decode": [],
            "rope_deltas": self._tensor_record(getattr(self.model.model, "rope_deltas", None))
                if generated is not None else None,
        }
        for name, source_records in (("prefill", [trace["prefill"]] if trace["prefill"] else []),
                                     ("decode", trace["decode"])):
            records = []
            for record in source_records:
                records.append({**record,
                    "position_ids": self._tensor_record(record["position_ids"]),
                    "cache_position": self._tensor_record(record["cache_position"]),
                })
            runtime[name] = records[0] if name == "prefill" and records else (None if name == "prefill" else records)
        result = {
            "status": "budget_interrupted" if budget["interrupted"] else "complete",
            "text": response, "output_token_ids": new_ids, "generated_tokens": len(new_ids),
            "raw_generated_ids": self._cpu(generated).tolist()[0] if generated is not None and gate_mode else None,
            "original_prompt_tokens": int(source_input_ids.shape[1]) if source_input_ids is not None else None,
            "kept_prompt_tokens": kept_total,
            "input_ids_sha256": hashlib.sha256(source_input_ids.numpy().tobytes()).hexdigest()
                if source_input_ids is not None else None,
            "input_ids_shape": list(source_input_ids.shape) if source_input_ids is not None else None,
            "image_grid_thw": self._cpu(inputs.image_grid_thw).tolist()
                if inputs is not None and "image_grid_thw" in inputs else None,
            "pixel_values_shape": list(inputs.pixel_values.shape)
                if inputs is not None and "pixel_values" in inputs else None,
            "source_image_size": source_size, "source_image_mode": source_mode,
            "resolution_reference": resolution_reference,
            "image_path": str(path), "prompt": prompt, "rendered_prompt": rendered,
            "min_pixels": int(min_pixels), "max_pixels": int(max_pixels),
            "initial_visual_tokens": initial_visual,
            "actual_keep_tokens": int(stats["kept_visual_tokens"]) if stats else initial_visual,
            "keep_indices": self._cpu(state["keep_indices"]).tolist() if state and gate_mode else None,
            "keep_indices_sha256": hashlib.sha256(self._cpu(state["keep_indices"]).numpy().tobytes()).hexdigest() if state else None,
            "hawk_enabled": bool(hawk_enabled), "keep_ratio": float(keep_ratio), "pruning": stats,
            "seed": int(seed), "effective_generation_config": effective_config.to_dict(),
            "generation_kwargs": generation_kwargs,
            "force_length": bool(force_length), "eos_token_ids": eos_ids,
            "stopped_on_eos": stopped_on_eos, "cap_reached": cap_reached,
            "truncated": bool(cap_reached and not stopped_on_eos and not force_length),
            "budget_interrupted": budget["interrupted"], "budget_stop_stage": budget["stage"],
            "deadline_exceeded_on_return": deadline is not None and ready >= deadline,
            "elapsed_seconds": elapsed, "elapsed_ms": elapsed * 1000,
            "first_logits_seconds": first["seconds"],
            "first_token_seconds": first_token["seconds"],
            "variant": variant, "gate_mode": bool(gate_mode),
            "stage_milliseconds": timer.milliseconds(),
            "variant_diagnostics": request.diagnostics,
            "instrumentation": self.metadata["instrumentation"],
            "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved,
            "runtime": runtime,
        }
        if return_first_logits:
            result["first_logits_cpu"] = self._cpu(first["logits"])
        # Return checks rather than raising after a completed generation: the
        # owner must fsync the raw answer before rejecting a failed assertion.
        if generated is not None:
            grid_n = int(inputs.image_grid_thw.prod(-1).sum().item()) // int(self.model.config.vision_config.spatial_merge_size) ** 2
            expected_keep = (max(1, math.ceil(initial_visual * keep_ratio))
                             if hawk_enabled else initial_visual)
            result["runtime_integrity"] = {
                "input_grid_matches_visual_N": initial_visual == grid_n,
                "actual_K_matches_ceil": result["actual_keep_tokens"] == expected_keep,
                "kept_prompt_length_matches_N_K": kept_total == result["original_prompt_tokens"] - initial_visual + result["actual_keep_tokens"],
                "raw_output_length_matches_slice": generated.shape[1] == kept_total + len(new_ids),
                "prefill_cache_matches_prompt": runtime["prefill_cache_length"] == kept_total,
                "final_cache_matches_generation": runtime["cache_sequence_length"] == kept_total + len(new_ids) - 1,
                "decode_count_matches_generated": trace["decode_count"] == max(0, len(new_ids) - 1),
                "decode_cache_lengths_consecutive": runtime["decode_cache_lengths_consecutive"],
                "fixed_length_matches_cap": not force_length or len(new_ids) == max_new_tokens,
                "natural_cap_respected": len(new_ids) <= max_new_tokens,
                "first_token_observed": first_token["seconds"] is not None,
            }
        else:
            result["runtime_integrity"] = {"generation_present": False}
        result["post_generation_audit_seconds"] = time.perf_counter() - ready
        return result

    def answer_reference(self, image_path, prompt, **kwargs):
        """Old frozen wrapper, unbound on these same weights; no second load.

        With no active ContextVar, installed hooks delegate to untouched author
        functions. The old full gate trace/return format is intentionally kept.
        """
        if ACTIVE.get() is not None:
            raise RuntimeError("Reference may not run inside a variant context")
        path = Path(__file__).resolve().parents[1] / "cvpr2026_reproduction/hawk_engine.py"
        spec = importlib.util.spec_from_file_location("hawk_full_frozen_reference_engine", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Engine.answer(self, image_path, prompt, **kwargs)
