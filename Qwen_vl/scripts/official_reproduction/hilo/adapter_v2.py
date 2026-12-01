"""Hi-Lo release plus the recorded index-cast and causal-edge repairs.

The selector, legal-edge probabilities, threshold, top-k and fusion strength
remain the author's code. Only future-key boost contributions are set to zero.
The qualified backend is explicit eager attention; FA2 remains unqualified.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from . import adapter as v1

DEFAULT_UPSTREAM = v1.DEFAULT_UPSTREAM
configure = v1.configure

CAUSAL_PATCH = {
    "id": "zero_strictly_future_selective_boost",
    "before": "        boosted_probs = attn_probs * boost_mask.float() * self.prune_fusion_strength\n",
    "after": """        boosted_probs = attn_probs * boost_mask.float() * self.prune_fusion_strength

        # Minimal causal compatibility repair: subset softmax can be uniform
        # when every selected key is masked by the finite dtype minimum.
        # Delete strictly future boost edges without renormalizing/re-ranking
        # or changing any already-legal edge's probability or strength.
        query_positions = keep_indices_q + (kv_len - q_len)
        causal_allowed = global_prune_indices[None, :] <= query_positions[:, None]
        boosted_probs = boosted_probs.masked_fill(~causal_allowed[None, None, :, :], 0)
""",
    "reason": "An all-future selected-key subset receives uniform softmax under the finite-minimum mask; explicitly remove future contributions. Existing legal-edge weights are unchanged. FA2 is not qualified by the CPU gates.",
}


def patched_source(upstream=DEFAULT_UPSTREAM):
    original, first = v1.patched_source(upstream)
    if first.count(CAUSAL_PATCH["before"]) != 1:
        raise ValueError("Causal repair does not have exactly one target")
    return original, first.replace(CAUSAL_PATCH["before"], CAUSAL_PATCH["after"], 1)


def write_patch_record(destination, upstream=DEFAULT_UPSTREAM):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    original, source = patched_source(upstream)
    record = {
        "upstream_commit": v1.UPSTREAM_COMMIT,
        "upstream_model_sha256": v1.MODEL_SHA256,
        "patched_model_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "fixes": [*v1.PATCHES, CAUSAL_PATCH],
        "qualified_backend": "eager only",
        "label": "author implementation with minimal causal repair",
        "scope": "No selector, valid-key weight, top-k, threshold, fusion-strength or decoder redesign.",
    }
    diff = "".join(difflib.unified_diff(original.splitlines(keepends=True), source.splitlines(keepends=True),
        fromfile=f"official/{v1.MODEL_RELATIVE}", tofile=f"minimal_causal_fix_v2/{v1.MODEL_RELATIVE}"))
    for name, text in [("patches_v2.diff", diff), ("fix_manifest_v2.json", json.dumps(record, indent=2) + "\n")]:
        path = destination / name
        if path.exists() and path.read_text() != text:
            raise FileExistsError(path)
        path.write_text(text)
    return record


def model_module(upstream=DEFAULT_UPSTREAM):
    upstream = Path(upstream).resolve()
    _, source = patched_source(upstream)
    name = "eadp_official_hilo_minimal_causal_v2"
    if name in sys.modules:
        return sys.modules[name]
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    module.__file__ = str(upstream / v1.MODEL_RELATIVE)
    sys.modules[name] = module
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def load_model(model_path, *, upstream=DEFAULT_UPSTREAM, keep_ratio=0.1,
               candidate_ratio=0.3, prune_layer=2, fusion=True,
               attn_implementation="eager", **kwargs):
    """Load local pretrained weights; the result exposes forward/generate.

    Root owns A40 loading and qualification. No fallback, download or GPU action
    is performed by importing this module.
    """
    if attn_implementation != "eager":
        raise ValueError("Only explicit eager attention has passed v2 CPU causal qualification")
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    configure(config, keep_ratio=keep_ratio, candidate_ratio=candidate_ratio,
              prune_layer=prune_layer, fusion=fusion)
    return model_module(upstream).Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, config=config, local_files_only=True,
        attn_implementation=attn_implementation, **kwargs,
    )


def prepare_image(model_path, image_path, prompt, *, min_tokens=256, max_tokens=2304,
                  processor=None, upstream=DEFAULT_UPSTREAM):
    """Official single-image processor/patch helper with explicit resource cap.

    The max-token cap is a registered local evaluation adaptation. Callers may
    supply a processor initialized once outside request timing. Image opening,
    native processing and patch construction belong in end-to-end request cost.
    Returned tensors initially remain on CPU.
    """
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor

    upstream = Path(upstream).resolve()
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    from hilo_prune.patches import image_to_merged_patch_features

    if not 1 <= min_tokens <= max_tokens:
        raise ValueError("Require 1 <= min_tokens <= max_tokens")
    if processor is None:
        processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True,
            min_pixels=min_tokens * 32 * 32, max_pixels=max_tokens * 32 * 32,
        )
    # Pass the original image as in the author's example; qwen-vl-utils applies
    # min/max pixels from the message before the native processor is called.
    messages = [{"role": "user", "content": [
        {"type": "image", "image": str(image_path),
         "min_pixels": min_tokens * 32 * 32, "max_pixels": max_tokens * 32 * 32},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt")
    with Image.open(image_path) as raw:
        patches = image_to_merged_patch_features(
            raw, inputs["image_grid_thw"][0].cpu(),
            patch_size=processor.image_processor.patch_size,
            merge_size=processor.image_processor.merge_size,
        )
    inputs["image_tensor"] = patches
    return processor, inputs
