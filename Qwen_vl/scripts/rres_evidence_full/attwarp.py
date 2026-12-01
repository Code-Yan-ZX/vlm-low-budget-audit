"""AttWarp on a Qwen2.5 native R-res canvas using the authors' CDF sampler.

The project adaptation changes the paper's square 512px working view to the
reader's native aspect/grid and uses the original RGB as the sampling source.
Both the selector's low-res draft and the reader's final image are encoded.
No published MarginalNet checkpoint is assumed.
"""
import hashlib
import importlib.util
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image


AUTHOR_COMMIT = "5c7aef08c1144e42ae2e96043e245e5c72561ad7"
WARP_RELATIVE = Path("AttWarp/Attention Guided Warping/new_method.py")
WARP_SHA256 = "9bcc2f14e77c1b5579c8d8797b801842f9f165d406350d75d3235fbe4f806359"
# Section 3.4 writes L={16} for Qwen. Use index 16 as in the released
# zero-based layer hooks, and report the exact index in every record.
LAYER = 16
DRAFT_CAP = 20


def load_sampler(assets):
    # OpenCV is provided by the same isolated wheel as the prior ROI run.
    from scripts.rres_auto_roi.locator import CV_ROOT, _pinned_module
    _pinned_module("cv2", CV_ROOT, "5.0.0")
    source = Path(assets) / WARP_RELATIVE
    if hashlib.sha256(source.read_bytes()).hexdigest() != WARP_SHA256:
        raise ValueError(f"Unexpected author warp source at {source}")
    spec = importlib.util.spec_from_file_location("rres_attwarp_author", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.set_transform_function("identity")
    return module.warp_image_by_attention


def image_attention(module, projected, position_embeddings, keys, image_indices):
    """Last query's conditional distribution over actual unmasked image tokens.

    Equivalent to the released extractor's per-head attention renormalization
    after slicing to image positions. Cached keys already have Qwen mRoPE.
    The reader remains on its native SDPA kernel.
    """
    import torch
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        apply_multimodal_rotary_pos_emb, repeat_kv,
    )

    query = projected.reshape(1, 1, module.num_heads, module.head_dim).transpose(1, 2)
    cos, sin = (table[..., -1:, :] for table in position_embeddings)
    query, _ = apply_multimodal_rotary_pos_emb(
        query, query, cos, sin, module.rope_scaling["mrope_section"]
    )
    image_keys = repeat_kv(keys.index_select(2, image_indices), module.num_key_value_groups)
    logits = torch.matmul(query.float(), image_keys.float().transpose(-2, -1)) * module.head_dim**-.5
    return logits.softmax(dim=-1).mean(dim=1).reshape(-1)


def draft_attention(engine, question, image):
    import torch

    model, processor = engine.model, engine.processor
    content = [{"type": "image"}, {"type": "text", "text": question}]
    messages = [{"role": "user", "content": content}]
    rendered = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
    # 'image' has already been through native R-res resizing. Bypass concurrent
    # outer view overrides and validate that the processor uses its exact grid.
    inputs = processor(text=rendered, images=[image], padding=True, return_tensors="pt").to(engine.device)
    t, h, w = inputs.image_grid_thw[0].tolist()
    merge = int(processor.image_processor.merge_size)
    grid = (h // merge, w // merge)
    indices = torch.nonzero(inputs.input_ids[0] == model.config.image_token_id).flatten()
    if (t != 1 or len(indices) != grid[0] * grid[1] or
            image.size != (w * processor.image_processor.patch_size, h * processor.image_processor.patch_size)):
        raise ValueError(f"Draft processor changed native image geometry {image.size} -> {[t,h,w]}")
    layer = model.model.language_model.layers[LAYER].self_attn
    config = getattr(model.model, "_hawk_config", None)
    if config is not None and config.enabled and config.keep_ratio != 1:
        raise ValueError("AttWarp requires the stock unpruned draft")
    projected = []
    rows = []
    def save_projection(_module, _args, result):
        projected.append(result[:, -1:, :])

    def save_row(module, _args, kwargs, _output):
        cache = kwargs["past_key_value"]
        keys = cache[module.layer_idx][0]
        rows.append(image_attention(module, projected.pop(), kwargs["position_embeddings"], keys, indices))

    with torch.inference_mode(), ExitStack() as stack:
        stack.enter_context(layer.q_proj.register_forward_hook(save_projection))
        stack.enter_context(layer.register_forward_hook(save_row, with_kwargs=True))
        generated = model.generate(
            **inputs, do_sample=False, num_beams=1, max_new_tokens=DRAFT_CAP, use_cache=True,
            temperature=1., top_p=1., top_k=50,
        )
    prefix_length = inputs.input_ids.shape[-1]
    tokens = generated[0, prefix_length:].tolist()
    if (not tokens or len(rows) != len(tokens) or projected or
            not torch.equal(generated[:, :prefix_length], inputs.input_ids)):
        raise RuntimeError("Draft token sequence and attention hook trace disagree")
    attention = torch.stack(rows).mean(dim=0).reshape(grid).float().cpu()
    if not torch.isfinite(attention).all() or abs(float(attention.sum()) - 1.) > 1e-4:
        raise ValueError("Nonfinite or unnormalized draft attention")
    return attention, tokens


def sampling_mask(attention, source_size):
    """Rectangular-grid version of the release's revise_mask and blend_mask."""
    import torch
    import torch.nn.functional as F

    low, high = attention.min(), attention.max()
    if low == high:
        return np.full(source_size[::-1], 255, dtype=np.uint8)
    normalized = (attention - low) / (high - low)
    enhanced = torch.sigmoid(10 * (normalized - normalized.mean()) / normalized.std())
    padded = F.pad(enhanced[None, None], (1, 1, 1, 1), mode="replicate")
    kernel = torch.full((1, 1, 3, 3), 1 / 9, dtype=enhanced.dtype, device=enhanced.device)
    smoothed = F.conv2d(padded, kernel)[0, 0]
    gray = Image.fromarray((255 * smoothed).to(torch.uint8).cpu().numpy())
    return np.asarray(gray.resize(source_size, Image.Resampling.LANCZOS))


def build(engine, assets, mode):
    if mode not in ("attwarp_teacher", "attwarp_teacher_native"):
        raise ValueError(f"Unknown AttWarp mode {mode!r}")
    sampler = load_sampler(assets)
    engine = getattr(engine, "core", engine)

    def run(source_rgb, question, native_rgb):
        attention, tokens = draft_attention(engine, question, native_rgb)
        source = native_rgb if mode == "attwarp_teacher_native" else source_rgb
        mask = sampling_mask(attention, source.size)
        rgb = np.asarray(source.convert("RGB"))
        warped = Image.fromarray(sampler(rgb, mask, *native_rgb.size))
        return warped, {
            "method": mode, "author_commit": AUTHOR_COMMIT, "sampler_sha256": WARP_SHA256,
            "layer_index": LAYER, "draft_cap": DRAFT_CAP, "draft_token_ids": tokens,
            "draft_sha256": hashlib.sha256(native_rgb.tobytes()).hexdigest(),
            "draft_grid_hw": list(attention.shape), "draft_visual_tokens": int(attention.numel()),
            "source_wh": list(source.size), "output_wh": list(warped.size),
            "draft_attention_sha256": hashlib.sha256(attention.numpy().tobytes()).hexdigest(),
            "attention_peak": float(attention.max()),
        }
    return run
