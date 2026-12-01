"""Observe a draft-conditioned attention row without changing SDPA or generation."""
from contextlib import contextmanager
import math

import numpy as np


class CaptureInputs:
    def __init__(self, processor, image_token):
        self.processor = processor
        self.image_token = image_token
        self.span = None

    def __getattr__(self, name):
        return getattr(self.processor, name)

    def __call__(self, **kwargs):
        batch = self.processor(**kwargs)
        visual = (batch.input_ids[0] == self.image_token).nonzero().flatten().tolist()
        time, height, width = batch.image_grid_thw.tolist()[0]
        shape = (height // 2, width // 2)
        if time != 1 or len(visual) != math.prod(shape) or visual != list(range(visual[0], visual[-1] + 1)):
            raise ValueError("Expected one contiguous native image span")
        self.span = slice(visual[0], visual[-1] + 1), shape
        return batch


def attention_row(q, k, cos, sin, attn, apply_rotary):
    """One query after native mRoPE and keys already rotated in the native cache."""
    q = q.view(1, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
    q, _ = apply_rotary(q, q, cos, sin, attn.rope_scaling["mrope_section"])
    groups = attn.num_key_value_groups
    q = q[0, :, 0].float().reshape(attn.num_key_value_heads, groups, attn.head_dim)
    scores = (q @ k[0].float().transpose(1, 2)) / math.sqrt(attn.head_dim)
    return scores.softmax(dim=-1).mean(dim=(0, 1))


@contextmanager
def observe(engine):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb

    layers = engine.model.model.language_model.layers
    indices = (len(layers) * 3 // 4, len(layers) - 1)
    original_processor = engine.processor
    original_vision = engine.process_vision_info
    processor = CaptureInputs(original_processor, int(engine.model.config.image_token_id))
    captured = {"low": None, "rows": {}, "layers": list(indices), "vision_calls": 0}
    handles = []

    def capture_vision(batch):
        images, videos = original_vision(batch)
        if len(images) != 1 or videos:
            raise ValueError("Expected the stock, single-image R-res request")
        captured["low"] = images[0]
        return images, videos

    def count_vision(module, args):
        captured["vision_calls"] += 1

    def register(attn):
        q_state = {}
        counts = {"steps": 0}

        def project(module, args, output):
            if counts["steps"] < 2:
                q_state["q"] = output[:, -1:, :]

        def record(module, args, kwargs, output):
            step = counts["steps"]
            if step >= 2:
                return
            counts["steps"] += 1
            visual, shape = processor.span
            past = kwargs["past_key_value"]
            cos, sin = (state[:, :, -1:, :] for state in kwargs["position_embeddings"])
            key = past.key_cache[module.layer_idx][:, :, visual, :]
            name = "prefill" if step == 0 else "first_draft_token"
            row = attention_row(q_state.pop("q"), key, cos, sin, module, apply_multimodal_rotary_pos_emb)
            captured["rows"].setdefault(name, []).append(row.reshape(shape))

        handles.append(attn.q_proj.register_forward_hook(project))
        handles.append(attn.register_forward_hook(record, with_kwargs=True))

    try:
        engine.processor = processor
        engine.process_vision_info = capture_vision
        handles.append(engine.model.model.visual.register_forward_pre_hook(count_vision))
        for index in indices:
            register(layers[index].self_attn)
        yield captured
    finally:
        for handle in handles:
            handle.remove()
        engine.processor = original_processor
        engine.process_vision_info = original_vision


def choose_box(captured, source_wh):
    """Find the strongest contiguous window on the answer-conditioned visual grid."""
    if "first_draft_token" not in captured["rows"]:
        return {"box": None, "reason": "no_draft_token_attention"}
    lead = captured["rows"]["first_draft_token"]
    prefill = captured["rows"]["prefill"]
    heat = ((lead[0] + lead[1]) * 0.375 + (prefill[0] + prefill[1]) * 0.125).float().cpu().numpy()
    return select_window(heat, source_wh)


def select_window(heat, source_wh):
    if not np.isfinite(heat).all() or heat.ndim != 2 or heat.size == 0:
        raise ValueError("Invalid localization heat")
    rows, columns = heat.shape
    crop_columns = min(columns, max(2, round(columns * 0.30)))
    crop_rows = min(rows, max(2, round(rows * 0.18)))
    summed = np.pad(heat.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    scores = (summed[crop_rows:, crop_columns:] - summed[:-crop_rows, crop_columns:]
              - summed[crop_rows:, :-crop_columns] + summed[:-crop_rows, :-crop_columns])
    row, column = np.unravel_index(int(scores.argmax()), scores.shape)
    height, width = source_wh[1], source_wh[0]
    box = [math.floor(column * width / columns), math.floor(row * height / rows),
           math.ceil((column + crop_columns) * width / columns),
           math.ceil((row + crop_rows) * height / rows)]
    mass = float(scores[row, column])
    uniform = (crop_columns * crop_rows) / heat.size
    rr, cc = np.indices(scores.shape)
    disjoint = (abs(rr - row) >= crop_rows) | (abs(cc - column) >= crop_columns)
    runnerup = float(scores[disjoint].max()) if disjoint.any() else 0.0
    reason = "selected"
    if mass < 1.15 * uniform:
        reason = "diffuse"
    elif runnerup > 0.92 * mass:
        reason = "competing_region"
    return {"box": box if reason == "selected" else None, "proposed_box": box,
            "reason": reason, "window_mass": mass, "uniform_mass": uniform,
            "disjoint_runnerup_mass": runnerup, "grid_hw": [rows, columns], "heat": heat.tolist()}
