"""Bias native text-to-image attention toward a fixed image region."""

from contextlib import ExitStack, contextmanager
from math import log

from scripts.rres_breadth_20261124.decoder import native_additive_mask, native_prefix


LATE = tuple(range(21, 28))
EARLY = tuple(range(7))
ODDS = 4.0
OPERATORS = {
    "late_zero": (LATE, None),
    "late_target": (LATE, "target"),
    "late_control": (LATE, "control"),
    "early_target": (EARLY, "target"),
    "early_zero": (EARLY, None),
}
ARMS = ("rres20", *OPERATORS)
NATURAL_CAP = 64
TIMING_CAP = 16
TIMING_REPEATS = 2


def regional_mask(native, first_text, columns, bias):
    changed = native.contiguous().clone()
    if columns:
        changed[:, :, first_text:, columns] += bias
    return changed


@contextmanager
def region_context(engine, item, arm, gate):
    torch = engine.torch
    model = engine.model.model
    layers = model.language_model.layers
    if len(layers) != 28 or model.training or model.config._attn_implementation != "sdpa":
        raise ValueError("Expected native frozen 28-layer SDPA decoder")
    indices, region = OPERATORS.get(arm, ((), None))
    slots = item[f"{region}_slots"] if region else []
    bias = log(ODDS) if region else 0.0
    audit = {"layers": list(indices), "bias": bias, "key_slots": slots,
             "prefill_calls": {i: 0 for i in indices}, "decode_calls": {i: 0 for i in indices},
             "selected_edges_only": True if gate else None, "native_mask_calls": 0,
             "vision_forward_calls": 0, "rgb": None, "pixel_values": None,
             "vision_embeddings": None}
    geometry = {}
    original_process = engine.process_vision_info

    def observe_raster(batch):
        images, videos = original_process(batch)
        if not images or len(images) != 1 or videos or audit["rgb"] is not None:
            raise ValueError("Expected one native RGB image in a fresh single-image request")
        audit["rgb"] = images[0]
        return images, videos

    def observe_input(_module, _args, kwargs):
        pixels = kwargs.get("pixel_values")
        if pixels is None:
            return
        if geometry:
            raise ValueError("The model saw more than one image-prefill input")
        ids = kwargs["input_ids"]
        if indices:
            first, end, first_text = native_prefix(ids, model.config)
            if end - first != item["visual_tokens"]:
                raise ValueError("The native image span and frozen raster grid disagree")
            geometry.update(first_text=first_text, length=ids.shape[1], columns=[first + s for s in slots])
        else:
            geometry["length"] = ids.shape[1]
        if gate:
            audit["pixel_values"] = pixels.detach()

    def observe_vision(_module, _args, output):
        audit["vision_forward_calls"] += 1
        if gate:
            audit["vision_embeddings"] = output.detach()

    def mask_hook(index):
        def apply(_module, args, kwargs):
            hidden = kwargs["hidden_states"]
            queries = hidden.shape[1]
            cache = kwargs.get("past_key_value")
            cached = 0 if cache is None else cache.get_seq_length(index)
            columns = geometry["columns"]
            if not cached and queries == geometry["length"] and audit["prefill_calls"][index] == 0:
                first_text = geometry["first_text"]
                audit["prefill_calls"][index] += 1
            elif queries == 1 and cached == geometry["length"] + audit["decode_calls"][index]:
                first_text = 0
                audit["decode_calls"][index] += 1
            else:
                raise ValueError("Unexpected query or native KV-cache geometry at region intervention")
            native = kwargs.get("attention_mask")
            audit["native_mask_calls"] += int(native is not None)
            base = native_additive_mask(torch, hidden, native, cached, cached + queries)
            changed = regional_mask(base, first_text, columns, bias)
            if gate:
                selected = torch.zeros_like(changed, dtype=torch.bool)
                selected[:, :, first_text:, columns] = True
                audit["selected_edges_only"] &= bool(
                    torch.equal(base[~selected], changed[~selected])
                    and torch.isfinite(base[selected]).all()
                    and torch.equal(changed[selected], base[selected] + bias)
                )
            return args, dict(kwargs, attention_mask=changed)

        return apply

    with ExitStack() as stack:
        engine.process_vision_info = observe_raster
        stack.callback(setattr, engine, "process_vision_info", original_process)
        stack.callback(model.register_forward_pre_hook(observe_input, with_kwargs=True).remove)
        stack.callback(model.visual.register_forward_hook(observe_vision).remove)
        for index in indices:
            attention = layers[index].self_attn
            stack.callback(attention.register_forward_pre_hook(mask_hook(index), with_kwargs=True).remove)
        yield audit
