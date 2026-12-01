"""Source-coordinate and footprint probes in native Qwen2.5 ViT attention."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import math


POSITION_ARMS = frozenset({"pos_identity", "pos_center", "pos_taper", "pos_area"})


def window_order_coordinates(torch, window_index, height, width, merge):
    """Return integer h/w positions in the stock vision attention order."""
    if height % merge or width % merge or window_index.numel() * merge**2 != height * width:
        raise ValueError("Native patch grid and window permutation are incompatible")
    columns = width // merge
    row_origins = window_index.div(columns, rounding_mode="floor") * merge
    col_origins = window_index.remainder(columns) * merge
    offsets = torch.arange(merge, device=window_index.device)
    height_offsets = offsets.repeat_interleave(merge)
    width_offsets = offsets.repeat(merge)
    height_ids = (row_origins[:, None] + height_offsets).flatten()
    width_ids = (col_origins[:, None] + width_offsets).flatten()
    return height_ids, width_ids


def footprint_components(torch, inverse_frequencies, scales_hw):
    """Uniform spatial rectangle, rotation expectation, and RMS-matched control."""
    inverse_frequencies = inverse_frequencies.float()
    half_widths = inverse_frequencies.new_tensor(scales_hw) * 0.5
    # torch.sinc(x) means sin(pi*x)/(pi*x), with exact unity at zero.
    attenuation = torch.sinc(half_widths[:, None] * inverse_frequencies[None, :] / math.pi).flatten()
    rms = attenuation.square().mean().sqrt()
    return attenuation, rms


def position_tables(torch, window_index, low_hw, full_hw, merge, inverse_frequencies, arm):
    """Construct the cos/sin tuple used directly for scaled-dot-product attention."""
    if arm not in POSITION_ARMS:
        raise ValueError(f"Unknown position arm: {arm}")
    scales = tuple(full / low for full, low in zip(full_hw, low_hw))
    inv = inverse_frequencies.float()
    window_index = window_index.to(device=inv.device)
    height_ids, width_ids = window_order_coordinates(torch, window_index, *low_hw, merge)

    if arm == "pos_identity":
        # This branch reconstructs the original tables for CPU qualification.
        # The runtime identity hook forwards the native table itself.
        angles = torch.cat((height_ids[:, None] * inv, width_ids[:, None] * inv), dim=-1)
    else:
        height_centers = (height_ids.float() + 0.5) * scales[0] - 0.5
        width_centers = (width_ids.float() + 0.5) * scales[1] - 0.5
        angles = torch.cat((height_centers[:, None] * inv, width_centers[:, None] * inv), dim=-1)

    phase = torch.cat((angles, angles), dim=-1)
    cos, sin = phase.cos(), phase.sin()
    if arm in {"pos_identity", "pos_center"}:
        return (cos, sin), None, None
    attenuation, rms = footprint_components(torch, inv, scales)
    if arm == "pos_area":
        gain = torch.cat((attenuation, attenuation))
        cos, sin = cos * gain, sin * gain
    else:
        cos, sin = cos * rms, sin * rms
    return (cos, sin), attenuation, rms


@contextmanager
def _bind_one_call(obj, name, replacement):
    """Restore an original instance attribute or the inherited method."""
    had_local_value = name in vars(obj)
    original = getattr(obj, name)
    setattr(obj, name, replacement)
    try:
        yield
    finally:
        if had_local_value:
            setattr(obj, name, original)
        else:
            delattr(obj, name)


@contextmanager
def position_probe(engine, arm):
    """Use around one HAWK variant="rres20" request.

    The source geometry and window order are captured inside the ordinary timed
    encoder call. Only global ViT SDPA blocks consume replacement cos/sin tables.
    The raster, window membership, causal order, and LLM mRoPE are stock.
    """
    if arm not in POSITION_ARMS:
        raise ValueError(f"Unknown position arm: {arm}")
    torch = engine.torch
    vision = engine.model.model.visual
    block_ids = tuple(vision.fullatt_block_indexes)
    if not block_ids or len(set(block_ids)) != len(block_ids):
        raise ValueError("Expected native full-attention vision block indices")
    for layer in block_ids:
        if type(vision.blocks[layer].attn).__name__ != "Qwen2_5_VLVisionSdpaAttention":
            raise ValueError("Position probe requires the native Qwen2.5 ViT SDPA path")

    native_resize = engine.smart_resize
    native_windows = vision.get_window_index
    calls = {}
    audit = {
        "arm": arm,
        "global_block_indices": list(block_ids),
        "invoked_global_blocks": [],
        "full_resize_calls": 0,
        "window_index_calls": 0,
        "position_table_builds": 0,
        "llm_position_overrides": 0,
    }

    def observe_resize(*args, **kwargs):
        result = native_resize(*args, **kwargs)
        audit["full_resize_calls"] += 1
        if audit["full_resize_calls"] != 1:
            raise ValueError("Expected a single stock full-grid geometry calculation")
        audit["full_source_raster_hw"] = [int(value) for value in result]
        return result

    def observe_windows(grid_thw):
        result = native_windows(grid_thw)
        audit["window_index_calls"] += 1
        if audit["window_index_calls"] != 1 or grid_thw.shape != (1, 3):
            raise ValueError("Position probe expects a single still-image encoding")
        temporal, low_h, low_w = grid_thw[0].tolist()
        if not (
            temporal == 1 and low_h > 0 and low_w > 0
            and vision.spatial_merge_size == 2
            and audit["full_resize_calls"] == 1
        ):
            raise ValueError("Missing R-res geometry or unsupported vision grid")
        patch = vision.patch_size
        full_hw = tuple(pixel // patch for pixel in audit["full_source_raster_hw"])
        if any(pixel % patch for pixel in audit["full_source_raster_hw"]):
            raise ValueError("Full geometry is not aligned with the processor's patch size")
        audit["low_grid_thw"] = [temporal, low_h, low_w]
        audit["full_grid_thw"] = [1, *full_hw]
        audit["mapped_center_scale_hw"] = [full / low for full, low in zip(full_hw, (low_h, low_w))]
        audit["source_footprint_halfwidth_hw"] = [scale / 2 for scale in audit["mapped_center_scale_hw"]]
        audit["visual_patch_count"] = low_h * low_w
        audit["window_index_length"] = result[0].numel()
        audit["window_cumulative_length"] = int(result[1][-1])
        if not (
            audit["window_index_length"] * vision.spatial_merge_unit == audit["visual_patch_count"]
            and audit["window_cumulative_length"] == audit["visual_patch_count"]
        ):
            raise ValueError("Native windows do not cover the full visual input")
        calls["window_index"] = result[0]
        return result

    def hook_for(layer):
        def use_position_tables(_module, args, kwargs):
            native = kwargs.get("position_embeddings")
            if native is None or "window_index" not in calls:
                raise ValueError("Native global attention positional input is missing")
            shape = (audit["visual_patch_count"], _module.qkv.out_features // (_module.num_heads * 3))
            if len(native) != 2 or any(tuple(tensor.shape) != shape for tensor in native):
                raise ValueError("Unexpected native ViT positional table shape")
            audit["invoked_global_blocks"].append(layer)
            audit["position_table_shape"] = list(shape)
            if arm == "pos_identity":
                audit["position_tables_passed_through"] = True
                return None
            if "tables" not in calls:
                low_hw = tuple(audit["low_grid_thw"][1:])
                full_hw = tuple(audit["full_grid_thw"][1:])
                tables, attenuation, rms = position_tables(
                    torch, calls["window_index"], low_hw, full_hw, vision.spatial_merge_size,
                    vision.rotary_pos_emb.inv_freq, arm,
                )
                if not all(t.shape == native[0].shape and t.device == native[0].device for t in tables):
                    raise ValueError("Replacement table changed native attention shape or device")
                calls.update(tables=tables, attenuation=attenuation, rms=rms)
                audit["position_table_builds"] += 1
            return args, {**kwargs, "position_embeddings": calls["tables"]}

        return use_position_tables

    with ExitStack() as cleanup:
        cleanup.enter_context(_bind_one_call(engine, "smart_resize", observe_resize))
        cleanup.enter_context(_bind_one_call(vision, "get_window_index", observe_windows))
        for layer in block_ids:
            handle = vision.blocks[layer].attn.register_forward_pre_hook(hook_for(layer), with_kwargs=True)
            cleanup.callback(handle.remove)
        yield audit

    if audit["invoked_global_blocks"] != list(block_ids):
        raise ValueError("The native visual encoder did not visit each targeted global SDPA block once")
    expected_builds = 0 if arm == "pos_identity" else 1
    if audit["position_table_builds"] != expected_builds:
        raise ValueError("Unexpected number of position table constructions")
    if arm in {"pos_taper", "pos_area"}:
        attenuation = calls["attenuation"]
        audit["footprint_gain_range"] = [float(attenuation.min().item()), float(attenuation.max().item())]
        audit["uniform_rms_gain"] = float(calls["rms"].item())
