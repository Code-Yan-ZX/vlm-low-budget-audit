"""Transfer source-specific packed patch residuals to the native R-res lattice."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path

from PIL import Image, ImageFilter


MODES = ("aligned", "shuffle", "sharpen")
PATCH_SIZE = 14
MERGE_SIZE = 2
BLUR_RADIUS = 1.0


def view_grid(view):
    grid = tuple(view["grid"])
    width, height = view["wh"]
    if (len(grid) != 3 or grid[0] != 1 or min(grid[1:]) < MERGE_SIZE
            or any(axis % MERGE_SIZE for axis in grid[1:])
            or (width, height) != (grid[2] * PATCH_SIZE, grid[1] * PATCH_SIZE)):
        raise ValueError(f"Expected an exact one-image Qwen patch grid: {grid}")
    return grid


def read_high_image(view):
    path = Path(view["path"])
    if not path.is_absolute():
        raise ValueError(f"Expected a validated absolute input path: {path}")
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != view["sha256"]:
        raise ValueError(f"Frozen high-grid PNG changed: {path}")
    with Image.open(BytesIO(payload)) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != tuple(view["wh"]):
            raise ValueError(f"Expected the materialized high-grid RGB PNG: {path}")
        rgb = image.copy()
    if sha256(rgb.tobytes()).hexdigest() != view["rgb_sha256"]:
        raise ValueError(f"Frozen high-grid RGB changed: {path}")
    return rgb


def unpack_physical(rows, height, width):
    """Invert Qwen's group-row, group-column, inner-row, inner-column order."""
    if rows.ndim != 2 or rows.shape[0] != height * width or height % MERGE_SIZE or width % MERGE_SIZE:
        raise ValueError(f"Packed patch row count does not match {height}x{width}: {rows.shape}")
    return (rows.reshape(height // MERGE_SIZE, width // MERGE_SIZE, MERGE_SIZE, MERGE_SIZE, -1)
            .permute(0, 2, 1, 3, 4).reshape(height, width, -1))


def pack_physical(lattice):
    height, width, channels = lattice.shape
    if height % MERGE_SIZE or width % MERGE_SIZE:
        raise ValueError(f"Incomplete native merger groups: {height}x{width}")
    return (lattice.reshape(height // MERGE_SIZE, MERGE_SIZE, width // MERGE_SIZE, MERGE_SIZE, channels)
            .permute(0, 2, 1, 3, 4).reshape(height * width, channels).contiguous())


def overlap_weights(torch, out_count, in_count, device):
    """Exact source-footprint overlap fractions, rounded once to FP32."""
    if min(out_count, in_count) <= 0:
        raise ValueError("Grid axes must be nonempty")
    # Endpoints use the common integer denominator out_count * in_count.
    low = torch.arange(out_count, dtype=torch.int64, device=device)[:, None] * in_count
    high = torch.arange(in_count, dtype=torch.int64, device=device)[None, :] * out_count
    shared = (torch.minimum(low + in_count, high + out_count) - torch.maximum(low, high)).clamp_min(0)
    # Each destination footprint has integer width in_count in this coordinate system.
    return shared.to(torch.float32) / in_count


def transport(torch, projected, high_hw, native_hw):
    high_h, high_w = high_hw
    native_h, native_w = native_hw
    high = unpack_physical(projected.to(torch.float32), high_h, high_w)
    wy = overlap_weights(torch, native_h, high_h, high.device)
    wx = overlap_weights(torch, native_w, high_w, high.device)
    y = torch.einsum("uv,vwc->uwc", wy, high)
    return torch.einsum("vw,uwc->uvc", wx, y)


def match_dose(torch, control, aligned):
    """Set each control vector's FP32 norm to the aligned norm at that position."""
    target_norm = torch.linalg.vector_norm(aligned, dim=-1, keepdim=True)
    control_norm = torch.linalg.vector_norm(control, dim=-1, keepdim=True)
    nonzero = control_norm > 0
    shape_count = control.shape[-1]
    # For a zero donor direction with positive target dose, use a fixed,
    # image-independent vector. The caller records the count of these rows.
    direction = torch.where(nonzero, control / control_norm.clamp_min(torch.finfo(torch.float32).tiny),
                            1.0 / math.sqrt(shape_count))
    return direction * target_norm, int(((target_norm > 0) & ~nonzero).sum().item())


def prepare(engine, item, mode):
    """Return one unscaled FP32 residual in the stock patch hook's physical order."""
    if mode not in MODES:
        raise ValueError(f"Invalid source residual condition: {mode!r}")
    torch = engine.torch
    views = item["views"]
    native_grid = view_grid(views["native"])
    high_grid = view_grid(views["same_pixels"])
    if high_grid != view_grid(views["source"]):
        raise ValueError("Source and same-pixel comparison must use the same exact grid")
    native_hw, high_hw = native_grid[1:], high_grid[1:]
    native_rows, high_rows = math.prod(native_hw), math.prod(high_hw)
    if high_rows <= native_rows:
        raise ValueError(f"Expected a larger source grid than the native grid: {high_grid}, {native_grid}")

    patch_embed = engine.model.model.visual.patch_embed
    processor = engine.processor.image_processor
    if (processor.patch_size, processor.merge_size, processor.temporal_patch_size) != (PATCH_SIZE, MERGE_SIZE, 2):
        raise ValueError("Unexpected Qwen image packing convention")
    if ((patch_embed.patch_size, patch_embed.temporal_patch_size, patch_embed.in_channels) != (PATCH_SIZE, 2, 3)
            or patch_embed.proj.bias is not None):
        raise ValueError("Source differencing requires the stock bias-free Qwen patch embedding")
    if patch_embed._forward_pre_hooks or patch_embed._forward_hooks:
        raise RuntimeError("Prepare source residuals before installing request hooks")

    same_pixels = read_high_image(views["same_pixels"])
    source = read_high_image(views["source"])
    frames = [same_pixels, source]
    if mode == "sharpen":
        frames.append(same_pixels.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS)))
    packed = processor(images=frames, return_tensors="pt")
    expected_cols = 3 * processor.temporal_patch_size * PATCH_SIZE**2
    if (packed["image_grid_thw"].tolist() != [list(high_grid)] * len(frames)
            or packed["pixel_values"].shape != (len(frames) * high_rows, expected_cols)):
        raise ValueError("Pinned image processor changed the high-grid geometry or packing")

    with torch.inference_mode():
        values = packed["pixel_values"].to(device=patch_embed.proj.weight.device, dtype=torch.float32)
        chunks = values.split(high_rows)
        signed_inputs = chunks[1] - chunks[0]
        if mode == "sharpen":
            signed_inputs = torch.cat((signed_inputs, chunks[0] - chunks[2]), dim=0)
        projected = patch_embed(signed_inputs)
        mapped = transport(torch, projected[:high_rows], high_hw, native_hw)
        unscaled = pack_physical(mapped)
        shuffle_shift, fallbacks = None, 0
        if mode == "aligned":
            delta = unscaled
        else:
            if mode == "shuffle":
                shuffle_shift = native_rows // 2
                direction = pack_physical(mapped.reshape(native_rows, -1)
                                         .roll(shifts=shuffle_shift, dims=0).reshape_as(mapped))
            else:
                direction = pack_physical(transport(torch, projected[high_rows:], high_hw, native_hw))
            delta, fallbacks = match_dose(torch, direction, unscaled)
        if delta.shape != (native_rows, patch_embed.embed_dim) or not torch.isfinite(delta).all().item():
            raise ValueError(f"Expected finite native patch residuals, got {delta.shape}")

        aligned_norm = torch.linalg.vector_norm(unscaled, dim=1)
        actual_norm = torch.linalg.vector_norm(delta, dim=1)
        relative_error = torch.where(aligned_norm > 0,
                                     (actual_norm - aligned_norm).abs() / aligned_norm.clamp_min(
                                         torch.finfo(torch.float32).tiny),
                                     actual_norm)
        nominal_rms, aligned_rms, max_row_relative_error = torch.stack((
            delta.square().mean().sqrt(), unscaled.square().mean().sqrt(), relative_error.max(),
        )).tolist()

    metadata = {
        "mode": mode,
        "native_grid": list(native_grid),
        "high_grid": list(high_grid),
        "order": "merge-group row, merge-group column, inner row, inner column",
        "overlap": "separable normalized source-footprint area",
        "projection_calls": 1,
        "projection_input_rows": signed_inputs.shape[0],
        "projection_dtype": str(projected.dtype),
        "packed_high_rgbs": len(frames),
        "rgb_sha256": {name: views[name]["rgb_sha256"] for name in ("same_pixels", "source")},
        "shuffle_row_major_shift": shuffle_shift,
        "sharpen_pillow_gaussian_radius": BLUR_RADIUS if mode == "sharpen" else None,
        "zero_control_direction_fallbacks": fallbacks,
        "nominal_delta_rms": nominal_rms,
        "nominal_aligned_rms": aligned_rms,
        "max_nominal_row_relative_error": max_row_relative_error,
    }
    return delta, metadata
