"""Fold float 2x bicubic, native patch projection and 2x2 averaging into a convolution."""

from contextlib import contextmanager

import torch
from torch.nn import functional as F


HALO = 2


def spatial_weight(weight):
    if weight.ndim != 5 or weight.shape[-2] != weight.shape[-1]:
        raise ValueError('Expected native square Conv3d patch kernel')
    return weight.flatten(1, 2)


def fused_kernel(weight):
    """Compose the exact real-valued linear operator in FP64, once per checkpoint."""
    native = spatial_weight(weight.detach()).to(device='cpu', dtype=torch.float64)
    patch = native.shape[-1]
    size = patch + 2 * HALO
    basis = torch.eye(size, dtype=native.dtype).reshape(size, 1, 1, size)
    resized = F.interpolate(basis, size=(1, 2 * size), mode='bicubic', align_corners=False)
    axis = resized[:, 0, 0, 2 * HALO:2 * (HALO + patch)].T.contiguous()
    fine = native.repeat(1, 1, 2, 2) * .25
    composed = axis.T @ fine @ axis
    return composed.to(device=weight.device, dtype=torch.float32).contiguous()


def unpack_native(patches, grid_hw, weight):
    """Undo Qwen's 2x2 merge-major pixel packing for one still image."""
    height, width = grid_hw
    _, channels, temporal, patch, _ = weight.shape
    if height % 2 or width % 2 or patches.shape != (height * width, channels * temporal * patch**2):
        raise ValueError('Pixel input does not match the native even merge grid')
    tiles = patches.reshape(height // 2, width // 2, 2, 2, channels, temporal, patch, patch)
    return tiles.permute(4, 5, 0, 2, 6, 1, 3, 7).reshape(1, channels * temporal, height * patch, width * patch)


def pack_native(picture, patch, channels=3, temporal=2):
    """Inverse of unpack_native, useful for processor/layout gates."""
    batch, channel_time, height, width = picture.shape
    if batch != 1 or channel_time != channels * temporal or height % (2 * patch) or width % (2 * patch):
        raise ValueError('Picture does not match a single even native patch grid')
    tiles = picture.reshape(channels, temporal, height // (2 * patch), 2, patch, width // (2 * patch), 2, patch)
    return tiles.permute(2, 5, 3, 6, 0, 1, 4, 7).reshape(-1, channels * temporal * patch**2)


def encode_stock_order(grid):
    batch, channels, height, width = grid.shape
    if batch != 1 or height % 2 or width % 2:
        raise ValueError('Patch projection must preserve the native even grid')
    return grid.reshape(channels, height // 2, 2, width // 2, 2).permute(1, 3, 2, 4, 0).reshape(-1, channels)


def projected_pixels(picture, kernel, patch):
    padded = F.pad(picture.to(dtype=kernel.dtype), (HALO,) * 4, mode='replicate')
    return F.conv2d(padded, kernel, stride=patch)


def explicit_projection(picture, weight):
    """Diagnostic reference with a materialized virtual raster and fine activations."""
    fine_image = F.interpolate(picture, scale_factor=2., mode='bicubic', align_corners=False)
    patch = weight.shape[-1]
    fine_patches = F.conv2d(fine_image, spatial_weight(weight).to(picture), stride=patch)
    return F.avg_pool2d(fine_patches, 2)


def projection_gate(weight, patches, grid_hw, kernel=None):
    """Compare real weights and pixels at FP32, including a flat response witness."""
    device = torch.device('cpu')
    weight = weight.detach().to(device=device, dtype=torch.float32)
    patches = patches.detach().to(device=device, dtype=torch.float32)
    size = weight.shape[-1]
    kernel = fused_kernel(weight) if kernel is None else kernel.detach().to(weight)
    picture = unpack_native(patches, grid_hw, weight)
    explicit = explicit_projection(picture, weight)
    composed = projected_pixels(picture, kernel, size)
    # Unique constant value per source channel, including the temporal slots.
    flat = torch.linspace(-1., 1., picture.shape[1]).reshape(1, -1, 1, 1).expand_as(picture).contiguous()
    dc_native = F.conv2d(flat, spatial_weight(weight), stride=size)
    dc_composed = projected_pixels(flat, kernel, size)
    repack_equal = torch.equal(pack_native(picture, size, weight.shape[1], weight.shape[2]), patches)
    fusion_close = torch.allclose(explicit, composed, atol=1e-4, rtol=1e-4)
    dc_close = torch.allclose(dc_native, dc_composed, atol=1e-4, rtol=1e-4)
    return {
        'passed': repack_equal and fusion_close and dc_close,
        'processor_pack_roundtrip': repack_equal,
        'explicit_matches_one_convolution': fusion_close,
        'same_constant_response_as_native': dc_close,
        'explicit_max_abs_error': float((explicit - composed).abs().max()),
        'constant_max_abs_error': float((dc_native - dc_composed).abs().max()),
        'grid': list(grid_hw), 'kernel_hw': list(kernel.shape[-2:]),
    }


@contextmanager
def use_fused_projection(engine, kernel, *, capture=False):
    """Change only the first patch convolution of a stock keep-all request."""
    visual = engine.model.model.visual
    module = visual.patch_embed
    weight = module.proj.weight
    if module.proj.bias is not None or visual.spatial_merge_size != 2:
        raise ValueError('Expected the frozen no-bias Qwen2.5-VL visual patch ingress')
    previous = module.__dict__.get('forward')
    audit = {'calls': 0, 'kind': 'fused_bicubic2x_native_projection_mean'}

    def record_grid(_module, args, kwargs):
        grid = kwargs.get('grid_thw', args[1] if len(args) > 1 else None)
        if grid is None or tuple(grid.shape) != (1, 3):
            raise ValueError('Fused projection is defined for one still image')
        temporal, height, width = grid.tolist()[0]
        if temporal != 1:
            raise ValueError('Fused projection expects one native temporal group')
        audit['grid'] = [height, width]

    def forward(patches):
        audit['calls'] += 1
        if capture:
            audit['patches'] = patches.detach()
        picture = unpack_native(patches, audit['grid'], weight)
        output = projected_pixels(picture, kernel, weight.shape[-1])
        return encode_stock_order(output).to(dtype=weight.dtype)

    hook = visual.register_forward_pre_hook(record_grid, with_kwargs=True)
    module.forward = forward
    try:
        yield audit
    finally:
        if previous is None:
            del module.forward
        else:
            module.forward = previous
        hook.remove()
