"""Cross vision encoder density and LLM prefix length on the same low RGB."""

from contextlib import ExitStack, contextmanager, nullcontext
import hashlib

from PIL import Image
import torch

from scripts.hawk_full.variants import ACTIVE
from scripts.rres_shallow_dense.runtime import (
    normalization_table,
    packed_pixels,
    replace_method,
    window_order,
)


CONNECTOR_ARMS = (
    'connector_dense_mean',
    'connector_dense_premerger',
    'connector_dense_long',
    'connector_sparse_long',
    'connector_native_detail',
    'connector_native_smooth',
)
CONNECTOR_IDENTITY_ARMS = ('connector_dense_identity', 'connector_premerger_identity')


def _grid(image):
    if image.mode != 'RGB' or image.width % 28 or image.height % 28:
        raise ValueError('Expected a merge-aligned RGB still image')
    return [1, image.height // 14, image.width // 14]


def _stage(name):
    request = ACTIVE.get()
    return request.timer.stage(name) if request is not None else nullcontext()


def _groups_to_coarse_patches(groups, low_height, low_width, factor):
    """Dense raster merge group to coarse merge-major patch rows."""
    patch_dim = groups.shape[-1] // 4
    if factor == 2:
        # Each dense group spans precisely one coarse patch.
        raster = groups.reshape(low_height, low_width, 4, patch_dim).mean(dim=2, dtype=torch.float32)
        raster = raster.to(groups.dtype)
        cells = raster.reshape(low_height // 2, 2, low_width // 2, 2, patch_dim)
        return cells.transpose(1, 2).reshape(-1, patch_dim)
    return groups.reshape(-1, patch_dim)


def _pool_dense_tokens(tokens, height, width):
    """Mean the four dense, post-merger embeddings in each coarse spatial bin."""
    depth = tokens.shape[-1]
    pooled = tokens.reshape(height // 2, 2, width // 2, 2, depth).mean((1, 3), dtype=torch.float32)
    return pooled.to(tokens.dtype).reshape(-1, depth)


def _repeat_sparse_tokens(tokens, height, width):
    depth = tokens.shape[-1]
    raster = tokens.reshape(height // 2, width // 2, depth)
    return raster.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1).reshape(-1, depth)


def _gain_inside_merge_group(features, gain):
    """Scale within-cell patch differences and preserve each cell's mean before rounding."""
    source = features.reshape(-1, 4, features.size(-1)).float()
    residual = source - source.mean(dim=1, keepdim=True)
    return (source + gain * residual).to(features.dtype).reshape_as(features)


def _normalizer(engine, visual):
    if '_breadth_connector_rgb_table' not in vars(engine):
        parameter = visual.patch_embed.proj.weight
        engine._breadth_connector_rgb_table = normalization_table(engine.processor.image_processor).to(parameter)
    return engine._breadth_connector_rgb_table


@contextmanager
def connector_context(engine, arm, gate=False):
    """Wrap one frozen keep-all request and fill its audit after the request clock."""
    if arm not in CONNECTOR_ARMS + CONNECTOR_IDENTITY_ARMS:
        raise ValueError(f'Unknown connector arm: {arm}')
    if arm in CONNECTOR_IDENTITY_ARMS and not gate:
        raise ValueError('Connector identities are restricted to interface gates')
    visual = engine.model.model.visual
    if visual.training or visual.patch_size != 14 or visual.spatial_merge_size != 2:
        raise ValueError('Expected a frozen Qwen2.5-VL visual tower with its native 2×2 merger')
    process_native = engine.process_vision_info
    encode_native = visual.forward
    processor = engine.processor.image_processor
    long_prefix = arm in ('connector_dense_long', 'connector_sparse_long')
    native = arm in ('connector_native_detail', 'connector_native_smooth')
    premerger = arm in ('connector_dense_premerger', 'connector_premerger_identity')
    factor = 1 if native or arm in CONNECTOR_IDENTITY_ARMS else 2
    rgb_table = None if native or arm == 'connector_dense_long' else _normalizer(engine, visual)
    rasters = {}
    audit = {'arm': arm, 'vision_forwards': 0, 'resize_factor': factor,
             'connector_point': 'premerger' if native or premerger else 'postmerger'}
    output_for_audit = None

    def process(messages):
        images, videos = process_native(messages)
        if rasters or images is None or len(images) != 1 or videos:
            raise ValueError('Connector probe requires exactly one still image and one request')
        low = images[0]
        audit['native_grid_thw'] = _grid(low)
        dense = low if factor == 1 else low.resize((factor * low.width, factor * low.height), Image.Resampling.BICUBIC)
        rasters.update(low=low, dense=dense)
        prompt = dense if long_prefix else low
        audit['llm_grid_thw'] = _grid(prompt)
        return [prompt], videos

    def encode(hidden_states, grid_thw):
        nonlocal output_for_audit
        if not rasters or audit['vision_forwards'] != 0 or grid_thw.shape != (1, 3):
            raise ValueError('Connector probe expects one native still-image encoding')
        audit['vision_forwards'] += 1
        llm_grid = audit['llm_grid_thw']
        if hidden_states.size(0) != llm_grid[1] * llm_grid[2]:
            raise ValueError('Prepared RGB raster and LLM visual grid disagree')
        if gate and grid_thw.tolist() != [llm_grid]:
            raise ValueError('Expected the stock processor grid for the delivered raster')

        encoder_rgb = rasters['low'] if native or arm == 'connector_sparse_long' else rasters['dense']
        encoder_grid = _grid(encoder_rgb)
        audit['encoder_grid_thw'] = encoder_grid
        _, low_height, low_width = audit['native_grid_thw']

        if native or arm == 'connector_dense_long':
            encoder_pixels, encoder_grid_tensor = hidden_states, grid_thw
        else:
            with _stage('connector_pack_rgb'):
                encoder_pixels = packed_pixels(encoder_rgb, rgb_table)
                encoder_grid_tensor = torch.tensor([encoder_grid], dtype=grid_thw.dtype, device=grid_thw.device)
            if gate:
                reference = processor(images=[encoder_rgb], do_resize=False, return_tensors='pt')
                matches = (reference.image_grid_thw.tolist() == [encoder_grid]
                           and torch.equal(reference.pixel_values.to(encoder_pixels), encoder_pixels))
                audit['encoder_pixels_match_native_processor'] = matches
                if not matches or (factor == 1 and not torch.equal(encoder_pixels, hidden_states)):
                    raise ValueError('Packed connector pixels disagree with the native processor')

        if premerger:
            # Native forward expects one output row per group to undo window order.
            # Carry the four unmerged patch features through that same permutation.
            def retain_groups(features):
                return features.reshape(features.size(0) // 4, 4 * features.size(-1))

            with replace_method(visual.merger, 'forward', retain_groups):
                groups = encode_native(encoder_pixels, encoder_grid_tensor)
            with _stage('connector_premerger_pool'):
                patches = _groups_to_coarse_patches(groups, low_height, low_width, factor)
                coarse_window, _ = visual.get_window_index(grid_thw)
                ordered = window_order(patches, coarse_window)
                output = visual.merger(ordered)[torch.argsort(coarse_window)]
        else:
            with ExitStack() as local:
                if native:
                    gain = .25 if arm == 'connector_native_detail' else -.25
                    audit['within_group_gain'] = gain
                    original_merger = visual.merger.forward

                    def adjust_detail(features):
                        with _stage('connector_native_detail_gain'):
                            adjusted = _gain_inside_merge_group(features, gain)
                        return original_merger(adjusted)

                    local.enter_context(replace_method(visual.merger, 'forward', adjust_detail))
                output = encode_native(encoder_pixels, encoder_grid_tensor)
            if arm == 'connector_sparse_long' or arm == 'connector_dense_mean':
                with _stage('connector_postmerger_geometry'):
                    output = (_repeat_sparse_tokens(output, low_height, low_width)
                              if arm == 'connector_sparse_long' else _pool_dense_tokens(output, low_height, low_width))

        audit['output_tokens'] = output.size(0)
        if audit['output_tokens'] != llm_grid[1] * llm_grid[2] // 4:
            raise ValueError('Connector failed to preserve the specified LLM spatial slots')
        if gate:
            output_for_audit = output.detach()
        return output

    with ExitStack() as stack:
        stack.enter_context(replace_method(engine, 'process_vision_info', process))
        stack.enter_context(replace_method(visual, 'forward', encode))
        yield audit

    if rasters:
        audit['low_rgb_sha256'] = hashlib.sha256(rasters['low'].tobytes()).hexdigest()
        audit['dense_rgb_sha256'] = hashlib.sha256(rasters['dense'].tobytes()).hexdigest()
    if output_for_audit is not None:
        array = output_for_audit.contiguous().view(torch.uint8).cpu().numpy()
        audit['vision_output_sha256'] = hashlib.sha256(array.tobytes()).hexdigest()
