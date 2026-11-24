"""One native dense vision block, followed by the stock short R-res path."""

from contextlib import ExitStack, contextmanager
import hashlib
import math
import time

import numpy as np
from PIL import Image
import torch

from scripts.hawk_full.variants import ACTIVE
from scripts.rres_repair.common import MODEL, UPSTREAM


def normalization_table(processor):
    """Evaluate the native processor's pointwise transform at every RGB byte."""
    if not (processor.do_rescale and processor.do_normalize and processor.do_convert_rgb):
        raise ValueError('Expected stock Qwen RGB normalization')
    ramp = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None], (1, 256, 3))
    scaled = processor.rescale(ramp, scale=processor.rescale_factor, input_data_format='channels_last')
    normalized = processor.normalize(scaled, mean=processor.image_mean, std=processor.image_std,
                                     input_data_format='channels_last')
    return torch.from_numpy(normalized[0].T.copy())


def packed_pixels(image, table, patch=14):
    """Normalize on-device and pack in the native 2x2 merger and paired-frame order."""
    width, height = image.size
    if image.mode != 'RGB' or width % (2 * patch) or height % (2 * patch):
        raise ValueError('Expected a merge-aligned RGB still image')
    rgb = torch.from_numpy(np.array(image)).to(device=table.device)
    planes = torch.stack([table[c][rgb[:, :, c].long()] for c in range(3)])
    tiles = planes.reshape(3, height // (2 * patch), 2, patch, width // (2 * patch), 2, patch)
    tiles = tiles.permute(1, 4, 2, 5, 0, 3, 6).unsqueeze(5)
    return tiles.expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(-1, 3 * 2 * patch**2)


def window_order(values, window_index):
    """Order merge-major patch rows exactly as the native visual blocks receive them."""
    return values.reshape(-1, 4, values.shape[-1])[window_index].reshape_as(values)


def aligned_residual(coarse, dense_in, dense_out, low_hw, factor, low_index, high_index):
    """Map dense block updates from their native windows to the corresponding coarse patches."""
    h, w = low_hw
    if factor not in (1, 2) or h % 2 or w % 2 or coarse.shape[0] != h * w:
        raise ValueError('Expected one even coarse grid and scale 1 or 2')
    if dense_in.shape != dense_out.shape or dense_in.shape != (h * w * factor**2, coarse.shape[-1]):
        raise ValueError('Fine and coarse features do not cover the same raster')
    delta = dense_out.float() - dense_in.float()
    groups = delta.reshape(-1, 4, coarse.shape[-1])
    reverse = torch.argsort(high_index)
    if factor == 2:
        # One dense merge group is exactly the four children of a single coarse patch.
        raster = groups.mean(dim=1)[reverse].reshape(h // 2, 2, w // 2, 2, -1)
        coarse_groups = raster.permute(0, 2, 1, 3, 4).reshape(-1, 4, coarse.shape[-1])
    else:
        coarse_groups = groups[reverse]
    update = coarse_groups[low_index].reshape_as(coarse)
    return (coarse.float() + update).to(dtype=coarse.dtype)


@contextmanager
def replace_method(obj, name, replacement):
    original = vars(obj).get(name)
    setattr(obj, name, replacement)
    try:
        yield
    finally:
        if original is None:
            delattr(obj, name)
        else:
            setattr(obj, name, original)


@contextmanager
def shallow_block(vision, processor, table, rasters, factor, *, gate):
    """Substitute only block 0. Its input and returned output both use stock coarse window order."""
    if (vision.training or vision.spatial_merge_unit != 4 or 0 in vision.fullatt_block_indexes
            or vision.spatial_merge_size != 2 or vision.patch_size != 14):
        raise ValueError('Expected a frozen Qwen2.5-VL native local first block')
    block = vision.blocks[0]
    native_block = block.forward
    native_windows = vision.get_window_index
    geometry = {}
    audit = {'dense_block0_calls': 0, 'stock_block0_calls': 0, 'scale': factor,
             'late_block_count': len(vision.blocks) - 1}

    def record_windows(grid_thw):
        result = native_windows(grid_thw)
        if 'coarse_index' in geometry:
            raise ValueError('Expected one coarse vision encoding')
        geometry['coarse_index'] = result[0]
        return result

    def first_block(coarse, *, cu_seqlens, position_embeddings):
        request = ACTIVE.get()
        if request is None or audit['dense_block0_calls'] or 'coarse_index' not in geometry:
            raise RuntimeError('Expected the active first block in a single stock R-res request')
        low, dense = rasters['low'], rasters['dense']
        low_w, low_h = low.size
        h, w = low_h // 14, low_w // 14
        if dense.size != (factor * low_w, factor * low_h) or coarse.shape[0] != h * w:
            raise ValueError('Vision geometry and prepared RGB do not agree')
        grid = [1, h * factor, w * factor]
        audit.update(coarse_grid_thw=[1, h, w], dense_grid_thw=grid)
        # Use CPU integer geometry for the native window/rotary builders, which index in
        # spatial order on CPU. Learned rotary frequencies and block activations stay on GPU.
        with request.timer.stage('shallow_dense_ingress'):
            fine_grid = torch.tensor([grid], dtype=torch.long)
            packed = packed_pixels(dense, table)
            fine = vision.patch_embed(packed)
            fine_index, bounds = native_windows(fine_grid)
            bounds = torch.tensor(bounds, device=coarse.device, dtype=torch.int32).unique_consecutive()
            fine = window_order(fine, fine_index)
            rotary = window_order(vision.rot_pos_emb(fine_grid), fine_index)
            phase = torch.cat((rotary, rotary), dim=-1)
            positions = phase.cos(), phase.sin()
        if gate:
            reference = processor(images=[dense], do_resize=False, return_tensors='pt')
            reference_patches = reference.pixel_values.to(device=packed.device, dtype=packed.dtype)
            matched = reference.image_grid_thw.tolist() == [grid] and torch.equal(packed, reference_patches)
            audit['dense_input_matches_native_processor'] = matched
            if not matched:
                raise ValueError('Packed dense RGB disagrees with the native processor')
            if factor == 1:
                checks = {'identity_patch_and_window_order': torch.equal(fine, coarse),
                          'identity_block_boundaries': torch.equal(bounds, cu_seqlens),
                          'identity_rotary': all(torch.equal(x, y) for x, y in zip(positions, position_embeddings))}
                audit.update(checks)
                if not all(checks.values()):
                    raise ValueError(f'Scale-one ingress differs from the native vision block: {checks}')
        with request.timer.stage('shallow_dense_block0'):
            dense_out = native_block(fine, cu_seqlens=bounds, position_embeddings=positions)
        audit['dense_block0_calls'] += 1
        with request.timer.stage('shallow_dense_fold'):
            output = aligned_residual(coarse, fine, dense_out, (h, w), factor,
                                      geometry['coarse_index'], fine_index)
        if gate and factor == 1:
            audit['identity_block_output_exact'] = torch.equal(output, dense_out)
            if not audit['identity_block_output_exact']:
                raise ValueError('Scale-one residual did not reconstruct the stock block output')
        return output

    with ExitStack() as stack:
        stack.enter_context(replace_method(vision, 'get_window_index', record_windows))
        stack.enter_context(replace_method(block, 'forward', first_block))
        if gate:
            counts = {}
            audit['late_block_patch_counts'] = counts
            def record_late(index):
                def observe(_module, args):
                    if index in counts:
                        raise ValueError(f'Unexpected duplicate coarse block call: {index}')
                    counts[index] = args[0].shape[0]
                return observe
            for index in range(1, len(vision.blocks)):
                hook = vision.blocks[index].register_forward_pre_hook(record_late(index))
                stack.callback(hook.remove)
        yield audit


class Runtime:
    def __init__(self):
        from scripts.hawk_full.engine import Engine
        self.engine = Engine(MODEL, upstream_path=UPSTREAM)
        self.model = self.engine.model
        self.torch = self.engine.torch
        self.vision = self.model.model.visual
        self.processor = self.engine.processor.image_processor
        if len(self.vision.blocks) != 32:
            raise ValueError('Expected the 32-block Qwen2.5-VL-7B vision tower')
        weight = self.vision.patch_embed.proj.weight
        self.table = normalization_table(self.processor).to(device=weight.device, dtype=weight.dtype)
        self.engine.metadata['shallow_dense'] = {
            'input': 'Pillow RGB bicubic 2x of actual stock low RGB',
            'operator': 'coarse projected patches plus aligned mean of first dense local-block updates',
            'late_blocks': '1 through 31 on stock coarse grid',
            'stage_scope': 'GPU stage spans are nested in vision_encoder; PIL resize is on timed request wall',
        }

    def answer(self, item, arm, cap, *, forced=False, identity=False, deadline=None, uniform_pixels=None):
        if arm not in ('stock', 'rres20', 'identity', 'shallow_dense', 'uniform', 'uniform106', 'uniform112'):
            raise ValueError(f'Unsupported shallow dense experiment arm: {arm}')
        if (arm == 'uniform') != (uniform_pixels is not None):
            raise ValueError('Provide exact uniform_pixels only for the uniform control')
        if uniform_pixels is not None and (type(uniform_pixels) is not int or uniform_pixels < 784
                                           or uniform_pixels % 784):
            raise ValueError('Expected a positive multiple of 784 requested pixels')
        factor = {'shallow_dense': 2, 'identity': 1}.get(arm)
        native_process = self.engine.process_vision_info
        view = {'vision_calls': 0}
        rasters = {}

        def process(batch):
            message, = batch[0]
            image, question = message['content']
            if arm in ('uniform106', 'uniform112'):
                ratio = 1.06 if arm == 'uniform106' else 1.12
                pixels = math.ceil(image['min_pixels'] // 784 * ratio) * 784
                image = image | {'min_pixels': pixels, 'max_pixels': pixels}
            images, videos = native_process([[message | {'content': [image, question]}]])
            if not images or len(images) != 1 or videos or images[0].mode != 'RGB':
                raise ValueError('Shallow dense runtime requires one native RGB still image')
            low = images[0]
            rasters['low'] = low
            view['requested_pixels'] = image['min_pixels']
            if factor is not None:
                start = time.perf_counter()
                rasters['dense'] = (low if factor == 1 else
                                    low.resize((2 * low.width, 2 * low.height), Image.Resampling.BICUBIC))
                view['dense_resize_wall_ms'] = (time.perf_counter() - start) * 1000
            return images, videos

        def seen_vision(_module, _args):
            view['vision_calls'] += 1

        with ExitStack() as stack:
            stack.enter_context(replace_method(self.engine, 'process_vision_info', process))
            stack.callback(self.vision.register_forward_pre_hook(seen_vision).remove)
            if factor is not None:
                operator = stack.enter_context(shallow_block(self.vision, self.processor, self.table, rasters,
                                                             factor, gate=identity))
                view['operator'] = operator
            options = (dict(variant='full', min_pixels=uniform_pixels, max_pixels=uniform_pixels)
                       if arm == 'uniform' else dict(variant='rres20'))
            result = self.engine.answer(item['image_path'], item['prompt'], max_new_tokens=cap,
                                        force_length=forced, gate_mode=identity, return_first_logits=identity,
                                        deadline=deadline, **options)
        low = rasters['low']
        view['low_rgb_sha256'] = hashlib.sha256(low.tobytes()).hexdigest()
        view['low_size'] = list(low.size)
        view['delivered_size'] = list(low.size)
        view['delivered_sha256'] = view['low_rgb_sha256']
        coarse_grid = [1, low.height // 14, low.width // 14]
        valid = (view['vision_calls'] == 1 and result['image_grid_thw'] == [coarse_grid]
                 and result['actual_keep_tokens'] == coarse_grid[1] * coarse_grid[2] // 4)
        if factor is not None:
            valid &= operator['coarse_grid_thw'] == coarse_grid and operator['dense_block0_calls'] == 1
            valid &= operator['stock_block0_calls'] == 0
            if identity:
                valid &= list(operator['late_block_patch_counts']) == list(range(1, len(self.vision.blocks)))
                valid &= all(n == coarse_grid[1] * coarse_grid[2] for n in operator['late_block_patch_counts'].values())
                view['dense_rgb_sha256'] = hashlib.sha256(rasters['dense'].tobytes()).hexdigest()
        if not valid:
            raise RuntimeError(f'Unexpected visual encoding or short LLM interface for {item["id"]}/{arm}')
        return result, view
