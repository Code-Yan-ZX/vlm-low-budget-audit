"""Keep the native first-block update while testing a fine-grid supplement."""

from contextlib import ExitStack, contextmanager
import hashlib
import time

from PIL import Image
import torch

from scripts.hawk_full.variants import ACTIVE
from scripts.rres_shallow_dense.runtime import (
    Runtime as ShallowDenseRuntime,
    aligned_residual,
    packed_pixels,
    replace_method,
    window_order,
)


ARMS = ('supplement', 'weak_replace', 'native_gain', 'supplement_zero')
ALPHA = 0.25


def rms(x):
    return x.square().mean().sqrt()


def matched_gain(native, dense):
    """Match per-image RMS across all patch and channel coordinates; zero update stays zero."""
    native_rms, dense_rms = rms(native), rms(dense)
    positive = native_rms > 0
    safe = torch.where(positive, native_rms, 1.)
    return torch.where(positive, dense_rms / safe, 0.)


def apply_update(arm, projected, stock, dense):
    alpha = 0. if arm == 'supplement_zero' else ALPHA
    if arm == 'native_gain':
        native = stock.float() - projected.float()
        scale = matched_gain(native, dense)
        contribution = native * (scale * alpha)
    else:
        contribution = dense * alpha
    base = projected if arm == 'weak_replace' else stock
    return (base.float() + contribution).to(dtype=base.dtype), contribution


def reference_delta(fine_in, fine_out, coarse_hw, coarse_index, fine_index):
    """Gather four fine children for each output patch from their explicit spatial coordinates."""
    h, w = coarse_hw
    device = fine_in.device
    coarse_cells = coarse_index.to(device=device)
    cell_y = coarse_cells.div(w // 2, rounding_mode='floor')
    cell_x = coarse_cells.remainder(w // 2)
    dy = coarse_cells.new_tensor([0, 0, 1, 1])
    dx = coarse_cells.new_tensor([0, 1, 0, 1])
    ys = (cell_y[:, None] * 2 + dy).flatten()
    xs = (cell_x[:, None] * 2 + dx).flatten()
    if ys.numel() != h * w:
        raise ValueError('Reference calculation requires a complete coarse grid')
    inverse = torch.argsort(fine_index).to(device=device)
    patch_addresses = 4 * inverse[ys * w + xs]
    child = torch.arange(4, device=device)
    slices = []
    for start in range(0, h * w, 128):
        ids = patch_addresses[start:start + 128, None] + child
        # FP64 oracle distinguishes the reference from the deployed FP32 calculation.
        updates = fine_out[ids].double() - fine_in[ids].double()
        slices.append(updates.mean(dim=1).float())
    return torch.cat(slices, dim=0)


def capture_reference(arm, projected, stock, dense, reference, output, contribution):
    """Independent high-precision check; tensors here only exist for gate/diagnostic requests."""
    alpha = 0. if arm == 'supplement_zero' else ALPHA
    native = None if stock is None else stock.float() - projected.float()
    stats = {'native_rms': None, 'dense_rms': float(rms(dense)),
             'scaled_injection_rms': float(rms(contribution)), 'cosine': None,
             'native_gain_scale': None, 'native_zero_rms': None}
    if native is not None:
        native_rms = float(rms(native))
        stats.update(native_rms=native_rms, native_zero_rms=native_rms == 0.,
                     native_gain_scale=float(matched_gain(native, dense)))
        if native_rms > 0. and stats['dense_rms'] > 0.:
            stats['cosine'] = float((native * dense).mean()) / (native_rms * stats['dense_rms'])
    if arm == 'native_gain':
        # The matched control in the reference uses an independently accumulated FP64 RMS.
        native64 = stock.double() - projected.double()
        denom = rms(native64)
        scale = rms(reference.double()) / denom if float(denom) > 0. else 0.
        expected = (stock.double() + alpha * scale * native64).to(output.dtype)
    else:
        base = projected if arm == 'weak_replace' else stock
        expected = (base.double() + alpha * reference.double()).to(output.dtype)
    update_error = float((dense - reference).abs().max())
    output_error = float((output.float() - expected.float()).abs().max())
    # A float32 reduction and a double-precision reference may land on opposite
    # sides of a BF16 rounding boundary. Report exact equality and require <=1 ulp.
    if output.dtype != torch.bfloat16:
        raise ValueError('This precision gate requires the pinned BF16 vision tower')
    def ordered_bits(x):
        bits = x.contiguous().view(torch.int16).int()
        magnitude = bits.bitwise_and(0x7fff)
        return torch.where(bits < 0, -magnitude, magnitude)
    within_ulp = bool(torch.isfinite(output).all() & torch.isfinite(expected).all()
                      & ((ordered_bits(output) - ordered_bits(expected)).abs() <= 1).all())
    # Near cancellation a small error in the FP32 gain can span multiple BF16
    # steps around zero. Bound those cases in the units of the terms being added.
    base = projected if arm == 'weak_replace' else stock
    add_scale = base.float().abs() + contribution.abs()
    fp32_tolerance = 1.e-6 + 8 * torch.finfo(torch.float32).eps * add_scale
    numerical_match = bool(torch.isfinite(output).all() & torch.isfinite(expected).all() & (
        ((ordered_bits(output) - ordered_bits(expected)).abs() <= 1) |
        ((output.float() - expected.float()).abs() <= fp32_tolerance)).all())
    passed = bool(torch.allclose(dense, reference, rtol=1.e-5, atol=1.e-6)) and numerical_match
    return {'delta_stats': stats, 'reference_passed': passed,
            'reference_update_max_abs_error': update_error, 'reference_output_max_abs_error': output_error,
            'reference_output_exact': torch.equal(output, expected), 'reference_output_within_one_bf16_ulp': within_ulp}


@contextmanager
def supplement_block(vision, processor, table, rasters, arm, *, capture=False):
    """Replace block 0 for this request and return activations in the stock coarse window order."""
    if arm not in ARMS or (vision.training or vision.spatial_merge_unit != 4 or 0 in vision.fullatt_block_indexes
                          or vision.spatial_merge_size != 2 or vision.patch_size != 14):
        raise ValueError('Expected a valid arm and the frozen local Qwen2.5-VL block 0')
    block = vision.blocks[0]
    native_forward = block.forward
    windows = vision.get_window_index
    geometry = {}
    audit = {'arm': arm, 'alpha': 0. if arm == 'supplement_zero' else ALPHA,
             'dense_block0_calls': 0, 'stock_block0_calls': 0, 'late_block_count': len(vision.blocks) - 1}

    def observe_windows(grid):
        result = windows(grid)
        if 'coarse_index' in geometry:
            raise ValueError('Expected one stock coarse-grid construction')
        geometry['coarse_index'] = result[0]
        return result

    def first_block(projected, *, cu_seqlens, position_embeddings):
        request = ACTIVE.get()
        if request is None or audit['dense_block0_calls'] or 'coarse_index' not in geometry:
            raise RuntimeError('Expected one active native first block')
        low, enlarged = rasters['low'], rasters['dense']
        h, w = low.height // 14, low.width // 14
        if enlarged.size != (2 * low.width, 2 * low.height) or projected.shape[0] != h * w:
            raise ValueError('Fine and coarse raster geometry disagree')
        grid = [1, 2 * h, 2 * w]
        audit.update(coarse_grid_thw=[1, h, w], dense_grid_thw=grid)
        coarse_index = geometry['coarse_index']
        stock = None
        if arm != 'weak_replace':
            with request.timer.stage('supplement_native_block0'):
                stock = native_forward(projected, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings)
            audit['stock_block0_calls'] += 1
        with request.timer.stage('shallow_dense_ingress'):
            fine_grid = torch.tensor([grid], dtype=torch.long)
            packed = packed_pixels(enlarged, table)
            fine = vision.patch_embed(packed)
            fine_index, bounds = windows(fine_grid)
            bounds = torch.tensor(bounds, device=fine.device, dtype=torch.int32).unique_consecutive()
            fine = window_order(fine, fine_index)
            rotary = window_order(vision.rot_pos_emb(fine_grid), fine_index)
            phase = torch.cat((rotary, rotary), dim=-1)
            positions = phase.cos(), phase.sin()
        if capture:
            ref = processor(images=[enlarged], do_resize=False, return_tensors='pt')
            matches = ref.image_grid_thw.tolist() == [grid] and torch.equal(ref.pixel_values.to(packed), packed)
            audit['dense_input_matches_native_processor'] = matches
            if not matches:
                raise ValueError('Fine pixels disagree with the native processor')
            del ref
        with request.timer.stage('shallow_dense_block0'):
            fine_out = native_forward(fine, cu_seqlens=bounds, position_embeddings=positions)
        audit['dense_block0_calls'] += 1
        with request.timer.stage('shallow_dense_fold'):
            # A float32 zero base recovers just the aligned FP32 update from the frozen operator.
            dense = aligned_residual(torch.zeros_like(projected, dtype=torch.float32), fine, fine_out,
                                     (h, w), 2, coarse_index, fine_index)
            output, contribution = apply_update(arm, projected, stock, dense)
        if capture:
            reference = reference_delta(fine, fine_out, (h, w), coarse_index, fine_index)
            checks = capture_reference(arm, projected, stock, dense, reference, output, contribution)
            audit.update(checks)
            if not checks['reference_passed']:
                raise ValueError(f'First block numerical gate failed: {checks}')
            if arm == 'supplement_zero' and not torch.equal(output, stock):
                raise ValueError('Zero supplement differs from native output')
        return output

    with ExitStack() as stack:
        stack.enter_context(replace_method(vision, 'get_window_index', observe_windows))
        stack.enter_context(replace_method(block, 'forward', first_block))
        if capture:
            counts = {}
            audit['late_block_patch_counts'] = counts
            def record_late(index):
                def observe(_module, args):
                    if index in counts:
                        raise ValueError(f'Duplicate vision block {index}')
                    counts[index] = args[0].shape[0]
                return observe
            for index in range(1, len(vision.blocks)):
                stack.callback(vision.blocks[index].register_forward_pre_hook(record_late(index)).remove)
        yield audit


class Runtime(ShallowDenseRuntime):
    def __init__(self):
        super().__init__()
        self.engine.metadata['shallow_supplement'] = {
            'arms': list(ARMS), 'alpha': ALPHA,
            'native_gain': 'match RMS of the aligned fine update per image before scaling; native zero gives zero',
            'reference': 'explicit fine children in FP64; BF16 one-ulp or FP32 additive roundoff allowance',
        }

    def answer(self, item, arm, cap, *, forced=False, identity=False, deadline=None, uniform_pixels=None):
        options = dict(forced=forced, identity=identity, deadline=deadline, uniform_pixels=uniform_pixels)
        if arm not in ARMS:
            return super().answer(item, arm, cap, **options)
        if uniform_pixels is not None:
            raise ValueError('The supplement arms use the stock R-res pixel budget')
        native_process = self.engine.process_vision_info
        rasters = {}
        def process(batch):
            images, videos = native_process(batch)
            if not images or len(images) != 1 or videos or images[0].mode != 'RGB':
                raise ValueError('Expected one native R-res RGB still image')
            low = images[0]
            start = time.perf_counter()
            rasters['low'] = low
            rasters['dense'] = low.resize((2 * low.width, 2 * low.height), Image.Resampling.BICUBIC)
            rasters['resize_ms'] = (time.perf_counter() - start) * 1000
            return images, videos
        with replace_method(self.engine, 'process_vision_info', process):
            with supplement_block(self.vision, self.processor, self.table, rasters, arm, capture=identity) as audit:
                result, view = super().answer(item, 'rres20', cap, **options)
        grid = result['image_grid_thw'][0]
        if (grid != audit['coarse_grid_thw'] or audit['dense_block0_calls'] != 1
                or audit['stock_block0_calls'] != int(arm != 'weak_replace')):
            raise ValueError(f'Unexpected first-block execution for {arm}')
        if identity:
            counts = audit['late_block_patch_counts']
            if list(counts) != list(range(1, len(self.vision.blocks))) or set(counts.values()) != {grid[1] * grid[2]}:
                raise ValueError('The late vision blocks did not receive the stock patch count')
            view['dense_rgb_sha256'] = hashlib.sha256(rasters['dense'].tobytes()).hexdigest()
        view.update(operator=audit, dense_resize_wall_ms=rasters['resize_ms'])
        return result, view
