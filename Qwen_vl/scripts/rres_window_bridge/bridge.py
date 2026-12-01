"""Repartition one existing Qwen2.5-VL local attention layer on the stock raster."""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from unittest.mock import patch

import torch

from scripts.rres_auto_roi.locator import question_hints


BLOCK = 1
LOCAL_CELLS = 4
PATCHES_PER_CELL = 4
STOCK, HIGH = "rres20", "uniform118"


@dataclass(frozen=True)
class Partition:
    cells: tuple[int, ...]
    lengths: tuple[int, ...]


@dataclass(frozen=True)
class Repartition:
    before: tuple[int, ...]
    after: tuple[int, ...]
    native_lengths: tuple[int, ...]
    shifted_lengths: tuple[int, ...]


def axis_intervals(length, phase=0):
    boundaries = (0, *range(phase or LOCAL_CELLS, length, LOCAL_CELLS), length)
    return tuple(zip(boundaries[:-1], boundaries[1:], strict=True))


def partition(height, width, phase_y=0, phase_x=0, *, reverse_windows=False):
    windows = [tuple(row * width + col for row in range(y0, y1) for col in range(x0, x1))
               for y0, y1 in axis_intervals(height, phase_y) for x0, x1 in axis_intervals(width, phase_x)]
    if reverse_windows:
        windows.reverse()
    return Partition(tuple(cell for window in windows for cell in window),
                     tuple(PATCHES_PER_CELL * len(window) for window in windows))


def eligible(height, width):
    return min(height, width) >= 2 * LOCAL_CELLS and bool(height % LOCAL_CELLS and width % LOCAL_CELLS)


def candidate(item):
    """Retain the strong rule's exact stock RGB and route without images or labels."""
    if not question_hints(item["question"])["text_readout"]:
        return STOCK, None
    time, height, width = item["geometry"][HIGH]["grid"]
    if time != 1 or height % 2 or width % 2:
        raise ValueError("Expected a single Qwen2.5-VL image and a complete merger grid")
    cells_h, cells_w = height // 2, width // 2
    return HIGH, "horizontal" if eligible(cells_h, cells_w) else None


@lru_cache(maxsize=128)
def repartition(height, width, arm):
    if not eligible(height, width):
        raise ValueError("Repartition requires a nonempty terminal short window on both axes")
    phase_y, phase_x = {
        "identity": (0, 0), "horizontal": (0, width % LOCAL_CELLS), "vertical": (height % LOCAL_CELLS, 0),
    }[arm]
    native = partition(height, width)
    changed = partition(height, width, phase_y, phase_x, reverse_windows=arm == "identity")
    if sorted(native.lengths) != sorted(changed.lengths):
        raise ValueError("Every arm must preserve the native attention window size multiset")
    old_slots = {cell: index for index, cell in enumerate(native.cells)}
    before = tuple(PATCHES_PER_CELL * old_slots[cell] + patch_index for cell in changed.cells
                   for patch_index in range(PATCHES_PER_CELL))
    inverse = [0] * len(before)
    for new_slot, old_slot in enumerate(before):
        inverse[old_slot] = new_slot
    return Repartition(before, tuple(inverse), native.lengths, changed.lengths)


def cumulative(lengths):
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    return offsets


@contextmanager
def bridge_attention(vision, grid_thw, arm, *, check_native_layout=False):
    """Call one attention with original patch positions on an unshared model instance."""
    temporal, grid_height, grid_width = grid_thw
    if (temporal != 1 or grid_height % 2 or grid_width % 2 or vision.window_size != 112
            or vision.spatial_merge_size != 2 or vision.patch_size != 14 or BLOCK in vision.fullatt_block_indexes):
        raise ValueError("Unexpected Qwen2.5-VL stock geometry or local attention stage")
    plan = repartition(grid_height // 2, grid_width // 2, arm)
    if check_native_layout:
        stock_cells, stock_cu = vision.get_window_index(torch.tensor([grid_thw], dtype=torch.long))
        observed_cells = tuple(stock_cells.tolist())
        expected_cells = partition(grid_height // 2, grid_width // 2).cells
        if observed_cells != expected_cells or sorted(set(stock_cu)) != cumulative(plan.native_lengths):
            raise ValueError("Independent partition differs from the model's own window order")
    attention = vision.blocks[BLOCK].attn
    forward = attention.forward
    log = {"calls": 0, "vision_calls": 0, "block": BLOCK, "grid_thw": list(grid_thw), "arm": arm,
           "window_count": len(plan.native_lengths), "window_lengths_multiset": sorted(plan.native_lengths),
           "query_key_pairs": sum(length**2 for length in plan.native_lengths)}

    def check_input(_module, args, kwargs):
        pixels = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        actual_grid = kwargs["grid_thw"] if "grid_thw" in kwargs else args[1]
        if (log["vision_calls"] or actual_grid.shape != (1, 3) or actual_grid.tolist() != [list(grid_thw)]
                or pixels.shape[0] != len(plan.before)):
            raise ValueError("Actual visual input differs from the planned one-image stock grid")
        log["vision_calls"] += 1

    def intervened(hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
        if (hidden_states.shape[0] != len(plan.before) or cu_seqlens.numel() != len(plan.native_lengths) + 1
                or rotary_pos_emb is not None or position_embeddings is None or log["calls"]):
            raise ValueError("Expected one stock attention call with explicit per-patch Vision RoPE")
        if check_native_layout and cu_seqlens.tolist() != cumulative(plan.native_lengths):
            raise ValueError("Original Qwen attention cu_seqlens differ from its native window partition")
        log["calls"] += 1
        device = hidden_states.device
        to_shifted = torch.tensor(plan.before, dtype=torch.long, device=device)
        to_native = torch.tensor(plan.after, dtype=torch.long, device=device)
        shifted_offsets = cu_seqlens.new_tensor(cumulative(plan.shifted_lengths))
        shifted_rope = tuple(rope.index_select(0, to_shifted) for rope in position_embeddings)
        if check_native_layout:
            log["exact_physical_rope"] = all(torch.equal(source, shifted.index_select(0, to_native))
                                             for source, shifted in zip(position_embeddings, shifted_rope, strict=True))
            if not log["exact_physical_rope"]:
                raise ValueError("The attention partition changed a patch's physical rotary positions")
        result = forward(hidden_states.index_select(0, to_shifted), cu_seqlens=shifted_offsets,
                         position_embeddings=shifted_rope)
        return result.index_select(0, to_native)

    hook = vision.register_forward_pre_hook(check_input, with_kwargs=True)
    try:
        with patch.object(attention, "forward", new=intervened):
            yield log
    finally:
        hook.remove()
    if log["calls"] != 1 or log["vision_calls"] != 1:
        raise ValueError("The intended Qwen local layer did not receive one intervention")
