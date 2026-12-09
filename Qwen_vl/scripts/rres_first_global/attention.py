"""Replace attention connectivity at Qwen2.5-VL's first global vision block."""

from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def first_global_window_mask(visual, *, local):
    """Keep the tower's native order and RoPE while optionally removing cross-window links."""
    block_index, *_ = visual.fullatt_block_indexes
    if block_index != 7:
        raise ValueError(f"Expected Qwen2.5-VL's first global vision block at index 7, got {block_index}")
    receipt = {"block_index": block_index, "local": local, "window_calls": 0, "block_calls": 0}
    original = visual.get_window_index

    def observe(grid):
        index, offsets = original(grid)
        receipt["window_calls"] += 1
        if receipt["window_calls"] != 1 or grid.shape != (1, 3) or grid[0, 0].item() != 1:
            raise ValueError("Expected one native window schedule for one still image")
        receipt["native_window_offsets"] = list(offsets)
        receipt["window_rows"] = index.numel()
        return index, offsets

    def substitute(_module, args, kwargs):
        receipt["block_calls"] += 1
        offsets = kwargs["cu_seqlens"]
        expected = offsets.new_tensor(receipt["native_window_offsets"]).unique_consecutive()
        if (receipt["block_calls"] != 1 or receipt["window_calls"] != 1 or offsets.ndim != 1
                or offsets.numel() != 2 or offsets[0].item() != 0 or expected[0].item() != 0
                or expected[-1].item() != offsets[-1].item() or expected.numel() <= 2):
            raise ValueError("Expected the stock full attention interval and multiple matching local intervals")
        selected = expected if local else offsets
        receipt["stock_global_offsets"] = offsets.tolist()
        receipt["applied_attention_offsets"] = selected.tolist()
        if local:
            return args, {**kwargs, "cu_seqlens": selected}
        return None

    with patch.object(visual, "get_window_index", new=observe), \
            visual.blocks[block_index].attn.register_forward_pre_hook(substitute, with_kwargs=True):
        yield receipt
    if receipt["window_calls"] != 1 or receipt["block_calls"] != 1:
        raise RuntimeError("The stock visual tower did not consume the single first-global mask")
