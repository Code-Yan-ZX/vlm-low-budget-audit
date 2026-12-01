"""CPU-only controls for the window identity failure; never loads production weights."""
from contextlib import contextmanager
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from scripts.rres_repair.common import UPSTREAM
from scripts.rres_window_bridge.bridge import BLOCK, bridge_attention


@contextmanager
def noop_gather_attention(vision):
    """Same gather/forward/scatter plumbing with stock order and stock windows."""
    attention = vision.blocks[BLOCK].attn
    original = attention.forward
    calls = []

    def forward(hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
        assert rotary_pos_emb is None and position_embeddings is not None
        idx = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        moved = tuple(x.index_select(0, idx) for x in position_embeddings)
        calls.append(1)
        out = original(hidden_states.index_select(0, idx), cu_seqlens=cu_seqlens.clone(),
                       position_embeddings=moved)
        return out.index_select(0, idx)

    with patch.object(attention, 'forward', new=forward):
        yield calls


def run_tower(vision, patches, grid):
    blocks = {}
    handles = []
    try:
        for i, block in enumerate(vision.blocks):
            def record(_module, _args, output, i=i):
                blocks[i] = output.detach().clone()
            handles.append(block.register_forward_hook(record))
        out = vision(patches, torch.tensor([grid])).detach().clone()
    finally:
        for handle in handles:
            handle.remove()
    return out, blocks


class CpuIdentityDiagnostics(unittest.TestCase):
    def test_baseline_noop_reverse_and_restoration(self):
        runtime = UPSTREAM / '.runtime/python'
        sys.path.insert(0, str(runtime))
        from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
        import inspect
        self.assertTrue(Path(inspect.getfile(Qwen2_5_VisionTransformerPretrainedModel)).is_relative_to(runtime))
        torch.set_num_threads(1)
        torch.manual_seed(319)
        grid = [1, 20, 18]
        with torch.inference_mode():
            for backend in ('eager', 'sdpa'):
                with self.subTest(backend=backend):
                    cfg = Qwen2_5_VLVisionConfig(depth=4, hidden_size=32, intermediate_size=64,
                        out_hidden_size=16, num_heads=4, window_size=112, fullatt_block_indexes=[3])
                    cfg._attn_implementation = backend
                    vision = Qwen2_5_VisionTransformerPretrainedModel(cfg).to(torch.bfloat16).eval()
                    patches = torch.randn(grid[1] * grid[2], 3 * 2 * 14 * 14).bfloat16()
                    native_forward = vision.blocks[BLOCK].attn.forward
                    stock, stock_layers = run_tower(vision, patches, grid)
                    with noop_gather_attention(vision) as calls:
                        noop, noop_layers = run_tower(vision, patches, grid)
                    self.assertEqual(calls, [1])
                    self.assertEqual(vision.blocks[BLOCK].attn.forward, native_forward)
                    with bridge_attention(vision, grid, 'identity', check_native_layout=True) as trace:
                        reverse, reverse_layers = run_tower(vision, patches, grid)
                    self.assertEqual(trace['calls'], 1)
                    self.assertEqual(vision.blocks[BLOCK].attn.forward, native_forward)
                    restore, restore_layers = run_tower(vision, patches, grid)
                    for name, out, layers in [('noop', noop, noop_layers), ('reverse', reverse, reverse_layers),
                                              ('restore', restore, restore_layers)]:
                        for idx in range(4):
                            diff = (stock_layers[idx].float() - layers[idx].float()).abs().max().item()
                            print(f'{backend} {name} block={idx} max_abs={diff}', flush=True)
                            self.assertTrue(torch.equal(stock_layers[idx], layers[idx]), (backend, name, idx, diff))
                        self.assertTrue(torch.equal(stock, out), (backend, name))


if __name__ == '__main__':
    unittest.main()
