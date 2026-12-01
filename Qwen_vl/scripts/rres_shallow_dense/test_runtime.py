"""CPU checks on the author's pinned native visual ingress and complete tiny tower."""

from contextlib import ExitStack
import inspect
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image
import torch

from scripts.hawk_full.variants import Request, StageTimer, request_context
from scripts.rres_repair.common import UPSTREAM

from .runtime import aligned_residual, normalization_table, packed_pixels, shallow_block, window_order


class ShallowDenseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = UPSTREAM / '.runtime/python'
        sys.path.insert(0, str(runtime))
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
        from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel

        if not Path(inspect.getfile(Qwen2_5_VisionTransformerPretrainedModel)).is_relative_to(runtime):
            raise RuntimeError('The tests require the author-pinned Transformers package')
        torch.set_num_threads(1)
        torch.manual_seed(293)
        config = Qwen2_5_VLVisionConfig(depth=3, hidden_size=32, intermediate_size=64,
                                        out_hidden_size=16, num_heads=4, window_size=56,
                                        fullatt_block_indexes=[1])
        config._attn_implementation = 'sdpa'
        cls.vision = Qwen2_5_VisionTransformerPretrainedModel(config).to(torch.bfloat16).eval()
        cls.processor = Qwen2VLImageProcessor()
        cls.table = normalization_table(cls.processor).bfloat16()
        rng = np.random.default_rng(419)
        cls.low = Image.fromarray(rng.integers(0, 256, size=(10*14, 6*14, 3), dtype=np.uint8))
        cls.grid = torch.tensor([[1, 10, 6]])
        cls.native = cls.processor(images=[cls.low], do_resize=False,
                                   return_tensors='pt').pixel_values.bfloat16()

    def test_byte_lut_matches_native_preprocessor_exactly(self):
        self.assertTrue(torch.equal(packed_pixels(self.low, self.table), self.native))

    def test_geometry_against_independent_pixel_loop(self):
        h, w, d = 10, 6, 12
        fine = torch.randn(2*h, 2*w, d)
        coarse = torch.randn(h, w, d)
        low_index, _ = self.vision.get_window_index(self.grid)
        high_index, _ = self.vision.get_window_index(torch.tensor([[1, 2*h, 2*w]]))
        self.assertFalse(torch.equal(low_index, torch.arange(len(low_index))))
        def raster_to_window(t, index):
            H, W, D = t.shape
            ordered = [t[2*i+di, 2*j+dj] for location in index.tolist()
                       for i, j in [divmod(location, W//2)] for di in range(2) for dj in range(2)]
            return torch.stack(ordered)
        fine_window = raster_to_window(fine, high_index)
        coarse_window = raster_to_window(coarse, low_index)
        actual = aligned_residual(coarse_window, 0*fine_window, fine_window, (h, w), 2, low_index, high_index)
        expected = torch.stack([torch.stack([coarse[i, j] + fine[2*i:2*i+2, 2*j:2*j+2].mean((0,1))
                                             for j in range(w)]) for i in range(h)])
        torch.testing.assert_close(actual, raster_to_window(expected, low_index))

    def test_scale_one_reconstructs_stock_and_restores_hooks(self):
        with torch.inference_mode():
            reference = self.vision(self.native, self.grid)
            request = Request('rres20', torch, StageTimer(torch, 'cpu'))
            with request_context(request), shallow_block(self.vision, self.processor, self.table,
                                                       {'low': self.low, 'dense': self.low}, 1, gate=True) as log:
                output = self.vision(self.native, self.grid)
            self.assertTrue(torch.equal(reference, output))
            self.assertTrue(log['identity_block_output_exact'])
            self.assertEqual(log['late_block_patch_counts'], {1: 60, 2: 60})
            self.assertEqual(log['dense_block0_calls'], 1)
            self.assertTrue(torch.equal(reference, self.vision(self.native, self.grid)))

    def test_dense_first_block_matches_full_native_dense_first_block(self):
        dense = self.low.resize((2*self.low.width, 2*self.low.height), Image.Resampling.BICUBIC)
        full = self.processor(images=[dense], do_resize=False, return_tensors='pt')
        captured = {}
        def capture(key):
            def hook(_module, args, result):
                captured[key] = (args[0].clone(), result.clone())
            return hook
        with torch.inference_mode():
            with ExitStack() as stack:
                stack.callback(self.vision.blocks[0].register_forward_hook(capture('reference')).remove)
                self.vision(full.pixel_values.bfloat16(), full.image_grid_thw)
            request = Request('rres20', torch, StageTimer(torch, 'cpu'))
            with request_context(request), ExitStack() as stack:
                log = stack.enter_context(shallow_block(self.vision, self.processor, self.table,
                                                        {'low': self.low, 'dense': dense}, 2, gate=True))
                stack.callback(self.vision.blocks[0].register_forward_hook(capture('coarse')).remove)
                self.vision(self.native, self.grid)
            fine_in, fine_out = captured['reference']
            coarse_in, coarse_out = captured['coarse']
            low_index, _ = self.vision.get_window_index(self.grid)
            high_index, _ = self.vision.get_window_index(full.image_grid_thw)
            expected = aligned_residual(coarse_in, fine_in, fine_out, (10,6), 2, low_index, high_index)
            self.assertTrue(torch.equal(expected, coarse_out))
            self.assertEqual(log['late_block_patch_counts'], {1: 60, 2: 60})
            self.assertEqual(log['dense_grid_thw'], [1,20,12])
            self.assertTrue(log['dense_input_matches_native_processor'])
            self.assertEqual(set(request.timer.milliseconds()), {'shallow_dense_ingress','shallow_dense_block0',
                                                               'shallow_dense_fold'})


if __name__ == '__main__':
    unittest.main()
