"""Method-specific CPU checks using a complete pinned tiny BF16 vision tower."""

from contextlib import ExitStack
import unittest

from PIL import Image
import torch

from scripts.hawk_full.variants import Request, StageTimer, request_context
from scripts.rres_shallow_dense import test_runtime as original
from .runtime import ALPHA, ARMS, apply_update, rms, supplement_block


class SupplementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original.ShallowDenseTest.setUpClass()
        cls.fixture = original.ShallowDenseTest

    def test_four_formulas_and_zero_native_rms(self):
        projected = torch.tensor([[2., 4.], [-2., 0.]], dtype=torch.bfloat16)
        native = torch.tensor([[1., 0.], [0., 1.]])
        dense = torch.tensor([[0., -2.], [2., 0.]])
        stock = projected.float() + native
        expected = {'supplement': stock + 0.25 * dense, 'weak_replace': projected + 0.25 * dense,
                    'native_gain': stock + 0.5 * native, 'supplement_zero': stock}
        for arm, target in expected.items():
            result, contribution = apply_update(arm, projected, stock.bfloat16(), dense)
            self.assertTrue(torch.equal(result, target.bfloat16()))
            if arm == 'native_gain':
                self.assertEqual(float(rms(contribution)), ALPHA * float(rms(dense)))
        zero, inc = apply_update('native_gain', projected, projected, dense)
        self.assertTrue(torch.equal(projected, zero))
        self.assertEqual(float(inc.abs().max()), 0.)

    def test_complete_tower_with_independent_native_forward_inputs_and_outputs(self):
        f = self.fixture
        dense = f.low.resize((2 * f.low.width, 2 * f.low.height), Image.Resampling.BICUBIC)
        dense_packet = f.processor(images=[dense], return_tensors='pt', do_resize=False)
        tapped = {}
        def capture(label):
            def hook(_module, args, result):
                tapped[label] = (args[0].clone(), result.clone())
            return hook
        with torch.inference_mode():
            with ExitStack() as stack:
                stack.callback(f.vision.blocks[0].register_forward_hook(capture('low')).remove)
                native_output = f.vision(f.native, f.grid)
            with ExitStack() as stack:
                stack.callback(f.vision.blocks[0].register_forward_hook(capture('dense')).remove)
                f.vision(dense_packet.pixel_values.bfloat16(), dense_packet.image_grid_thw)
            low, stock = tapped['low']
            fi, fo = tapped['dense']
            low_idx, _ = f.vision.get_window_index(f.grid)
            high_idx, _ = f.vision.get_window_index(dense_packet.image_grid_thw)
            # Rebuild a raster in merger order and average the four children explicitly.
            groups = (fo.double() - fi.double()).reshape(-1, 4, fo.shape[1])[high_idx.argsort()]
            raster = groups.mean(dim=1).reshape(10, 6, -1)
            indices = [(2*(i//3)+a, 2*(i%3)+b) for i in low_idx.tolist() for a in (0,1) for b in (0,1)]
            pooled = torch.stack([raster[y, x] for y, x in indices])
            native = stock.double() - low.double()
            references = {
                'supplement': stock.double() + .25 * pooled,
                'weak_replace': low.double() + .25 * pooled,
                'native_gain': stock.double() + .25 * (rms(pooled) / rms(native)) * native,
                'supplement_zero': stock.double(),
            }
            for arm in ARMS:
                with self.subTest(arm=arm), ExitStack() as stack:
                    request = Request('rres20', torch, StageTimer(torch, 'cpu'))
                    stack.enter_context(request_context(request))
                    audit = stack.enter_context(supplement_block(f.vision, f.processor, f.table,
                                                 {'low': f.low, 'dense': dense}, arm, capture=True))
                    stack.callback(f.vision.blocks[0].register_forward_hook(capture('proposed')).remove)
                    output = f.vision(f.native, f.grid)
                    self.assertTrue(torch.equal(tapped['proposed'][1], references[arm].bfloat16()))
                    self.assertTrue(audit['reference_passed'] and audit['dense_input_matches_native_processor'])
                    self.assertEqual(audit['dense_block0_calls'], 1)
                    self.assertEqual(audit['stock_block0_calls'], int(arm != 'weak_replace'))
                    self.assertEqual(audit['late_block_patch_counts'], {1: 60, 2: 60})
                    if arm == 'supplement_zero':
                        self.assertTrue(torch.equal(output, native_output))
                    if arm in ('native_gain', 'supplement'):
                        self.assertAlmostEqual(audit['delta_stats']['scaled_injection_rms'],
                                               .25 * audit['delta_stats']['dense_rms'], places=6)
            self.assertTrue(torch.equal(f.vision(f.native, f.grid), native_output))

    def test_formal_path_omits_extra_diagnostics(self):
        f = self.fixture
        dense = f.low.resize((2 * f.low.width, 2 * f.low.height), Image.Resampling.BICUBIC)
        with torch.inference_mode(), request_context(Request('rres20', torch, StageTimer(torch, 'cpu'))):
            with supplement_block(f.vision, f.processor, f.table, {'low': f.low, 'dense': dense},
                                  'supplement', capture=False) as audit:
                f.vision(f.native, f.grid)
        self.assertNotIn('delta_stats', audit)
        self.assertNotIn('late_block_patch_counts', audit)
        self.assertNotIn('reference_passed', audit)


if __name__ == '__main__':
    unittest.main()
