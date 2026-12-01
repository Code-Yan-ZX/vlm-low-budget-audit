"""Fixed-budget stroke renderer regression tests."""

import unittest

import numpy as np
from PIL import Image

from scripts.rres_three_probes.strokes import render


class StrokesTest(unittest.TestCase):
    def test_source_aware_and_control_match_energy_and_keep_cell_rgb_sums(self):
        pixels = np.full((160, 216, 3), 100, dtype=np.uint8)
        for x in range(33, 186, 16):
            pixels[20:146, x:x + 3] = 224
            pixels[20:146, x + 5:x + 8] = 40
        pixels[:40, :44] = (60, 105, 140)
        source = Image.fromarray(pixels)
        low = source.resize((54, 40), Image.Resampling.BICUBIC)

        # Reverse weak stock contrast. The source and low-only controls then
        # have genuinely different alignment signals on the support.
        stock = np.asarray(low, dtype=np.int16).copy()
        achromatic = stock.max(axis=-1) - stock.min(axis=-1) <= 42
        stock[achromatic] = 128 + (128 - stock[achromatic]) // 2
        low = Image.fromarray(stock.astype(np.uint8))
        image, details = render(source, low, 'strokes')
        control, control_details = render(source, low, 'stroke_control')
        first = np.asarray(image, dtype=np.int16) - stock
        second = np.asarray(control, dtype=np.int16) - stock

        self.assertGreater(details['applied_pairs'], 0)
        self.assertGreater(details['source_control_different_pairs'], 0)
        self.assertEqual(image.size, low.size)
        self.assertEqual(image.mode, 'RGB')
        self.assertEqual(details['rgb_squared_delta'], control_details['rgb_squared_delta'])
        self.assertEqual(details['rgb_l1_delta'], int(np.abs(first).sum()))
        self.assertEqual(details['rgb_squared_delta'], int(np.square(first).sum()))
        np.testing.assert_array_equal(np.abs(first), np.abs(second))
        self.assertTrue(np.any(first != second))
        for delta in (first, second):
            self.assertFalse(np.any(delta[~achromatic]))
            np.testing.assert_array_equal(delta[..., 0], delta[..., 1])
            np.testing.assert_array_equal(delta[..., 1], delta[..., 2])
            self.assertFalse(np.any(delta.reshape(20, 2, 27, 2, 3).sum(axis=(1, 3))))
        repeated, repeated_details = render(source, low, 'strokes')
        self.assertEqual(repeated.tobytes(), image.tobytes())
        self.assertEqual(repeated_details, details)

    def test_isolated_step_and_flat_rasters_have_no_supported_pairs(self):
        pixels = np.full((64, 72, 3), 50, dtype=np.uint8)
        pixels[:, 36:] = 190
        source = Image.fromarray(pixels)
        stock = source.resize((18, 16), Image.Resampling.BICUBIC)
        result, details = render(source, stock, 'strokes')
        self.assertEqual(result.tobytes(), stock.tobytes())
        self.assertEqual(details['status'], 'no_supported_pairs')
        same, no_compression = render(source, source, 'stroke_control')
        self.assertEqual(same.tobytes(), source.tobytes())
        self.assertEqual(no_compression['status'], 'source_not_larger_on_both_axes')

    def test_invalid_variant_is_rejected(self):
        raster = Image.new('RGB', (5, 6))
        with self.assertRaises(ValueError):
            render(raster, raster, 'other')


if __name__ == '__main__':
    unittest.main()
