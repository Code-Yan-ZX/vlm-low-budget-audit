"""CPU checks against direct stock Qwen and independently constructed known canvases."""
import unittest

import numpy as np
from PIL import Image

from .views import geometry, render


class AspectCanvasTest(unittest.TestCase):
    def setUp(self):
        vals = np.random.default_rng(8427).integers(0, 256, (384, 512, 4), dtype=np.uint8)
        self.color = Image.fromarray(vals[:, :, :3], mode='RGB')
        self.alpha = Image.fromarray(vals, mode='RGBA')

    def test_native_qwen_fetch_matches_stock_for_rgb_and_transparency(self):
        from qwen_vl_utils.vision_process import fetch_image

        for source in (self.color, self.alpha, self.color.convert('L')):
            stock = fetch_image({'image': source, 'resized_width': 504, 'resized_height': 364})
            self.assertEqual(stock.tobytes(), render(source, (504, 364), 'stock').tobytes())

    def test_full_content_and_all_borders_in_both_orientations(self):
        cases = [
            (self.color, (504, 364), 'fit', (484, 363), (10, 0), [10, 0, 10, 1]),
            (self.color, (504, 364), 'area_control', (494, 356), (5, 4), [5, 4, 5, 4]),
            (self.color.transpose(Image.Transpose.TRANSPOSE), (364, 504), 'fit', (363, 484), (0, 10), [0, 10, 1, 10]),
            (self.color.transpose(Image.Transpose.TRANSPOSE), (364, 504), 'area_control', (356, 494), (4, 5), [4, 5, 4, 5]),
        ]
        for source, canvas, arm, content, (left, top), borders in cases:
            with self.subTest(canvas=canvas, arm=arm):
                expected = np.full((canvas[1], canvas[0], 3), 127, dtype=np.uint8)
                resized = np.asarray(source.resize(content, Image.Resampling.BICUBIC))
                expected[top:top+content[1], left:left+content[0]] = resized
                np.testing.assert_array_equal(np.asarray(render(source, canvas, arm)), expected)
                g = geometry(source.size, canvas, arm)
                self.assertEqual(g['content_pixels'], content[0] * content[1])
                self.assertEqual(g['content_box'], [left, top, left+content[0], top+content[1]])
                self.assertEqual(g['pad_ltrb'], borders)

    def test_content_areas_and_ratio(self):
        fit = geometry(self.color.size, (504, 364), 'fit')
        control = geometry(self.color.size, (504, 364), 'area_control')
        x, y = fit['content_wh']
        self.assertEqual(x * 3, y * 4)
        self.assertEqual(control['content_pixels'] - fit['content_pixels'], 172)
        self.assertLess(abs(control['content_pixels']/fit['content_pixels'] - 1.), .001)
        self.assertLess(abs((494/356)/(504/364) - 1.), .0022)
        self.assertEqual((504//28)*(364//28), 234)

    def test_exclude_noneligible_sources_wrong_orientation_and_unknown_arms(self):
        for original, canvas, arm in [
                ((513,384), (504,364), 'fit'), ((0,0), (504,364), 'fit'),
                ((384,512), (504,364), 'area_control'), ((512,384), (504,364), 'other')]:
            with self.assertRaises(ValueError):
                geometry(original, canvas, arm)


if __name__ == '__main__':
    unittest.main()
