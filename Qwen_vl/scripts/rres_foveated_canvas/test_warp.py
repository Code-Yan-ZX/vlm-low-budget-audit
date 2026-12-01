"""Regression checks for fixed canvas geometry and stock resize identity."""

import unittest

from PIL import Image

from .warp import OUTSIDE_FLOOR, plan, render


class WarpTests(unittest.TestCase):
    def test_unit_gain_is_stock_identity(self):
        image = Image.linear_gradient("L").convert("RGB")
        size = (504, 364)
        expected = image.resize(size, resample=Image.Resampling.BICUBIC)
        warped = render(image, plan((0.13, 0.09, 0.71, 0.66), size, gain=1.0))
        self.assertEqual(warped.tobytes(), expected.tobytes())

    def test_edge_and_interior_boxes_receive_same_inner_allocation(self):
        size = (504, 364)
        edge = plan((0.0, 0.0, 0.78, 0.63), size)
        middle = plan((0.11, 0.27, 0.89, 0.90), size)
        for key in ("x", "y"):
            self.assertEqual(edge["axes"][key]["box_pixels"], middle["axes"][key]["box_pixels"])
            self.assertEqual(edge["axes"][key]["destination_edges"][1], 0)
            for result in (edge, middle):
                self.assertLessEqual(result["axes"][key]["inner_gain"], 1.6 + 1e-12)
                for gain in result["axes"][key]["outside_gains"]:
                    if gain is not None:
                        self.assertGreaterEqual(gain + 1e-12, OUTSIDE_FLOOR)

    def test_tiles_fill_canvas_even_when_one_axis_needs_no_warp(self):
        image = Image.new("RGB", (237, 299), (62, 170, 128))
        size = (480, 364)
        for box in ((0.14, 0.18, 0.32, 0.25), (0.0, 0.18, 1.0, 0.25), (0.8, 0.18, 1.0, 1.0)):
            canvas = render(image, plan(box, size))
            self.assertEqual(canvas.mode, "RGB")
            self.assertEqual(canvas.size, size)
            self.assertEqual(canvas.tobytes(), Image.new("RGB", size, (62, 170, 128)).tobytes())

    def test_selection_really_receives_more_spatial_samples(self):
        image = Image.new("RGB", (100, 100), (255, 0, 0))
        image.paste((0, 0, 255), (30, 40, 50, 60))
        mapping = plan((0.3, 0.4, 0.5, 0.6), (100, 100))
        canvas = render(image, mapping)
        x0, x1 = mapping["axes"]["x"]["destination_edges"][1:3]
        y0, y1 = mapping["axes"]["y"]["destination_edges"][1:3]
        self.assertEqual((x1 - x0, y1 - y0), (32, 32))
        self.assertEqual(canvas.getpixel(((x0 + x1) // 2, (y0 + y1) // 2)), (0, 0, 255))
        self.assertEqual(canvas.getpixel((99, 99)), (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
