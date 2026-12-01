"""CPU qualification for the blank-border detector and its native-grid plans."""

import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
from qwen_vl_utils import smart_resize

from .geometry import ACTIONS, MIN_PIXELS, MAX_PIXELS, detect_blank_border, plan_geometry


def framed_photo() -> Image.Image:
    image = Image.new("RGB", (448, 336), (252, 247, 249))
    ImageDraw.Draw(image).rectangle((120, 92, 327, 243), fill=(195, 172, 154))
    return image


class BlankGeometryTests(unittest.TestCase):
    def test_near_white_source_borders_and_padding(self):
        image = framed_photo()
        found = detect_blank_border(image)
        self.assertTrue(found["detected"])
        self.assertEqual(found["content_bbox"], [120, 92, 328, 244])
        self.assertEqual(found["padding_xy"], [9, 7])
        self.assertEqual(found["bbox"], [111, 85, 337, 251])
        self.assertGreater(found["removed_fraction"], .12)
        ary = np.asarray(image)
        x0, y0, x1, y1 = found["bbox"]
        outside = np.ones(ary.shape[:2], dtype=bool)
        outside[y0:y1, x0:x1] = False
        self.assertTrue((ary[outside].min(axis=-1) >= 243).all())
        self.assertTrue((np.ptp(ary[outside], axis=-1) <= 10).all())

    def test_thin_near_white_glyph_or_colored_corner_is_retained(self):
        image = framed_photo()
        image.putpixel((447, 4), (242, 242, 242))
        image.putpixel((5, 335), (254, 243, 243))
        found = detect_blank_border(image)
        self.assertEqual(found["content_bbox"], [5, 4, 448, 336])
        self.assertFalse(found["detected"])
        self.assertEqual(found["bbox"], [0, 0, 448, 336])

    def test_one_edge_glyph_and_large_interior_whitespace(self):
        image = Image.new("RGB", (400, 240), (248, 248, 248))
        drawer = ImageDraw.Draw(image)
        drawer.rectangle((50, 80, 75, 130), fill=(30, 30, 30))
        drawer.point((399, 118), fill=(24, 24, 24))
        found = detect_blank_border(image)
        self.assertTrue(found["detected"])
        self.assertEqual(found["bbox"], [42, 75, 400, 136])
        self.assertEqual(image.crop(found["bbox"]).getpixel((200, 12)), (248, 248, 248))
        self.assertEqual(image.crop(found["bbox"]).getpixel((357, 43)), (24, 24, 24))

    def test_all_white_and_unsupported_shapes_fall_back(self):
        image = Image.new("RGB", (400, 240), (243, 243, 243))
        self.assertEqual(detect_blank_border(image)["reason"], "all_blank")
        image = Image.new("RGB", (2000, 10), "white")
        ImageDraw.Draw(image).line((2, 5, 1997, 5), fill=(0, 0, 0))
        self.assertEqual(detect_blank_border(image)["reason"], "unsupported_crop_aspect")
        with patch("scripts.rres_blank_trim.geometry.MAX_SCAN_PIXELS", 100):
            found = detect_blank_border(framed_photo())
        self.assertEqual(found["reason"], "scan_limit")
        self.assertEqual(found["scanned_pixels"], 0)

    def test_opaque_pixel_analysis_requires_native_rgb(self):
        with self.assertRaises(ValueError):
            detect_blank_border(Image.new("RGBA", (30, 40)))

    def test_real_native_grids_and_qualified_adaptive_action(self):
        image = framed_photo()
        plan = plan_geometry(smart_resize, image)
        self.assertEqual(tuple(plan["actions"]), ACTIONS)
        img_w, img_h = image.size
        native_h, native_w = smart_resize(img_h, img_w, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        self.assertEqual(plan["actions"]["rres20"]["requested_k"], (native_h * native_w // 784 + 4) // 5)
        for key, action in plan["actions"].items():
            x0, y0, x1, y1 = action["bbox"]
            h, w = smart_resize(y1 - y0, x1 - x0, factor=28, min_pixels=action["pixels"],
                                max_pixels=action["pixels"])
            self.assertEqual(action["wh"], [w, h], key)
            self.assertEqual(action["actual_k"], w * h // 784, key)
        for key, ref in (("trim106", "uniform106"), ("trim85", "uniform85")):
            found, baseline = plan["actions"][key], plan["actions"][ref]
            self.assertTrue(found["trim_applied"])
            self.assertLessEqual(abs(found["actual_k"] - baseline["actual_k"]), max(4, baseline["actual_k"] * .03))
        self.assertTrue(plan["adaptive_eligible"])
        self.assertEqual(plan["adaptive_action"], "trim85")
        self.assertGreaterEqual(min(plan["sampling_ratio_xy"]), .98)
        self.assertLess(plan["actions"]["trim85"]["actual_k"], plan["actions"]["uniform106"]["actual_k"])

    def test_unmatched_grid_records_rejection_instead_of_a_loose_crop(self):
        image = framed_photo()

        def resize(height, width, **kwargs):
            return smart_resize(height, width, **kwargs) if (width, height) == image.size else (56, 56)

        plan = plan_geometry(resize, image)
        self.assertTrue(plan["trim"]["detected"])
        self.assertEqual(plan["adaptive_action"], "uniform106")
        for arm, ref in (("trim106", "uniform106"), ("trim85", "uniform85")):
            self.assertFalse(plan["actions"][arm]["trim_applied"])
            self.assertEqual(plan["actions"][arm]["fallback_reason"], "no_matched_native_grid")
            self.assertEqual(plan["actions"][arm]["actual_k"], plan["actions"][ref]["actual_k"])
            self.assertEqual(plan["matches"][arm]["closest_k"], 4)

    def test_full_frame_for_nontrimmed_source_and_near_white_only(self):
        image = Image.new("RGB", (1008, 672), (243, 243, 243))
        found = detect_blank_border(image)
        plan = plan_geometry(smart_resize, image, detection=found)
        for trim, reference in (("trim106", "uniform106"), ("trim85", "uniform85")):
            self.assertEqual(plan["actions"][trim]["wh"], plan["actions"][reference]["wh"])
            self.assertEqual(plan["actions"][trim]["bbox"], [0, 0, 1008, 672])
        self.assertFalse(plan["adaptive_eligible"])
        self.assertEqual(plan["adaptive_action"], "uniform106")


if __name__ == "__main__":
    unittest.main()
