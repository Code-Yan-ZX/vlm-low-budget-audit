"""CPU checks for matched resolution routing and query-conditioned pooling."""

import math
import unittest

import numpy as np
from PIL import Image

from .selector import GENERIC_QUESTION, Selector, pixel_scores, question_score, roi_tiles, window_boxes


class _StubSemanticSelector(Selector):
    def __init__(self):
        self.calls = []

    def semantic_scores(self, low, boxes, questions):
        self.calls.append((low.size, questions))
        result = np.zeros((len(questions), len(boxes)))
        for row, question in enumerate(questions):
            winning_box = 4 if question == GENERIC_QUESTION else 8 if "right" in question else 0
            result[row, winning_box] = 1
        return result


class SelectorTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(924)
        self.pixels = Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))

    def test_global_matches_scalar_reference_on_rectangular_and_thin_grids(self):
        for low, high in (((56, 84), (84, 112)), ((112, 168), (168, 196)), ((28, 28), (28, 56))):
            with self.subTest(low=low, high=high):
                source = self.pixels.convert("L")
                large = source.resize(high, Image.Resampling.BICUBIC)
                via_low = source.resize(low, Image.Resampling.BICUBIC).resize(high, Image.Resampling.BICUBIC)
                values = []
                for row in range(0, high[1], 28):
                    for column in range(0, high[0], 28):
                        box = (column, row, column + 28, row + 28)
                        a, b = list(large.crop(box).getdata()), list(via_low.crop(box).getdata())
                        values.append(sum(abs(x - y) for x, y in zip(a, b)) / 784)
                top = sorted(values, reverse=True)[:math.ceil(len(values) / 10)]
                result = pixel_scores(self.pixels, low, high)
                self.assertAlmostEqual(result["global_score"], sum(top) / len(top), places=12)
                self.assertEqual(sum(result["tile_mae"], []), values)

    def test_equal_resolution_has_no_residual(self):
        result = pixel_scores(self.pixels, (84, 168), (84, 168))
        self.assertEqual(result["global_score"], 0)

    def test_window_cover_and_thin_roi_support(self):
        shape = (84, 56)
        coverage = np.zeros((shape[1], shape[0]))
        boxes = window_boxes(shape)
        self.assertEqual(len(boxes), 9)
        for x0, y0, x1, y1 in boxes:
            coverage[y0:y1, x0:x1] += 1
        self.assertTrue((coverage >= 1).all())
        self.assertTrue((coverage > 1).any())
        for box in boxes:
            self.assertGreaterEqual(roi_tiles(np.zeros((1, 1)), box, shape).size, 1)

    def test_real_and_sham_pool_identical_map_with_independent_query(self):
        selector = _StubSemanticSelector()
        sizes = ((140, 140), (168, 168))
        both = selector.select(self.pixels, *sizes, "What is written on the right?",
                               mismatched_question=GENERIC_QUESTION)
        alone = selector.select(self.pixels, *sizes, "What is written on the right?")
        opposite = selector.select(self.pixels, *sizes, "What is written on the left?",
                                   mismatched_question=GENERIC_QUESTION)
        self.assertEqual(both["local_score"], alone["local_score"])
        self.assertEqual(both["box"], alone["box"])
        self.assertEqual(both["semantic_scores"], alone["semantic_scores"])
        self.assertEqual(both["control_box"], opposite["control_box"])
        self.assertEqual(both["control_score"], opposite["control_score"])
        self.assertNotEqual(both["box"], opposite["box"])
        self.assertEqual(both["global_score"], pixel_scores(self.pixels, *sizes)["global_score"])

    def test_question_only_score(self):
        for question, expected in (("What is written on the lower sign?", 3),
                                   ("What year did it open?", 2),
                                   ("What color is the item on the right?", 1),
                                   ("Is this daytime?", 0)):
            self.assertEqual(question_score(question), expected)


if __name__ == "__main__":
    unittest.main()
