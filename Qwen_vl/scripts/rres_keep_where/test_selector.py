"""Regression checks for one-pass feature extraction and signed action selection."""

import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from . import selector


BOXES = ((0.0, 0.0, .52, .52), (.48, 0.0, 1.0, .52), (0.0, .48, .52, 1.0),
         (.48, .48, 1.0, 1.0), (.24, .24, .76, .76))


class _Detector:
    input_name = "pixels"

    def __init__(self):
        self.session = self
        self.calls = 0

    def run(self, _outputs, inputs):
        tensor = inputs[self.input_name]
        self.calls += 1
        image = np.zeros_like(tensor[:, :1])
        image[:, :, :image.shape[-2] // 3, :image.shape[-1] // 3] = .75
        return [image]


class SelectorTests(unittest.TestCase):
    def test_conditional_single_detector_and_regional_features(self):
        detector = _Detector()
        with patch.object(selector.locator, "Locator", return_value=detector):
            extractor = selector.Extractor()
        image = Image.new("RGB", (480, 640), "red")
        rows = extractor.features(image, "What is written at the top left of the red sign?", BOXES)
        self.assertEqual(detector.calls, 1)
        self.assertEqual(rows.shape, (5, 58))
        self.assertTrue(np.isfinite(rows).all())
        ocr_index = selector.FEATURE_NAMES.index("box_ocr_probability")
        hint_index = selector.FEATURE_NAMES.index("hint_x_overlap")
        color_index = selector.FEATURE_NAMES.index("box_question_color_support")
        self.assertGreater(rows[0, ocr_index], rows[4, ocr_index])
        self.assertGreater(rows[0, hint_index], rows[1, hint_index])
        np.testing.assert_allclose(rows[:, color_index], 1.0)
        rows = extractor.features(image, "Where is the truck?", BOXES)
        self.assertEqual(detector.calls, 1)
        np.testing.assert_array_equal(rows[:, ocr_index], 0.0)

    def test_fit_uses_negative_and_tied_deltas_and_json_roundtrips(self):
        x = np.zeros((36, 5, len(selector.FEATURE_NAMES)))
        y = np.zeros((36, 5))
        for parent in range(len(x)):
            winner, loser = parent % 5, (parent + 1) % 5
            x[parent, winner, 0] = 1.0
            x[parent, loser, 0] = -1.0
            y[parent, winner], y[parent, loser] = .6, -.4
        model = selector.fit(x[:25], y[:25], x[25:], y[25:])
        model = json.loads(json.dumps(model, allow_nan=False))
        self.assertEqual(model["fit_delta_counts"], {"positive": 25, "negative": 25, "tied": 75})
        self.assertEqual(model["threshold"], .10)
        self.assertEqual(model["parameter_count"], 59)
        for parent in range(25, len(x)):
            action = selector.select(model, x[parent])
            predictions = selector.predicted_deltas(model, x[parent])
            self.assertEqual(action, 1 + parent % 5)
            self.assertEqual(action, selector.select_from_deltas(model, predictions))
            self.assertLess(predictions[(parent + 1) % 5], 0.0)

    def test_dev_ties_keep_the_original_thumbnail(self):
        x = np.zeros((7, 5, len(selector.FEATURE_NAMES)))
        model = selector.fit(x[:5], np.full((5, 5), .3), x[5:], np.zeros((2, 5)))
        self.assertIsNone(model["threshold"])
        self.assertEqual(selector.select(model, x[-1]), 0)
        self.assertEqual(selector.select_from_deltas(model | {"threshold": .2}, [.2] * 5), 0)
        self.assertEqual(selector.select_from_deltas(model | {"threshold": .2}, [.3] * 5), 1)


if __name__ == "__main__":
    unittest.main()
