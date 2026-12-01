"""Regression checks for source-frame anchoring and the CPU detector route."""

import unittest

from PIL import Image

from .locator import Locator, THUMBNAIL_EDGE, _candidate_scores, _decide, question_hints


class LocatorTests(unittest.TestCase):
    def test_non_text_question_skips_detector(self):
        # No native backend is present. Any accidental detector call would fail.
        locator = Locator.__new__(Locator)
        decision = locator.locate(None, "What color is the person's jacket?\nAnswer the question using a single word or phrase.")
        self.assertIsNone(decision["roi"])
        self.assertEqual(decision["reason"], "question_no_text_cue")
        self.assertEqual(decision["detector_calls"], 0)

    def test_question_selects_location_and_answer_field(self):
        hints = question_hints("What number is in the upper left corner?")
        self.assertEqual(hints, {"text_readout": True, "field": "numeric", "x": .14, "y": .14})
        self.assertIsNone(question_hints("What time is it right now?")["x"])
        self.assertTrue(question_hints("How many square meters is the room?")["text_readout"])

    def test_ambiguity_is_resolved_only_by_explicit_anchor(self):
        spans = [{"pixel_box": [30, 30, 50, 40], "confidence": .91, "fill": .8},
                 {"pixel_box": [150, 30, 170, 40], "confidence": .91, "fill": .8}]
        size = (200, 100)
        undirected = _decide(_candidate_scores(spans, size, question_hints("What does the sign say?")))
        self.assertEqual(undirected[:2], (None, "ambiguous_separated_components"))
        for side in ("left", "right"):
            roi, reason, _ = _decide(_candidate_scores(
                spans, size, question_hints(f"What does the sign on the {side} say?")))
            self.assertEqual(reason, "text_component")
            self.assertLess(roi[0], roi[2])
            self.assertTrue(all(0 <= v <= 1 for v in roi))
            self.assertEqual(roi[0] < .5, side == "left")

    def test_pinned_model_has_no_text_proposal_on_blank(self):
        locator = Locator()
        decision = locator.locate(Image.new("RGB", (1000, 500), "white"), "What word is printed?")
        self.assertEqual(locator.metadata["backend"], "CPUExecutionProvider")
        self.assertEqual(decision["detector_calls"], 1)
        self.assertEqual(decision["thumbnail_wh"], [THUMBNAIL_EDGE, THUMBNAIL_EDGE // 2])
        self.assertIsNone(decision["roi"])
        self.assertEqual(decision["reason"], "no_confident_text_component")


if __name__ == "__main__":
    unittest.main()
