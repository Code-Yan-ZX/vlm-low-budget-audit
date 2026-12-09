"""Guard same-prefix output and distinct-grid invalidation on tiny native BF16 Qwen."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import torch

from scripts.rres_budget_replay.image_prefix_cache import ImagePrefixCache
from scripts.rres_budget_replay.byte_limited_vision_cache import ByteLimitedVisionCache
from scripts.rres_budget_replay.test_shared_cache import TinyEngine


class ImagePrefixTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(227)
        self.engine = TinyEngine()
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.image = Path(temporary.name) / "photo.png"
        image = Image.new("RGB", (112, 84))
        image.putdata([(10 + x % 130, 25 + y % 160, (x * y + 21) % 256)
                       for y in range(84) for x in range(112)])
        image.save(self.image)

    def test_suffix_reference_and_resident_storage(self):
        questions = ("label in the centre?", "different long question about the top row?",
                     "same event with new suffix?", "and a distinct grid?", "recall the first grid after eviction?")
        sizes = ((84, 84), (84, 84), (84, 84), (112, 84), (84, 84))
        references = [self.engine.answer(self.image, question, size=size)
                      for question, size in zip(questions, sizes, strict=True)]
        with ImagePrefixCache(self.engine) as cache:
            for i, (question, size) in enumerate(zip(questions, sizes, strict=True)):
                with cache.request(keep_for_next=i < len(questions) - 1) as trace:
                    output = self.engine.answer(self.image, question, size=size)
                warm = i in (1, 2)
                self.assertEqual(trace["prefix_hit"], warm)
                self.assertEqual(trace["vision_encoder_calls"], int(not warm))
                self.assertEqual(output["tokens"], references[i]["tokens"])
                self.assertEqual(output["language"][0]["prior_cache_length"], trace["prefix_tokens"] if warm else 0)
                self.assertTrue(trace["exact_prefill_positions"])
                for a, b in zip(output["logits"], references[i]["logits"], strict=True):
                    torch.testing.assert_close(a[:, -1].float(), b[:, -1].float(), rtol=0, atol=0.015625)
                if i == 0:
                    retained = [t.clone() for layer in cache.entry.layers for t in layer]
                if warm:
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(
                        retained, [t for layer in cache.entry.layers for t in layer], strict=True)))
            self.assertEqual(cache.retained_bytes, 0)

    def test_different_question_prefix_is_a_cold_request_even_on_same_image(self):
        different = "now the template places the image elsewhere"
        reference = self.engine.answer(self.image, different, size=(84, 84))
        with ImagePrefixCache(self.engine) as cache:
            with cache.request(keep_for_next=True):
                self.engine.answer(self.image, "short", size=(84, 84))
            with cache.request(keep_for_next=False) as trace:
                actual = self.engine.answer(self.image, different, size=(84, 84))
            self.assertFalse(trace["prefix_hit"])
            self.assertEqual(actual["tokens"], reference["tokens"])
        self.assertEqual(cache.retained_bytes, 0)

    def test_equal_byte_budget_can_retain_both_actual_grids(self):
        low, high = (84, 84), (112, 84)
        question = "How large is the first object?"
        sizes = {}
        for shape in (low, high):
            with ImagePrefixCache(self.engine) as cache:
                with cache.request(keep_for_next=True):
                    self.engine.answer(self.image, question, size=shape)
                sizes[shape] = cache.retained_bytes
        cold = self.engine.answer(self.image, question, size=high)
        for budget, expected_hit in ((max(sizes.values()), False), (sum(sizes.values()), True)):
            with self.subTest(budget=budget), ImagePrefixCache(self.engine, max_grids=2, byte_budget=budget) as cache:
                for shape in (high, low):
                    with cache.request(keep_for_next=True) as trace:
                        self.engine.answer(self.image, question, size=shape)
                    self.assertFalse(trace["prefix_hit"])
                    self.assertLessEqual(cache.retained_bytes, budget)
                with cache.request(keep_for_next=False) as trace:
                    observed = self.engine.answer(self.image, question, size=high)
                self.assertEqual(trace["prefix_hit"], expected_hit)
                self.assertEqual(observed["tokens"], cold["tokens"])
                self.assertLessEqual(cache.peak_bytes, budget)
                self.assertEqual(cache.retained_bytes, 0)

    def test_exact_cold_vision_can_bypass_admission(self):
        low, high = (84, 84), (112, 84)
        question = "Read the display"
        sizes = {}
        for shape in (low, high):
            with ByteLimitedVisionCache(self.engine, byte_budget=10_000) as cache:
                with cache.request(keep_for_next=True):
                    self.engine.answer(self.image, question, size=shape)
                sizes[shape] = cache.retained_bytes
        for budget, admit_low in ((max(sizes.values()), False), (sum(sizes.values()), True)):
            with ByteLimitedVisionCache(self.engine, byte_budget=budget) as cache:
                for shape, admit in ((high, True), (low, admit_low)):
                    with cache.request(keep_for_next=True, admit=admit) as trace:
                        self.engine.answer(self.image, question, size=shape)
                    self.assertEqual(trace["vision_encoder_calls"], 1)
                self.assertEqual(cache.retained_bytes, sum(sizes.values()) if admit_low else sizes[high])
                with cache.request(keep_for_next=True, admit=False) as trace:
                    self.engine.answer(self.image, question, size=high)
                self.assertTrue(trace["cache_hit"])
                self.assertGreater(cache.retained_bytes, 0)
                self.assertLessEqual(cache.peak_bytes, budget)


if __name__ == "__main__":
    unittest.main()
