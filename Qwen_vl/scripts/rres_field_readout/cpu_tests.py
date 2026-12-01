"""CPU qualification checks for the R-res field localization math."""

import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb

from .localize import CaptureInputs, attention_row, select_window


class LocalizationTests(unittest.TestCase):
    def test_grouped_attention_matches_repeated_heads_after_native_mrope(self):
        rng = torch.Generator().manual_seed(2804)
        attn = SimpleNamespace(num_heads=28, num_key_value_heads=4, num_key_value_groups=7,
                               head_dim=128, rope_scaling={"mrope_section": [16, 24, 24]})
        q = torch.randn((1, 1, 28 * 128), generator=rng).bfloat16()
        keys = torch.randn((1, 4, 83, 128), generator=rng).bfloat16()
        keys = keys[:, :, 3:72]
        angle = torch.randn((3, 1, 1, 128), generator=rng)
        cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
        found = attention_row(q, keys, cos, sin, attn, apply_multimodal_rotary_pos_emb)
        row = q.reshape(1, 28, 1, 128)
        row, _ = apply_multimodal_rotary_pos_emb(row, row, cos, sin, [16, 24, 24])
        repeated = keys.repeat_interleave(7, dim=1).float()
        logits = torch.einsum("bhqd,bhkd->bhqk", row.float(), repeated) / math.sqrt(128)
        expected = logits.softmax(-1).mean(dim=1)[0, 0]
        torch.testing.assert_close(found, expected, atol=2e-7, rtol=2e-6)
        self.assertAlmostEqual(float(found.sum()), 1.0, places=6)

    def test_window_matches_brute_force(self):
        rng = np.random.default_rng(144)
        for shape in ((20, 41), (28, 12), (1, 12), (1, 1), (5, 1)):
            with self.subTest(shape=shape):
                heat = rng.uniform(size=shape)
                heat /= heat.sum()
                rows, columns = shape
                source_width, source_height = 987, 583
                actual = select_window(heat, (source_width, source_height))
                height, width = min(rows, max(2, round(rows * .18))), min(columns, max(2, round(columns * .30)))
                candidates = {(r, c): heat[r:r+height, c:c+width].sum()
                              for r in range(rows - height + 1) for c in range(columns - width + 1)}
                r, c = max(candidates, key=candidates.get)
                best = candidates[r, c]
                runnerup = max((mass for (rr, cc), mass in candidates.items()
                                if abs(rr - r) >= height or abs(cc - c) >= width), default=0)
                self.assertAlmostEqual(actual["window_mass"], best)
                self.assertAlmostEqual(actual["disjoint_runnerup_mass"], runnerup)
                self.assertEqual(actual["proposed_box"], [
                    math.floor(c * source_width / columns), math.floor(r * source_height / rows),
                    math.ceil((c + width) * source_width / columns), math.ceil((r + height) * source_height / rows)])

    def test_competing_year_boxes_and_diffuse_abstain(self):
        flat = np.ones((16, 20), dtype=np.float64) / 320
        self.assertEqual(select_window(flat, (800, 640))["reason"], "diffuse")
        paired = np.zeros((16, 20), dtype=np.float64)
        paired[2:5, 3:9] = 1
        paired[10:13, 12:18] = 1
        paired /= paired.sum()
        self.assertEqual(select_window(paired, (800, 640))["reason"], "competing_region")
        paired[10:] *= 0.1
        paired /= paired.sum()
        self.assertEqual(select_window(paired, (800, 640))["box"], [120, 80, 360, 200])

    def test_capture_input_preserves_stock_batch_and_native_row_major_span(self):
        batch = SimpleNamespace(input_ids=torch.tensor([[1, 9, 9, 9, 9, 9, 9, 2, 3]]),
                                image_grid_thw=torch.tensor([[1, 4, 6]]))
        wrapped = CaptureInputs(lambda **_: batch, image_token=9)
        self.assertIs(wrapped(text=["anything"]), batch)
        self.assertEqual(wrapped.span, (slice(1, 7), (2, 3)))


if __name__ == "__main__":
    unittest.main()
