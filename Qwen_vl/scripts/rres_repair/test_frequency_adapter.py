"""CPU-only checks, including exact ordering against the installed processor."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch
from torch import nn

try:
    from .frequency_adapter import (FrequencyAdapter, ProcessorConfig, attach_frequency_adapter,
                                    haar2d, inverse_haar2d, open_rgb, pack_image, prepare_bands)
except ImportError:
    from frequency_adapter import (FrequencyAdapter, ProcessorConfig, attach_frequency_adapter,
                                   haar2d, inverse_haar2d, open_rgb, pack_image, prepare_bands)


class _PatchEmbed(nn.Module):
    def __init__(self, width: int = 7):
        super().__init__()
        self.embed_dim = width
        self.proj = nn.Linear(1176, width, bias=False)

    def forward(self, values):
        return self.proj(values.to(dtype=self.proj.weight.dtype))


class _Visual(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = _PatchEmbed()

    def forward(self, hidden_states, grid_thw):
        return self.patch_embed(hidden_states)


class FrequencyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="rres_frequency_cpu_")
        self.root = Path(self.tmp.name)
        self.rgb = np.random.default_rng(13).integers(0, 256, (91, 137, 3), dtype=np.uint8)
        self.path = self.root / "source.png"
        Image.fromarray(self.rgb).save(self.path)
        self.grid = (1, 4, 6)

    def tearDown(self):
        self.tmp.cleanup()

    def test_native_processor_order_and_normalization(self):
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
        processor = Qwen2VLImageProcessor()
        config = ProcessorConfig.from_processor(processor)
        image = open_rgb(self.path).resize((84, 56), resample=processor.resample)
        native = processor.preprocess(images=image, do_resize=False, return_tensors="np")
        actual = prepare_bands(self.path, self.grid, processor, mode="lowpass")
        self.assertTrue(np.array_equal(native["image_grid_thw"], [self.grid]))
        self.assertEqual(actual.values.shape, (24, 3528))
        for block in actual.values.numpy().reshape(24, 3, 1176).transpose(1, 0, 2):
            self.assertTrue(np.array_equal(block, native["pixel_values"]))
        self.assertEqual(config.raw_patch_dim, 1176)

    def test_explicit_temporal_merge_order(self):
        config = ProcessorConfig(patch_size=2, merge_size=2, temporal_patch_size=2)
        image = np.arange(3 * 8 * 12, dtype=np.float32).reshape(3, 8, 12)
        packed = pack_image(image, self.grid, config)
        expected = []
        for parent_y in range(2):
            for parent_x in range(3):
                for child_y in range(2):
                    for child_x in range(2):
                        y, x = (parent_y * 2 + child_y) * 2, (parent_x * 2 + child_x) * 2
                        crop = image[:, y:y+2, x:x+2]
                        expected.append(np.repeat(crop[:, None], 2, axis=1).reshape(-1))
        np.testing.assert_array_equal(packed, np.stack(expected))

    def test_haar_reconstruction_and_signed_orientation(self):
        image = np.random.default_rng(19).normal(size=(3, 16, 22)).astype(np.float32)
        components = haar2d(image)
        np.testing.assert_allclose(inverse_haar2d(*components), image, atol=3e-7, rtol=2e-6)
        a = np.array([[1, -1], [1, -1]], dtype=np.float32)
        ll, h, v, d = haar2d(a)
        self.assertEqual((float(ll[0, 0]), float(h[0, 0]), float(v[0, 0]), float(d[0, 0])), (0, 2, 0, 0))
        self.assertEqual(float(haar2d(-a)[1][0, 0]), -2)
        for detail in haar2d(np.ones((3, 8, 12), dtype=np.float32))[1:]:
            np.testing.assert_array_equal(detail, 0)

    def test_rgba_white_matches_qwen(self):
        from qwen_vl_utils.vision_process import to_rgb
        rgba = np.random.default_rng(9).integers(0, 256, (63, 81, 4), dtype=np.uint8)
        rgba[0, 0] = (0, 0, 0, 0)
        path = self.root / "alpha.png"
        Image.fromarray(rgba, mode="RGBA").save(path)
        with Image.open(path) as source:
            np.testing.assert_array_equal(np.asarray(open_rgb(path)), np.asarray(to_rgb(source)))
        np.testing.assert_array_equal(np.asarray(open_rgb(path))[0, 0], (255, 255, 255))

    def test_same_grid_count_dimension_and_band_values(self):
        config = ProcessorConfig()
        high = prepare_bands(self.path, torch.tensor([self.grid]), config)
        low = prepare_bands(self.path, self.grid, config, mode="lowpass")
        self.assertEqual(high.grid_thw, low.grid_thw)
        self.assertEqual(high.values.shape, low.values.shape)
        self.assertEqual(high.values.dtype, torch.float32)
        self.assertEqual(high.values.device.type, "cpu")
        self.assertEqual(high.metadata["sampled_size_hw"], [112, 168])
        self.assertTrue(torch.isfinite(high.values).all())
        self.assertTrue((high.values < 0).any())
        self.assertTrue((high.values > 0).any())
        self.assertFalse(torch.equal(high.values, low.values))
        with self.assertRaises(ValueError):
            prepare_bands(self.path, (2, 4, 6))
        with self.assertRaises(ValueError):
            prepare_bands(self.path, (1, 3, 6))
        with self.assertRaises(ValueError):
            prepare_bands(self.path, self.grid, mode="unknown")

    def test_zero_initialization_gradient_and_equal_parameter_counts(self):
        torch.manual_seed(11)
        adapter = FrequencyAdapter(hidden_dim=7)
        other = FrequencyAdapter(hidden_dim=7)
        self.assertEqual(sum(p.numel() for p in adapter.parameters()), 16 * (3528 + 7))
        self.assertEqual(sum(p.numel() for p in adapter.parameters()), sum(p.numel() for p in other.parameters()))
        features = prepare_bands(self.path, self.grid).values
        output = adapter(features)
        self.assertTrue(torch.equal(output, torch.zeros_like(output)))
        target = torch.randn_like(output)
        (output - target).square().mean().backward()
        self.assertGreater(adapter.up.weight.grad.abs().sum().item(), 0)
        self.assertEqual(adapter.down.weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            adapter.up.weight.add_(adapter.up.weight.grad, alpha=-.1)
        adapter.zero_grad(set_to_none=True)
        adapter(features).square().mean().backward()
        self.assertGreater(adapter.down.weight.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(adapter.down.weight.grad).all())

    def test_hook_scoping_exact_identity_dtype_and_training(self):
        visual = nn.Module()
        visual.patch_embed = _PatchEmbed()
        visual.requires_grad_(False)
        adapter = FrequencyAdapter(hidden_dim=7)
        handle = attach_frequency_adapter(visual, adapter)
        pixels = torch.randn(24, 1176)
        baseline = visual.patch_embed(pixels)
        with mock.patch.object(Image, "open", wraps=Image.open) as opening:
            with handle.activate(self.path, self.grid) as diagnostic:
                self.assertEqual(opening.call_count, 0)
                actual = visual.patch_embed(pixels)
                self.assertEqual(opening.call_count, 1)
            self.assertEqual(diagnostic["patch_embed_calls"], 1)
        self.assertTrue(torch.equal(actual, baseline))
        self.assertTrue(actual.requires_grad)
        actual.square().sum().backward()
        self.assertIsNone(visual.patch_embed.proj.weight.grad)
        self.assertGreater(adapter.up.weight.grad.abs().sum().item(), 0)
        prepared = prepare_bands(self.path, self.grid, mode="lowpass")
        with handle.activate_prepared(prepared):
            self.assertTrue(torch.equal(visual.patch_embed(pixels), baseline))
        self.assertTrue(torch.equal(visual.patch_embed(pixels), baseline))
        with self.assertRaises(ValueError):
            with handle.activate(self.path, self.grid):
                visual.patch_embed(pixels[:20])
        handle.remove()

    def test_hook_rejects_repeated_or_missing_encode(self):
        visual = nn.Module()
        visual.patch_embed = _PatchEmbed()
        handle = attach_frequency_adapter(visual, FrequencyAdapter(hidden_dim=7))
        with self.assertRaises(RuntimeError):
            with handle.activate(self.path, self.grid):
                pass
        with self.assertRaises(RuntimeError):
            with handle.activate(self.path, self.grid):
                visual.patch_embed(torch.randn(24, 1176))
                visual.patch_embed(torch.randn(24, 1176))
        handle.remove()

    def test_observe_native_grid_without_external_image_read_bfloat16(self):
        visual = _Visual().to(dtype=torch.bfloat16)
        visual.requires_grad_(False)
        adapter = FrequencyAdapter(hidden_dim=7)
        handle = attach_frequency_adapter(visual, adapter)
        pixels = torch.randn(24, 1176)
        grid = torch.tensor([self.grid])
        baseline = visual(pixels, grid_thw=grid)
        with mock.patch.object(Image, "open", wraps=Image.open) as opening:
            with handle.activate(self.path) as diagnostic:
                self.assertEqual(opening.call_count, 0)
                actual = visual(pixels, grid_thw=grid)
            self.assertEqual(opening.call_count, 1)
        self.assertEqual(diagnostic["grid_thw"], list(self.grid))
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(adapter.down.weight.dtype, torch.float32)
        self.assertTrue(torch.equal(actual, baseline))
        actual.float().square().mean().backward()
        self.assertGreater(adapter.up.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(visual.patch_embed.proj.weight.grad)
        with self.assertRaises(ValueError):
            with handle.activate(self.path, (1, 6, 4)):
                visual(pixels, grid_thw=grid)
        prepared = prepare_bands(self.path, (1, 6, 4))
        with self.assertRaises(ValueError):
            with handle.activate_prepared(prepared):
                visual(pixels, grid_thw=grid)
        handle.remove()

    def test_tiny_native_qwen_answer_ce_and_checkpoint_backward(self):
        # Real installed Qwen2.5 modules, tiny random CPU weights; no 7B load.
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
        from scripts.rres_repair.runtime import Runtime
        config = Qwen2_5_VLConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=256, attention_dropout=0.,
            rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
            vision_config=dict(depth=2, hidden_size=32, intermediate_size=64,
                num_heads=4, out_hidden_size=32, patch_size=14, spatial_merge_size=2,
                temporal_patch_size=2, window_size=56, fullatt_block_indexes=[1]),
            image_token_id=60, video_token_id=61, vision_start_token_id=58,
            vision_end_token_id=59, pad_token_id=0, eos_token_id=2)
        model = Qwen2_5_VLForConditionalGeneration(config).eval().requires_grad_(False)
        ids = torch.tensor([[10, 58, *([60] * 6), 59, 11, 12, 13, 2]])
        inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                      pixel_values=torch.randn(24, 1176), image_grid_thw=torch.tensor([self.grid]))
        prepared = dict(inputs=inputs, prompt_length=11, targets=torch.tensor([[13, 2]]))
        runtime = Runtime.__new__(Runtime)
        runtime.torch, runtime.model = torch, model
        runtime.reset_hawk = lambda: setattr(model.model, "rope_deltas", None)
        labels = ids.clone()
        labels[:, :11] = -100
        with torch.no_grad():
            baseline = runtime.loss(prepared)
            model.model.rope_deltas = None
            reference = model(**inputs, labels=labels, use_cache=False).loss
        self.assertTrue(torch.equal(baseline, reference))
        versions = [(p, p._version) for p in model.parameters()]
        adapter = FrequencyAdapter(hidden_dim=32)
        handle = attach_frequency_adapter(model.model.visual, adapter)
        with handle.activate(self.path):
            zero = runtime.loss(prepared)
            zero.backward()
        self.assertTrue(torch.equal(zero.detach(), baseline))
        plain_gradient = adapter.up.weight.grad.detach().clone()
        self.assertGreater(plain_gradient.abs().sum().item(), 0)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.train()
        adapter.zero_grad(set_to_none=True)
        with handle.activate(self.path):
            checkpointed = runtime.loss(prepared)
            checkpointed.backward()
        self.assertTrue(torch.equal(checkpointed.detach(), baseline))
        self.assertTrue(torch.equal(adapter.up.weight.grad, plain_gradient))
        self.assertTrue(all(p.grad is None and p._version == version for p, version in versions))
        model.gradient_checkpointing_disable()
        model.disable_input_require_grads()
        handle.remove()


if __name__ == "__main__":
    unittest.main()
