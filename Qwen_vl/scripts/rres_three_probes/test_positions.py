"""CPU qualifications against the actual frozen HAWK vision implementation."""
from __future__ import annotations

import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from ..rres_repair.common import UPSTREAM
from .positions import footprint_components, position_probe, position_tables


class NativePositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = UPSTREAM / ".runtime/python"
        sys.path.insert(0, str(runtime))
        import torch
        from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel

        if not Path(inspect.getfile(Qwen2_5_VisionTransformerPretrainedModel)).is_relative_to(runtime):
            raise RuntimeError("The native position tests must use the pinned HAWK Transformers")
        cls.torch = torch
        torch.manual_seed(11)
        config = Qwen2_5_VLVisionConfig(
            depth=4, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=16,
            fullatt_block_indexes=[1, 3], window_size=56,
        )
        config._attn_implementation = "sdpa"
        cls.vision = Qwen2_5_VisionTransformerPretrainedModel(config).eval().requires_grad_(False)
        cls.grid = torch.tensor([[1, 10, 14]])
        cls.pixels = torch.randn(140, 3 * 2 * 14 * 14)

    def test_reconstructed_identity_table_matches_window_permutation_bitwise(self):
        torch = self.torch
        windows, lengths = self.vision.get_window_index(self.grid)
        self.assertTrue((windows != torch.arange(len(windows))).any())
        self.assertEqual(lengths[-1], 140)
        phase = self.vision.rot_pos_emb(self.grid).reshape(35, 4, -1)[windows].reshape(140, -1)
        phase = torch.cat((phase, phase), dim=-1)
        (cos, sin), _, _ = position_tables(
            torch, windows, (10, 14), (24, 36), 2, self.vision.rotary_pos_emb.inv_freq, "pos_identity"
        )
        self.assertTrue(torch.equal(cos, phase.cos()))
        self.assertTrue(torch.equal(sin, phase.sin()))

    def test_area_matches_quadrature_and_uniform_control_matches_rms(self):
        torch = self.torch
        freq = torch.tensor([0., 0.2, 1.0])
        scales = (2.0, 3.0)
        weights, rms = footprint_components(torch, freq, scales)
        points = torch.linspace(-0.5, 0.5, 131073)
        mean_rotation = [
            (points[:, None] * scale * freq[None, :]).cos().mean(dim=0) for scale in scales
        ]
        self.assertTrue(torch.allclose(weights, torch.cat(mean_rotation), atol=4e-6))
        self.assertTrue(torch.allclose(weights.square().mean(), rms.square()))
        self.assertLess(float(weights[-1]), float(weights[2]))

    def test_global_only_native_attention_and_exact_restoration(self):
        torch = self.torch
        vision = self.vision
        engine = SimpleNamespace(
            torch=torch, model=SimpleNamespace(model=SimpleNamespace(visual=vision)),
            smart_resize=lambda *_args, **_kwargs: (24 * 14, 36 * 14),
        )

        def run():
            engine.smart_resize(183, 283)
            return vision(self.pixels, self.grid)

        seen = []
        handle = vision.blocks[0].attn.register_forward_pre_hook(
            lambda _module, _args, kwargs: seen.append(kwargs["position_embeddings"]), with_kwargs=True,
        )
        try:
            with torch.inference_mode():
                untreated = run()
                original = engine.smart_resize
                with position_probe(engine, "pos_identity") as identity:
                    retained = run()
                with position_probe(engine, "pos_center") as center:
                    mapped = run()
                with position_probe(engine, "pos_taper") as taper:
                    uniform = run()
                with position_probe(engine, "pos_area") as area:
                    integrated = run()
                restored = run()
                with self.assertRaisesRegex(RuntimeError, "restoration sentinel"):
                    with position_probe(engine, "pos_area"):
                        raise RuntimeError("restoration sentinel")
                self.assertTrue(torch.equal(untreated, run()))
        finally:
            handle.remove()
        self.assertIs(engine.smart_resize, original)
        self.assertNotIn("get_window_index", vars(vision))
        self.assertTrue(torch.equal(untreated, retained))
        self.assertTrue(torch.equal(untreated, restored))
        self.assertFalse(torch.equal(mapped, untreated))
        self.assertFalse(torch.equal(uniform, mapped))
        self.assertFalse(torch.equal(integrated, uniform))
        self.assertTrue(all(torch.equal(seen[0][0], pair[0]) for pair in seen))
        self.assertTrue(all(torch.equal(seen[0][1], pair[1]) for pair in seen))
        for audit, builds in ((identity, 0), (center, 1), (taper, 1), (area, 1)):
            self.assertEqual(audit["invoked_global_blocks"], [1, 3])
            self.assertEqual(audit["position_table_shape"], [140, 16])
            self.assertEqual(audit["window_index_calls"], 1)
            self.assertEqual(audit["position_table_builds"], builds)
            self.assertEqual(audit["low_grid_thw"], [1, 10, 14])
            self.assertEqual(audit["full_grid_thw"], [1, 24, 36])


if __name__ == "__main__":
    unittest.main()
