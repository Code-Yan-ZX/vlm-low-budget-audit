import unittest

import torch

from .fused import encode_stock_order, fused_kernel, pack_native, projection_gate, use_fused_projection


class FusedProjectionTest(unittest.TestCase):
    def setUp(self):
        self.projection = torch.nn.Conv3d(3, 11, (2, 14, 14), stride=(2, 14, 14), bias=False)
        rng = torch.Generator().manual_seed(320)
        self.image = torch.randn(1, 6, 56, 84, generator=rng)
        self.pack = pack_native(self.image, 14)

    def test_projection_equivalence_on_non_square_grid(self):
        result = projection_gate(self.projection.weight, self.pack, (4, 6))
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['kernel_hw'], [18, 18])

    def test_runtime_hook_preserves_native_order_and_restores_forward(self):
        from types import SimpleNamespace

        class PatchEmbed(torch.nn.Module):
            def forward(self, x):
                return self.proj(x.reshape(-1, 3, 2, 14, 14)).reshape(-1, 11)

        class Vision(torch.nn.Module):
            spatial_merge_size = 2

            def forward(self, x, grid_thw):
                return self.patch_embed(x)

        visual = Vision()
        visual.patch_embed = PatchEmbed()
        visual.patch_embed.proj = self.projection
        engine = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(visual=visual)))
        grid = torch.tensor([[1, 4, 6]])
        before = visual(self.pack, grid_thw=grid)
        expected_native = torch.nn.functional.conv2d(
            self.image, self.projection.weight.flatten(1, 2), stride=14,
        )
        torch.testing.assert_close(before, encode_stock_order(expected_native))
        with use_fused_projection(engine, fused_kernel(self.projection.weight), capture=True) as audit:
            observed = visual(self.pack, grid_thw=grid)
        self.assertEqual(observed.shape, before.shape)
        self.assertEqual(audit['calls'], 1)
        self.assertTrue(torch.equal(audit['patches'], self.pack))
        self.assertTrue(torch.equal(visual(self.pack, grid_thw=grid), before))
        self.assertFalse('forward' in visual.patch_embed.__dict__)
