"""Small CPU-only operator gates; they are not native Qwen generation tests."""
import unittest

import torch
from torch import nn

from scripts.research20_followups.shared_gate import GateFactors, apply_mlp, make_layout, set_factors


class CountLinear(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows = []

    def forward(self, x):
        self.rows.append(x.numel()//x.shape[-1])
        return super().forward(x)


class MLP(nn.Module):
    def __init__(self, d=6, f=10):
        super().__init__()
        self.gate_proj = CountLinear(d, f, bias=False, dtype=torch.float64)
        self.up_proj = CountLinear(d, f, bias=False, dtype=torch.float64)
        self.down_proj = CountLinear(f, d, bias=False, dtype=torch.float64)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x))


class SharedGateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.model = MLP().requires_grad_(False)
        self.x = torch.randn(1, 11, 6, dtype=torch.float64)
        self.mask = torch.tensor([False, True, True, True, True, True, True, True, True, False, False])
        self.layout = make_layout(self.mask, group_size=3)
        self.factors = GateFactors(6, 10, 2, dtype=torch.float64)

    def test_consecutive_mapping_and_counts(self):
        self.assertEqual(self.layout.anchor_visual.tolist(), [0, 3, 6])
        self.assertEqual(self.layout.visual_to_anchor.tolist(), [0, 0, 0, 1, 1, 1, 2, 2])
        self.assertEqual(self.layout.native_gate_rows.numel(), 6)

    def test_random_is_causal_idempotent_and_reproducible(self):
        a = make_layout(self.mask, 3, 'random', 23)
        b = make_layout(self.mask, 3, 'random', 23)
        assignment = a.anchor_visual[a.visual_to_anchor]
        self.assertTrue(bool((assignment <= torch.arange(8)).all()))
        self.assertTrue(torch.equal(assignment[assignment], assignment))
        self.assertTrue(torch.equal(a.visual_to_anchor, b.visual_to_anchor))
        self.assertEqual(sorted(torch.bincount(a.visual_to_anchor).tolist()), [2, 3, 3])

    def test_native_and_group_one_exact(self):
        target = self.model(self.x)
        for mode in ('native', 'anchor_residual', 'anchor_only', 'whole_ffn_reuse'):
            layout = make_layout(self.mask, 1)
            actual = apply_mlp(self.x, self.model, layout, self.factors, mode)
            self.assertTrue(torch.equal(actual, target))

    def test_post_silu_formula_and_native_projection_row_counts(self):
        with torch.no_grad():
            self.factors.B.normal_()
        x = self.x[0]
        values = []
        for row in range(len(x)):
            if not bool(self.mask[row]):
                gate = self.model.act_fn(self.model.gate_proj(x[row]))
            else:
                vi = self.layout.visual.tolist().index(row)
                av = self.layout.anchor_visual[self.layout.visual_to_anchor[vi]]
                anchor = self.layout.visual[av]
                gate = self.model.act_fn(self.model.gate_proj(x[anchor]))
                gate = gate + self.factors.project(x[row]-x[anchor])
            values.append(self.model.down_proj(gate*self.model.up_proj(x[row])))
        expected = torch.stack(values)[None]
        for layer in (self.model.gate_proj, self.model.up_proj, self.model.down_proj):
            layer.rows.clear()
        actual = apply_mlp(self.x, self.model, self.layout, self.factors)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(self.model.gate_proj.rows, [6])
        self.assertEqual(self.model.up_proj.rows, [11])
        self.assertEqual(self.model.down_proj.rows, [11])

    def test_zero_residual_matches_anchor_only(self):
        a = apply_mlp(self.x, self.model, self.layout, self.factors)
        b = apply_mlp(self.x, self.model, self.layout, None, 'anchor_only')
        self.assertTrue(torch.equal(a, b))

    def test_positive_control_starts_native_and_has_live_gradient(self):
        with torch.enable_grad():
            actual = apply_mlp(self.x, self.model, self.layout, self.factors, 'exact_residual_positive')
            self.assertTrue(torch.equal(actual, self.model(self.x)))
            actual.square().sum().backward()
        self.assertGreater(float(self.factors.B.grad.norm()), 0)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.factors.parameters()))

    def test_global_is_silu_of_lowrank_not_linear_postgate(self):
        with torch.no_grad():
            self.factors.B.normal_()
        x = self.x[0]
        g = self.model.act_fn(self.model.gate_proj(x))
        g = g.index_copy(0, self.layout.visual, self.model.act_fn(self.factors.project(x[self.layout.visual])))
        expected = self.model.down_proj(g*self.model.up_proj(x))[None]
        actual = apply_mlp(self.x, self.model, self.layout, self.factors, 'global_lowrank')
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        linear = apply_mlp(self.x, self.model, self.layout, self.factors, 'global_postlinear_diagnostic')
        self.assertFalse(torch.allclose(actual, linear))

    def test_text_rows_unchanged_for_all_modes(self):
        native = self.model(self.x)[:, ~self.mask]
        for mode in ('anchor_residual', 'anchor_only', 'exact_residual_positive',
                     'global_lowrank', 'global_postlinear_diagnostic', 'whole_ffn_reuse'):
            actual = apply_mlp(self.x, self.model, self.layout, self.factors, mode)
            torch.testing.assert_close(actual[:, ~self.mask], native, rtol=1e-12, atol=1e-12)

    def test_full_ffn_reuse_is_gathered_native_output(self):
        x = self.x[0]
        original = self.model(x)
        assignment = self.layout.anchor_visual[self.layout.visual_to_anchor]
        expected = original.index_copy(0, self.layout.visual, original[self.layout.visual[assignment]])
        actual = apply_mlp(self.x, self.model, self.layout, None, 'whole_ffn_reuse')
        torch.testing.assert_close(actual[0], expected, rtol=1e-12, atol=1e-12)

    def test_no_visual_is_native(self):
        layout = make_layout(torch.zeros(11, dtype=torch.bool))
        self.assertTrue(torch.equal(apply_mlp(self.x, self.model, layout, self.factors), self.model(self.x)))

    def test_postlinear_calibrated_bias_is_explicit_and_text_unchanged(self):
        bias = torch.arange(10, dtype=torch.float64)/10
        x = self.x[0]
        gate = self.model.act_fn(self.model.gate_proj(x))
        gate = gate.index_copy(0, self.layout.visual, self.factors.project(x[self.layout.visual])+bias)
        expected = self.model.down_proj(gate*self.model.up_proj(x))[None]
        actual = apply_mlp(self.x, self.model, self.layout, self.factors,
                           'global_postlinear_diagnostic', post_bias=bias)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        with self.assertRaises(ValueError):
            apply_mlp(self.x, self.model, self.layout, self.factors, 'global_lowrank', post_bias=bias)
        with self.assertRaises(ValueError):
            apply_mlp(self.x, self.model, self.layout, self.factors,
                      'global_postlinear_diagnostic', post_bias=bias.requires_grad_())

    def test_native_forward_wrapper_does_not_recurse(self):
        expected = self.model(self.x)
        self.model.forward = lambda value: apply_mlp(value, self.model, self.layout, self.factors, 'native')
        self.assertTrue(torch.equal(self.model(self.x), expected))

    def test_conditional_shared_bias_identity(self):
        with torch.no_grad(): self.factors.B.normal_()
        x = self.x[0]
        anchors = self.layout.visual[self.layout.anchor_visual[self.layout.visual_to_anchor]]
        local = self.model.act_fn(self.model.gate_proj(x[anchors])) + self.factors.project(x[self.layout.visual]-x[anchors])
        bias = self.model.act_fn(self.model.gate_proj(x[anchors])) - self.factors.project(x[anchors])
        expanded = self.factors.project(x[self.layout.visual]) + bias
        torch.testing.assert_close(local, expanded, rtol=1e-12, atol=1e-12)

    def test_invalid_layout_dtype_shape_and_rank_rejected(self):
        with self.assertRaises(ValueError): make_layout(self.mask.long())
        with self.assertRaises(ValueError): make_layout(self.mask, 0)
        with self.assertRaises(ValueError): apply_mlp(self.x[:, :1], self.model, self.layout, self.factors)
        with self.assertRaises(ValueError): apply_mlp(self.x.expand(2, -1, -1), self.model, self.layout, self.factors)
        with self.assertRaises(ValueError): set_factors(self.factors, torch.zeros(3, 6), torch.zeros(10, 3))

    def test_new_factors_are_not_registered_on_native_model(self):
        before = set(dict(self.model.named_parameters()))
        apply_mlp(self.x, self.model, self.layout, self.factors)
        self.assertEqual(set(dict(self.model.named_parameters())), before)
        self.assertEqual(self.factors.parameter_count(), 32)


if __name__ == '__main__':
    unittest.main()
