import unittest
import torch
from torch.nn import functional as F

from scripts.research20_followups.shared_gate_fixedstate import (
    calibrate_controls, error_metrics, evaluate_controls, fit_ridge, input_pca_basis, predict_gate,
)


class FixedStateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(37)
        self.x = torch.randn(24, 6, dtype=torch.float64)
        self.xa = torch.randn(24, 6, dtype=torch.float64)
        self.wg = torch.randn(10, 6, dtype=torch.float64)
        self.wu = torch.randn(10, 6, dtype=torch.float64)
        self.wd = torch.randn(6, 10, dtype=torch.float64)
        self.g = F.silu(self.x @ self.wg.T)
        self.ga = F.silu(self.xa @ self.wg.T)
        self.fit = dict(x=self.x, xa=self.xa, g=self.g, ga=self.ga)

    def test_uncentered_pca_is_orthonormal_and_preserves_mean_direction(self):
        x = torch.tensor([[10., 1.], [10., -1.], [10., 0.]], dtype=torch.float64)
        a, info = input_pca_basis(x, 1)
        torch.testing.assert_close(a@a.T, torch.eye(1, dtype=torch.float64))
        self.assertGreater(float(a[0, 0].abs()), .99)
        self.assertEqual(info['centering'], 'none')

    def test_insufficient_numerical_rank_refused(self):
        with self.assertRaises(ValueError): input_pca_basis(torch.ones(4, 6), 2)
        with self.assertRaises(ValueError): input_pca_basis(self.x, 7)

    def test_ridge_intercept_is_unpenalized(self):
        z = torch.randn(20, 3, dtype=torch.float64)+5
        y = torch.full((20, 4), 7., dtype=torch.float64)
        b, bias, info = fit_ridge(z, y, ridge_scale=.1, fit_bias=True)
        torch.testing.assert_close(b, torch.zeros_like(b), atol=1e-12, rtol=0)
        torch.testing.assert_close(bias, torch.full_like(bias, 7.))
        self.assertFalse(info['intercept_penalized'])

    def test_global_control_uses_original_preactivation_weight(self):
        controls = calibrate_controls(self.fit, self.wg, 2, (2, 4))
        c = controls['global_lowrank_4']
        expected_b = self.wg.float() @ c['A'].T
        torch.testing.assert_close(c['B'], expected_b, atol=1e-6, rtol=1e-6)
        expected = F.silu((self.x.float()@c['A'].T)@c['B'].T)
        torch.testing.assert_close(predict_gate(self.fit, c), expected)
        self.assertEqual(controls['global_postlinear_bias_4']['bias'].shape, (10,))

    def test_positive_init_matches_native_and_sameM_uses_identical_factors(self):
        c = calibrate_controls(self.fit, self.wg, 2, (2, 4))
        torch.testing.assert_close(predict_gate(self.fit, c['exact_residual_positive_init']), self.g.float())
        self.assertTrue(torch.equal(c['sameM_fitted_constant_bias']['A'], c['anchor_residual']['A']))
        self.assertTrue(torch.equal(c['sameM_fitted_constant_bias']['B'], c['anchor_residual']['B']))

    def test_affine_postgate_control_with_full_rank_recovers_synthetic_affine(self):
        target = self.x @ self.wg.T + torch.arange(10, dtype=torch.float64)
        fit = dict(self.fit, g=target)
        c = calibrate_controls(fit, self.wg, 2, (6,), ridge_scale=1e-10)
        prediction = predict_gate(fit, c['global_postlinear_bias_6'])
        torch.testing.assert_close(prediction, target.float(), atol=5e-6, rtol=1e-6)

    def test_full_readout_and_bf16_gap_are_reported_without_subtraction(self):
        controls = calibrate_controls(self.fit, self.wg, 2, (2, 4))
        u = (self.x @ self.wu.T).to(torch.bfloat16)
        g = self.g.to(torch.bfloat16)
        y = (g*u).float() @ self.wd.float().T
        y = y.to(torch.bfloat16)
        rows = dict(self.fit, g=g, u=u, y=y)
        result = evaluate_controls(rows, controls, self.wd)
        self.assertEqual(result['controls']['native']['FFN_vs_native_FP32']['relative_l2'], 0)
        self.assertGreater(result['native_FP32_vs_captured_BF16']['relative_l2'], 0)
        self.assertFalse(result['subtraction_of_numerical_gap'])
        self.assertEqual(len(result['controls']['anchor_residual']['FFN_vs_native_FP32']['row_relative_l2']),24)

    def test_inputs_not_mutated_and_no_autograd_graph_retained(self):
        original = {k:v.clone() for k,v in self.fit.items()}
        c = calibrate_controls(self.fit, self.wg, 2, (2, 4))
        for k,v in original.items(): self.assertTrue(torch.equal(v,self.fit[k]))
        self.assertFalse(c['anchor_residual']['A'].requires_grad)
        self.assertFalse(c['anchor_residual']['B'].requires_grad)

    def test_zero_reference_metric_is_finite_and_invalid_data_refused(self):
        m = error_metrics(torch.zeros(3,2), torch.zeros(3,2))
        self.assertEqual(m['relative_l2'],0)
        bad = dict(self.fit, g=self.g.clone());bad['g'][0,0]=float('nan')
        with self.assertRaises(ValueError):calibrate_controls(bad,self.wg,2,(2,4))
        with self.assertRaises(ValueError):fit_ridge(self.x,self.g,ridge_scale=0)


if __name__ == '__main__': unittest.main()
