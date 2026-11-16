"""Bias-rounding gates; run on one CPU thread after original timing ends."""
import unittest

import torch

from scripts.research20_followups.coupled_sampling import finite_proposal, compact_draws
from scripts.research20_followups.r21_fixed_queries import ratio_weights, evaluate_query, VARIANTS


class BiasRoundingGates(unittest.TestCase):
    def test_capture_statistics_keep_masked_future_and_full_text_mass(self):
        from scripts.research20_followups.collect_r21_queries import query_statistics
        a=torch.tensor([[.125,.25,.5,.125,0.],[.25,.25,.25,.25,0.]])
        values=torch.arange(20).reshape(2,5,2).float()/7
        stats=query_statistics(a,values,1,3)
        expected=torch.einsum('ht,htd->hd',a,values)/a.sum(-1)[:,None]
        self.assertTrue(torch.allclose(stats['dense_y'],expected,atol=1e-7))
        self.assertTrue(torch.equal(stats['visual_probabilities'],a[:,1:3]))
        self.assertTrue(torch.equal(stats['target_total_mass'],a.sum(-1)))
        changed=values.clone();changed[:,-1]=100000
        self.assertTrue(torch.equal(stats['dense_y'],query_statistics(a,changed,1,3)['dense_y']))

    def test_matches_actual_compact_bias_including_duplicates_and_padding(self):
        proposal = finite_proposal(torch.tensor([[.1, .2, .3, .4], [.4, .3, .2, .1]]))
        draws = torch.tensor([[0, 0, 2, 3, 3], [0, 1, 1, 1, 3]])
        selected, bias, unique = compact_draws(draws, proposal)
        counts = torch.zeros(2, 1, 4, dtype=torch.int16)
        counts.scatter_add_(2, draws[:, None], torch.ones_like(draws[:, None], dtype=torch.int16))
        weights = ratio_weights(counts, proposal.probability, 5, 'bf16_log_bias')[:, 0]
        for g in range(2):
            native = bias[g, :unique[g]].to(torch.bfloat16).float().exp()
            self.assertTrue(torch.equal(weights[g, selected[g, :unique[g]]], native))
            self.assertTrue(torch.all(weights[g, counts[g, 0] == 0] == 0))
            self.assertTrue(torch.isneginf(bias[g, unique[g]:]).all())

    def test_population_uniform_count_has_exact_unit_weights_in_both_modes(self):
        counts = torch.ones(2, 4, 4, dtype=torch.int16)
        probability = torch.full((2, 4), .25, dtype=torch.float64)
        for mode in ('exact_ratio', 'bf16_log_bias'):
            self.assertTrue(torch.equal(ratio_weights(counts, probability, 4, mode), counts.float()))

    def test_rounding_can_change_weights_and_rejects_unknown_mode(self):
        counts = torch.tensor([[[0, 1, 3]]], dtype=torch.int16)
        probability = torch.tensor([[.173, .301, .526]], dtype=torch.float64)
        exact = ratio_weights(counts, probability, 4)
        rounded = ratio_weights(counts, probability, 4, 'bf16_log_bias')
        self.assertFalse(torch.equal(exact, rounded))
        self.assertEqual(float(rounded[0, 0, 0]), 0.)
        self.assertTrue(torch.isfinite(rounded).all())
        with self.assertRaises(ValueError):
            ratio_weights(counts, probability, 4, 'unrecorded')

    def test_operator_result_declares_scope_and_native_rounding_effect(self):
        proposal = finite_proposal(torch.tensor([[.1, .2, .3, .4], [.4, .3, .2, .1]]))
        counts = torch.tensor([[[1, 1, 0, 2], [0, 2, 1, 1], [2, 0, 1, 1], [1, 0, 2, 1]],
                               [[0, 1, 2, 1], [1, 1, 1, 1], [2, 1, 0, 1], [0, 2, 2, 0]]], dtype=torch.int16)
        vv = torch.arange(16).reshape(2, 4, 2).float()/11
        a = torch.tensor([[.05, .15, .2, .1], [.1, .1, .15, .15]])
        text_num = torch.tensor([[.1, .2], [.2, .1]])
        text_mass = torch.full((2,), .5)
        weight = torch.eye(4)
        outputs = []
        for mode in ('exact_ratio', 'bf16_log_bias'):
            result = evaluate_query(proposal, {v:counts for v in VARIANTS}, vv, a,
                text_num, text_mass, weight, count=4, chunk=4, threads=1, operator_mode=mode)
            self.assertEqual(result['operator_mode'], mode)
            self.assertFalse(result['native_SDPA_arithmetic_reproduced'])
            self.assertLess(result['variants']['iid']['decomposition_abs_error'], 1e-10)
            outputs.append(result['variants']['iid']['total_MSE']['mean'])
        self.assertNotEqual(outputs[0], outputs[1])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
