"""Regression checks for exposure matching and teacher-probability compression."""

import unittest

import torch

from .training import choose_teachers, coarsened_log_probs, compressed_target


class TeacherTargetTests(unittest.TestCase):
    def test_direct_exposures_match_screened_per_native_correctness(self):
        families = {
            f'case-{i}': {
                'native': {'base': i % 2 == 0},
                'up': {'base': i < 10, 'target_edit': i < 6, 'distractor_edit': i != 1},
            }
            for i in range(12)
        }
        roster = choose_teachers(families)
        for native_correct in (True, False):
            counts = [sum(families[uid]['native']['base'] == native_correct for uid in roster[arm])
                      for arm in ('direct', 'screened')]
            self.assertEqual(*counts)
        self.assertNotIn('case-1', roster['screened'])
        self.assertNotIn('case-10', roster['direct'])

    def test_exact_mass_of_tail_keeps_gold_and_propagates_gradient(self):
        logits = torch.tensor([[5., 3., 2., 1.], [0., 1., 2., 3.]], requires_grad=True)
        gold = torch.tensor([[3], [0]])
        ids, log_probs = compressed_target(logits.detach(), gold, 2, torch)
        self.assertTrue((ids.eq(gold).any(-1)).all())
        self.assertTrue(torch.allclose(log_probs.exp().sum(-1), torch.ones(2)))
        self.assertTrue(torch.allclose(logits.softmax(-1).gather(-1, ids), log_probs[:, :-1].exp()))
        student = coarsened_log_probs(logits + torch.tensor([1., 0., 0., 0.]), ids, torch)
        loss = torch.nn.functional.kl_div(student, log_probs, log_target=True, reduction='batchmean')
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0.)
