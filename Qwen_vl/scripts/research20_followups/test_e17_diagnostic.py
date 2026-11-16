"""CPU-only tests of diagnostic anchoring and preservation contracts."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import torch

from scripts.research20 import decoder
from scripts.research20_followups.e17_diagnostic import (
    ShadowLayer, choose_parent_count, decode_calls, observe_retrieval, require_original_complete)


class ShadowTests(unittest.TestCase):
    def test_certified_full_scans_do_not_move_shadow_anchor(self):
        keys = torch.tensor([[[2., 0.], [-2., 0.], [0., 1.]]])
        observer = ShadowLayer(decoder, keys, 1., 1)
        queries = [torch.tensor([[1., 0.]]), torch.tensor([[1.01, 0.]]),
                   torch.tensor([[1.02, 0.]]), torch.tensor([[-1., 0.]]), torch.tensor([[-1.01, 0.]])]
        rows = [observer.observe(q, keys, 1., decoder._retrieval_logits(q, keys, 1.))[0] for q in queries]
        self.assertFalse(rows[0]['eligible'])
        self.assertTrue(rows[1]['shadow_certified'])
        self.assertTrue(rows[2]['shadow_certified'])
        self.assertEqual(rows[2]['references']['shadow_anchor']['age'], 2)
        self.assertEqual(rows[2]['references']['previous_query']['age'], 1)
        self.assertTrue(rows[3]['shadow_refresh'])
        self.assertFalse(rows[3]['references']['shadow_anchor']['set_equal'])
        self.assertEqual(rows[4]['references']['shadow_anchor']['age'], 1)

    def test_boundary_tie_is_never_certified(self):
        keys = torch.tensor([[[1., 0.], [1., 0.], [-1., 0.]]])
        q = torch.tensor([[1., 0.]])
        observer = ShadowLayer(decoder, keys, 1., 1)
        observer.observe(q, keys, 1., decoder._retrieval_logits(q, keys, 1.))
        row = observer.observe(q, keys, 1., decoder._retrieval_logits(q, keys, 1.))[0]
        self.assertTrue(row['references']['shadow_anchor']['boundary_tie'])
        self.assertTrue(row['references']['shadow_anchor']['set_equal'])
        self.assertFalse(row['shadow_certified'])
        self.assertLess(row['references']['shadow_anchor']['stored_gap_lower'], 0)

    def test_each_head_refreshes_independently(self):
        keys = torch.tensor([[[2., 0.], [-2., 0.]], [[2., 0.], [-2., 0.]]])
        observer = ShadowLayer(decoder, keys, 1., 1)
        for q in (torch.tensor([[1., 0.], [1., 0.]]), torch.tensor([[1.01, 0.], [-1., 0.]])):
            rows = observer.observe(q, keys, 1., decoder._retrieval_logits(q, keys, 1.))
        self.assertTrue(rows[0]['shadow_certified'])
        self.assertTrue(rows[1]['shadow_refresh'])
        self.assertEqual(observer.anchor['step'].tolist(), [0, 1])

    def test_unsafe_inputs_are_recorded_and_rejected(self):
        keys = torch.tensor([[[1., 0.], [-1., 0.]]])
        q = torch.tensor([[1., torch.finfo(torch.float32).tiny/2]])
        observer = ShadowLayer(decoder, keys, 1., 1)
        for _ in range(2):
            row = observer.observe(q, keys, 1., decoder._retrieval_logits(q, keys, 1.))[0]
        self.assertFalse(row['shadow_certified'])
        self.assertIn('query_normal_or_zero', row['references']['shadow_anchor']['unsafe_reasons'])
        keys[0, 0, 0] = torch.nan
        q = torch.tensor([[1., 0.]])
        observer = ShadowLayer(decoder, keys, 1., 1)
        for _ in range(2):
            row = observer.observe(q, keys, 1., decoder._retrieval_logits(q, keys, 1.))[0]
        self.assertIn('keys_finite', row['references']['shadow_anchor']['unsafe_reasons'])
        self.assertFalse(row['shadow_certified'])

    def test_observer_does_not_modify_inputs_or_return(self):
        q, keys = torch.tensor([[1., 0.]]), torch.tensor([[[2., 0.], [-2., 0.]]])
        original_q, original_keys = q.clone(), keys.clone()
        result = decoder._retrieval_logits(q, keys, 1.)
        original_result = result.clone()
        stub = SimpleNamespace(_retrieval_logits=lambda *args: result)
        collector = SimpleNamespace(capture=lambda *args: ShadowLayer(decoder, keys, 1., 1).observe(*args))
        before = stub._retrieval_logits
        with observe_retrieval(stub, collector):
            actual = stub._retrieval_logits(q, keys, 1.)
            self.assertIs(actual, result)
        self.assertIs(stub._retrieval_logits, before)
        self.assertTrue(torch.equal(result, original_result))
        self.assertTrue(torch.equal(q, original_q))
        self.assertTrue(torch.equal(keys, original_keys))

    def test_eos_and_expansion(self):
        self.assertEqual(decode_calls({'token_ids': [1, 2], 'truncated': False}), 2)
        self.assertEqual(decode_calls({'token_ids': [1, 2], 'truncated': True}), 1)
        self.assertEqual(choose_parent_count([{'eligible_head_steps': 333}]*3), 6)
        self.assertEqual(choose_parent_count([{'eligible_head_steps': 334}]*3), 3)

    def test_missing_completion_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                require_original_complete(directory)
            path = Path(directory)/'coordination/supervisor_status.json'
            path.parent.mkdir()
            path.write_text(json.dumps({'state': 'running'}))
            with self.assertRaises(RuntimeError):
                require_original_complete(directory)


if __name__ == '__main__':
    unittest.main()
