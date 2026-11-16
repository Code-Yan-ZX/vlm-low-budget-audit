"""Small CPU fixtures; no model checkpoint, CUDA execution or private QA labels."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from scripts.research20_followups import collect_causal_support as c


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.scaling = .5
    def forward(self, hidden_states, position_embeddings):
        return hidden_states*3, None


class CollectorTests(unittest.TestCase):
    def test_query_rows_are_unique_visual_plus_suffix(self):
        self.assertEqual(c.query_indices(2, 7, 10).tolist(), list(range(2, 10)))
        self.assertEqual(c.query_indices(2, 7, 20).tolist(), list(range(2, 7))+list(range(12, 20)))
        self.assertEqual(c.query_indices(0, 3, 3).tolist(), [0, 1, 2])
        with self.assertRaises(ValueError): c.query_indices(3, 2, 10)

    def test_observer_preserves_outputs_and_uses_full_shape(self):
        attn = Attention(); engine = SimpleNamespace(text=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)]))
        hidden = torch.arange(48).reshape(1, 12, 4).float(); original = hidden.clone()
        calls = []
        def q(module, h, cos, sin):
            calls.append(tuple(h.shape)); return h.view(1, 12, 2, 2).transpose(1, 2)
        with patch.object(c.decoder, '_q', q):
            with c.observe(engine, 2, 6, 12, (0,)) as (data, counts):
                result = attn(hidden_states=hidden, position_embeddings=(None, None))
                self.assertTrue(torch.equal(result[0], original*3))
                self.assertTrue(torch.equal(hidden, original))
                attn(hidden_states=torch.zeros(1, 1, 4), position_embeddings=(None, None))
                captured = data[0]['native_attention_outputs'].clone()
                result[0].add_(100)
                self.assertTrue(torch.equal(captured, data[0]['native_attention_outputs']))
        self.assertEqual(calls, [(1, 12, 4)])
        self.assertEqual(counts, {0: dict(prefill=1, decode=1)})
        self.assertEqual(len(attn._forward_hooks), 0); self.assertEqual(len(attn._forward_pre_hooks), 0)
        self.assertEqual(data[0]['queries'].shape, (2, 10, 2))
        self.assertTrue(data[0]['native_output_is_post_o_proj'])

    def test_hook_cleanup_on_failure(self):
        attn = Attention(); engine = SimpleNamespace(text=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)]))
        with self.assertRaises(RuntimeError):
            with c.observe(engine, 2, 6, 12, (0,)): raise RuntimeError('fixture')
        self.assertFalse(attn._forward_hooks); self.assertFalse(attn._forward_pre_hooks)

    def test_eos_forward_identity_including_cap_boundary(self):
        tok = SimpleNamespace(decode=lambda ids, **kw: ','.join(map(str, ids)))
        for n in (0, 1, 15, 16, 20):
            expected = dict(token_ids=list(range(n))); ids = expected['token_ids'][:16]
            counts = {0: dict(prefill=1, decode=len(ids)-int(len(ids)==16))}
            check = c.check_identity(ids, tok.decode(ids), counts, expected, tok)
            self.assertTrue(check['passed'])
            counts[0]['decode'] += 1
            self.assertFalse(c.check_identity(ids, tok.decode(ids), counts, expected, tok)['passed'])
        self.assertFalse(c.check_identity([99], '99', {0:dict(prefill=1,decode=1)}, dict(token_ids=[2]), tok)['passed'])

    def test_private_input_rejected_before_prepare(self):
        with patch.object(c.common, 'prepare') as prepare:
            with self.assertRaises(ValueError): c.collect(None, dict(answer='secret'))
            prepare.assert_not_called()

    def test_completion_rechecks_both_capture_and_shared_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); parent = out/'parents'/'x'; parent.mkdir(parents=True)
            weight = out/'w'; weight.write_text('weight'); tensor = out/'capture'; tensor.write_text('data')
            value = dict(state='complete_native_identity', identity=dict(passed=True),
                artifact_sha256={str(tensor):c.sha256(tensor)}, weight_artifact_sha256={str(weight):c.sha256(weight)})
            (parent/'complete.json').write_text(json.dumps(value))
            self.assertIsNotNone(c.completed(out, dict(item_id='x')))
            weight.write_text('changed')
            with self.assertRaises(ValueError): c.completed(out, dict(item_id='x'))

    def test_cumulative_budget_and_unknown_interrupted_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); activity = out/'activities'/'a'; activity.mkdir(parents=True)
            (activity/'start.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError, 'unknown cost'): c.previous_parent_work(out)
            (activity/'resource.json').write_text(json.dumps(dict(parent_work_seconds=70.0)))
            other = out/'activities'/'b'; other.mkdir()
            (other/'resource.json').write_text(json.dumps(dict(parent_work_seconds=49.5)))
            self.assertEqual(c.previous_parent_work(out), 119.5)
            self.assertTrue(c.budget_allows_next(119.5))
            self.assertFalse(c.budget_allows_next(119.5, .5))
            self.assertFalse(c.budget_allows_next(119.5, 1.5))


if __name__ == '__main__':
    torch.set_num_threads(1); unittest.main()
