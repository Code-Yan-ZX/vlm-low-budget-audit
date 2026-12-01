"""CPU-only behavioral tests; synthetic attention, no weights or CUDA calls."""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

try:
    from .qk_adapter import install, available_units, matched_random_units, HeadSaliencyCollector, select_top_units
except ImportError:
    from qk_adapter import install, available_units, matched_random_units, HeadSaliencyCollector, select_top_units


class Attention(nn.Module):
    def __init__(self, heads=8, kv=4, dim=3):
        super().__init__()
        self.num_heads, self.num_key_value_heads, self.head_dim = heads, kv, dim
        self.config = SimpleNamespace(num_attention_heads=heads, num_key_value_heads=kv)
        width = heads * dim
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, kv * dim)
        self.v_proj = nn.Linear(width, kv * dim)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        b, length, _ = x.shape
        q = self.q_proj(x).view(b, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        repeat = self.num_heads // self.num_key_value_heads
        k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
        probability = torch.softmax(q @ k.transpose(-1, -2) / self.head_dim ** .5, -1)
        y = (probability @ v).transpose(1, 2).contiguous().view(b, length, -1)
        return self.o_proj(y)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()

    def forward(self, x):
        return x + self.self_attn(x)


class Model(nn.Module):
    def __init__(self, layers=4):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([Decoder() for _ in range(layers)])

    def forward(self, x):
        for layer in self.model.language_model.layers:
            x = layer(x)
        return x


class AdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7001)
        self.model = Model()
        self.units = [(layer, group) for layer in range(4) for group in (0, 2)]
        self.x = torch.randn(2, 5, 24)

    def test_zero_identity_and_only_adapter_trainable(self):
        before = self.model(self.x).detach()
        bank = install(self.model, self.units, rank=8)
        self.assertTrue(torch.equal(before, self.model(self.x)))
        actual = {id(p) for p in self.model.parameters() if p.requires_grad}
        self.assertEqual(actual, {id(p) for p in bank.parameters()})
        self.assertEqual(bank.metadata["unit_count"], 8)
        self.assertEqual(bank.metadata["query_head_count"], 16)
        self.assertEqual(bank.metadata["key_head_count"], 8)
        self.assertEqual(bank.metadata["parameter_count"], 8 * 8 * (2 * 24 + 6 + 3))
        self.assertTrue(all(torch.count_nonzero(p) == 0 for n, p in bank.named_parameters() if n.endswith(".B")))

    def test_only_selected_output_rows_change_and_gqa_mapping(self):
        attention = self.model.model.language_model.layers[1].self_attn
        q, k, v = [getattr(attention, name)(self.x).detach() for name in ("q_proj", "k_proj", "v_proj")]
        bank = install(self.model, [(1, 2)], rank=3)
        with torch.no_grad():
            for name, parameter in bank.named_parameters():
                if name.endswith(".B"):
                    parameter.normal_()
        self.assertEqual(bank.metadata["per_unit"][0]["query_heads"], [4, 5])
        for name, original, changed in (("q_proj", q, list(range(12, 18))), ("k_proj", k, list(range(6, 9)))):
            result = getattr(attention, name)(self.x)
            keep = [i for i in range(result.shape[-1]) if i not in changed]
            self.assertTrue(torch.equal(result[..., keep], original[..., keep]))
            self.assertGreater(float((result[..., changed] - original[..., changed]).detach().abs().sum()), 0)
        self.assertTrue(torch.equal(v, attention.v_proj(self.x)))

    def test_merge_equivalence_exact_unmerge_and_repeat(self):
        bank = install(self.model, self.units, rank=4)
        originals = {key: wrapper.weight.detach().clone() for key, wrapper in bank.wrappers.items()}
        with torch.no_grad():
            for name, p in bank.named_parameters():
                if name.endswith(".B"):
                    p.normal_(std=.07)
        expected = self.model(self.x).detach()
        for _ in range(3):
            bank.merge()
            self.assertTrue(torch.allclose(expected, self.model(self.x), atol=1e-6, rtol=1e-6))
            with self.assertRaises(RuntimeError):
                bank.merge()
            bank.unmerge()
            self.assertTrue(torch.equal(expected, self.model(self.x)))
            for key, wrapper in bank.wrappers.items():
                self.assertTrue(torch.equal(originals[key], wrapper.weight))

    def test_close_restores_original_linear_objects_and_full_output(self):
        attention = self.model.model.language_model.layers[1].self_attn
        original_q, original_k = attention.q_proj, attention.k_proj
        original_output = self.model(self.x).detach()
        bank = install(self.model, [(1, 2)], rank=4)
        with torch.no_grad():
            for name, parameter in bank.named_parameters():
                if name.endswith(".B"):
                    parameter.normal_(std=.1)
        bank.merge()
        bank.close()
        bank.close()
        self.assertIs(attention.q_proj, original_q)
        self.assertIs(attention.k_proj, original_k)
        self.assertTrue(torch.equal(original_output, self.model(self.x)))
        with self.assertRaises(RuntimeError):
            bank.merge()

    def test_gradients_and_real_optimizer_step(self):
        bank = install(self.model, self.units, rank=4)
        optimizer = torch.optim.SGD(bank.parameters(), lr=.1)
        target = torch.randn_like(self.x)
        before = self.model(self.x).detach()
        for step in range(2):
            optimizer.zero_grad()
            (self.model(self.x) - target).square().mean().backward()
            for name, p in bank.named_parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
                # B=0 makes A's FIRST gradient exactly zero, as required by LoRA.
                if step or name.endswith(".B"):
                    self.assertGreater(float(p.grad.abs().sum()), 0, name)
            optimizer.step()
        self.assertFalse(torch.equal(before, self.model(self.x)))

    def test_nonreentrant_checkpoint_matches_outputs_and_adapter_gradients(self):
        from torch.utils.checkpoint import checkpoint
        other = copy.deepcopy(self.model)
        bank = install(self.model, self.units, rank=4)
        with torch.no_grad():
            for name, parameter in bank.named_parameters():
                if name.endswith(".B"):
                    parameter.normal_(std=.05)
        second = install(other, self.units, rank=4)
        second.load_state_dict(bank.state_dict())
        self.model.train()
        other.train()
        ordinary = self.model(self.x)
        checked = self.x
        for decoder in other.model.language_model.layers:
            checked = checkpoint(decoder, checked, use_reentrant=False)
        self.assertTrue(torch.equal(ordinary, checked))
        ordinary.square().mean().backward()
        checked.square().mean().backward()
        for (name, first), (other_name, latter) in zip(bank.named_parameters(), second.named_parameters()):
            self.assertEqual(name, other_name)
            self.assertTrue(torch.equal(first.grad, latter.grad), name)

    def test_qwen28_heads_four_gqa_groups_and_bf16_roundtrip(self):
        self.model.model.language_model.layers = nn.ModuleList([Decoder()])
        self.model.model.language_model.layers[0].self_attn = Attention(heads=28, kv=4, dim=2).to(torch.bfloat16)
        x = torch.randn(1, 3, 56, dtype=torch.bfloat16)
        expected = self.model(x).detach()
        bank = install(self.model, [(0, 2)], rank=8)
        self.assertEqual(bank.metadata["per_unit"][0]["query_heads"], list(range(14, 21)))
        self.assertTrue(torch.equal(expected, self.model(x)))
        self.assertTrue(all(p.dtype == torch.float32 for p in bank.parameters()))
        with torch.no_grad():
            for name, p in bank.named_parameters():
                if name.endswith(".B"):
                    p.normal_(std=.01)
        unmerged = self.model(x).detach()
        bank.merge()
        self.assertTrue(torch.allclose(unmerged.float(), self.model(x).float(), atol=.032, rtol=.01))
        bank.unmerge()
        self.assertTrue(torch.equal(unmerged, self.model(x)))
        bank.close()
        self.assertTrue(torch.equal(expected, self.model(x)))

    def test_saved_state_roundtrip_and_contract_validation(self):
        other = copy.deepcopy(self.model)
        bank = install(self.model, self.units, rank=4)
        with torch.no_grad():
            for p in bank.parameters():
                p.normal_(std=.1)
        second = install(other, self.units, rank=4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            bank.save(path)
            second.load(path)
            self.assertTrue(torch.equal(self.model(self.x), other(self.x)))
            with self.assertRaises(FileExistsError):
                bank.save(path)
        state = bank.state_dict()
        first_key = next(iter(state["parameters"]))
        state["parameters"][first_key].fill_(float("nan"))
        with self.assertRaises(ValueError):
            second.load_state_dict(state)
        second.merge()
        with self.assertRaises(RuntimeError):
            second.load_state_dict(bank.state_dict())
        second.unmerge()

    def test_random_control_exact_layer_and_parameter_match(self):
        before = torch.get_rng_state().clone()
        control = matched_random_units(self.model, self.units, seed=31, disjoint=True)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(control, matched_random_units(self.model, self.units, seed=31, disjoint=True))
        self.assertFalse(set(control) & set(self.units))
        base = copy.deepcopy(self.model)
        a = install(self.model, self.units, rank=8)
        b = install(base, control, rank=8)
        self.assertEqual(a.metadata["parameter_count"], b.metadata["parameter_count"])
        self.assertEqual(a.metadata["query_head_count"], b.metadata["query_head_count"])
        self.assertEqual(sorted(layer for layer, _ in control), sorted(layer for layer, _ in self.units))
        self.assertEqual(len(available_units(base)), 16)

    def test_invalid_unit_rosters_fail_before_mutation(self):
        for roster in ([(0, 0), (0, 0)], [(0, 4)], [(4, 0)], [], [(True, 0)]):
            with self.assertRaises(ValueError):
                install(self.model, roster)
        self.assertTrue(all(p.requires_grad for p in self.model.parameters()))
        with self.assertRaises(ValueError):
            matched_random_units(self.model, [(0, 0), (0, 1), (0, 2)], 1, disjoint=True)
        install(self.model, self.units)
        with self.assertRaises(ValueError):
            install(self.model, [(0, 0)])

    def test_saliency_exact_head_aggregation_and_no_forward_change(self):
        attention = self.model.model.language_model.layers[0].self_attn
        x = self.x.clone().requires_grad_(True)
        mask = torch.tensor([[1, 0, 1, 0, 1], [1, 1, 0, 0, 0]], dtype=torch.bool)
        y0 = attention.o_proj(x)
        with HeadSaliencyCollector(self.model, token_mask=mask) as collector:
            y = attention.o_proj(x)
            self.assertTrue(torch.equal(y, y0))
            y.square().sum().backward()
            expected = (x.detach() * x.grad).abs() * mask.unsqueeze(-1)
            expected = expected.reshape(-1, 8, 3).sum((0, 2))
            self.assertTrue(torch.equal(collector.scores()[0], expected))
            self.assertTrue(torch.equal(collector.scores(normalize=True)[0], expected / mask.sum()))
            grouped = collector.group_scores()
            for group in range(4):
                self.assertEqual(grouped[(0, group)], float(expected[group * 2:group * 2 + 2].sum()))
            collector.reset()
            self.assertEqual(collector.scores(), {})
        self.assertEqual(len(attention.o_proj._forward_pre_hooks), 0)

    def test_saliency_real_attention_backward_and_strict_missing_grad(self):
        self.model.requires_grad_(False)
        with HeadSaliencyCollector(self.model) as collector:
            with self.assertRaises(RuntimeError):
                self.model(self.x)
            self.model(self.x.clone().requires_grad_(True)).square().mean().backward()
            self.assertEqual(len(collector.group_scores()), 16)
            self.assertTrue(all(value > 0 for value in collector.group_scores().values()))
            selected = select_top_units(collector.group_scores(), 8)
            self.assertEqual(len(selected), 8)
        self.assertFalse(torch.cuda.is_initialized())

    def test_tie_selection_is_stable(self):
        self.assertEqual(select_top_units({(1, 1): 1., (0, 2): 1., (0, 0): 2.}, 2), [(0, 0), (0, 2)])


if __name__ == "__main__":
    unittest.main()
