"""CPU checks for actual crop geometry, budget optimization and system isolation."""
from __future__ import annotations

import itertools
import math
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import pytest
import torch
from torch import nn

from . import systems as s


def test_real_crops_have_equal_budget_and_correct_source_coordinates():
    image = Image.new("RGB", (160, 100), (255, 0, 0))
    for x in range(40, 120):
        for y in range(30, 70):
            image.putpixel((x, y), (0, 255, 0))
    variants = s.build_crop_variants(image, (40, 30, 120, 70), halo_fraction=0.25)
    assert set(variants) == {"crop", "halo", "global_plus_crop", "global_plus_halo"}
    for variant in variants.values():
        assert variant.metadata["total_visual_tokens"] == 256
        assert sum(v["visual_tokens"] for v in variant.metadata["views"]) == 256
        assert variant.metadata["pixel_crop_before_encoder"]
        for view, meta in zip(variant.images, variant.metadata["views"]):
            assert list(view.size) == meta["output_size_wh"]
            l, t, r, b = meta["content_box_xyxy"]
            transform = meta["output_to_source_affine"]
            assert transform[0][0] * l + transform[0][2] == pytest.approx(meta["source_box_xyxy"][0])
            assert transform[1][1] * t + transform[1][2] == pytest.approx(meta["source_box_xyxy"][1])
            assert transform[0][0] * r + transform[0][2] == pytest.approx(meta["source_box_xyxy"][2])
            assert transform[1][1] * b + transform[1][2] == pytest.approx(meta["source_box_xyxy"][3])
    crop = variants["crop"].images[0]
    assert crop.getpixel((256, 256)) == (0, 255, 0)
    assert crop.getpixel((256, 0)) == (127, 127, 127)
    assert variants["halo"].metadata["halo_box_xyxy"] == [20, 20, 140, 80]


def test_crop_normalization_and_boundary_clipping():
    image = Image.new("RGB", (100, 80))
    a = s.build_crop_variants(image, (0, 0, 0.5, 0.5), normalized=True, halo_fraction=1)
    assert a["halo"].metadata["halo_box_xyxy"] == [0, 0, 100, 80]
    with pytest.raises(ValueError, match="inside"):
        s.build_crop_variants(image, (-1, 0, 2, 5))
    with pytest.raises(ValueError, match="identical"):
        s.build_crop_variants(image, (1, 1, 3, 4), detail_grid=(16, 16))


def test_budget_dp_matches_exhaustive_and_uses_batch_costs():
    utilities = [dict(low=0.3, high=0.9), dict(low=0.6, high=0.8),
                 dict(low=0.8, high=0.9), dict(low=0.7, high=0.9)]
    costs = {"low": {1: 2.0, 2: 2.5, 4: 4.0}, "high": {1: 5.0, 2: 6.0, 4: 9.0}}
    plan = s.allocate_batch_budget(utilities, costs, 8.5)
    assert plan.counts == {"high": 2, "low": 2}
    assert plan.cost_ms == pytest.approx(8.5)
    assert plan.actions[0] == "high"
    assert plan.utility == pytest.approx(3.2)
    exhaustive = []
    for assignment in itertools.product(costs, repeat=len(utilities)):
        counts = {a: assignment.count(a) for a in costs}
        # Exhaustive compositions for the tiny batch, independent of allocation DP.
        def price(action, n):
            if n == 0:
                return 0
            return min((c + price(action, n - b) for b, c in costs[action].items() if b <= n), default=math.inf)
        cost = sum(price(a, counts[a]) for a in costs)
        if cost <= 8.5:
            exhaustive.append(sum(row[action] for row, action in zip(utilities, assignment)))
    assert plan.utility == pytest.approx(max(exhaustive))


def test_budget_cannot_invent_batch_size_or_drop_a_query():
    with pytest.raises(ValueError, match="No complete assignment"):
        s.allocate_batch_budget([dict(a=1)] * 3, {"a": {2: 1}}, 100)
    assert s.allocate_batch_budget([dict(a=1)] * 4, {"a": {2: 1}}, 2).batches["a"] == (2, 2)
    with pytest.raises(ValueError, match="positive finite"):
        s.allocate_batch_budget([dict(a=1)], {"a": {1: -1}}, 3)
    with pytest.raises(ValueError, match="known"):
        s.allocate_batch_budget([dict(b=1)], {"a": {1: 1}}, 3)


def _depth_fixture():
    visual = SimpleNamespace(blocks=[None] * 27, spatial_merge_size=2,
                             deepstack_visual_indexes=[8, 16, 24])
    engine = SimpleNamespace(inner=SimpleNamespace(visual=visual))
    prep = dict(pv=torch.ones(16, 3), gthw=torch.tensor([[1, 4, 4]]), n_vis=4)
    return engine, prep


def test_depth_wrapper_preserves_keep_and_native_prefill_contract():
    engine, prep = _depth_fixture()
    recorded = {}
    def depth_forward(visual, pv, grid, **kwargs):
        recorded.update(kwargs)
        k = len(kwargs["keep_groups"])
        return torch.ones(k, 3), [torch.ones(k, 3) * i for i in range(3)]
    with patch.object(s, "_load_m13", return_value=SimpleNamespace(depth_sparse_forward=depth_forward)):
        selected = s.encode_at_depth(engine, prep, [3, 0], 8)
    assert recorded["L"] == 8
    assert recorded["mode"] == "drop"
    assert recorded["timings"] is None
    assert selected.keep.tolist() == [0, 3]
    assert selected.metadata["answer_in_selection"]
    assert not selected.metadata["selection_cost_included"]
    engine.prefill = lambda *args, **kwargs: (args, kwargs)
    args, kwargs = s.prefill_depth_selection(engine, prep, selected)
    assert args[1:3] == (None, None)
    assert kwargs["pos"] == "mrope3d" and kwargs["deepstack"]
    assert kwargs["V_sel"] is selected.V
    assert len(kwargs["DS_sel"]) == 3


def test_depth_wrapper_rejects_unsupported_shape_and_bad_keep_before_loading():
    engine, prep = _depth_fixture()
    with patch.object(s, "_load_m13") as loader:
        for indices in ([1, 1], [-1, 2], [0, 4], [0.0, 1.0]):
            with pytest.raises(ValueError):
                s.encode_at_depth(engine, prep, indices, 8)
        with pytest.raises(ValueError, match="integer"):
            s.encode_at_depth(engine, prep, [1], 28)
        engine.inner.visual.deepstack_visual_indexes = [7, 15, 23]
        with pytest.raises(ValueError, match="architecture"):
            s.encode_at_depth(engine, prep, [1], 8)
        loader.assert_not_called()


class ToyPatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 4)
    def forward(self, x):
        return self.proj(x)


class ToyMerger(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 6)
    def forward(self, x):
        return self.proj(x.reshape(-1, 16))


class ToyContextBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)
    def forward(self, x, cu_seqlens, position_embeddings):
        assert int(cu_seqlens[-1]) == len(x)
        assert len(position_embeddings[0]) == len(x)
        return x + 0.01 * self.proj(x) + 0.02 * x.mean(0, keepdim=True)


class ToyQwenVisual(nn.Module):
    spatial_merge_size = 2
    deepstack_visual_indexes = [8, 16, 24]
    def __init__(self):
        super().__init__()
        self.patch_embed = ToyPatchEmbed()
        self.blocks = nn.ModuleList([ToyContextBlock() for _ in range(27)])
        self.deepstack_merger_list = nn.ModuleList([ToyMerger() for _ in range(3)])
        self.merger = ToyMerger()
    def fast_pos_embed_interpolate(self, grid):
        return torch.zeros(int(grid.prod(-1).sum()), 4)
    def rot_pos_emb(self, grid):
        return torch.zeros(int(grid.prod(-1).sum()), 2)
    def forward(self, pv, grid_thw):
        x = self.patch_embed(pv)
        ds = []
        for i, block in enumerate(self.blocks):
            x = block(x, torch.tensor([0, len(x)]), (torch.ones_like(x), torch.zeros_like(x)))
            if i in self.deepstack_visual_indexes:
                ds.append(self.deepstack_merger_list[self.deepstack_visual_indexes.index(i)](x))
        return self.merger(x), ds


def test_actual_m13_cpu_function_identity_and_ds_alignment_across_depths():
    # Calls the real M13/RetinaGate functions; only the weights and tensor sizes
    # are synthetic. This catches argument/layout bugs missed by a mocked call.
    visual = ToyQwenVisual().eval()
    engine = SimpleNamespace(inner=SimpleNamespace(visual=visual))
    prep = dict(pv=torch.arange(48, dtype=torch.float32).reshape(16, 3) / 48,
                gthw=torch.tensor([[1, 4, 4]]), n_vis=4)
    reference_v, reference_ds = visual(prep["pv"], prep["gthw"])
    for depth in (0, 8, 9, 17, 25, 27):
        complete = s.encode_at_depth(engine, prep, [0, 1, 2, 3], depth)
        assert torch.equal(complete.V, reference_v)
        assert all(torch.equal(a, b) for a, b in zip(complete.DS, reference_ds))
        for mode in ("drop", "merge"):
            partial = s.encode_at_depth(engine, prep, [0, 3], depth, mode=mode)
            assert partial.V.shape == (2, 6)
            assert all(ds.shape == (2, 6) for ds in partial.DS)
            # Every already-computed DS stream must be an exact full-grid subset.
            for i, branch in enumerate(visual.deepstack_visual_indexes):
                if branch < depth:
                    assert torch.equal(partial.DS[i], reference_ds[i][[0, 3]])


class CountingMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.rows = []
    def forward(self, x):
        self.rows.append(len(x))
        return x * 2 + 1


class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = CountingMLP()
        self.attention_rows = []
    def forward(self, x):
        self.attention_rows.append(len(x))
        # Each row participates in and receives the complete-sequence attention.
        x = x + x.mean(0, keepdim=True)
        return x + self.mlp(x)


class ToyVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([ToyBlock(), ToyBlock()])
    def forward(self, pv, grid_thw):
        x = pv
        ds = []
        for block in self.blocks:
            x = block(x)
            ds.append(x)
        return x, ds


def test_sparse_mlp_executes_fewer_rows_but_attention_keeps_full_sequence():
    visual = ToyVisual().eval()
    x = torch.arange(12, dtype=torch.float32).reshape(4, 3).requires_grad_()
    mask = torch.tensor([True, False, True, False])
    with s.sparse_mlp_context(visual, {0: mask, 1: torch.zeros(4, dtype=torch.bool)}) as audit:
        output, _ = visual(x, None)
        output.sum().backward()
    assert visual.blocks[0].mlp.rows == [2]
    assert visual.blocks[1].mlp.rows == []
    assert [b.attention_rows for b in visual.blocks] == [[4], [4]]
    assert audit[0]["executed_patch_rows"] == 2 and audit[1]["executed_patch_rows"] == 0
    assert x.grad is not None and bool(torch.isfinite(x.grad).all())
    assert "forward" not in visual.blocks[0].mlp.__dict__
    assert not hasattr(visual.blocks[0].mlp, "_idea_sweep_sparse")


def test_sparse_mlp_identity_and_restore_after_exception():
    visual = ToyVisual().eval()
    x = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    gate = s.sparse_mlp_identity_gate(visual, x, torch.tensor([[1, 2, 2]]))
    assert gate["passed"] and gate["tensor_count"] == 3
    assert all(v["full_calls"] == 1 for v in gate["layers"].values())
    with pytest.raises(ValueError, match="length"):
        with s.sparse_mlp_context(visual, {0: torch.ones(3, dtype=torch.bool)}):
            visual(x, None)
    assert "forward" not in visual.blocks[0].mlp.__dict__
    with pytest.raises(ValueError, match="layer"):
        with s.sparse_mlp_context(visual, {0: [0, 1], 3: [0]}):
            pass
    assert "forward" not in visual.blocks[0].mlp.__dict__
    assert s.group_mask_to_patch_mask(torch.tensor([True, False])).tolist() == [True] * 4 + [False] * 4


class ToyEngine:
    def __init__(self):
        self.encode_calls = 0
        self.prefill_questions = []
        self.pixel_value = 1
    def prepare(self, message, dataset):
        return dict(message=message, dataset=dataset, has_image=True, n_vis=2,
                    pv=torch.ones(8, 3) * self.pixel_value,
                    gthw=torch.tensor([[1, 2, 4]]), ids=torch.tensor([[len(message)]]))
    def encode(self, prep):
        self.encode_calls += 1
        v = torch.ones(2, 3) * self.pixel_value
        return v, [v + i for i in range(3)]
    def prefill(self, prep, V, DS, keep, **kwargs):
        self.prefill_questions.append(prep["message"])
        return {"question": prep["message"], "kv": object()}
    def decode(self, state, max_new_tokens):
        return [1], "answer:" + state["question"]


def test_cache_reuses_only_features_and_questions_get_fresh_prefill():
    engine, cache = ToyEngine(), s.VisualFeatureCache()
    one = s.run_cached_question(cache, engine, "question1", "test", "page1")
    two = s.run_cached_question(cache, engine, "question-two", "test", "page1")
    assert engine.encode_calls == 1
    assert engine.prefill_questions == ["question1", "question-two"]
    assert one["prediction"] != two["prediction"]
    assert not one["cache_hit"] and two["cache_hit"]
    entry = cache._entries["page1"]
    assert set(entry.__dict__) == {"signature", "engine_id", "V", "DS"}
    summary = cache.summary()
    assert summary["hits"] == 1 and summary["requests"] == 2
    assert not summary["language_kv_cached"]
    assert summary["amortized_complete_ms"] > 0


def test_cache_detects_stale_pixels_and_engine_and_evicts():
    engine, cache = ToyEngine(), s.VisualFeatureCache(max_entries=1)
    cache.prepare(engine, "q", "d", "a")
    engine.pixel_value = 2
    with pytest.raises(ValueError, match="different visual"):
        cache.prepare(engine, "q2", "d", "a")
    engine.pixel_value = 1
    with pytest.raises(ValueError, match="another engine"):
        cache.prepare(ToyEngine(), "q3", "d", "a")
    cache.prepare(engine, "q", "d", "b")
    assert list(cache._entries) == ["b"]
    cache.prepare(engine, "q", "d", "a")
    assert engine.encode_calls == 3


def test_router_handles_fractional_repair_break_and_real_cost():
    targets = s.router_targets(torch.tensor([0.1, 0.9, 0.4]), torch.tensor([0.7, 0.4, 0.4]))
    assert torch.allclose(targets, torch.tensor([[0.6, 0], [0, 0.5], [0, 0]]))
    logits = torch.logit(torch.tensor([[0.8, 0.1], [0.2, 0.7], [0.8, 0.1]]))
    decision = s.router_decision(logits, torch.tensor([1., 1., 100.]), cost_weight=0.01)
    assert decision["use_repair"].tolist() == [True, False, False]
    assert torch.isfinite(s.router_loss(logits, [0.1, 0.9, 0.4], [0.7, 0.4, 0.4]))
    with pytest.raises(ValueError, match="normalized"):
        s.router_targets([70], [80])
    with pytest.raises(ValueError, match="nonnegative"):
        s.router_decision(logits, -1)


def test_router_can_learn_opposite_actions_from_answer_free_features():
    # Small real optimization test: repair helps positive features and harms negatives.
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        features = torch.tensor([[-2.], [-1.], [1.], [2.]])
        model, history = s.train_router(features, [1., 1., 0., 0.], [0., 0., 1., 1.],
                                        steps=100, learning_rate=0.03, hidden_dim=8)
        actions = s.router_decision(model(features), 0)["use_repair"]
        assert actions.tolist() == [False, False, True, True]
        assert history[-1] < history[0] / 5
    finally:
        torch.set_num_threads(previous_threads)
