"""CPU tests exercise native Transformers Qwen3 blocks, not a toy attention."""
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from scripts.context_substitution import encoder as e


@pytest.fixture
def case():
    with torch.random.fork_rng():
        torch.manual_seed(17)
        config = Qwen3VLVisionConfig(depth=4, hidden_size=32, intermediate_size=48,
                                    num_heads=4, patch_size=2, temporal_patch_size=2,
                                    spatial_merge_size=2, out_hidden_size=24,
                                    num_position_embeddings=16,
                                    deepstack_visual_indexes=[0, 1, 2])
        config._attn_implementation = "sdpa"
        visual = Qwen3VLVisionModel(config).eval()
        high = dict(pv=torch.randn(64, 24), gthw=torch.tensor([[1, 8, 8]]), n_vis=16)
        low = dict(pv=torch.randn(16, 24), gthw=torch.tensor([[1, 4, 4]]), n_vis=4)
        donor = dict(pv=torch.randn(16, 24), gthw=torch.tensor([[1, 4, 4]]), n_vis=4)
        yield visual, high, low, donor, torch.tensor([0, 2, 3, 8])


def _equal_streams(left, right):
    torch.testing.assert_close(left.V, right.V, rtol=0, atol=0)
    for a, b in zip(left.DS, right.DS):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_full_keep_drop_is_native_bitwise_identity(case):
    visual, high, _, _, _ = case
    with torch.no_grad():
        native_v, native_ds = visual(high["pv"], high["gthw"])
    result = e.encode_context(visual, high, torch.arange(16), mode="drop")
    torch.testing.assert_close(result.V, native_v, rtol=0, atol=0)
    for actual, expected in zip(result.DS, native_ds):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert result.metadata["context_patch_embed_rows"] == 0
    assert not result.V.requires_grad


@pytest.mark.parametrize("backend", ["sdpa", "eager"])
def test_independent_low_state_is_native_every_layer_and_reuses_qkv_once(case, backend):
    visual, _, low, _, _ = case
    visual.config._attn_implementation = backend
    with torch.no_grad():
        absolute, positions = e._positions(visual, low["gthw"])
        mapped = e._mapped_context_positions(visual, (8, 8), (4, 4), torch.device("cpu"))
        x = visual.patch_embed(low["pv"]) + absolute
        cu = torch.tensor([0, len(x)], dtype=torch.int32)
        for block in visual.blocks:
            native = block(x, cu_seqlens=cu, position_embeddings=positions)
            calls = []
            handle = block.attn.qkv.register_forward_hook(lambda _m, inp, _out: calls.append(len(inp[0])))
            try:
                actual, keys, values = e._independent_low_step(block, x, positions, mapped)
            finally:
                handle.remove()
            assert calls == [16]
            torch.testing.assert_close(actual, native, rtol=0, atol=0)
            assert keys.shape == values.shape == (16, 4, 8)
            x = actual


def test_source_coordinate_map_is_native_at_same_scale_and_uses_patch_centers(case):
    visual = case[0]
    grid = torch.tensor([[1, 4, 4]])
    _, expected = e._positions(visual, grid)
    actual = e._mapped_context_positions(visual, (4, 4), (4, 4), torch.device("cpu"))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    mapped = e._mapped_context_positions(visual, (8, 8), (4, 4), torch.device("cpu"))
    # The top-left low patch is centered at high-grid coordinate (0.5, 0.5).
    frequencies = torch.cat((visual.rotary_pos_emb.inv_freq * .5,) * 2)
    phases = torch.cat((frequencies,) * 2)
    torch.testing.assert_close(mapped[0][0], phases.cos(), rtol=0, atol=0)
    torch.testing.assert_close(mapped[1][0], phases.sin(), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["drop", "same", "zero", "wrong", "shuffled", "mixed"])
def test_each_arm_only_embeds_selected_high_pixels_and_has_three_aligned_streams(case, mode):
    visual, high, low, donor, keep = case
    calls = []
    handle = visual.patch_embed.register_forward_pre_hook(lambda _m, inp: calls.append(inp[0].clone()))
    kwargs = dict(mode=mode, low_prep=low if mode != "drop" else None)
    if mode == "wrong":
        kwargs["wrong_prep"] = donor
    timers = {}
    try:
        result = e.encode_context(visual, high, keep.flip(0), timings=timers, **kwargs)
    finally:
        handle.remove()
    patch_indices = (keep[:, None] * 4 + torch.arange(4)).flatten()
    torch.testing.assert_close(calls[0], high["pv"][patch_indices], rtol=0, atol=0)
    assert [len(x) for x in calls] == ([16] if mode == "drop" else [16, 16])
    assert result.V.shape == (4, 24)
    assert len(result.DS) == 3
    assert all(x.shape == result.V.shape and not x.requires_grad for x in result.DS)
    assert torch.equal(result.keep, keep)
    assert all(value >= 0 for value in timers.values())
    assert result.metadata["context_llm_tokens"] == 0
    assert result.metadata["complete_high_resolution_encoding"] is False
    assert result.metadata["selector_cost_included"] is False
    assert result.metadata["total_mlp_patch_rows"] == (16 if mode == "drop" else 32) * 4
    assert result.metadata["total_attention_query_key_pairs"] == (
        16**2 if mode == "drop" else 32**2 if mode == "mixed" else 16**2 + 16 * 32) * 4


def test_unselected_high_pixels_do_not_affect_any_stream(case):
    visual, high, low, _, keep = case
    changed = dict(high, pv=high["pv"].clone())
    selected = (keep[:, None] * 4 + torch.arange(4)).flatten()
    mask = torch.ones(64, dtype=torch.bool)
    mask[selected] = False
    changed["pv"][mask] = 1000
    a = e.encode_context(visual, high, keep, low_prep=low)
    b = e.encode_context(visual, changed, keep, low_prep=low)
    _equal_streams(a, b)


def test_actual_1024_to_256_group_budget_with_64_group_context(case):
    visual = case[0]
    with torch.random.fork_rng():
        torch.manual_seed(22)
        high = dict(pv=torch.randn(4096, 24), gthw=torch.tensor([[1, 64, 64]]), n_vis=1024)
        low = dict(pv=torch.randn(256, 24), gthw=torch.tensor([[1, 16, 16]]), n_vis=64)
    keep = torch.arange(256) * 4
    calls = []
    handle = visual.patch_embed.register_forward_pre_hook(lambda _m, inp: calls.append(len(inp[0])))
    try:
        result = e.encode_context(visual, high, keep, low_prep=low)
    finally:
        handle.remove()
    assert calls == [1024, 256]
    assert result.V.shape == (256, 24)
    assert all(value.shape == (256, 24) for value in result.DS)
    assert result.metadata["context_visual_tokens"] == 64
    assert result.metadata["total_attention_query_key_pairs"] == 4 * (256**2 + 1024 * 1280)
    assert result.metadata["total_mlp_patch_rows"] == 4 * 1280


def test_zero_control_preserves_denominator_but_cannot_read_low_content(case):
    visual, high, low, donor, keep = case
    a = e.encode_context(visual, high, keep, low_prep=low, mode="zero")
    b = e.encode_context(visual, high, keep, low_prep=donor, mode="zero")
    _equal_streams(a, b)
    drop = e.encode_context(visual, high, keep, mode="drop")
    assert not torch.equal(a.V, drop.V)  # zero K still consumes softmax mass
    assert a.metadata["context_zero_policy"] == "post_projection_K_and_V"


def test_shuffled_context_changes_content_positions_not_low_trajectory(case):
    visual, _, low, _, _ = case
    with torch.no_grad():
        absolute, native = e._positions(visual, low["gthw"])
        mapped = e._mapped_context_positions(visual, (8, 8), (4, 4), torch.device("cpu"))
        x = visual.patch_embed(low["pv"]) + absolute
        _, perm = e._shuffle_indices(4, 2, 4, torch.device("cpu"))
        next_a, key_a, val_a = e._independent_low_step(visual.blocks[0], x, native, mapped)
        next_b, key_b, val_b = e._independent_low_step(visual.blocks[0], x, native, mapped, perm)
        torch.testing.assert_close(next_a, next_b, rtol=0, atol=0)
        torch.testing.assert_close(val_b, val_a[perm], rtol=0, atol=0)
        assert not torch.equal(key_b, key_a[perm])  # positions must stay in place


def test_shuffled_and_wrong_controls_are_real_deterministic_interventions(case):
    visual, high, low, donor, keep = case
    rng_before = torch.get_rng_state().clone()
    same = e.encode_context(visual, high, keep, low_prep=low)
    shuffled = e.encode_context(visual, high, keep, low_prep=low, mode="shuffled", shuffle_seed=11)
    again = e.encode_context(visual, high, keep, low_prep=low, mode="shuffled", shuffle_seed=11)
    wrong = e.encode_context(visual, high, keep, low_prep=low, mode="wrong", wrong_prep=donor)
    _equal_streams(shuffled, again)
    assert not torch.equal(same.V, shuffled.V)
    assert not torch.equal(same.V, wrong.V)
    assert torch.equal(rng_before, torch.get_rng_state())
    assert shuffled.metadata["total_mlp_patch_rows"] == same.metadata["total_mlp_patch_rows"]


def test_mixed_is_plain_joint_native_encoder_baseline(case):
    visual, high, low, _, keep = case
    with torch.no_grad():
        indices = (keep[:, None] * 4 + torch.arange(4)).flatten()
        absolute, positions = e._positions(visual, high["gthw"], indices)
        low_absolute, _ = e._positions(visual, low["gthw"])
        low_positions = e._mapped_context_positions(visual, (8, 8), (4, 4), torch.device("cpu"))
        x = torch.cat((visual.patch_embed(high["pv"][indices]) + absolute,
                       visual.patch_embed(low["pv"]) + low_absolute))
        positions = tuple(torch.cat((a, b)) for a, b in zip(positions, low_positions))
        ds = []
        for index, block in enumerate(visual.blocks):
            x = block(x, cu_seqlens=torch.tensor([0, 32], dtype=torch.int32), position_embeddings=positions)
            if index in visual.deepstack_visual_indexes:
                ds.append(visual.deepstack_merger_list[index](x[:16]))
        v = visual.merger(x[:16])
    actual = e.encode_context(visual, high, keep, low_prep=low, mode="mixed")
    _equal_streams(actual, SimpleNamespace(V=v, DS=ds))


@pytest.mark.parametrize("keep", [[], [0, 0], [-1, 2], [0, 16], [0., 1.], [True, False]])
def test_invalid_keep_cannot_silently_change_the_budget(case, keep):
    visual, high, low, _, _ = case
    with pytest.raises(ValueError):
        e.encode_context(visual, high, keep, low_prep=low)


def test_invalid_context_training_and_backend_fail_closed(case):
    visual, high, low, _, keep = case
    with pytest.raises(ValueError, match="low_prep"):
        e.encode_context(visual, high, keep)
    with pytest.raises(ValueError, match="explicit donor"):
        e.encode_context(visual, high, keep, low_prep=low, mode="wrong")
    with pytest.raises(ValueError, match="identical"):
        e.encode_context(visual, high, keep, low_prep=low, mode="wrong", wrong_prep=low)
    with pytest.raises(ValueError, match="n_vis"):
        e.encode_context(visual, dict(high, n_vis=15), keep, mode="drop")
    visual.train()
    with pytest.raises(ValueError, match="eval"):
        e.encode_context(visual, high, keep, mode="drop")
    visual.eval()
    visual.config._attn_implementation = "flash_attention_2"
    with pytest.raises(ValueError, match="backend"):
        e.encode_context(visual, high, keep, mode="drop")


def test_encoder_does_not_access_answers_questions_or_high_features(case):
    visual, high, low, _, keep = case

    class Restricted(dict):
        def __getitem__(self, key):
            assert key in {"pv", "gthw", "n_vis"}, f"Forbidden field access: {key}"
            return super().__getitem__(key)

    result = e.encode_context(visual, Restricted(high), keep, low_prep=Restricted(low))
    assert result.metadata["answer_fields_accessed"] is False
    assert result.metadata["selection_audit_external_required"] is True


def test_prefill_preserves_native_source_keep_and_deepstack(case):
    visual, high, low, _, keep = case
    result = e.encode_context(visual, high, keep, low_prep=low)
    calls = []
    engine = SimpleNamespace(prefill=lambda *args, **kwargs: calls.append((args, kwargs)) or "state")
    assert e.prefill_context(engine, high, result) == "state"
    args, kwargs = calls[0]
    assert args[0] is high and args[1:3] == (None, None)
    assert args[3] is result.keep
    assert kwargs["V_sel"] is result.V
    assert all(a is b for a, b in zip(kwargs["DS_sel"], result.DS))
    assert kwargs["deepstack"] is True and kwargs["pos"] == "mrope3d"
