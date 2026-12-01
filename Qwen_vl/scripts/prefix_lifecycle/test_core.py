"""CPU gates execute installed Qwen3 text layers, mRoPE and three DeepStacks."""
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

from .core import (backend_audit, build_prefix, decode, forward_span, packet_from_inputs,
                   query_prefill, spatial_keep, spatial_mean, tensor_bytes, quantized_backend_tensor_gate)


def fixture(layers=5):
    torch.manual_seed(419)
    cfg = Qwen3VLTextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        rope_scaling={'rope_type': 'default', 'mrope_section': [2, 1, 1]})
    cfg._attn_implementation = 'sdpa'
    text = Qwen3VLTextModel(cfg).eval().requires_grad_(False)
    head = torch.nn.Linear(32, 64, bias=False).eval().requires_grad_(False)
    # Two distinct visual spans with three ordinary text tokens between pages.
    ids = torch.tensor([[1, 2] + [63]*16 + [3, 4, 5] + [63]*16 + [6, 7, 8, 9, 10]])
    pos = torch.arange(ids.shape[1]).reshape(1, 1, -1).expand(3, 1, -1).clone()
    for start in (2, 21):
        pos[1, 0, start:start+16] = torch.arange(16)//4 + start
        pos[2, 0, start:start+16] = torch.arange(16)%4 + start
    inner = SimpleNamespace(get_input_embeddings=text.get_input_embeddings,
                            get_rope_index=lambda *a, **kw: (pos, torch.tensor([[0]])))
    eng = SimpleNamespace(text=text, inner=inner,
        model=SimpleNamespace(config=SimpleNamespace(image_token_id=63), lm_head=head), eos_ids={-1})
    inputs = dict(input_ids=ids, image_grid_thw=torch.tensor([[1, 8, 8], [1, 8, 8]]))
    V, DS = torch.randn(32, 32), [torch.randn(32, 32)*.01 for _ in range(3)]
    return eng, inputs, V, DS


def test_multi_page_mask_keeps_interpage_text_and_native_positions():
    eng, inputs, V, DS = fixture()
    keep = spatial_keep(inputs['image_grid_thw'])
    packet = packet_from_inputs(eng, inputs, V, DS, keep)
    assert keep.tolist() == [5, 7, 13, 15, 21, 23, 29, 31]
    assert [3, 4, 5] == packet.ids[0, 6:9].tolist()
    assert packet.visual_mask.sum() == 8
    assert len(packet.DS) == 3 and all(torch.equal(x, y[keep]) for x, y in zip(packet.DS, DS))
    assert torch.equal(packet.positions[:, :, packet.visual_mask[0]],
                       eng.inner.get_rope_index()[0][:, :, inputs['input_ids'][0].eq(63)][:, :, keep])


@pytest.mark.parametrize('layers', [5, 36])
def test_full_prefix_matches_fresh_for_two_unknown_queries_and_bank_unchanged(layers):
    eng, inputs, V, DS = fixture(layers)
    first = packet_from_inputs(eng, inputs, V, DS)
    bank = build_prefix(eng, first)
    originals = [(l.keys.clone(), l.values.clone()) for l in bank.cache.layers]
    for suffix in ([6, 7, 8, 9, 10], [11, 12, 13, 14, 15]):
        changed = dict(inputs, input_ids=inputs['input_ids'].clone())
        changed['input_ids'][0, -5:] = torch.tensor(suffix)
        packet = packet_from_inputs(eng, changed, V, DS)
        (shared, a), times = query_prefill(eng, packet, bank)
        fresh, b = forward_span(eng, packet)
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)
        assert decode(eng, packet, shared, a, cap=6, fixed=True) == decode(eng, packet, fresh, b, cap=6, fixed=True)
        assert times['branch_copy_ms'] >= 0
        for layer, (k, v) in zip(bank.cache.layers, originals):
            assert torch.equal(k, layer.keys) and torch.equal(v, layer.values)
        assert bank.cache.get_seq_length() == packet.boundary


def test_prefix_never_includes_query_and_refuses_position_or_id_changes():
    eng, inputs, V, DS = fixture()
    packet = packet_from_inputs(eng, inputs, V, DS)
    assert packet.boundary == 37 and packet.ids.shape[1] == 42
    bank = build_prefix(eng, packet)
    packet.positions = packet.positions.clone()
    packet.positions[0, 0, 2] += 1
    with pytest.raises(ValueError, match='Prefix IDs'):
        query_prefill(eng, packet, bank)
    packet = packet_from_inputs(eng, inputs, V, DS)
    packet.ids[0, 0] = 22
    with pytest.raises(ValueError, match='Prefix IDs'):
        query_prefill(eng, packet, bank)


def test_compression_uses_fresh_question_kv_and_full_selection_identity():
    eng, inputs, V, DS = fixture()
    full = packet_from_inputs(eng, inputs, V, DS)
    identity = packet_from_inputs(eng, inputs, V, DS, torch.arange(32))
    a, la = forward_span(eng, full)
    b, lb = forward_span(eng, identity)
    assert torch.equal(la, lb)
    keep = spatial_keep(inputs['image_grid_thw'])
    short = packet_from_inputs(eng, inputs, V, DS, keep)
    short_cache, _ = forward_span(eng, short)
    assert a.get_seq_length() == 42 and short_cache.get_seq_length() == 18
    assert all(l.keys.shape[-2] == 18 for l in short_cache.layers)


def test_storage_deduplicates_shared_bank_branch_and_views():
    x = torch.randn(16, 8)
    assert tensor_bytes([x, x, x[:3]])['cpu'] == x.untyped_storage().nbytes()


def test_owner_stop_sentinel_prevents_next_model_call(tmp_path, monkeypatch):
    from . import run as runner
    sentinel = tmp_path/'STOP_REQUESTED'
    monkeypatch.setattr(runner, 'STOP_FILE', sentinel)
    runner.check_deadline(float('inf'))
    sentinel.write_text('Foreign compute observed by owner monitor')
    with pytest.raises(InterruptedError, match='stop sentinel'):
        runner.check_deadline(float('inf'))


def test_actual_native_visual_model_fresh_stock_equals_prefix_branch():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig, Qwen3VLVisionConfig
    from transformers import Qwen3VLForConditionalGeneration
    eng, _, _, _ = fixture()
    vision = Qwen3VLVisionConfig(depth=4, hidden_size=32, intermediate_size=48,
        num_heads=4, patch_size=2, temporal_patch_size=2, spatial_merge_size=2,
        out_hidden_size=32, num_position_embeddings=16, deepstack_visual_indexes=[0, 1, 2])
    cfg = Qwen3VLConfig(text_config=eng.text.config.to_dict(), vision_config=vision.to_dict(),
        image_token_id=63, vision_start_token_id=61, vision_end_token_id=62, video_token_id=59)
    cfg._attn_implementation = 'sdpa'
    model = Qwen3VLForConditionalGeneration(cfg).eval().requires_grad_(False)
    eng.model, eng.inner, eng.text = model, model.model, model.model.language_model
    ids = torch.tensor([[1, 61]+[63]*16+[62, 2, 61]+[63]*16+[62, 3, 4, 5]])
    grid = torch.tensor([[1, 8, 8], [1, 8, 8]])
    pixels = torch.randn(128, 24)
    with torch.inference_mode():
        V, DS = eng.inner.visual(pixels, grid_thw=grid)
        packet = packet_from_inputs(eng, dict(input_ids=ids, image_grid_thw=grid), V, DS)
        assert packet.ids[0, packet.boundary-1] == 62
        bank = build_prefix(eng, packet)
        (branch, logits), _ = query_prefill(eng, packet, bank)
        stock = model(input_ids=ids, pixel_values=pixels, image_grid_thw=grid,
                      attention_mask=torch.ones_like(ids), use_cache=True, logits_to_keep=1)
        assert torch.allclose(logits, stock.logits, atol=1e-6, rtol=1e-5)
        assert decode(eng, packet, branch, logits, 5, True) == decode(eng, packet, stock.past_key_values, stock.logits, 5, True)


def test_spatial_mean_odd_edges_three_deepstacks_and_original_mrope():
    eng, _, _, _ = fixture()
    ids = torch.tensor([[1] + [63]*15 + [2, 3] + [63]*6 + [4, 5]])
    pos = torch.arange(ids.shape[1]).reshape(1, 1, -1).expand(3, 1, -1).clone()
    for start, h, w in ((1, 3, 5), (18, 2, 3)):
        pos[1, 0, start:start+h*w] = torch.arange(h*w)//w + start
        pos[2, 0, start:start+h*w] = torch.arange(h*w)%w + start
    eng.inner.get_rope_index = lambda *a, **kw: (pos, torch.tensor([[0]]))
    inputs = dict(input_ids=ids, image_grid_thw=torch.tensor([[1, 6, 10], [1, 4, 6]]))
    V = torch.arange(21*32).reshape(21, 32).float()
    DS = [V + value for value in (1000, 2000, 3000)]
    keep, pooled, ds = spatial_mean(eng, inputs, V, DS)
    assert keep.tolist() == [0, 2, 4, 10, 12, 14, 15, 17]
    expected = torch.stack([V[x].mean(0) for x in ([0, 1, 5, 6], [2, 3, 7, 8],
             [4, 9], [10, 11], [12, 13], [14], [15, 16, 18, 19], [17, 20])])
    assert torch.equal(pooled, expected)
    assert all(torch.equal(d, expected+value) for d, value in zip(ds, (1000, 2000, 3000)))
    packet = packet_from_inputs(eng, inputs, V, DS, keep)
    packet.V, packet.DS = pooled, ds
    assert torch.equal(packet.positions[:, :, packet.visual_mask[0]], pos[:, :, ids[0].eq(63)][:, :, keep])
    # Compacted physical cache coordinates are shorter than original mRoPE.
    cache, _ = forward_span(eng, packet)
    assert cache.get_seq_length() == len(ids[0])-21+8
    assert int(packet.positions.max()) > cache.get_seq_length()-1
    pos[1, 0, 2] += 1
    with pytest.raises(ValueError, match='row-major'):
        spatial_mean(eng, inputs, V, DS)


@pytest.mark.skipif(not backend_audit()['supported'], reason='Real Quanto backend unavailable')
def test_real_device_tensor_gate_executes_repack_on_cpu():
    eng, _, _, _ = fixture()
    result = quantized_backend_tensor_gate(eng.text.config, torch.device('cpu'))
    assert result['pass_gate'] and result['pack_dequant_append_repack']


@pytest.mark.skipif(not backend_audit()['supported'], reason='Real Quanto backend unavailable')
def test_real_quanto_packed_branch_updates_are_isolated_and_counted():
    eng, inputs, V, DS = fixture()
    packet = packet_from_inputs(eng, inputs, V, DS)
    bank = build_prefix(eng, packet, quantized=True, q_group_size=8)
    for layer in bank.cache.layers:
        layer.residual_length = 4  # Decode must execute the stock requantization path.
    state_before = [(l._quantized_keys._data._data.clone(), l._quantized_values._data._data.clone(), l.cumulative_length)
                    for l in bank.cache.layers]
    # Two independent branches execute actual stock dequantization and SDPA.
    (a, la), _ = query_prefill(eng, packet, bank)
    (b, lb), _ = query_prefill(eng, packet, bank)
    assert torch.equal(la, lb) and bool(torch.isfinite(la).all())
    assert decode(eng, packet, a, la, cap=4, fixed=True) == decode(eng, packet, b, lb, cap=4, fixed=True)
    for layer, (raw, values, length) in zip(bank.cache.layers, state_before):
        assert torch.equal(layer._quantized_keys._data._data, raw)
        assert torch.equal(layer._quantized_values._data._data, values)
        assert layer.cumulative_length == length == packet.boundary
    assert 0 < tensor_bytes(bank.cache)['cpu'] < tensor_bytes(forward_span(eng, packet)[0])['cpu']
