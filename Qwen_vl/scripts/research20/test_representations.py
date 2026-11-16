"""Numerical and native CPU-interface checks; never scientific QA evidence."""
import pytest
import torch
from scripts.research20 import representations as r


@pytest.mark.parametrize('method,variant',[(2,'candidate'),(2,'shared'),(2,'spatial'),(2,'permuted'),
    (3,'candidate'),(3,'medoids'),(3,'mean'),(3,'random'),(6,'candidate'),(6,'edge'),(6,'degree'),
    (7,'candidate'),(7,'raw'),(7,'random'),(9,'candidate'),(9,'main'),(9,'uniform'),(9,'random')])
def test_feature_packet_contract(method,variant):
    torch.manual_seed(3);x=torch.randn(64,32);ds=[torch.randn_like(x) for _ in range(3)]
    before=[a.clone() for a in [x,*ds]]
    p=r.compress_features(method,x,ds,16,variant=variant)
    assert p['V'].shape==(16,32) and len(p['DS'])==3
    assert len(p['keep'].unique())==16 and bool(torch.all(p['keep'][1:]>p['keep'][:-1]))
    assert all(torch.isfinite(a).all() for a in [p['V'],*p['DS']])
    assert all(torch.equal(a,b) for a,b in zip(before,[x,*ds]))


def test_four_stream_identity_not_an_approximation():
    x=torch.randn(64,32);ds=[torch.randn_like(x) for _ in range(3)]
    for i in (2,3,6,7,9):
        p=r.compress_features(i,x,ds,64)
        assert torch.equal(p['V'],x)
        assert all(torch.equal(a,b) for a,b in zip(p['DS'],ds))


def test_three_bit_real_payload_and_reconstruction():
    x=torch.linspace(-3,3,256).reshape(2,128)
    payload,info=r.pack_three_bit(x)
    assert isinstance(payload,bytes) and len(payload)==96+4
    y=r.unpack_three_bit(payload,info,'cpu',torch.float32)
    assert y.shape==x.shape and torch.isfinite(y).all()
    assert y.unique().numel()<=7
    assert float((x-y).abs().max())<=.501
    payload2,info2=r.pack_three_bit(y)
    assert payload==payload2 and info==info2


def test_cross_stream_controls_have_exact_same_byte_budget():
    torch.manual_seed(5);v=torch.randn(64,128).to(torch.bfloat16);ds=[torch.randn_like(v) for _ in range(3)]
    values=[]
    for variant in ('candidate','independent','shuffled'):
        out,streams,meta=r.quantize_streams(v,ds,variant)
        assert out.dtype==v.dtype and all(x.shape==v.shape for x in streams)
        values.append(meta['payload_bytes'])
        assert meta['payload_bytes']<meta['input_bytes']
    assert len(set(values))==1


def _tiny_vision():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
    config=Qwen3VLVisionConfig(depth=10,hidden_size=32,intermediate_size=64,num_heads=4,
        patch_size=2,spatial_merge_size=2,temporal_patch_size=1,out_hidden_size=32,
        num_position_embeddings=64,deepstack_visual_indexes=[2,5,8])
    config._attn_implementation='sdpa'
    return Qwen3VLVisionModel(config).eval()


@pytest.mark.parametrize('kind',['ffn','attention'])
def test_native_full_identity_and_scoped_restoration(kind):
    torch.manual_seed(7);vision=_tiny_vision();pv=torch.randn(64,12);grid=torch.tensor([[1,8,8]])
    manager=r._vision_ffn_context if kind=='ffn' else r._vision_landmark_context
    with torch.no_grad():
        expected=vision(pv,grid_thw=grid);audit=[]
        with manager(vision,'full',audit):actual=vision(pv,grid_thw=grid)
        restored=vision(pv,grid_thw=grid)
    for got in (actual,restored):
        assert torch.equal(got[0],expected[0])
        assert all(torch.equal(a,b) for a,b in zip(got[1],expected[1]))
    assert len(audit)==2


@pytest.mark.parametrize('variant',['candidate','nearest','skip'])
def test_native_sparse_ffn_executes_only_half_rows(variant):
    vision=_tiny_vision();pv=torch.randn(64,12);grid=torch.tensor([[1,8,8]]);audit=[]
    with torch.no_grad(),r._vision_ffn_context(vision,variant,audit):out=vision(pv,grid_thw=grid)
    assert out[0].shape==(16,32) and all(torch.isfinite(x).all() for x in [out[0],*out[1]])
    assert len(audit)==2 and all(a['executed_patch_rows']==32 and a['dense_patch_rows']==64 for a in audit)


def test_native_landmarks_retain_queries_and_physically_shorten_kv():
    vision=_tiny_vision();pv=torch.randn(64,12);grid=torch.tensor([[1,8,8]]);audit=[]
    with torch.no_grad(),r._vision_landmark_context(vision,'candidate',audit):out=vision(pv,grid_thw=grid)
    assert out[0].shape==(16,32) and all(torch.isfinite(x).all() for x in [out[0],*out[1]])
    assert len(audit)==2 and all(a['query_rows']==64 and a['key_value_rows']==16 for a in audit)
