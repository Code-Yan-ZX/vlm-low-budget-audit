"""Meaningful CPU gates using the installed native Qwen3 text model."""
from types import SimpleNamespace

import pytest
import torch

from scripts.research20.decoder import infer_packet, clear_prefix_cache, importance_sample


def fixture():
    from model.native_qwen3 import NativeEngine
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
    torch.manual_seed(193)
    config=Qwen3VLTextConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=5,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,
        rope_scaling={'rope_type':'default','mrope_section':[2,1,1]})
    config._attn_implementation='sdpa'
    text=Qwen3VLTextModel(config).eval().requires_grad_(False)
    head=torch.nn.Linear(32,64,bias=False).eval().requires_grad_(False)
    engine=object.__new__(NativeEngine)
    engine.text=text;engine._layer_calls=0;engine.eos_ids={-1}
    engine.model=SimpleNamespace(lm_head=head,get_input_embeddings=text.get_input_embeddings)
    pos=torch.arange(24).reshape(1,1,24).expand(3,1,24).clone()
    pos[1,0,2:18]=torch.arange(16)//4+2
    pos[2,0,2:18]=torch.arange(16)%4+2
    engine.inner=SimpleNamespace(get_input_embeddings=text.get_input_embeddings,
        get_rope_index=lambda *a,**kw:(pos,torch.tensor([[0]])))
    engine.tok=SimpleNamespace(decode=lambda ids,**kw:' '.join(map(str,ids)))
    prep=dict(ids=torch.randint(0,64,(1,24)),img_start=2,img_end=18,n_vis=16,gthw=None)
    packet=dict(prep=prep,V=torch.randn(16,32),DS=[torch.randn(16,32)*.01 for _ in range(3)],
                source_image_sha256='synthetic-only')
    return engine,packet


@pytest.mark.parametrize('key,variant',[
    ('influence','method'),('influence','scalar'),('influence','value_norm'),('moments','method'),('moments','count'),
    ('value_refit','method'),('value_refit','original'),('phase','method'),('phase','rotated'),
    ('importance_sample','method'),('importance_sample','count'),('importance_sample','no_weight'),
    ('freeze','method'),('freeze','compute_control'),('causal_order','method'),
    ('causal_order','raster'),('causal_order','random'),('causal_order','full'),
    ('causal_order','reverse'),('causal_order','full_raster'),('causal_order','full_reverse'),
    ('causal_order','full_random'),
    ('lazy_retrieval','method'),('lazy_retrieval','dynamic'),('retirement','method'),
    ('retirement','fixed'),('shared_prefix','method'),('shared_prefix','full'),
    ('graft','method'),('graft','hard'),('graft','dense_pruned')])
def test_native_real_layers_all_mechanisms_execute_and_clean_hooks(key,variant):
    eng,packet=fixture()
    result=infer_packet(eng,packet,dict(key=key,variant=variant,k=4),cap=4,fixed=True)
    assert len(result['token_ids'])==4 and result['elapsed_ms']>0
    assert not result['audit']['answer_in_selection']
    assert all(not l.self_attn._forward_pre_hooks for l in eng.text.layers)
    assert all(p.grad is None for p in eng.text.parameters())
    assert all(x>0 for x in result['stages_ms'].values())


def test_lazy_certified_and_full_scan_retrieval_generate_identically():
    eng,packet=fixture()
    a=infer_packet(eng,packet,dict(key='lazy_retrieval',variant='method',k=4,
                                 debug_selection_identity=True),cap=12,fixed=True)
    b=infer_packet(eng,packet,dict(key='lazy_retrieval',variant='dynamic',k=4),cap=12,fixed=True)
    assert a['token_ids']==b['token_ids']
    assert a['audit']['full_scans']<=b['audit']['full_scans']
    assert a['audit']['debug_selection_checks']==11*5*2
    assert a['audit']['debug_selection_mismatches']==0


def test_shared_prefix_different_question_matches_fresh_dense_native():
    eng,packet=fixture();clear_prefix_cache(eng)
    first=infer_packet(eng,packet,dict(key='shared_prefix',variant='full',k=4),cap=4,fixed=True)
    assert not first['audit']['shared_prefix_hit']
    packet['prep']['ids']=packet['prep']['ids'].clone()
    packet['prep']['ids'][:,-4:]=torch.tensor([[31,32,33,34]])
    reused=infer_packet(eng,packet,dict(key='shared_prefix',variant='full',k=4),cap=4,fixed=True)
    assert reused['audit']['shared_prefix_hit']
    clear_prefix_cache(eng)
    fresh=infer_packet(eng,packet,dict(key='shared_prefix',variant='full',k=4),cap=4,fixed=True)
    assert reused['token_ids']==fresh['token_ids']


def test_freeze_skipped_compute_matches_same_state_update_control():
    eng,packet=fixture()
    a=infer_packet(eng,packet,dict(key='freeze',variant='method'),cap=6,fixed=True)
    b=infer_packet(eng,packet,dict(key='freeze',variant='compute_control'),cap=6,fixed=True)
    assert a['token_ids']==b['token_ids']


def test_full_cache_retention_preserves_native_generation():
    eng,packet=fixture()
    state=eng.prefill(packet['prep'],packet['V'],packet['DS'],None,deepstack=True)
    ids,_=eng.decode(state,6,ignore_eos=True)
    for key in ('influence','value_refit','attention_kv'):
        result=infer_packet(eng,packet,dict(key=key,k=16),cap=6,fixed=True)
        assert result['token_ids']==ids


def test_importance_sampling_support_padding_and_estimator_identity():
    scores=torch.tensor([[1.,0.,0.,0.],[.1,.2,.3,.4]])
    chosen,bias,p,counts=importance_sample(scores,16,11)
    assert bool((p>0).all()) and torch.allclose(p.sum(-1),torch.ones(2))
    assert all(1<=c<=4 for c in counts)
    assert all(bool(torch.isneginf(bias[h,c:]).all()) for h,c in enumerate(counts))
    # The merged estimator is algebraically identical to all individual draws.
    for h,c in enumerate(counts):
        reconstructed_counts=(bias[h,:c].exp()*16*p[h,chosen[h,:c]])
        assert torch.allclose(reconstructed_counts,reconstructed_counts.round(),atol=1e-5)
        assert abs(float(reconstructed_counts.sum())-16)<1e-4


def test_sampling_seed_reproducible_but_not_best_seed_selection():
    scores=torch.ones(2,64)
    a=importance_sample(scores,16,11)
    b=importance_sample(scores,16,11)
    c=importance_sample(scores,16,23)
    assert torch.equal(a[0],b[0]) and torch.equal(a[1],b[1])
    assert not torch.equal(a[0],c[0])


def test_enumerated_sampling_numerator_denominator_unbiased_but_ratio_biased():
    # Exhaust all possible m=1 draws: distinguishes the claimed estimator
    # identity from the false claim that self-normalized attention is unbiased.
    p=torch.tensor([.5,.5],dtype=torch.float64)
    weight=torch.tensor([1.,4.],dtype=torch.float64)
    value=torch.tensor([0.,1.],dtype=torch.float64)
    numerator=weight*value/p;denominator=weight/p
    assert torch.allclose((p*numerator).sum(),(weight*value).sum())
    assert torch.allclose((p*denominator).sum(),weight.sum())
    assert not torch.allclose((p*numerator/denominator).sum(),(weight*value).sum()/weight.sum())


def test_cancellation_selection_really_changes_scalar_rank_set():
    eng,packet=fixture()
    a=infer_packet(eng,packet,dict(key='influence',variant='method',k=4),cap=2,fixed=True)
    b=infer_packet(eng,packet,dict(key='influence',variant='scalar',k=4),cap=2,fixed=True)
    assert a['audit']['cancellation_candidate_pool']==8
    assert a['audit']['per_layer_head_indices']!=b['audit']['per_layer_head_indices']


def test_full_raster_identity_and_random_order_seed_changes():
    eng,packet=fixture()
    state=eng.prefill(packet['prep'],packet['V'],packet['DS'],None,deepstack=True)
    ids,_=eng.decode(state,4,ignore_eos=True)
    result=infer_packet(eng,packet,dict(key='causal_order',variant='full_raster',k=4),cap=4,fixed=True)
    assert result['token_ids']==ids
    a=infer_packet(eng,packet,dict(key='causal_order',variant='full_random',seed=11),cap=2,fixed=True)
    b=infer_packet(eng,packet,dict(key='causal_order',variant='full_random',seed=23),cap=2,fixed=True)
    assert a['audit']['causal_traversal']!=b['audit']['causal_traversal']


@pytest.mark.parametrize('fixed_step',[1,4,8])
def test_fixed_retirement_occurs_at_declared_generated_step(fixed_step):
    eng,packet=fixture()
    result=infer_packet(eng,packet,dict(key='retirement',variant='fixed',fixed_step=fixed_step,k=4),cap=10,fixed=True)
    assert result['audit']['retired_at']==fixed_step
    assert result['audit']['visual_mass']==[]
    assert result['audit']['retirement_trigger']=='fixed_step'


def test_graft_controls_count_only_executed_prefills():
    eng,packet=fixture()
    result=infer_packet(eng,packet,dict(key='graft',variant='dense_pruned',k=4),cap=3,fixed=True)
    assert result['audit']['prefill_passes']==1


def test_fp32_retrieval_error_bound_and_failclosed_inputs():
    from scripts.research20.decoder import _retrieval_logits,_retrieval_error_bound,_retrieval_movement_bound
    torch.manual_seed(731)
    q=torch.randn(4,128);keys=torch.randn(4,64,128)
    scale=128**-.5;max_abs=keys.double().abs().amax(1)
    actual=_retrieval_logits(q,keys,scale).double()
    mathematical=(q.double()[:,None]*keys.double()).sum(-1)*float(torch.tensor(scale,dtype=torch.float32))
    error,safe=_retrieval_error_bound(q,max_abs,scale)
    assert bool(safe.all())
    assert bool(((actual-mathematical).abs()<=error[:,None]).all())
    changed=q+torch.randn_like(q)*1e-4
    movement=_retrieval_movement_bound(changed,q,max_abs,scale)
    difference=((changed.double()-q.double())[:,None]*keys.double()).sum(-1).abs()*float(torch.tensor(scale,dtype=torch.float32))
    assert bool((difference<=movement[:,None]).all())
    q[0,0]=torch.finfo(torch.float32).tiny/2
    q[1,0]=torch.inf;q[2,0]=torch.nan;q[3,0]=torch.finfo(torch.float32).max
    _,safe=_retrieval_error_bound(q,max_abs,scale)
    assert not bool(safe.any())


def test_shared_token_numerical_gate_has_exact_nulls():
    from scripts.research20.gpu_gates import freeze_numerical_gate
    eng,packet=fixture()
    result=freeze_numerical_gate(eng,packet,cap=4)
    assert result['gate_pass']
    assert result['no_freeze']['logits_bitwise_equal']
    assert result['k_full']['hidden_bitwise_equal']
    assert len(result['freeze']['steps'])==4


@pytest.mark.parametrize('key,variant',[
    ('moments','method'),('moments','count'),('phase','method'),('phase','rotated'),('shared_prefix','full')])
def test_methods_without_prefill_query_dependency_do_not_capture(monkeypatch,key,variant):
    from scripts.research20 import decoder
    def forbidden(*args,**kwargs):raise AssertionError('Unused prefill query capture')
    monkeypatch.setattr(decoder,'capture_queries',forbidden)
    eng,packet=fixture()
    result=infer_packet(eng,packet,dict(key=key,variant=variant,k=4),cap=4,fixed=True)
    assert not result['audit']['probe_capture_charged_to_prefill']
    if key=='shared_prefix':
        repeated=infer_packet(eng,packet,dict(key=key,variant=variant,k=4),cap=4,fixed=True)
        assert repeated['audit']['shared_prefix_hit']
        assert repeated['token_ids']==result['token_ids']


def test_count_only_clusters_and_bias_skip_unused_second_moments_and_q(monkeypatch):
    from scripts.research20 import decoder
    keys=torch.randn(2,16,8);values=torch.randn_like(keys)
    a=decoder._clusters(keys,values,4)
    b=decoder._clusters(keys,values,4,need_variance=False)
    assert b[2] is None
    assert all(torch.equal(a[i],b[i]) for i in (0,1,3))
    def forbidden(*args,**kwargs):raise AssertionError('Count bias needs no extra Q')
    monkeypatch.setattr(decoder,'_q',forbidden)
    eng,packet=fixture()
    result=infer_packet(eng,packet,dict(key='moments',variant='count',k=4),cap=4,fixed=True)
    assert result['audit']['per_layer_head_indices'] is None
