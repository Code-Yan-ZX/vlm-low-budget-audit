"""CPU gates for the trained carrier and the native generation intervention."""
import json

import pytest
import torch

from scripts.research20 import common
from scripts.research20.state_transport import (
    _input_roster, _prefill, fit_transport, generate_transport, predict_delta,
    uniform_pool_packet,
)
from scripts.research20.test_decoder import fixture


def test_closed_form_carrier_learns_held_out_linear_residual_and_bad_pairing_does_not():
    g=torch.Generator().manual_seed(501)
    x=torch.randn(144,16,generator=g)
    vx=torch.randn(36,16,generator=g)
    target_map=torch.randn(16,16,generator=g)*.1
    offset=torch.randn(16,generator=g)*.03
    y=x@target_map+offset;vy=vx@target_map+offset
    models=[]
    for seed in (11,23,37):
        model,report=fit_transport(x,y,vx,vy,seed=seed,rank=16,ridge_ratio=1e-5)
        assert report['positive_control']['passed']
        assert report['metrics']['val']['candidate']['mse_over_no_correction']<.01
        assert report['metrics']['val']['random_pair']['mse']>report['metrics']['val']['candidate']['mse']*10
        prediction=predict_delta(vx,model)
        assert float((prediction-vy).square().mean())<.01*float(vy.square().mean())
        assert all(i!=j for i,j in enumerate(model['random_pair_permutation']))
        models.append(model)
    assert not torch.equal(models[0]['projection'],models[1]['projection'])


def test_no_correction_matches_native_compressed_generation_and_zero_map_is_identity():
    eng,ctx=fixture();p=uniform_pool_packet(ctx,4)
    expected=common.generate_packet(eng,ctx,p,cap=8,fixed=True)
    actual=generate_transport(eng,ctx,variant='no_correction',k=4,cap=8,fixed=True)
    assert actual['token_ids']==expected['token_ids']
    assert actual['positions_sha256']==expected['positions_sha256']
    assert actual['metadata']['inference_dense_teacher_calls']==0
    assert actual['metadata']['prefix_kv_edited'] is False
    model=dict(seed=11,center=torch.zeros(32),projection=torch.ones(32,2),scale=torch.ones(2),
               mean_delta=torch.zeros(32),weights=torch.zeros(2,32),random_weights=torch.zeros(2,32),
               compression_budget=4,training_pairs=144)
    corrected=generate_transport(eng,ctx,model,k=4,cap=8,fixed=True)
    assert corrected['token_ids']==expected['token_ids']
    assert corrected['metadata']['correction_norm']==0
    assert all(p.grad is None for p in eng.text.parameters())


def test_prefill_no_cache_teacher_matches_cached_prefill_state():
    eng,ctx=fixture();p=uniform_pool_packet(ctx,4)
    a,_,_,_=_prefill(eng,ctx,p,use_cache=False)
    b,_,_,_=_prefill(eng,ctx,p,use_cache=True)
    assert torch.equal(a.last_hidden_state[:,-1],b.last_hidden_state[:,-1])


def test_teacher_roster_refuses_screen_and_parent_overlap(tmp_path):
    path=tmp_path/'index.json'
    path.write_text(json.dumps(dict(input_rows=[dict(item_id='a',role='screen')],rows=[])))
    with pytest.raises(ValueError,match='FIT/VAL'):_input_roster(path)
    rows=[dict(item_id='a',dataset='doc',parent_id='same',role='fit'),
          dict(item_id='b',dataset='doc',parent_id='same',role='val')]
    path.write_text(json.dumps(dict(input_rows=rows)))
    with pytest.raises(ValueError,match='parent leakage'):_input_roster(path)


def test_all_streams_pool_and_identity_budget_preserve_native_payloads():
    eng,ctx=fixture()
    full=uniform_pool_packet(ctx,16)
    assert torch.equal(full['V'],ctx['V'])
    assert all(torch.equal(a,b) for a,b in zip(full['DS'],ctx['DS']))
    pooled=uniform_pool_packet(ctx,4)
    assert len(pooled['keep'])==4
    assert all(t.shape==(4,32) for t in [pooled['V'],*pooled['DS']])
    assert bool(torch.isfinite(pooled['V']).all())
