import pytest
import torch

from .run import donor_map, fixed_keep, freeze_decision


def test_pixel_selector_is_answer_free_deterministic_and_exact():
    prep = dict(n_vis=1024,gthw=torch.tensor([[1,64,64]]),pv=torch.zeros(4096,12))
    prep['pv'][4000:4004] = torch.arange(12)
    first = fixed_keep(prep)
    assert len(first) == len(first.unique()) == 256
    assert torch.equal(first, fixed_keep(prep))
    assert 1000 in first
    axis = torch.arange(2,32,4)
    assert all(int(i) in first for i in (axis[:,None]*32+axis[None,:]).reshape(-1))


def test_selector_rejects_wrong_native_grid():
    with pytest.raises(ValueError):
        fixed_keep(dict(n_vis=256,gthw=torch.tensor([[1,32,32]]),pv=torch.zeros(1024,12)))


def test_donors_are_same_domain_independent_and_fixed():
    rows = [dict(item_id=str(i),parent_id='p'+str(i),image_sha256='sha'+str(i)) for i in range(3)]
    manifest = dict(datasets={'d':{'screen':rows}})
    donors = donor_map(manifest,'screen')
    assert donors['0']['item_id']=='1'
    assert donors['2']['item_id']=='0'
    rows[1]['parent_id']='p0'
    with pytest.raises(ValueError):
        donor_map(manifest,'screen')


def test_decision_freeze_resumes_and_rejects_changed_evidence(tmp_path):
    result=dict(decision='go',mechanism={},deployability={},next_stage={},updated='old')
    row=dict(phase='screen',item='q',arm='lr_context',cap=128,block=0,score=.8)
    first=freeze_decision(tmp_path,result,[row])
    result['updated']='new'
    assert freeze_decision(tmp_path,result,[row])==first
    with pytest.raises(ValueError):
        freeze_decision(tmp_path,result,[dict(row,score=.9)])
