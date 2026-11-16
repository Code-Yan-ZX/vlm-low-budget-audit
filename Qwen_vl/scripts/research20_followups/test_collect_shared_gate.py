"""Read-only roster and source-order gates; no model or confirmation payloads."""
from pathlib import Path
import torch
from scripts.research20_followups.collect_shared_gate import roster,sampled_rows,capture,result_from_rows


def test_fixed_capture_rows_never_read_a_future_anchor():
    rows,anchors=sampled_rows(17,1041)
    assert len(rows)==64 and rows.unique().numel()==64
    assert bool((anchors<rows).all())
    assert bool((anchors>=17).all()) and bool((rows<1041).all())
    assert set(((anchors-17)%8).tolist())=={0}


def test_fit_and_dev_roster_are_disjoint_and_cache_is_input_only_by_contract():
    original=Path(__file__).resolve().parents[2]/'outputs/research20/run_20261116'
    items,sources=roster(original)
    assert len(items)==14 and len({i['parent_id'] for i in items})==14
    assert len([i for i in items if i['role']=='fit'])==8
    assert len([i for i in items if i['role']=='dev'])==6
    assert all(i['input_cache']['role']=='fit' for i in items[:8])
    assert len(sources)==3


def test_taps_copy_native_full_shape_values_and_restore_after_exception():
    import types
    import pytest
    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj=torch.nn.Linear(8,12,bias=False)
            self.up_proj=torch.nn.Linear(8,12,bias=False)
            self.down_proj=torch.nn.Linear(12,8,bias=False)
            self.act_fn=torch.nn.SiLU()
        def forward(self,x):return self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x))
    torch.manual_seed(7)
    layers=[types.SimpleNamespace(mlp=MLP()) for _ in range(36)]
    engine=types.SimpleNamespace(text=types.SimpleNamespace(layers=layers))
    prep=dict(ids=torch.zeros(1,1044,dtype=torch.long),img_start=17,img_end=1041)
    x=torch.randn(1,1044,8)
    expected=[layer.mlp(x).detach() for layer in layers]
    with capture(engine,prep) as (rows,selected,anchors):
        actual=[layer.mlp(x) for layer in layers]
    assert all(torch.equal(a,b) for a,b in zip(actual,expected))
    assert all(not module._forward_hooks and not module._forward_pre_hooks for layer in layers for module in layer.mlp.modules())
    torch.testing.assert_close(rows[0]['x'],x[0,selected])
    torch.testing.assert_close(rows[0]['y'],expected[0][0,selected])
    torch.testing.assert_close(rows[0]['ga'],layers[0].mlp.act_fn(layers[0].mlp.gate_proj(x))[0,anchors])
    with pytest.raises(RuntimeError,match='intentional'):
        with capture(engine,prep):raise RuntimeError('intentional')
    assert all(not module._forward_hooks and not module._forward_pre_hooks for layer in layers for module in layer.mlp.modules())


def test_reconstruct_complete_result_keeps_failed_cost_and_unknown_wall(tmp_path):
    import json
    events=tmp_path/'events';events.mkdir()
    for number,(name,state,ms) in enumerate([('load_engine','complete',100.),('prepare_x','failed',300.),('capture_y','complete',200.)]):
        (events/f'{number}.json').write_text(json.dumps(dict(name=name,state=state,elapsed_ms=ms)))
    rows=[dict(role='fit',prediction=None) for _ in range(8)]+[dict(role='dev',prediction={}) for _ in range(6)]
    result=result_from_rows(tmp_path,rows)
    assert result['state']=='complete' and result['native_full_qa_calls']==6 and result['fit_prefills']==8
    assert result['parent_work_seconds']==.5 and result['cumulative_recorded_load_ms']==100.
    assert result['process_wall_seconds'] is None
