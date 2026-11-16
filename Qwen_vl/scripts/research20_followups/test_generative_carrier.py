"""Small numerical gates for the learning adapter, with no model/data loading."""
import types
import torch
from scripts.research20_followups.generative_carrier import FourStreamResidual, gold_from_packet, training_spent


def test_zero_adapter_is_exact_and_cannot_mix_streams():
    torch.manual_seed(2)
    m = FourStreamResidual(width=12,rank=3)
    x = [torch.randn(5,12)*(i+1) for i in range(4)]
    y = m(x)
    assert all(torch.equal(a,b) for a,b in zip(x,y))
    with torch.no_grad(): m.down[2].weight.fill_(.1)
    changed = m(x)
    assert not torch.equal(changed[2],x[2])
    assert all(torch.equal(changed[i],x[i]) for i in (0,1,3))


def test_all_streams_learn_known_targets_including_zero_input():
    torch.manual_seed(6)
    m = FourStreamResidual(width=12,rank=4)
    x = [torch.randn(7,12) for _ in range(4)]
    x[0][0].zero_()
    teacher = FourStreamResidual(width=12,rank=4)
    teacher.load_state_dict(m.state_dict())
    with torch.no_grad():
        for d in teacher.down: d.weight.normal_(std=.1)
        target = [v.detach() for v in teacher(x)]
    opt = torch.optim.Adam(m.parameters(),lr=.03)
    initial = None
    for step in range(70):
        opt.zero_grad(); y=m(x)
        loss=sum((a-b).square().mean() for a,b in zip(y,target))
        if initial is None: initial=float(loss.detach())
        loss.backward()
        assert all(d.weight.grad is not None and torch.isfinite(d.weight.grad).all() for d in m.down)
        opt.step()
    assert float(loss.detach()) < initial*.05
    assert all(torch.isfinite(v).all() for v in m(x))


def test_bfloat16_interface_preserves_gradient_to_fp32_parameters():
    torch.manual_seed(1)
    m=FourStreamResidual(width=8,rank=2)
    x=[torch.randn(3,8).bfloat16() for _ in range(4)]
    y=m(x)
    assert all(v.dtype==torch.bfloat16 for v in y)
    sum(v.float().square().mean() for v in y).backward()
    assert all(d.weight.grad is not None and d.weight.grad.abs().sum()>0 for d in m.down)


def test_native_sequence_targets_causality_checkpoint_and_four_gradients():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
    from scripts.multistream_oracle.oracle import forward_gold, frozen_decoder
    torch.manual_seed(33)
    config=Qwen3VLTextConfig(vocab_size=32,hidden_size=64,intermediate_size=96,
        num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,head_dim=16,
        attention_dropout=0.,rope_scaling={'rope_type':'default','mrope_section':[2,3,3]})
    config._attn_implementation='sdpa'
    text=Qwen3VLTextModel(config)
    model=torch.nn.Module(); model.text=text; model.lm_head=torch.nn.Linear(64,32,bias=False)
    model.eval().requires_grad_(False)
    positions=torch.arange(12).reshape(1,1,-1).expand(3,1,-1)
    engine=types.SimpleNamespace(model=model,text=text,
        inner=types.SimpleNamespace(get_input_embeddings=lambda:text.embed_tokens),
        positions_full=lambda prep:(positions,None))
    ctx=dict(prep=dict(ids=torch.arange(12)[None],n_vis=8,img_start=2,img_end=10),
        V=torch.randn(8,64),DS=[torch.randn(8,64) for _ in range(3)])
    keep=torch.tensor([0,2,4,6]); source=[v[keep] for v in (ctx['V'],*ctx['DS'])]
    module=FourStreamResidual(width=64,rank=8)
    with frozen_decoder(engine,checkpointing=True):
        streams=module(source)
        batch=gold_from_packet(engine,ctx,keep,streams,torch.tensor([4,7,31]))
        logits,loss=forward_gold(engine,batch)
        assert batch.prediction_positions.tolist()==[7,8,9]
        assert batch.inputs['position_ids'][:,:,-2:].tolist()==[[[12,13]]]*3
        loss.backward()
    assert all(d.weight.grad is not None and d.weight.grad.abs().sum()>0 for d in module.down)
    assert all(p.grad is None for p in model.parameters())
    assert not text.is_gradient_checkpointing
    with frozen_decoder(engine),torch.no_grad():
        different=gold_from_packet(engine,ctx,keep,module(source),torch.tensor([4,8,30]))
        other,_=forward_gold(engine,different)
    torch.testing.assert_close(logits[:2],other[:2],rtol=1e-5,atol=1e-6)
    assert not torch.equal(logits[2],other[2])


def test_resume_costs_failed_orphan_updates_and_rejects_unknown_cost(tmp_path):
    import json
    import pytest
    p=tmp_path/'events'; p.mkdir()
    for name,state,elapsed in [('a','complete',200.),('b','failed',350.)]:
        (p/f'{name}_train_step_0.json').write_text(json.dumps(dict(state=state,elapsed_ms=elapsed)))
    assert training_spent(tmp_path)==.55
    (p/'c_train_step_1.json').write_text(json.dumps(dict(state='running')))
    with pytest.raises(RuntimeError,match='unknown cost'): training_spent(tmp_path)
