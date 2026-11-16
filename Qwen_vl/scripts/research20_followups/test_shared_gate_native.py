"""Real small native Qwen3 forward/backward and restoration, CPU only."""
import types
import torch
import pytest
from scripts.research20_followups.shared_gate_native import GateBank,gate_scope
from scripts.multistream_oracle.oracle import build_gold_batch,forward_gold,frozen_decoder


def fixture():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
    torch.manual_seed(60)
    config=Qwen3VLTextConfig(vocab_size=32,hidden_size=64,intermediate_size=96,
        num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,head_dim=16,
        attention_dropout=0.,rope_scaling={'rope_type':'default','mrope_section':[2,3,3]})
    config._attn_implementation='sdpa'
    text=Qwen3VLTextModel(config)
    model=torch.nn.Module();model.text=text;model.lm_head=torch.nn.Linear(64,32,bias=False)
    model.eval().requires_grad_(False)
    positions=torch.arange(12).reshape(1,1,-1).expand(3,1,-1)
    engine=types.SimpleNamespace(model=model,text=text,
        inner=types.SimpleNamespace(get_input_embeddings=lambda:text.embed_tokens),
        positions_full=lambda prep:(positions,None))
    prep=dict(ids=torch.arange(12)[None],n_vis=8,img_start=2,img_end=10)
    V=torch.randn(8,64);DS=[torch.randn(8,64) for _ in range(3)]
    return engine,prep,V,DS


def test_null_positive_and_split_shape_preserve_native_math_and_restore():
    engine,prep,V,DS=fixture();targets=torch.tensor([4,7,31])
    bank=GateBank(64,96,8,4)
    originals=[l.mlp.forward for l in engine.text.layers]
    with torch.no_grad():
        reference,_=forward_gold(engine,build_gold_batch(engine,prep,V,DS,targets))
        for mode in ('native','exact_residual_positive','split_native_shape_control'):
            with gate_scope(engine,prep,mode,bank,answer_tokens=3):
                logits,_=forward_gold(engine,build_gold_batch(engine,prep,V,DS,targets))
            torch.testing.assert_close(logits,reference,atol=1e-6,rtol=1e-5)
    assert all(a==l.mlp.forward for a,l in zip(originals,engine.text.layers))


def test_external_all_layer_gradients_survive_stock_checkpoint_recomputation():
    engine,prep,V,DS=fixture();bank=GateBank(64,96,8,4)
    targets=torch.tensor([4,7,31])
    with gate_scope(engine,prep,'anchor_residual',bank,answer_tokens=3,group_size=2):
        with frozen_decoder(engine,checkpointing=True):
            _,loss=forward_gold(engine,build_gold_batch(engine,prep,V,DS,targets))
            loss.backward()
    assert all(f.B.grad is not None and f.B.grad.abs().sum()>0 for f in bank.factors[:-1])
    # The final visual FFN output has no path to a subsequent text prediction.
    assert bank.factors[-1].B.grad is not None and bank.factors[-1].B.grad.abs().sum()==0
    assert all(p.grad is None for p in engine.model.parameters())
    assert not engine.text.is_gradient_checkpointing


def test_exception_restores_native_forward_and_rejects_attached_parameters():
    engine,prep,_,_=fixture();bank=GateBank(64,96,8,4)
    originals=[l.mlp.forward for l in engine.text.layers]
    with pytest.raises(RuntimeError,match='intentional'):
        with gate_scope(engine,prep,'anchor_residual',bank):raise RuntimeError('intentional')
    assert all(a==l.mlp.forward for a,l in zip(originals,engine.text.layers))
    engine.model.bad_attached_bank=bank
    with pytest.raises(ValueError,match='outside'): 
        with gate_scope(engine,prep,'anchor_residual',bank):pass


def test_native_decode_uses_original_forward_without_stale_layout():
    engine,prep,_,_=fixture();x=torch.randn(1,1,64)
    expected=[l.mlp(x) for l in engine.text.layers]
    with gate_scope(engine,prep,'anchor_only'):
        actual=[l.mlp(x) for l in engine.text.layers]
    assert all(torch.equal(a,b) for a,b in zip(actual,expected))


def test_final_native_layer_has_no_allocated_or_trainable_unused_factors():
    engine,prep,V,DS=fixture();bank=GateBank(64,96,8,4,layer_indices=(0,1,2))
    original_final=engine.text.layers[-1].mlp.forward
    with gate_scope(engine,prep,'anchor_residual',bank,answer_tokens=3,active_layers=(0,1,2),group_size=2):
        assert engine.text.layers[-1].mlp.forward==original_final
        with frozen_decoder(engine,checkpointing=True):
            _,loss=forward_gold(engine,build_gold_batch(engine,prep,V,DS,torch.tensor([4,7,31])))
            loss.backward()
    assert len(bank.factors)==3
    assert all(f.B.grad is not None and f.B.grad.abs().sum()>0 for f in bank.factors)
