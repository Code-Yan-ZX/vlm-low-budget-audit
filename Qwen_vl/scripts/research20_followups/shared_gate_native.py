"""Temporary native-decoder integration for the separately tested gate core.

Factors remain external to the frozen decoder. The scope spans backward when
checkpointing is used, so recomputation executes the same explicit operator.
No model, data, CUDA work or experiment is started on import.
"""
from __future__ import annotations

from contextlib import contextmanager
import torch
from torch import nn

from .shared_gate import GateFactors, apply_mlp, make_layout, set_factors


class GateBank(nn.Module):
    def __init__(self,width,intermediate,rank,layers,layer_indices=None):
        super().__init__()
        self.decoder_layers=layers
        self.layer_indices=tuple(range(layers)) if layer_indices is None else tuple(layer_indices)
        if not self.layer_indices or len(set(self.layer_indices))!=len(self.layer_indices) or any(i<0 or i>=layers for i in self.layer_indices):
            raise ValueError('Distinct valid decoder layer indices required')
        self.index_by_layer={li:i for i,li in enumerate(self.layer_indices)}
        self.factors=nn.ModuleList([GateFactors(width,intermediate,rank,dtype=torch.float32) for _ in self.layer_indices])

    def initialize(self,controls):
        if len(controls)!=len(self.factors):raise ValueError('Exactly one control per layer required')
        for factor,control in zip(self.factors,controls):set_factors(factor,control['A'],control['B'])


def split_native_mlp(x,mlp,layout):
    """No approximation: isolate the two gate-GEMM row shapes used by sharing.

    BF16 accumulation can differ from native despite algebraic equality. This
    is a mechanism control, not an accelerated implementation or identity claim.
    """
    if x.ndim!=3 or x.shape[0]!=1 or x.shape[1]!=layout.n_rows:
        raise ValueError('One complete prefill sequence required')
    flat=x[0];other=layout.visual[layout.nonanchor_visual]
    selected=mlp.act_fn(mlp.gate_proj(flat[layout.native_gate_rows]))
    nonanchor=mlp.act_fn(mlp.gate_proj(flat[other]))
    gate=torch.empty(len(flat),mlp.gate_proj.out_features,device=x.device,dtype=selected.dtype)
    gate=gate.index_copy(0,layout.native_gate_rows,selected).index_copy(0,other,nonanchor)
    return mlp.down_proj(gate*mlp.up_proj(flat))[None]


@contextmanager
def gate_scope(engine,prep,mode,bank=None,*,answer_tokens=1,group_size=8,grouping='consecutive',seed=20261116,active_layers=None):
    """Install before forward and keep active through loss.backward().

    At decode, length-one rows execute each original MLP. Prefill/training
    length and visual span are validated once before patching. Constructing the
    public layout is real setup work; a caller timing E2E must include it.
    """
    if not isinstance(answer_tokens,int) or answer_tokens<1:raise ValueError('Positive target token count required')
    length=prep['ids'].shape[1]+answer_tokens-1
    start,end=int(prep['img_start']),int(prep['img_end'])
    if not 0<=start<end<=length or end-start!=int(prep['n_vis']):raise ValueError('Visual span mismatch')
    cpu_mask=torch.zeros(length,dtype=torch.bool);cpu_mask[start:end]=True
    cpu_layout=make_layout(cpu_mask,group_size,grouping,seed)
    layout=cpu_layout.to(prep['ids'].device)
    layers=engine.text.layers
    active=tuple(range(len(layers))) if active_layers is None else tuple(active_layers)
    if len(set(active))!=len(active) or any(i<0 or i>=len(layers) for i in active):raise ValueError('Invalid active layers')
    if bank is not None:
        if bank.decoder_layers!=len(layers) or not set(active)<=set(bank.layer_indices):raise ValueError('Factor bank layer coverage mismatch')
        model_parameters={id(p) for p in engine.model.parameters()}
        if any(id(p) in model_parameters for p in bank.parameters()):
            raise ValueError('Trainable factors must remain outside the frozen model')
    needed=mode in ('anchor_residual','exact_residual_positive','global_lowrank','global_postlinear_diagnostic')
    if needed and bank is None:raise ValueError('External bank required')
    originals=[]
    try:
        for li,layer in enumerate(layers):
            if li not in active:continue
            mlp=layer.mlp;original=mlp.forward
            factor=None if bank is None else bank.factors[bank.index_by_layer[li]]
            def wrapped(hidden_states,original=original,mlp=mlp,factor=factor):
                if hidden_states.shape[-2]==1:return original(hidden_states)
                if hidden_states.shape[-2]!=length:raise ValueError('Unexpected sequence length inside gate scope')
                if mode=='split_native_shape_control':return split_native_mlp(hidden_states,mlp,layout)
                return apply_mlp(hidden_states,mlp,layout,factor,mode)
            originals.append((mlp,original));mlp.forward=wrapped
        yield dict(mode=mode,grouping=grouping,layout=cpu_layout.metadata(),
            active_layers=list(active),
            factor_dtype=None if bank is None else str(bank.factors[0].A.dtype),
            trainable_parameters=0 if bank is None else sum(p.numel() for p in bank.parameters()),
            external_parameters=True,native_decode=True)
    finally:
        for mlp,original in originals:mlp.forward=original
