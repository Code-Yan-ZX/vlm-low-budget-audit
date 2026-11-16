"""Causal visual-anchor SwiGLU approximation. Independent research operator.

No model loading, monkey-patching, data access or GPU execution occurs on import.
The gate factors are EXTERNAL modules: never attach them to a model that will be
passed to oracle.frozen_decoder, which freezes every attached parameter.

Locked proposal: post-SiLU native anchor gate + B A (x_i - x_anchor).
The strong global control is SiLU(B A x_i), not a linear post-gate proxy.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F


MODES = frozenset({
    'native', 'anchor_residual', 'exact_residual_positive', 'global_lowrank',
    'anchor_only', 'whole_ffn_reuse', 'global_postlinear_diagnostic',
})


@dataclass(frozen=True)
class GateLayout:
    n_rows: int
    n_visual: int
    group_size: int
    grouping: str
    seed: int
    visual: torch.Tensor
    text: torch.Tensor
    anchor_visual: torch.Tensor
    visual_to_anchor: torch.Tensor
    nonanchor_visual: torch.Tensor
    native_gate_rows: torch.Tensor

    @property
    def n_anchors(self):
        return self.anchor_visual.numel()

    def to(self, device):
        names = ('visual', 'text', 'anchor_visual', 'visual_to_anchor',
                 'nonanchor_visual', 'native_gate_rows')
        return replace(self, **{name: getattr(self, name).to(device) for name in names})

    def metadata(self):
        """Call outside timed/model regions; CPU copies are explicit audit cost."""
        return dict(n_rows=self.n_rows, n_visual=self.n_visual,
                    group_size=self.group_size, grouping=self.grouping, seed=self.seed,
                    n_anchors=self.n_anchors,
                    visual_indices=self.visual.detach().cpu().tolist(),
                    anchor_visual_indices=self.anchor_visual.detach().cpu().tolist(),
                    visual_to_anchor=self.visual_to_anchor.detach().cpu().tolist(),
                    native_gate_row_count=self.native_gate_rows.numel())


def make_layout(visual_mask, group_size=8, grouping='consecutive', seed=20261116):
    """Validate on CPU once, then move the result once with layout.to(device).

    Random grouping uses a fixed CPU permutation, partitions it into equal-size
    groups, and chooses each group's earliest source-order row as its anchor.
    It is causal, but causal distance differs from consecutive grouping.
    """
    mask = torch.as_tensor(visual_mask)
    if mask.device.type != 'cpu':
        raise ValueError('Construct layout on CPU outside timed forward; no implicit GPU sync')
    if mask.ndim == 2 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim != 1 or mask.dtype != torch.bool:
        raise ValueError('Expected one boolean visual mask, batch one')
    if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size < 1:
        raise ValueError('group_size must be a positive integer')
    if grouping not in ('consecutive', 'random'):
        raise ValueError('Unknown grouping')
    visual = torch.where(mask)[0]
    text = torch.where(~mask)[0]
    n = visual.numel()
    order = torch.arange(n)
    if grouping == 'random':
        generator = torch.Generator(device='cpu').manual_seed(int(seed))
        order = torch.randperm(n, generator=generator)
    anchor_for = torch.empty(n, dtype=torch.long)
    for group in order.split(group_size):
        if group.numel():
            anchor_for[group] = group.min()
    if n and not bool((anchor_for <= torch.arange(n)).all()):
        raise AssertionError('A visual row cannot use a future anchor')
    anchors, inverse = torch.unique(anchor_for, sorted=True, return_inverse=True)
    if n and not torch.equal(anchor_for[anchor_for], anchor_for):
        raise AssertionError('Anchor assignments must be idempotent')
    nonanchors = torch.where(anchor_for != torch.arange(n))[0]
    # One dense native gate GEMM for text and anchors. All other original GEMMs
    # remain on the original complete row tensor in apply_mlp.
    native_rows = torch.cat((text, visual[anchors]))
    return GateLayout(mask.numel(), n, group_size, grouping, int(seed), visual,
                      text, anchors, inverse, nonanchors, native_rows)


class GateFactors(nn.Module):
    """A nonzero / B zero initialization has a live B gradient and exact delta0.

    Caller sets parameter dtype deliberately. Computation uses that dtype and
    casts the gate back to native activation dtype; FP32 training is not silently
    labeled BF16 inference. Use factors.to(dtype=...) for a deployment snapshot.
    """
    def __init__(self, width, intermediate, rank, *, device=None, dtype=None):
        super().__init__()
        if min(width, intermediate, rank) < 1:
            raise ValueError('Positive dimensions required')
        self.width, self.intermediate, self.rank = int(width), int(intermediate), int(rank)
        self.A = nn.Parameter(torch.empty(rank, width, device=device, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(intermediate, rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def project(self, x):
        return F.linear(F.linear(x.to(self.A.dtype), self.A), self.B)

    def parameter_count(self):
        return self.rank * (self.width + self.intermediate)


def _check_shape(x, native_mlp, layout, factors, mode):
    if mode not in MODES:
        raise ValueError(f'Unknown mode: {mode}')
    if x.ndim not in (2, 3) or (x.ndim == 3 and x.shape[0] != 1):
        raise ValueError('Only a single [rows,width] or [1,rows,width] sequence is supported')
    flat = x[0] if x.ndim == 3 else x
    if flat.shape[0] != layout.n_rows:
        raise ValueError('Layout row count differs from this forward; decode uses native MLP')
    if layout.visual.device != x.device:
        raise ValueError('Move the prevalidated layout to the activation device before forward')
    if flat.shape[-1] != native_mlp.gate_proj.in_features:
        raise ValueError('Native hidden width mismatch')
    needs_factors = mode in ('anchor_residual', 'exact_residual_positive',
                            'global_lowrank', 'global_postlinear_diagnostic')
    if needs_factors and factors is None:
        raise ValueError('This mode requires an external GateFactors module')
    if factors is not None:
        if factors.width != flat.shape[-1] or factors.intermediate != native_mlp.gate_proj.out_features:
            raise ValueError('Factor dimensions differ from the native gate')
        if factors.A.device != x.device:
            raise ValueError('Factors and activations must be on the same device')
    return flat


def _native_forward(x, native_mlp):
    # Spell out the installed bias-free SwiGLU path instead of calling forward:
    # the runner may have temporarily wrapped that method, which would recurse.
    return native_mlp.down_proj(native_mlp.act_fn(native_mlp.gate_proj(x)) * native_mlp.up_proj(x))


def apply_mlp(x, native_mlp, layout, factors=None, mode='anchor_residual', post_bias=None):
    """Return the ordinary MLP shape, with an explicit prefill-only layout.

    Do not call this wrapper during native decode with a stale prefill layout.
    Runner owns installation/restoration. Native evaluation uses the three
    original projection modules directly, so a wrapped forward cannot recurse.
    No tensor->CPU checks/synchronization occur inside this function.
    """
    flat = _check_shape(x, native_mlp, layout, factors, mode)
    if post_bias is not None:
        if mode != 'global_postlinear_diagnostic':
            raise ValueError('Post-gate bias is only an explicit diagnostic control')
        if post_bias.shape != (native_mlp.gate_proj.out_features,) or post_bias.device != x.device:
            raise ValueError('Post-gate bias must be one F-dimensional vector on the activation device')
        if post_bias.requires_grad:
            raise ValueError('This interface accepts an offline calibrated bias buffer, not an undisclosed parameter')
    if mode == 'native' or not layout.n_visual:
        return _native_forward(x, native_mlp)
    if mode in ('anchor_only', 'anchor_residual', 'whole_ffn_reuse') and layout.n_anchors == layout.n_visual:
        return _native_forward(x, native_mlp)
    if mode == 'whole_ffn_reuse':
        selected = _native_forward(flat[layout.native_gate_rows], native_mlp)
        text_values = selected[:layout.text.numel()]
        visual_values = selected[layout.text.numel():][layout.visual_to_anchor]
        out = torch.empty_like(flat).index_copy(0, layout.text, text_values)
        out = out.index_copy(0, layout.visual, visual_values)
        return out[None] if x.ndim == 3 else out

    if mode == 'exact_residual_positive':
        gate = native_mlp.act_fn(native_mlp.gate_proj(flat))
    elif mode in ('global_lowrank', 'global_postlinear_diagnostic'):
        text_gate = native_mlp.act_fn(native_mlp.gate_proj(flat[layout.text]))
        visual_gate = factors.project(flat[layout.visual])
        if mode == 'global_lowrank':
            visual_gate = native_mlp.act_fn(visual_gate)
        elif post_bias is not None:
            visual_gate = visual_gate + post_bias.to(visual_gate.dtype)
        visual_gate = visual_gate.to(text_gate.dtype)
        gate = torch.empty(flat.shape[0], native_mlp.gate_proj.out_features,
                           device=flat.device, dtype=text_gate.dtype)
        gate = gate.index_copy(0, layout.text, text_gate)
        gate = gate.index_copy(0, layout.visual, visual_gate)
    else:
        selected = native_mlp.act_fn(native_mlp.gate_proj(flat[layout.native_gate_rows]))
        text_gate = selected[:layout.text.numel()]
        anchor_gate = selected[layout.text.numel():]
        gate = torch.empty(flat.shape[0], native_mlp.gate_proj.out_features,
                           device=flat.device, dtype=selected.dtype)
        gate = gate.index_copy(0, layout.text, text_gate)
        gate = gate.index_copy(0, layout.visual, anchor_gate[layout.visual_to_anchor])

    if mode in ('anchor_residual', 'exact_residual_positive') and layout.nonanchor_visual.numel():
        rows = layout.visual[layout.nonanchor_visual]
        anchor_ids = layout.anchor_visual[layout.visual_to_anchor[layout.nonanchor_visual]]
        anchor_rows = layout.visual[anchor_ids]
        # Difference and lowrank projections use the declared factor dtype.
        # FP32 training and BF16 deployment are distinct, recorded settings.
        difference = flat[rows].to(factors.A.dtype) - flat[anchor_rows].to(factors.A.dtype)
        delta = factors.project(difference).to(gate.dtype)
        gate = gate.index_add(0, rows, delta)
    # Keep each row's independent native up/down path and original row ordering.
    out = native_mlp.down_proj(gate * native_mlp.up_proj(flat))
    return out[None] if x.ndim == 3 else out


@torch.no_grad()
def set_factors(factors, A, B):
    """Explicit calibrated initialization; no hidden SVD or fitting cost."""
    if A.shape != factors.A.shape or B.shape != factors.B.shape:
        raise ValueError('Initialization shapes differ from the declared rank')
    if not bool(torch.isfinite(A).all()) or not bool(torch.isfinite(B).all()):
        raise ValueError('Nonfinite factor initialization')
    factors.A.copy_(A.to(device=factors.A.device, dtype=factors.A.dtype))
    factors.B.copy_(B.to(device=factors.B.device, dtype=factors.B.dtype))
