"""R21 v2: same-marginal coupling of different KV groups, experimental core.

No model loading, reference answers, generation, or GPU execution on import.
This is a new follow-up; frozen research20 results/code are not modified.
The planner uses a linearized ratio-attention error, not an error guarantee.
Callers must charge projection preparation, probe attention and planning cost.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FiniteProposal:
    boundaries: torch.Tensor  # [KV groups, N], integer CDF upper boundaries
    probability: torch.Tensor  # exact finite-grid probabilities, float64
    bits: int


@dataclass(frozen=True)
class CouplingPlan:
    pairs: tuple[tuple[int, int], ...]
    shifts: torch.Tensor  # [number of pairs], integers in [0, grid)
    correlations: torch.Tensor  # [pairs, grid], linearized sketch only
    grid: int


def finite_proposal(scores: torch.Tensor, uniform_mix=0.1, bits=52):
    """Build a full-support proposal and an exactly representable integer CDF.

    Uniform integers on [0, 2**bits) induce probability = interval_size/2**bits.
    All variants use this same effective probability for importance correction.
    This differs only by CDF rounding from the requested floating proposal;
    it does not claim bitwise equivalence with torch.multinomial in old E13.
    """
    if scores.ndim != 2 or not 1 <= bits <= 52 or not 0 < uniform_mix <= 1:
        raise ValueError('Need [groups,N], bits in [1,52], and positive uniform mix')
    if not bool(torch.isfinite(scores).all()):
        raise ValueError('Nonfinite proposal scores')
    p = scores.double().clamp_min(0)
    total = p.sum(-1, keepdim=True)
    n = p.shape[-1]
    p = torch.where(total > 0, p / total.clamp_min(1e-300), torch.full_like(p, 1/n))
    p = (1-uniform_mix)*p + uniform_mix/n
    boundaries = torch.ceil(p.cumsum(-1).clamp_max(1)*(1 << bits)).long()
    boundaries[:, -1] = 1 << bits
    counts = torch.diff(boundaries, prepend=torch.zeros_like(boundaries[:, :1]), dim=-1)
    if not bool((counts > 0).all()):
        raise ValueError('Finite grid too small for a full-support proposal')
    return FiniteProposal(boundaries, counts.double()/(1 << bits), int(bits))


def projected_output_blocks(weight: torch.Tensor, head_dim: int, rank=8, seed=1907):
    """PyTorch o_proj.weight[out,in] -> [Hq,head_dim,rank].

    One common Rademacher sketch is essential: independent per-group sketches
    would destroy the output-space cross terms. Model-load cost is not zero.
    The return is reusable across images but must be keyed to weight identity.
    """
    if weight.ndim != 2 or weight.shape[1] % head_dim or rank <= 0:
        raise ValueError('Incompatible projection geometry')
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    r = (torch.randint(0, 2, (weight.shape[0], rank), generator=gen).float()*2-1)
    r = r.to(weight.device)/math.sqrt(rank)
    return (weight.float().T @ r).reshape(-1, head_dim, rank)


def influence_sketch(probabilities: torch.Tensor, values: torch.Tensor,
                     output_blocks: torch.Tensor, proposal: FiniteProposal,
                     visual_start: int, visual_end: int):
    """Centered first-order ratio-error function [G,P,N,R].

    probabilities: [Hq,P,T], native causal dense attention, all text + visual.
    values: [G,T,D]; output_blocks: [Hq,D,R]. Each GQA group's all query heads
    are summed AFTER their respective original output-projection blocks.
    Query positions are kept separate rather than averaged before products.
    """
    h, probes, length = probabilities.shape
    groups, value_length, dim = values.shape
    if h % groups or value_length != length or output_blocks.shape[:2] != (h, dim):
        raise ValueError('Incompatible GQA/projection shapes')
    if proposal.probability.shape != (groups, visual_end-visual_start):
        raise ValueError('Proposal differs from visual interval')
    if not 0 <= visual_start < visual_end <= length:
        raise ValueError('Invalid visual interval')
    dtype = torch.float64 if probabilities.dtype == torch.float64 else torch.float32
    a = probabilities.to(dtype).reshape(groups, h//groups, probes, length)
    v = values.to(dtype)
    w = output_blocks.to(dtype).reshape(groups, h//groups, dim, -1)
    y = torch.einsum('gapt,gtd->gapd', a, v)  # includes exact text contribution
    pv = torch.einsum('gnd,gadr->ganr', v[:, visual_start:visual_end], w)
    py = torch.einsum('gapd,gadr->gapr', y, w)
    ratio = a[..., visual_start:visual_end]/proposal.probability[:, None, None].to(dtype)
    f = (ratio[..., None]*(pv[:, :, None]-py[:, :, :, None])).sum(1)
    mean = (f*proposal.probability[:, None, :, None].to(dtype)).sum(2, keepdim=True)
    return f-mean


def plan_shifts(influence: torch.Tensor, proposal: FiniteProposal, grid=128):
    """Fixed adjacent KV pairs; input-side CDF cross-correlation chooses shift.

    No final selection RNG is accepted. Candidate shifts are j/grid. The grid
    is deterministic quadrature, not draws eventually retained in the cache.
    Sign convention: the second group uses (U + shift/grid) modulo one.
    """
    groups, probes, n, rank = influence.shape
    if grid < 2 or grid & (grid-1) or grid > (1 << proposal.bits):
        raise ValueError('Grid must be a power of two within the finite RNG grid')
    if proposal.probability.shape != (groups, n):
        raise ValueError('Influence and proposal disagree')
    pairs = tuple((g, g+1) for g in range(0, groups-1, 2))
    if not pairs:
        return CouplingPlan(pairs, torch.zeros(0, device=influence.device, dtype=torch.long),
                            torch.zeros(0, grid, device=influence.device), grid)
    # Midpoint quantiles are design information, not the final sample uniforms.
    quantiles = ((torch.arange(grid, device=influence.device, dtype=torch.float64)+.5)/grid)
    cdf = proposal.boundaries.double()/(1 << proposal.bits)
    indices = torch.searchsorted(cdf.contiguous(), quantiles.expand(groups, -1).contiguous(), right=True)
    f = influence.gather(2, indices[:, None, :, None].expand(groups, probes, grid, rank))
    f = f-f.mean(2, keepdim=True)
    ft = torch.fft.rfft(f, dim=2)
    left = torch.tensor([p[0] for p in pairs], device=influence.device)
    right = left+1
    corr = torch.fft.irfft(ft[left].conj()*ft[right], n=grid, dim=2).sum((1, 3))/(probes*grid)
    return CouplingPlan(pairs, corr.argmin(-1), corr, int(grid))


def sample_draws(proposal: FiniteProposal, plan: CouplingPlan, count: int,
                 seed: int, variant='geometry', design_seed=2909):
    """Return [G,count] visual indices with identical whole-group draw laws.

    iid/common/random_shift/geometry differ only in pairwise RNG coupling.
    Each group still has count IID draws. Different pairs are independent.
    Random control shifts use a separate, fixed design RNG, never final U.
    All variants must call the same planner upstream for cost-matched diagnosis.
    """
    if count <= 0 or variant not in ('iid', 'common', 'random_shift', 'geometry'):
        raise ValueError('Invalid sample count or variant')
    groups = proposal.probability.shape[0]
    if plan.grid > (1 << proposal.bits):
        raise ValueError('Plan shift is not representable')
    gen = torch.Generator(device=proposal.boundaries.device).manual_seed(int(seed))
    limit = 1 << proposal.bits
    raw = torch.randint(limit, (groups, count), generator=gen, device=proposal.boundaries.device)
    if variant != 'iid':
        shifts = plan.shifts
        if variant == 'common':
            shifts = torch.zeros_like(shifts)
        elif variant == 'random_shift':
            design = torch.Generator(device=proposal.boundaries.device).manual_seed(int(design_seed))
            shifts = torch.randint(plan.grid, shifts.shape, generator=design, device=shifts.device)
        for j, (left, right) in enumerate(plan.pairs):
            raw[right] = (raw[left]+shifts[j]*(limit//plan.grid)) % limit
    return torch.searchsorted(proposal.boundaries.contiguous(), raw.contiguous(), right=True)


def compact_draws(draws: torch.Tensor, proposal: FiniteProposal):
    """E13-compatible unique/padded indices and ratio-attention logit offsets.

    Text entries retain offset zero in the caller. Padded visual entries have
    -inf offsets, but their physical storage must still be counted.
    """
    groups, count = draws.shape
    selected = torch.zeros_like(draws)
    bias = torch.full(draws.shape, -torch.inf, device=draws.device, dtype=torch.float32)
    unique_counts = []
    for group in range(groups):
        indices, multiplicity = draws[group].unique(sorted=True, return_counts=True)
        n = len(indices)
        selected[group, :n] = indices
        bias[group, :n] = (multiplicity.double().log() -
                           (count*proposal.probability[group, indices]).log()).float()
        unique_counts.append(n)
    return selected, bias, unique_counts
