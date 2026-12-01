"""Executable student hypotheses 9--24; no answer is accepted by inference APIs.

Teacher/loss functions are explicitly TRAINING-ONLY. Structure selectors need
input-derived OCR/line/graph metadata, which must be produced and timed outside
this module. Their existence does not demonstrate a useful QA mechanism.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import WeightedRandomSampler

from ..paired_pruning.models import PruningScorer


def _finite(x: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(x).all()):
        raise ValueError(f"nonfinite {name}")


def _maps(maps: torch.Tensor) -> torch.Tensor:
    _finite(maps, "teacher")
    if maps.ndim < 2 or min(maps.shape[-2:]) < 1 or bool((maps < 0).any()):
        raise ValueError("teacher maps must be nonnegative [...,A,N]")
    total = maps.sum(-1, keepdim=True)
    # A zero map carries no ranking information; use a neutral distribution.
    return torch.where(total > 0, maps / total.clamp_min(1e-30),
                       torch.full_like(maps, 1 / maps.shape[-1]))


def alias_teacher(maps: torch.Tensor, weights: torch.Tensor | None = None,
                  alternative_weight: float = 0.25) -> dict[str, torch.Tensor]:
    """9. Pool validated legal-alias maps without intersecting alternative evidence.

    ``maps`` is [..., aliases, tokens]. Mixture mean preserves alias-specific
    evidence; a bounded max component prevents one rare alias from disappearing.
    Weighting and correctness validation must use fit data, never test answers.
    """
    if not 0 <= alternative_weight <= 1:
        raise ValueError("alternative_weight must be in [0,1]")
    p = _maps(maps.detach().float())
    if weights is None:
        w = torch.full_like(p[..., 0], 1 / p.shape[-2])
    else:
        w = weights.detach().to(p)
        if tuple(w.shape) != tuple(p.shape[:-1]) or bool((w < 0).any()):
            raise ValueError("one nonnegative weight per alias required")
        _finite(w, "alias weights")
        if bool((w.sum(-1) <= 0).any()):
            raise ValueError("at least one positive alias weight required")
        w = w / w.sum(-1, keepdim=True)
    mean = (p * w[..., None]).sum(-2)
    maximum = p.masked_fill(w[..., None] == 0, 0).amax(-2)
    maximum = maximum / maximum.sum(-1, keepdim=True).clamp_min(1e-30)
    utility = (1 - alternative_weight) * mean + alternative_weight * maximum
    disagreement = ((p - mean[..., None, :]).square() * w[..., None]).sum(-2)
    return {"utility": utility, "disagreement": disagreement}


def contrastive_objective(correct_logp: torch.Tensor, wrong_logp: torch.Tensor,
                          wrong_mask: torch.Tensor | None = None,
                          temperature: float = 1.0) -> torch.Tensor:
    """10. Minimize negative correct-vs-credible-distractor log probability margin.

    Inputs are length-normalized answer sequence log probabilities. Negatives
    must be distinct, independently verified wrong answers from TRAIN data.
    Returns one objective per example for gradient teacher extraction.
    """
    if temperature <= 0 or correct_logp.ndim != 1 or wrong_logp.ndim != 2:
        raise ValueError("require positive temperature, correct [B], wrong [B,M]")
    if wrong_logp.shape[0] != correct_logp.shape[0]:
        raise ValueError("batch mismatch")
    _finite(correct_logp, "correct logp"); _finite(wrong_logp, "wrong logp")
    mask = torch.ones_like(wrong_logp, dtype=torch.bool) if wrong_mask is None else wrong_mask
    if mask.dtype != torch.bool or mask.shape != wrong_logp.shape or not bool(mask.any(-1).all()):
        raise ValueError("each example needs at least one valid negative")
    rivals = (wrong_logp / temperature).masked_fill(~mask, -torch.inf)
    reference = temperature * (torch.logsumexp(rivals, -1) - mask.sum(-1).log())
    return reference - correct_logp


def gradient_teacher(objectives: torch.Tensor, features: torch.Tensor,
                     retain_graph: bool = False) -> torch.Tensor:
    """TRAINING ONLY: gradient-times-input magnitude, aggregated over V/DS streams.

    features must be the actual differentiable [B,S,N,D] leaf/readout used by
    the model, not a detached cache. Gradient extraction is never an inference
    path. Call separately for each legal alias to obtain idea 9 maps.
    """
    if features.ndim != 4 or objectives.shape != features.shape[:1]:
        raise ValueError("require objective [B], features [B,S,N,D]")
    grad, = torch.autograd.grad(objectives.sum(), features, retain_graph=retain_graph)
    result = (features * grad).square().sum(-1).sum(1).sqrt().detach()
    _finite(result, "gradient teacher")
    return result


def visual_answer_weights(full_nll: torch.Tensor, masked_nll: torch.Tensor,
                          valid: torch.Tensor, minimum: float = 0.2) -> torch.Tensor:
    """11. Detached per-answer-token visual sensitivity, normalized on real tokens."""
    if full_nll.shape != masked_nll.shape or full_nll.shape != valid.shape or valid.dtype != torch.bool:
        raise ValueError("matching [B,T] full/masked NLL and bool valid required")
    if not 0 < minimum <= 1 or not bool(valid.any(-1).all()):
        raise ValueError("positive minimum and nonempty answers required")
    _finite(full_nll, "full NLL"); _finite(masked_nll, "masked NLL")
    delta = (masked_nll - full_nll).detach().clamp_min(0).masked_fill(~valid, 0)
    mean = delta.sum(-1, keepdim=True) / valid.sum(-1, keepdim=True)
    relative = torch.where(mean > 0, delta / mean.clamp_min(1e-12), torch.ones_like(delta))
    w = (minimum + (1 - minimum) * relative).masked_fill(~valid, 0)
    return w * valid.sum(-1, keepdim=True) / w.sum(-1, keepdim=True)


def teacher_reliability(maps: torch.Tensor, correctness: torch.Tensor, k: int,
                        minimum: float = 0.1) -> torch.Tensor:
    """12. Fit-label correctness x variant Top-K agreement, with a nonzero floor.

    Returns [B]; equal difficulty controls remain necessary in experiments.
    All-zero variants receive only the minimum reliability.
    """
    if maps.ndim != 3 or correctness.shape != maps.shape[:1] or not 0 <= minimum < 1:
        raise ValueError("require maps [B,A,N], correctness [B], minimum in [0,1)")
    _maps(maps)
    if not 0 < k <= maps.shape[-1] or bool(((correctness < 0) | (correctness > 1)).any()):
        raise ValueError("invalid K or correctness")
    _finite(correctness, "correctness")
    chosen = torch.zeros_like(maps, dtype=torch.bool)
    chosen.scatter_(-1, maps.argsort(dim=-1, descending=True, stable=True)[..., :k], True)
    pairs = []
    for i in range(maps.shape[1]):
        for j in range(i):
            intersection = (chosen[:, i] & chosen[:, j]).sum(-1).float()
            union = (chosen[:, i] | chosen[:, j]).sum(-1).float()
            pairs.append(intersection / union.clamp_min(1))
    agreement = torch.stack(pairs).mean(0) if pairs else correctness.new_ones(correctness.shape)
    informative = (maps.sum(-1) > 0).all(-1).to(correctness)
    return (minimum + (1 - minimum) * agreement * correctness.detach() * informative).detach()


def soft_membership(utility: torch.Tensor, k: int, temperature: float = 0.05,
                    iterations: int = 64) -> torch.Tensor:
    """13. Smooth the score boundary while keeping expected set size exactly K.

    Temperature is relative to each map's score standard deviation. Degenerate
    maps return uniform K/N membership instead of arbitrary hard labels.
    """
    if utility.ndim != 2 or not 0 <= k <= utility.shape[-1] or temperature <= 0 or iterations < 1:
        raise ValueError("require utility [B,N], 0<=K<=N and positive temperature/iterations")
    _finite(utility, "utility")
    x = utility.detach().float()
    if k in (0, x.shape[-1]):
        return torch.full_like(x, k / x.shape[-1])
    scale = x.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6) * temperature
    low = x.min(-1, keepdim=True).values - 40 * scale
    high = x.max(-1, keepdim=True).values + 40 * scale
    for _ in range(iterations):
        midpoint = (low + high) / 2
        mass = torch.sigmoid((x - midpoint) / scale).sum(-1, keepdim=True)
        low = torch.where(mass > k, midpoint, low)
        high = torch.where(mass > k, high, midpoint)
    return torch.sigmoid((x - (low + high) / 2) / scale)


def membership_loss(logits: torch.Tensor, targets: torch.Tensor,
                    reliability: torch.Tensor | None = None) -> torch.Tensor:
    """Per-example BCE for hard or soft supervision, optionally reliability weighted."""
    if logits.ndim == 3 and logits.shape[1] == 1:
        logits = logits[:, 0]
    if logits.shape != targets.shape or logits.ndim != 2:
        raise ValueError("matching [B,N] logits and membership required")
    _finite(logits, "logits"); _finite(targets, "targets")
    if bool(((targets < 0) | (targets > 1)).any()):
        raise ValueError("membership outside [0,1]")
    loss = F.binary_cross_entropy_with_logits(logits, targets.detach(), reduction="none").mean(-1)
    if reliability is not None:
        if reliability.shape != loss.shape or bool((reliability < 0).any()):
            raise ValueError("nonnegative reliability [B] required")
        _finite(reliability, "reliability")
        loss = loss * reliability.detach()
    return loss


def consistency_loss(original: torch.Tensor, changed: torch.Tensor,
                     unchanged_mask: torch.Tensor | None = None,
                     correspondence: torch.Tensor | None = None) -> torch.Tensor:
    """14/17. Symmetric probability consistency on verified equivalent evidence.

    ``correspondence[b,i]`` is changed-image token index for original token i;
    -1 excludes unmapped coordinates. For irrelevant-field edits pass a bool
    mask excluding edited tokens. Both branches retain gradients; QA/teacher
    anchoring must be included to prevent constant-collapse solutions.
    """
    if original.ndim == 3 and original.shape[1] == 1:
        original = original[:, 0]
    if changed.ndim == 3 and changed.shape[1] == 1:
        changed = changed[:, 0]
    if original.shape != changed.shape or original.ndim != 2:
        raise ValueError("matching [B,N] logits required")
    _finite(original, "original"); _finite(changed, "changed")
    mask = torch.ones_like(original, dtype=torch.bool) if unchanged_mask is None else unchanged_mask.clone()
    if mask.shape != original.shape or mask.dtype != torch.bool:
        raise ValueError("unchanged_mask must be bool [B,N]")
    if correspondence is not None:
        if correspondence.shape != original.shape or correspondence.dtype != torch.long:
            raise ValueError("correspondence must be long [B,N]")
        if bool(((correspondence < -1) | (correspondence >= original.shape[-1])).any()):
            raise ValueError("invalid correspondence")
        mask &= correspondence >= 0
        changed = changed.gather(-1, correspondence.clamp_min(0))
    if not bool(mask.any(-1).all()):
        raise ValueError("each example needs an unchanged mapped token")
    p, q = original.sigmoid(), changed.sigmoid()
    eps = torch.finfo(p.dtype).eps
    p = p.clamp(eps, 1 - eps); q = q.clamp(eps, 1 - eps)
    divergence = 0.5 * ((p - q) * (torch.logit(p) - torch.logit(q)))
    return divergence.masked_fill(~mask, 0).sum(-1) / mask.sum(-1)


class ContextualQuestionScorer(nn.Module):
    """15. Accept externally computed frozen contextual embeddings, never load a model.

    The external encoder must be frozen and its full cost charged at inference.
    Projection is trainable. Embeddings are detached here to enforce freezing.
    """
    def __init__(self, base: PruningScorer, contextual_dim: int):
        super().__init__()
        if contextual_dim < 1:
            raise ValueError("positive contextual_dim required")
        self.base = base
        self.projection = nn.Linear(contextual_dim, int(base.config["feature_dim"]))

    def forward(self, features, contextual_question, question_mask):
        return self.base(features, self.projection(contextual_question.detach().float()), question_mask)


class RoleQuestionScorer(PruningScorer):
    """16. Stem and shared option encoder, invariant to option permutation.

    Input has no A/B/C/D label tokens. Options are [B,O,L,D] with masks
    [B,O,L]; empty options are allowed. A pooled vector per option is presented
    to visual cross-attention as an unordered set, so within-option word order
    remains available without encoding arbitrary option-list positions.
    """
    def __init__(self, config):
        super().__init__(config)
        self.roles = nn.Embedding(2, int(self.config["hidden_dim"]))

    def _encode_role(self, question, mask, role):
        if question.ndim != 3 or question.shape[:2] != mask.shape or mask.dtype != torch.bool:
            raise ValueError("role tokens [B,L,D], mask bool [B,L] required")
        if question.shape[-1] != self.config["feature_dim"] or question.shape[1] > self.config["max_question_tokens"]:
            raise ValueError("incompatible role token dimensions or excessive length")
        if not bool(mask.any(-1).all()):
            raise ValueError("encoder requires nonempty role rows")
        q = question.float().masked_fill(~mask[..., None], 0)
        q = self.question(q / (q.square().mean(-1, keepdim=True) + 1e-6).sqrt())
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        q = q + self.position_encoding[positions] + self.roles.weight[role]
        return self.question_norm(self.query_encoder(q, src_key_padding_mask=~mask))

    def forward(self, features, stem, stem_mask, options, option_mask):
        if features.ndim != 4 or options.ndim != 4 or option_mask.shape != options.shape[:3]:
            raise ValueError("require visual [B,S,N,D], options [B,O,L,D], mask [B,O,L]")
        b, streams, _, d = features.shape
        if streams != self.config["streams"] or d != self.config["feature_dim"] or options.shape[0] != b:
            raise ValueError("incompatible visual/options dimensions")
        if option_mask.dtype != torch.bool:
            raise ValueError("option_mask must be bool")
        qstem = self._encode_role(stem, stem_mask, 0)
        b, o, length, dimension = options.shape
        if length < 1:
            raise ValueError("at least one token slot required; O=0 supports native VQA")
        flattened, omask = options.reshape(b * o, length, dimension), option_mask.reshape(b * o, length)
        nonempty = omask.any(-1)
        pooled = qstem.new_zeros((b * o, qstem.shape[-1]))
        if bool(nonempty.any()):
            encoded = self._encode_role(flattened[nonempty], omask[nonempty], 1)
            pooled[nonempty] = (encoded * omask[nonempty, :, None]).sum(1) / omask[nonempty].sum(-1, keepdim=True)
        q = torch.cat((qstem, pooled.reshape(b, o, qstem.shape[-1])), dim=1)
        mask = torch.cat((stem_mask, nonempty.reshape(b, o)), dim=1)
        x = features.float()
        rms = (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        visual = self.visual((x / rms).permute(0, 2, 1, 3).flatten(2))
        visual = visual + self.visual_scale(rms.squeeze(-1).transpose(1, 2).log())
        attended, _ = self.cross_attention(self.visual_norm(visual), q, q,
                                           key_padding_mask=~mask, need_weights=False)
        scores = self.token_head(torch.cat((visual, attended), -1)).transpose(1, 2)
        qmean = q.masked_fill(~mask[..., None], 0).sum(1) / mask.sum(-1, keepdim=True)
        return {"scores": scores,
                "gate_logits": self.gate(torch.cat((visual.mean(1), qmean), -1))}


class BudgetConditionalScorer(nn.Module):
    """18. Budget-feature interaction can change rankings, rather than add a constant.

    Initialized as exact base identity. The trainable residual receives normalized
    per-token V/DS features and budget fraction/log fraction. It can learn
    nonnested ranking but must be trained with budget-specific teacher sets.
    """
    def __init__(self, base: PruningScorer, hidden_dim: int = 32):
        super().__init__()
        self.base = base
        dimension = int(base.config["feature_dim"]) * int(base.config["streams"])
        heads = int(base.config["mode_heads"])
        self.budget_rank = nn.Sequential(nn.Linear(dimension + 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, heads))
        nn.init.zeros_(self.budget_rank[-1].weight); nn.init.zeros_(self.budget_rank[-1].bias)

    def forward(self, features, question, question_mask, budget):
        output = self.base(features, question, question_mask)
        b, _, n, _ = features.shape
        budget = torch.as_tensor(budget, device=features.device, dtype=features.dtype)
        if budget.ndim == 0:
            budget = budget.expand(b)
        if budget.shape != (b,) or bool(((budget < 1) | (budget > n) | (budget != budget.round())).any()):
            raise ValueError("budget must be integer [B], 1<=K<=N")
        _finite(budget, "budget")
        fraction = budget.float() / n
        condition = torch.stack((fraction, fraction.log()), -1)[:, None].expand(-1, n, -1)
        x = features.float()
        x = x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        residual = self.budget_rank(torch.cat((x.permute(0, 2, 1, 3).flatten(2), condition), -1))
        return {**output, "scores": output["scores"] + residual.transpose(1, 2)}


def group_balanced_sampler(groups: Sequence[str], num_samples: int, seed: int = 11):
    """19. Equal group probability; replacement and exposure count are explicit."""
    if not groups or num_samples < 1:
        raise ValueError("nonempty groups and positive sample count required")
    counts = Counter(groups)
    weights = torch.tensor([1 / counts[g] for g in groups], dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples, replacement=True,
                                 generator=torch.Generator().manual_seed(seed))


def grouped_loss(losses: torch.Tensor, groups: Sequence[str], worst_weight: float = 0.0):
    """19. Equal-group mean plus optional explicit worst-group risk penalty."""
    if losses.ndim != 1 or len(groups) != len(losses) or not groups or not 0 <= worst_weight <= 1:
        raise ValueError("losses [B], B groups, worst_weight in [0,1] required")
    _finite(losses, "losses")
    means = torch.stack([losses[[i for i, group in enumerate(groups) if group == g]].mean()
                         for g in dict.fromkeys(groups)])
    return (1 - worst_weight) * means.mean() + worst_weight * means.max()


def active_selection(seed_scores: torch.Tensor, embeddings: torch.Tensor, count: int,
                     k: int, diversity_weight: float = 0.5,
                     random_fraction: float = 0.2, seed: int = 11) -> torch.Tensor:
    """20. Choose unlabeled FIT candidates by seed disagreement and feature diversity.

    seed_scores [C,S,N]; no answer/teacher labels or test scores accepted.
    Embeddings [C,D] must be input-derived. A random reserved fraction prevents
    all teacher budget being spent on uncertain outliers. Returns CPU indices.
    """
    if seed_scores.ndim != 3 or embeddings.ndim != 2 or embeddings.shape[0] != seed_scores.shape[0]:
        raise ValueError("require scores [C,S,N] and embeddings [C,D]")
    c, s, n = seed_scores.shape
    if not 0 < count <= c or not 0 < k <= n or s < 2 or not 0 <= diversity_weight <= 1 or not 0 <= random_fraction <= 1:
        raise ValueError("invalid active selection parameters")
    _finite(seed_scores, "seed_scores"); _finite(embeddings, "embeddings")
    chosen_sets = torch.zeros_like(seed_scores, dtype=torch.float32)
    chosen_sets.scatter_(-1, seed_scores.argsort(dim=-1, descending=True, stable=True)[..., :k], 1)
    disagreement = chosen_sets.var(1, unbiased=False).sum(-1).detach().cpu()
    if float(disagreement.max()) > 0:
        disagreement /= disagreement.max()
    e = F.normalize(embeddings.detach().float().cpu(), dim=-1)
    distances = (1 - e @ e.T).clamp(0, 2) / 2
    reserved = min(count, int(math.ceil(count * random_fraction)))
    random_order = torch.randperm(c, generator=torch.Generator().manual_seed(seed)).tolist()
    selected = random_order[:reserved]
    while len(selected) < count:
        novelty = distances[:, selected].min(-1).values if selected else torch.ones(c)
        acquisition = (1 - diversity_weight) * disagreement + diversity_weight * novelty
        if selected:
            acquisition[selected] = -torch.inf
        selected.append(int(acquisition.argmax()))
    return torch.tensor(selected, dtype=torch.long)


def _validate_selection(scores: torch.Tensor, k: int):
    if scores.ndim != 1 or not 0 <= k <= len(scores):
        raise ValueError("scores [N] and 0<=K<=N required")
    _finite(scores, "selection scores")


def _components(n: int, groups: Sequence[Sequence[int]]) -> list[list[int]]:
    """Union overlapping integrity groups; unmentioned positions are singletons."""
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for group in groups:
        values = list(dict.fromkeys(int(i) for i in group))
        if any(i < 0 or i >= n for i in values):
            raise ValueError("group index outside image")
        for i in values[1:]:
            parent[find(i)] = find(values[0])
    result = {}
    for i in range(n):
        result.setdefault(find(i), []).append(i)
    return list(result.values())


def select_atomic_groups(scores: torch.Tensor, groups: Sequence[Sequence[int]], k: int) -> torch.Tensor:
    """21. Exact-K maximum additive utility with indivisible small evidence groups.

    Overlapping groups are unioned. A 0/1 knapsack chooses complete components;
    impossible K raises instead of silently breaking a word or changing budget.
    This is a CPU structural baseline; its full extraction/selection cost counts.
    """
    _validate_selection(scores, k)
    components = _components(len(scores), groups)
    values = scores.detach().float().cpu()
    dp = {0: (0.0, ())}
    for index, group in enumerate(components):
        size, value = len(group), float(values[group].sum())
        updated = dict(dp)
        for mass, (utility, picked) in dp.items():
            total = mass + size
            if total <= k and (total not in updated or utility + value > updated[total][0]):
                updated[total] = (utility + value, (*picked, index))
        dp = updated
    if k not in dp:
        raise ValueError("K infeasible without splitting an atomic evidence group")
    selected = sorted(i for group in dp[k][1] for i in components[group])
    return torch.tensor(selected, device=scores.device, dtype=torch.long)


def select_supported_fields(scores: torch.Tensor, fields: Sequence[dict], k: int) -> torch.Tensor:
    """22. Value+label/row/column supports as complete bundles, strict K.

    Each field supplies ``value`` and ``support`` token indices derived from
    input OCR/layout. This conservative baseline makes each bundle symmetric;
    selecting either side reserves its context. Overlap can make K infeasible.
    """
    bundles = []
    for field in fields:
        if not field.get("value") or not field.get("support"):
            raise ValueError("each field needs nonempty value and support")
        bundles.append([*field["value"], *field["support"]])
    return select_atomic_groups(scores, bundles, k)


def select_connected_paths(scores: torch.Tensor, paths: Sequence[Sequence[int]], k: int) -> torch.Tensor:
    """23. Protect input-detected endpoint+connection paths as complete bundles.

    Each path must contain both endpoints and intervening connection tokens.
    Metadata is not an oracle: extraction accuracy and time need measurement.
    """
    if any(len(set(path)) < 2 for path in paths):
        raise ValueError("each connection needs at least two distinct positions")
    return select_atomic_groups(scores, paths, k)


def select_negative_coverage(scores: torch.Tensor, regions: torch.Tensor, k: int,
                             needs_coverage: bool, quota: int = 1) -> torch.Tensor:
    """24. Reserve region coverage for input-predicted broad-inspection questions.

    ``needs_coverage`` is derived from the question or a trained fit-only gate,
    never the gold yes/no answer. Regions [N] are nonnegative input-layout IDs.
    K remains exact; infeasible minimum coverage raises. This does not claim
    that arbitrary spatial coverage proves absence of an object.
    """
    _validate_selection(scores, k)
    if regions.shape != scores.shape or regions.dtype != torch.long or bool((regions < 0).any()) or quota < 1:
        raise ValueError("nonnegative region IDs [N] and positive quota required")
    order = scores.argsort(descending=True, stable=True)
    if not needs_coverage:
        return order[:k].sort().values
    required = []
    for region in regions.unique(sorted=True):
        candidates = order[regions[order] == region]
        required.extend(candidates[:quota].tolist())
    if len(required) > k:
        raise ValueError("K too small for requested region coverage")
    required_set = set(required)
    required.extend(i for i in order.tolist() if i not in required_set)
    return torch.tensor(sorted(required[:k]), device=scores.device, dtype=torch.long)
