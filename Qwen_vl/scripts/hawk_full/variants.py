"""Single-request experimental variants over the frozen author's HAWK hooks.

No upstream file is edited. ContextVars ensure an installed hook delegates
exactly to the author's function unless this request explicitly activates it.
EADP helpers are imported from the unchanged project model/pruner.py.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import importlib.util
import inspect
import math
from pathlib import Path
import time
from typing import Any

VARIANTS = ("full", "hawk20", "hawk_entropy20", "hawk_facility20",
            "hawk_entropy_facility20", "eadp20", "rres20")
ENTROPY = {"hawk_entropy20", "hawk_entropy_facility20"}
FACILITY = {"hawk_facility20", "hawk_entropy_facility20"}
ACTIVE: ContextVar[Any] = ContextVar("hawk_full_current_request", default=None)


class StageTimer:
    """CUDA-event durations, resolved after the engine's end synchronization."""
    def __init__(self, torch: Any, device: Any):
        self.torch, self.device, self.spans = torch, device, []

    @contextmanager
    def stage(self, name: str):
        cuda = str(self.device).startswith("cuda")
        if cuda:
            start, end = self.torch.cuda.Event(enable_timing=True), self.torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            start, end = time.perf_counter(), None
        try:
            yield
        finally:
            if cuda:
                end.record()
            else:
                end = time.perf_counter()
            self.spans.append((name, start, end, cuda))

    def milliseconds(self):
        result = {}
        for name, start, end, cuda in self.spans:
            value = float(start.elapsed_time(end)) if cuda else (end - start) * 1000
            result[name] = result.get(name, 0.0) + value
        return result


@dataclass
class Request:
    variant: str
    torch: Any
    timer: StageTimer
    image_grid_thw: Any = None
    text_alone_embeddings: Any = None
    deadline: float | None = None
    diagnostics: dict = field(default_factory=dict)
    visual_features: Any = None
    query_weights: Any = None

    def check_deadline(self):
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            raise TimeoutError("Deadline reached between pruning stages")


@contextmanager
def request_context(request: Request):
    if request.variant not in VARIANTS:
        raise ValueError(request.variant)
    if ACTIVE.get() is not None:
        raise RuntimeError("Nested/concurrent same-context HAWK requests are unsupported")
    token = ACTIVE.set(request)
    try:
        yield request
    finally:
        ACTIVE.reset(token)


def load_eadp(path: Path):
    spec = importlib.util.spec_from_file_location("hawk_full_original_eadp_pruner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def nonnegative_minmax(scores):
    """Method definition, not an FL-invariant transformation.

    Only positive scalar multiplication preserves the weighted FL objective's
    greedy ranking. A constant score vector maps to uniform positive weights.
    """
    values = scores.float()
    if values.ndim != 1 or values.numel() < 1 or not bool(values.isfinite().all()):
        raise ValueError("Finite nonempty one-dimensional HAWK scores required")
    lower, upper = values.min(), values.max()
    flat = bool(upper == lower)
    weights = values.new_ones(values.shape) if flat else (values - lower) / (upper - lower)
    if not bool(weights.isfinite().all()) or not bool(((weights >= 0) & (weights <= 1)).all()):
        raise ValueError("Minmax produced nonfinite/out-of-range facility weights")
    return weights, {"raw_min": float(lower.item()), "raw_max": float(upper.item()),
                     "flat_uniform_fallback": flat,
                     "formula": "(s-min)/(max-min); flat vector -> ones"}


def diagnose_topk_minmax(scores, weights, k, torch):
    """Permit only exact mapped-boundary ties, never an actual reversal.

    FP32 affine normalization can collapse distinct source values. Different
    Top-K indices at that same mapped boundary are diagnostic, not a failure of
    the defined FP32 facility objective. This is fixed before any new QA.
    """
    if scores.numel() != weights.numel() or not 1 <= k <= scores.numel():
        raise ValueError("Invalid K or mismatched score/weight vector")
    raw_top = torch.topk(scores, k=k, sorted=False).indices.sort().values
    mapped_top = torch.topk(weights, k=k, sorted=False).indices.sort().values
    exact = bool(torch.equal(raw_top, mapped_top))
    diagnostic = {"topk_set_identity": exact,
                  "topk_policy": "FP32 minmax defines FL weights; only exact mapped-boundary ties may differ",
                  "tie_only_difference": False, "new_boundary_tie": False,
                  "lost_raw_topk_count": 0, "added_mapped_topk_count": 0}
    if exact:
        return diagnostic
    raw_mask = torch.zeros_like(scores, dtype=torch.bool)
    mapped_mask = torch.zeros_like(scores, dtype=torch.bool)
    raw_mask[raw_top], mapped_mask[mapped_top] = True, True
    lost, added = torch.where(raw_mask & ~mapped_mask)[0], torch.where(mapped_mask & ~raw_mask)[0]
    if lost.numel() != added.numel() or not lost.numel():
        raise ValueError("Top-K set difference has invalid cardinality")
    lost_w, added_w = weights[lost], weights[added]
    tie_only = bool((lost_w == lost_w[0]).all() and (added_w == lost_w[0]).all())
    # A mapped selection may not strictly displace a higher mapped weight.
    # Different raw indices are allowed only when every displacement is tied
    # at one exact mapped boundary. No numerical tolerance is introduced.
    if not tie_only:
        raise ValueError("Minmax Top-K mismatch is not an exact mapped-boundary tie")
    lost_raw, added_raw = scores[lost], scores[added]
    diagnostic.update(tie_only_difference=True,
        new_boundary_tie=bool(lost_raw.max() > added_raw.min()),
        lost_raw_topk_count=int(lost.numel()), added_mapped_topk_count=int(added.numel()),
        lost_raw_indices=lost.detach().cpu().tolist(), added_mapped_indices=added.detach().cpu().tolist(),
        lost_raw_scores=lost_raw.detach().float().cpu().tolist(),
        added_raw_scores=added_raw.detach().float().cpu().tolist(),
        mapped_boundary=float(lost_w[0].item()))
    return diagnostic


def entropy_query_weights(visual, text, eadp):
    """EADP negative-cosine entropy over N, selecting text columns over L.

    Uses the same operation order/formulas as the original helpers. The explicit
    indices are needed here because the original filter returns only gathered
    similarities/entropy values, not its chosen text-column indices.
    """
    torch = ACTIVE.get().torch
    v = visual.float() / visual.float().norm(dim=-1, keepdim=True).clamp(min=1e-8)
    t = text.float() / text.float().norm(dim=-1, keepdim=True).clamp(min=1e-8)
    local = -torch.einsum("bnc,mlc->bnml", v, t)
    probabilities = torch.softmax(local * 100.0, dim=1)
    entropy = -(probabilities * torch.log(probabilities + 1e-12)).sum(dim=1)
    k = max(1, int(entropy.shape[-1] * .2))
    h, indices = torch.topk(entropy, k=k, dim=-1, largest=False)
    retained_weights = torch.softmax(-h / (.01 + 1e-6), dim=-1)
    all_weights = torch.zeros_like(entropy).scatter(-1, indices, retained_weights)
    if not bool(all_weights.isfinite().all()) or not bool(entropy.isfinite().all()):
        raise ValueError("Nonfinite entropy auxiliary")
    return all_weights[0, 0], {"query_count": int(entropy.shape[-1]),
        "retained_query_count": k, "retained_query_relative_indices": indices[0, 0].detach().cpu().tolist(),
        "retained_query_entropies": h[0, 0].detach().cpu().tolist(),
        "retained_query_weights": retained_weights[0, 0].detach().cpu().tolist(),
        "softmax_axis": "visual N", "filter_axis": "text L", "T_multiplier": 100.0,
        "keep_ratio": .2, "negative_entropy_temperature": .01,
        "text_source": "HAWK actual query span, original pre-LM input embeddings",
        "weighted_QK_reduction": "FP32 accumulation then cast to author QK dtype before unchanged postprocessing"}


def _weighted_query_reduce(scores):
    request = ACTIVE.get()
    weights = request.query_weights
    if weights is None or weights.numel() != scores.shape[2]:
        raise ValueError("Entropy weights do not match author's text query axis")
    return (scores.float() * weights.view(1, 1, -1, 1)).sum(dim=2).to(scores.dtype)


def _build_entropy_score(original):
    """Change one AST expression; every post-reduction author operation stays."""
    source = inspect.getsource(original)
    tree = ast.parse(source)
    changed = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            call = node.value
            if (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "scores" and call.func.attr == "mean"
                    and len(call.keywords) == 1 and call.keywords[0].arg == "dim"
                    and isinstance(call.keywords[0].value, ast.Constant) and call.keywords[0].value.value == 2):
                node.value = ast.Call(func=ast.Name(id="_weighted_query_reduce", ctx=ast.Load()),
                                      args=[ast.Name(id="scores", ctx=ast.Load())], keywords=[])
                changed += 1
    if changed != 1:
        raise RuntimeError(f"Expected exactly one author text mean expression, found {changed}")
    namespace = dict(original.__globals__, _weighted_query_reduce=_weighted_query_reduce)
    exec(compile(ast.fix_missing_locations(tree), "<hawk_full_single_mean_replacement>", "exec"), namespace)
    return namespace[original.__name__], hashlib.sha256(source.encode()).hexdigest()


def install_hooks(hawk, eadp):
    """Install once. Outside request_context all three wrappers are exact delegates."""
    if hasattr(hawk, "_hawk_full_hook_metadata"):
        if getattr(hawk, "_hawk_full_context_owner", None) is not ACTIVE:
            raise RuntimeError("HAWK hooks already belong to a different ContextVar; use one variants import path")
        return hawk._hawk_full_hook_metadata
    original_score = hawk.compute_hawk_scores
    original_select = hawk.select_keep_indices
    original_prune = hawk.prune_qwen_prefill
    weighted_score, source_sha = _build_entropy_score(original_score)

    def score(query_states, key_states, head_weights, normalization="l2", diagnostics=None):
        ctx = ACTIVE.get()
        if ctx is None:
            return original_score(query_states, key_states, head_weights, normalization, diagnostics)
        with ctx.timer.stage("hawk_score"):
            fn = weighted_score if ctx.variant in ENTROPY else original_score
            result = fn(query_states, key_states, head_weights, normalization, diagnostics)
        ctx.check_deadline()
        return result

    def select(visual_indices, visual_scores, sequence_length, keep_ratio, min_visual_tokens=1):
        ctx = ACTIVE.get()
        if ctx is None:
            return original_select(visual_indices, visual_scores, sequence_length, keep_ratio, min_visual_tokens)
        if ctx.variant not in FACILITY or keep_ratio >= 1:
            with ctx.timer.stage("topk_selection"):
                return original_select(visual_indices, visual_scores, sequence_length, keep_ratio, min_visual_tokens)
        if ctx.visual_features is None:
            raise RuntimeError("Missing original visual features for facility kernel")
        torch = ctx.torch
        k = min(visual_indices.numel(), max(min_visual_tokens, math.ceil(visual_indices.numel() * keep_ratio)))
        with ctx.timer.stage("facility_weight_transform"):
            weights, transform = nonnegative_minmax(visual_scores)
            transform.update(diagnose_topk_minmax(visual_scores, weights, k, torch))
            ctx.diagnostics["facility_score_transform"] = transform
        with ctx.timer.stage("visual_similarity"):
            similarity = eadp._sim_visual_impl(ctx.visual_features)
        ctx.check_deadline()
        with ctx.timer.stage("facility_selection"):
            relative, _ = eadp._greed_select_impl(weights.unsqueeze(0), similarity, k)
        if (tuple(relative.shape) != (1, k) or torch.unique(relative).numel() != k
                or not bool(((relative >= 0) & (relative < visual_indices.numel())).all())):
            raise ValueError("Facility selector returned invalid K/duplicate/out-of-range indices")
        selected_visual = visual_indices.index_select(0, relative[0]).sort().values
        keep_mask = torch.ones(sequence_length, dtype=torch.bool, device=visual_indices.device)
        keep_mask[visual_indices] = False
        keep_mask[selected_visual] = True
        ctx.check_deadline()
        return torch.where(keep_mask)[0].long(), selected_visual

    def prune_impl(model, inputs_embeds, input_ids, attention_mask, position_ids, cache_position, config):
        ctx = ACTIVE.get()
        arguments = dict(model=model, inputs_embeds=inputs_embeds, input_ids=input_ids,
            attention_mask=attention_mask, position_ids=position_ids, cache_position=cache_position, config=config)
        if (ctx is None or config.keep_ratio >= 1 or not config.enabled
                or ctx.variant in {"full", "hawk20", "rres20"}):
            return original_prune(**arguments)
        torch = ctx.torch
        if input_ids is None or input_ids.shape[0] != 1:
            raise ValueError("Single-image batch1 input IDs required")
        row = input_ids[0]
        visual_mask = ((row == int(model.config.image_token_id))
                       | (row == int(getattr(model.config, "video_token_id", 151656))))
        if attention_mask is not None:
            visual_mask &= attention_mask[0].bool()
        indices = torch.where(visual_mask)[0].long()
        if not indices.numel():
            return original_prune(**arguments)
        ctx.visual_features = inputs_embeds.index_select(1, indices)
        if ctx.variant in ENTROPY:
            queries = hawk._query_indices(input_ids, indices, int(model.config.vision_end_token_id), config.im_end_token_id)
            with ctx.timer.stage("entropy_auxiliary"):
                ctx.query_weights, diagnostic = entropy_query_weights(
                    ctx.visual_features, inputs_embeds.index_select(1, queries), eadp)
            ctx.diagnostics["entropy"] = diagnostic
            ctx.check_deadline()
        if ctx.variant != "eadp20":
            return original_prune(**arguments)

        text = ctx.text_alone_embeddings
        if text is None or text.ndim != 3 or text.shape[0] != 1:
            raise ValueError("EADP requires original text-alone embedding sequence")
        grid = ctx.image_grid_thw
        if grid is None or list(grid.shape) != [1, 3] or int(grid[0, 0]) != 1:
            raise ValueError("EADP image-only reference requires one native grid")
        merge = int(getattr(model.config.vision_config, "spatial_merge_size", 2))
        gh, gw = int(grid[0, 1]) // merge, int(grid[0, 2]) // merge
        k = min(indices.numel(), max(config.min_visual_tokens, math.ceil(indices.numel() * config.keep_ratio)))
        scorer = eadp.VisualTokenPruner(visual_token_num=k, alpha=.5, beta=2.,
                                      visual_dim=inputs_embeds.shape[-1], spatial_merge_size=merge)
        with ctx.timer.stage("eadp_importance"):
            importance = scorer.compute_importance(ctx.visual_features, text.mean(dim=1), text, gh, gw)
        with ctx.timer.stage("visual_similarity"):
            similarity = eadp._sim_visual_impl(ctx.visual_features)
        ctx.check_deadline()
        with ctx.timer.stage("facility_selection"):
            relative, _ = eadp._greed_select_impl(importance, similarity, k)
        selected_visual = indices.index_select(0, relative[0]).sort().values
        keep_mask = torch.ones(row.numel(), dtype=torch.bool, device=row.device)
        keep_mask[indices] = False
        keep_mask[selected_visual] = True
        keep = torch.where(keep_mask)[0].long()
        stats = hawk.PruningStats(applied=k < indices.numel(), original_total_tokens=row.numel(),
            kept_total_tokens=keep.numel(), original_visual_tokens=indices.numel(), kept_visual_tokens=k,
            removed_visual_tokens=indices.numel()-k, keep_ratio_requested=config.keep_ratio,
            keep_ratio_actual=k/indices.numel(), query_tokens=text.shape[1],
            score_normalization="eadp_alpha0.5_minmax_gaussian3_beta2")
        hawk._store_state(model, keep, stats)
        ctx.diagnostics["eadp"] = {"alpha": .5, "beta": 2., "query_count": text.shape[1],
            "text_source": "task prompt text alone; tokenizer add_special_tokens=True",
            "native_grid": [gh, gw], "K_policy": "ceil(keep_ratio*N)"}
        ctx.check_deadline()
        return hawk.PrunedPrefill(inputs_embeds.index_select(1, keep),
            attention_mask.index_select(1, keep) if attention_mask is not None else None,
            position_ids.index_select(2, keep) if position_ids is not None else None,
            cache_position[:keep.numel()] if cache_position is not None else None,
            keep, stats)

    def prune(*args, **kwargs):
        ctx = ACTIVE.get()
        if ctx is None:
            return prune_impl(*args, **kwargs)
        with ctx.timer.stage("pruning_total"):
            return prune_impl(*args, **kwargs)

    hawk.compute_hawk_scores, hawk.select_keep_indices, hawk.prune_qwen_prefill = score, select, prune
    metadata = {"variants": list(VARIANTS), "author_score_source_sha256": source_sha,
        "entropy_AST_change": "Only scores.mean(dim=2) -> weighted query reduction; author's remaining body unchanged",
        "facility_objective": "sum_j importance_j * max_selected_i (1+cos(v_i,v_j))/2",
        "facility_complexity": "N^2 similarity memory; O(N^2 D) kernel; exact K-round O(KN^2) greedy",
        "facility_minmax_precision": "FP32; exact mapped-boundary Top-K ties recorded, actual reversals rejected",
        "stage_timing_scope": {
            "pruning_total": "Entire pruning function, including LN/QK projections, scoring, selection and compaction; all variants including keep1",
            "hawk_score": "compute_hawk_scores only, excluding LN/QK projections",
            "topk_selection": "Original author select_keep_indices call when a request context is active",
            "aggregation": "Nested durations overlap; do not sum pruning_total with its child stages",
            "reference": "ContextNone delegates without extra event instrumentation",
        },
        "no_candidate_prefilter": True, "off_context_exact_delegation": True,
        "original_functions": {"score": original_score, "select": original_select, "prune": original_prune}}
    hawk._hawk_full_hook_metadata = metadata
    # Ownership is an internal module attribute, never JSON metadata.
    hawk._hawk_full_context_owner = ACTIVE
    return metadata
