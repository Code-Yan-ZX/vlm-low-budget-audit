"""Paper-derived SFPruner reference on the project's Qwen2.5-VL-7B runtime.

The public author repository has no implementation. Equations (4)–(10) and
the smaller-system solve are from https://arxiv.org/html/2607.23046v1.
We use the appendix's Qwen setting (alpha=0, ridge=0.005). The choice of
final full-attention ViT block, mean incoming attention across all heads
and patch queries, and mean across each native 2×2 patch group are local
choices for the paper's underspecified Qwen saliency proxy. Encoder output,
image geometry, mRoPE, and KV compaction use the existing runtime.
"""

from contextlib import ExitStack, contextmanager
import math
from unittest.mock import patch

import torch
from torch.nn.functional import normalize


ARMS = ('sfpruner', 'sfpruner_saliency', 'sfpruner_ridge')
RIDGE = 0.005


def ridge_leverage(unit_features, ridge=RIDGE):
    """Calculate the diagonal of the ridge hat matrix without forming it."""
    rows, width = unit_features.shape
    features = unit_features.float()
    if width < rows:
        covariance = features.T @ features
        covariance.diagonal().add_(ridge)
        lower = torch.linalg.cholesky(covariance)
        whitened = torch.linalg.solve_triangular(lower, features.T, upper=False)
        leverage = whitened.square().sum(dim=0)
    else:
        gram = features @ features.T
        gram.diagonal().add_(ridge)
        lower = torch.linalg.cholesky(gram)
        identity = torch.eye(rows, device=features.device, dtype=features.dtype)
        inverse_lower = torch.linalg.solve_triangular(lower, identity, upper=False)
        leverage = 1.0 - ridge * inverse_lower.square().sum(dim=0)
    return leverage.clamp_(0.0, 1.0)


def directional_scores(unit_features, scores, row_chunk=512):
    """Apply strictly higher-score masking with FP16 pairwise similarities."""
    embeddings = unit_features.half()
    size = embeddings.shape[0]
    final_scores = torch.empty_like(scores)
    for start in range(0, size, row_chunk):
        end = min(start + row_chunk, size)
        similarity = embeddings[start:end] @ embeddings.T
        eligible = scores[None, :] > scores[start:end, None]
        similarity.masked_fill_(~eligible, 0.0)
        max_overlap = similarity.amax(dim=1).float().clamp_(0.0, 1.0)
        final_scores[start:end] = scores[start:end] * (1.0 - max_overlap)
    return final_scores


def score_visual_tokens(features, saliency, arm='sfpruner'):
    """Score post-merger visual features paired with aligned ViT saliency."""
    if arm not in ARMS or features.ndim != 2 or features.shape[0] < 1:
        raise ValueError('Expected a supported arm and nonempty [visual tokens, hidden] features')
    if saliency.shape != (features.shape[0],):
        raise ValueError('Attention saliency and post-merger features disagree')
    guide = saliency.float()
    minimum, maximum = torch.aminmax(guide)
    guide = (guide - minimum) / (maximum - minimum + 1e-12)
    if arm == 'sfpruner_saliency':
        return guide
    unit_features = normalize(features.float(), dim=-1)
    scores = guide * ridge_leverage(unit_features)
    if arm == 'sfpruner_ridge':
        return scores
    return directional_scores(unit_features, scores)


def mean_incoming_attention(queries, keys, max_score_elements=4 * 1024 * 1024):
    """Compute the mean head/query probability for each key of a full ViT block.

    Q and K follow the native post-rotary [patch, head, head width] axes.
    Tiles partition heads and queries only, so each softmax sees every key.
    """
    if queries.ndim != 3 or queries.shape != keys.shape or not queries.shape[0]:
        raise ValueError('Expected matching nonempty [patch, attention head, head width] tensors')
    patches, heads, width = queries.shape
    all_queries = queries.transpose(0, 1).float()
    all_keys = keys.transpose(0, 1).float().transpose(1, 2)
    total = all_queries.new_zeros(patches)
    head_chunk = min(heads, max(1, max_score_elements // patches))
    query_chunk = max(1, max_score_elements // (patches * head_chunk))
    for start_head in range(0, heads, head_chunk):
        end_head = min(start_head + head_chunk, heads)
        tile_keys = all_keys[start_head:end_head]
        for start_query in range(0, patches, query_chunk):
            tile_queries = all_queries[start_head:end_head, start_query:start_query + query_chunk]
            logits = torch.bmm(tile_queries, tile_keys).mul_(width ** -0.5)
            total.add_(logits.softmax(dim=-1).sum(dim=(0, 1)))
    return total / (heads * patches)


@contextmanager
def sfpruner_context(engine, arm='sfpruner', gate=False):
    """Wrap one serial Engine.answer(..., variant='hawk20') request."""
    from hawk import pruning
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

    from scripts.hawk_full.variants import ACTIVE

    if arm not in ARMS:
        raise ValueError(f'Unknown SFPruner reference arm: {arm}')
    vision = engine.model.model.visual
    block_index = max(vision.fullatt_block_indexes)
    attention = vision.blocks[block_index].attn
    native_windows = vision.get_window_index
    native_prune = pruning.prune_qwen_prefill
    capture = {}
    audit = {
        'arm': arm,
        'provenance': 'paper-derived SFPruner',
        'saliency': 'mean incoming last full ViT attention grouped by native merger',
        'vision_block': block_index,
        'scored': False,
    }

    def record_windows(grid):
        window_index, window_edges = native_windows(grid)
        capture['window_index'] = window_index
        return window_index, window_edges

    def record_attention(_module, _args, kwargs):
        capture['positions'] = kwargs['position_embeddings']
        capture['sequence_edges'] = kwargs['cu_seqlens']

    def record_qkv(_module, _args, output):
        capture['qkv'] = output

    def prune(model, inputs_embeds, input_ids, attention_mask, position_ids, cache_position, config):
        if config.keep_ratio >= 1.0:
            return native_prune(model, inputs_embeds, input_ids, attention_mask, position_ids, cache_position, config)
        request = ACTIVE.get()
        if request is None or request.variant != 'hawk20' or input_ids is None or input_ids.shape[0] != 1:
            raise ValueError('SFPruner requires one active HAWK wrapper image request')
        if audit['scored'] or capture['sequence_edges'].numel() != 2:
            raise ValueError('SFPruner saliency requires one still image and one full attention block')
        count = inputs_embeds.shape[1]
        visual_mask = input_ids[0] == model.config.image_token_id
        if attention_mask is not None:
            visual_mask &= attention_mask[0].bool()
        visual_indices = torch.where(visual_mask)[0]
        num_visual = visual_indices.numel()
        merge_unit = vision.spatial_merge_unit
        qkv = capture.pop('qkv')
        patches = qkv.shape[0]
        if num_visual * merge_unit != patches:
            raise ValueError('Native patch/merger geometry does not match visual prompt length')

        with request.timer.stage('sfpruner_spatial_saliency'):
            packed = qkv.reshape(patches, 3, attention.num_heads, -1)
            queries, keys = apply_rotary_pos_emb_vision(packed[:, 0], packed[:, 1], *capture.pop('positions'))
            saliency = mean_incoming_attention(queries, keys)
            native_window = capture.pop('window_index')
            # The frozen Qwen runtime builds window indices on CPU and uses
            # advanced indexing. index_select requires the activation device.
            inverse_window = native_window.argsort().to(device=saliency.device)
            saliency = saliency.reshape(num_visual, merge_unit).mean(dim=1).index_select(0, inverse_window)
        request.check_deadline()
        with request.timer.stage('sfpruner_select'):
            features = inputs_embeds[0].index_select(0, visual_indices)
            scores = score_visual_tokens(features, saliency, arm)
            keep, selected = pruning.select_keep_indices(
                visual_indices, scores, count, config.keep_ratio, config.min_visual_tokens,
            )
        request.check_deadline()
        kept = selected.numel()
        expected_kept = min(num_visual, max(config.min_visual_tokens, math.ceil(config.keep_ratio * num_visual)))
        if kept != expected_kept:
            raise ValueError('SFPruner and HAWK disagree on requested visual token count')
        stats = pruning.PruningStats(
            applied=kept < num_visual, original_total_tokens=count, kept_total_tokens=keep.numel(),
            original_visual_tokens=num_visual, kept_visual_tokens=kept, removed_visual_tokens=num_visual - kept,
            keep_ratio_requested=config.keep_ratio, keep_ratio_actual=kept / num_visual, query_tokens=0,
            score_normalization=arm,
        )
        pruning._store_state(model, keep, stats)
        audit.update(scored=True, patches=patches, actual_n=num_visual, actual_k=kept)
        if gate:
            audit.update(
                finite_scores=bool(scores.isfinite().all()),
                saliency_sums_to_one=bool(torch.isclose(saliency.sum() * merge_unit, saliency.new_tensor(1.0))),
                sorted_unique_kept=bool((selected.diff() > 0).all()),
                native_window_index_device=str(native_window.device),
                inverse_window_matches_saliency_device=inverse_window.device == saliency.device,
            )
            if not all(audit[key] for key in (
                'finite_scores', 'saliency_sums_to_one', 'sorted_unique_kept', 'inverse_window_matches_saliency_device',
            )):
                raise ValueError(f'SFPruner runtime gate failed: {audit}')
        return pruning.PrunedPrefill(
            inputs_embeds.index_select(1, keep),
            attention_mask.index_select(1, keep) if attention_mask is not None else None,
            position_ids.index_select(2, keep) if position_ids is not None else None,
            cache_position[:keep.numel()] if cache_position is not None else None,
            keep,
            stats,
        )

    with ExitStack() as stack:
        stack.enter_context(patch.object(vision, 'get_window_index', new=record_windows))
        stack.enter_context(attention.register_forward_pre_hook(record_attention, with_kwargs=True))
        stack.enter_context(attention.qkv.register_forward_hook(record_qkv))
        stack.enter_context(patch.object(pruning, 'prune_qwen_prefill', new=prune))
        yield audit
