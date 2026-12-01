"""Inference-only Qwen3-VL vision context interventions.

Only retained source patches are embedded.  Independent low-resolution states
evolve through the unmodified native equations; their pre-block K/V projections
are reused by detail queries at each depth.  The low-resolution branch never
receives information from the detail branch, and never contributes LLM tokens.

This is a mechanism diagnostic, not a cost-matched compression method: all
low-resolution computation, including attention, MLPs and projections, counts.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class ContextEncoding:
    V: torch.Tensor
    DS: tuple[torch.Tensor, ...]
    keep: torch.Tensor
    metadata: dict[str, Any]


class _Timers:
    def __init__(self, destination, device):
        self.destination, self.device, self.records = destination, device, []

    def start(self):
        if self.destination is None:
            return None
        if self.device.type == "cuda":
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return perf_counter()

    def stop(self, name, start):
        if self.destination is None:
            return
        if self.device.type == "cuda":
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.records.append((name, start, end))
        else:
            self.destination[name] = self.destination.get(name, 0.0) + (perf_counter() - start) * 1000

    def finish(self):
        if self.records:
            self.records[-1][-1].synchronize()
            for name, start, end in self.records:
                self.destination[name] = self.destination.get(name, 0.0) + start.elapsed_time(end)


def _grid(prep: Mapping[str, Any], merge: int, label: str):
    grid, pv = prep["gthw"], prep["pv"]
    if not isinstance(grid, torch.Tensor) or tuple(grid.shape) != (1, 3):
        raise ValueError(f"{label}: exactly one static image is required")
    if grid.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{label}: grid must have integer dtype")
    t, h, w = [int(v) for v in grid[0]]
    if t != 1 or h <= 0 or w <= 0 or h % merge or w % merge:
        raise ValueError(f"{label}: unsupported temporal or merge grid")
    if not isinstance(pv, torch.Tensor) or pv.ndim != 2 or pv.shape[0] != h * w:
        raise ValueError(f"{label}: pixel rows do not match the patch grid")
    n = h * w // merge**2
    if int(prep["n_vis"]) != n:
        raise ValueError(f"{label}: n_vis does not match the patch grid")
    return grid, pv, h, w, n


def _keep_indices(keep, n, device):
    keep = torch.as_tensor(keep, device=device)
    if keep.ndim != 1 or keep.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("keep must be a one-dimensional integer vector")
    keep = keep.long().sort().values
    if not keep.numel() or int(keep[0]) < 0 or int(keep[-1]) >= n or keep.unique().numel() != keep.numel():
        raise ValueError("keep must be nonempty, unique, and within the source merged grid")
    return keep


def _positions(visual, grid, patch_indices=None):
    absolute = visual.fast_pos_embed_interpolate(grid)
    rotary = visual.rot_pos_emb(grid)
    if patch_indices is not None:
        absolute, rotary = absolute[patch_indices], rotary[patch_indices]
    emb = torch.cat((rotary, rotary), dim=-1)
    return absolute, (emb.cos(), emb.sin())


def _mapped_context_positions(visual, high_hw, low_hw, device):
    """Low-patch centers in source patch units, in native merge-group order.

    Native low self-attention still uses native low-grid rotary coordinates.
    Only interactions with high-grid detail use this source-coordinate map.
    """
    hh, hw = high_hw
    lh, lw = low_hw
    ms = visual.spatial_merge_size
    rows = torch.arange(lh, device=device, dtype=torch.float32)[:, None].expand(lh, lw)
    cols = torch.arange(lw, device=device, dtype=torch.float32)[None, :].expand(lh, lw)
    coords = torch.stack(((rows + .5) * (hh / lh) - .5,
                          (cols + .5) * (hw / lw) - .5), dim=-1)
    coords = coords.reshape(lh // ms, ms, lw // ms, ms, 2).permute(0, 2, 1, 3, 4).reshape(-1, 2)
    inv_freq = visual.rotary_pos_emb.inv_freq.to(device=device, dtype=torch.float32)
    rotary = (coords[..., None] * inv_freq).flatten(1)
    emb = torch.cat((rotary, rotary), dim=-1)
    return emb.cos(), emb.sin()


def _qkv(block, hidden):
    attn = block.attn
    return attn.qkv(block.norm1(hidden)).reshape(len(hidden), 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)


def _rotate(q, k, positions):
    # Reuse native fp32 rotary multiplication and restoration of source dtype.
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision
    return apply_rotary_pos_emb_vision(q, k, *positions)


def _attend(attn, q, k, v):
    """Same native eager/SDPA interface, with potentially rectangular Q/K."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        ALL_ATTENTION_FUNCTIONS, eager_attention_forward,
    )
    implementation = attn.config._attn_implementation
    if implementation not in ("eager", "sdpa"):
        raise ValueError("Context diagnostic requires native eager or sdpa; no silent backend fallback")
    interface = eager_attention_forward if implementation == "eager" else ALL_ATTENTION_FUNCTIONS[implementation]
    out, _ = interface(attn, q.transpose(0, 1).unsqueeze(0),
                       k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0),
                       attention_mask=None, scaling=attn.scaling, dropout=0.0, is_causal=False)
    return attn.proj(out.reshape(len(q), -1).contiguous())


def _finish_block(block, hidden, attention_output):
    hidden = hidden + attention_output
    return hidden + block.mlp(block.norm2(hidden))


def _independent_low_step(block, low, native_positions, mapped_positions, content_permutation=None):
    """Native low block plus reusable, source-positioned pre-block K/V.

    There is one QKV projection.  Re-rotating K does not recompute projections
    or alter the low-resolution branch's own attention.
    """
    q, k, v = _qkv(block, low)
    q_native, k_native = _rotate(q, k, native_positions)
    updated = _finish_block(block, low, _attend(block.attn, q_native, k_native, v))
    if content_permutation is not None:
        k, v = k[content_permutation], v[content_permutation]
    # The detail branch only needs the mapped key, not a mapped low query.
    _, k_mapped = _rotate(k, k, mapped_positions)
    return updated, k_mapped, v


def _shuffle_indices(n_groups, merge, seed, device):
    if n_groups < 2:
        raise ValueError("shuffled context requires at least two merged groups")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    groups = torch.randperm(n_groups, generator=generator)
    if torch.equal(groups, torch.arange(n_groups)):
        groups = groups.roll(1)
    intra = torch.arange(merge**2)
    patches = (groups[:, None] * merge**2 + intra[None, :]).flatten().to(device)
    return groups.tolist(), patches


@torch.no_grad()
def encode_context(visual, prep, keep_groups, *, low_prep=None, mode="same",
                   wrong_prep=None, shuffle_seed=0, timings=None) -> ContextEncoding:
    """Return selected native V/three DeepStack streams and source indices.

    ``same/zero/wrong/shuffled`` use independently updated low context.
    ``drop`` performs native sparse encoding without a low branch.
    ``mixed`` jointly updates concatenated detail and low tokens, the ordinary
    mixed-resolution baseline.  Low tokens are omitted from every merger.

    The caller must create low_prep by resizing the *same source image* as prep
    and must audit keep selection separately.  Only pv/gthw/n_vis are accessed;
    no question, answer, teacher, or complete high-resolution features are read.
    ``zero`` zeros projected context K/V but still executes the entire low
    branch.  ``shuffled`` permutes low feature content between merge groups,
    preserving the source-position assignments and the low branch's trajectory.
    Empty keep is rejected because native mergers/prefill require visual rows.
    """
    allowed = {"drop", "same", "zero", "wrong", "shuffled", "mixed"}
    if mode not in allowed:
        raise ValueError(f"Unknown context mode: {mode}")
    if visual.training:
        raise ValueError("Context encoder is inference-only; visual.eval() is required")
    ms = int(visual.spatial_merge_size)
    if ms != 2:
        raise ValueError("Context encoder requires native 2x2 merge-group atoms")
    ds_indexes = tuple(visual.deepstack_visual_indexes)
    if (len(ds_indexes) != 3 or tuple(sorted(set(ds_indexes))) != ds_indexes
            or ds_indexes[0] < 0 or ds_indexes[-1] >= len(visual.blocks)):
        raise ValueError("Three ordered native DeepStack merger depths are required")
    for block in visual.blocks:
        if block.attn.config._attn_implementation not in ("sdpa", "eager"):
            raise ValueError("Unsupported attention backend; requires native eager or sdpa")
    high_grid, high_pv, hh, hw, n = _grid(prep, ms, "high")
    dev = high_pv.device
    if dev != visual.patch_embed.proj.weight.device:
        raise ValueError("Source pixels and vision encoder must be on the same device")
    keep = _keep_indices(keep_groups, n, dev)
    kp = (keep[:, None] * ms**2 + torch.arange(ms**2, device=dev)).flatten()
    timer = _Timers(timings, dev)
    start = timer.start()
    absolute, detail_positions = _positions(visual, high_grid, kp)
    detail = visual.patch_embed(high_pv[kp].to(visual.patch_embed.proj.weight.dtype)) + absolute
    timer.stop("detail_patch_position_ms", start)
    detail_count, low_count, low_groups = len(detail), 0, 0
    low = native_low_positions = context_positions = None
    group_permutation = patch_permutation = None
    if mode != "drop":
        if low_prep is None:
            raise ValueError("All context modes require low_prep")
        low_grid, low_pv, lh, lw, low_groups = _grid(low_prep, ms, "low")
        if lh > hh or lw > hw:
            raise ValueError("Context grid must not exceed the source grid")
        if mode == "wrong":
            if wrong_prep is None:
                raise ValueError("wrong mode requires an explicit donor wrong_prep")
            donor_grid, donor_pv, dh, dw, donor_groups = _grid(wrong_prep, ms, "wrong")
            if (dh, dw, donor_groups) != (lh, lw, low_groups):
                raise ValueError("Donor context must match the low grid exactly")
            if donor_pv.shape != low_pv.shape:
                raise ValueError("Donor pixel layout differs from low context")
            if torch.equal(donor_pv, low_pv):
                raise ValueError("Wrong-image control cannot use identical pixel rows")
            low_grid, low_pv = donor_grid, donor_pv
        elif wrong_prep is not None:
            raise ValueError("wrong_prep is only valid for wrong mode")
        if low_pv.device != dev:
            raise ValueError("Low/context pixels and detail pixels must share a device")
        start = timer.start()
        low_absolute, native_low_positions = _positions(visual, low_grid)
        low = visual.patch_embed(low_pv.to(visual.patch_embed.proj.weight.dtype)) + low_absolute
        context_positions = _mapped_context_positions(visual, (hh, hw), (lh, lw), dev)
        low_count = len(low)
        if mode == "shuffled":
            group_permutation, patch_permutation = _shuffle_indices(low_groups, ms, shuffle_seed, dev)
        timer.stop("low_patch_position_ms", start)
    cu = torch.tensor([0, detail_count], device=dev, dtype=torch.int32)
    if mode == "mixed":
        joined = torch.cat((detail, low), dim=0)
        mixed_positions = tuple(torch.cat((a, b), dim=0) for a, b in zip(detail_positions, context_positions))
        mixed_cu = torch.tensor([0, len(joined)], device=dev, dtype=torch.int32)
    ds = [None] * 3
    counts = []
    for layer, block in enumerate(visual.blocks):
        if mode == "drop":
            start = timer.start()
            detail = block(detail, cu_seqlens=cu, position_embeddings=detail_positions)
            timer.stop("detail_blocks_ms", start)
            pairs = detail_count**2
        elif mode == "mixed":
            start = timer.start()
            joined = block(joined, cu_seqlens=mixed_cu, position_embeddings=mixed_positions)
            detail = joined[:detail_count]
            timer.stop("mixed_blocks_ms", start)
            pairs = (detail_count + low_count)**2
        else:
            start = timer.start()
            # For shuffled controls, permute *unrotated* content before applying
            # mapped positions.  Permuting complete rotated KV pairs would be
            # an attention-invariant no-op, an invalid spatial control.
            low_next, context_k, context_v = _independent_low_step(
                block, low, native_low_positions, context_positions, patch_permutation)
            low = low_next
            if mode == "zero":
                context_k, context_v = torch.zeros_like(context_k), torch.zeros_like(context_v)
            timer.stop("low_blocks_ms", start)
            start = timer.start()
            q, k, v = _qkv(block, detail)
            q, k = _rotate(q, k, detail_positions)
            detail = _finish_block(block, detail, _attend(
                block.attn, q, torch.cat((k, context_k), dim=0), torch.cat((v, context_v), dim=0)))
            timer.stop("detail_blocks_ms", start)
            pairs = low_count**2 + detail_count * (detail_count + low_count)
        counts.append(dict(layer=layer, detail_patches=detail_count, context_patches=low_count,
                           independently_updated_low_patches=low_count if mode not in ("drop", "mixed") else 0,
                           attention_query_key_pairs=pairs,
                           attention_query_key_pairs_all_heads=pairs * block.attn.num_heads,
                           qkv_projected_patch_rows=detail_count + low_count,
                           mlp_patch_rows=detail_count + low_count))
        if layer in ds_indexes:
            start = timer.start()
            index = ds_indexes.index(layer)
            ds[index] = visual.deepstack_merger_list[index](detail)
            timer.stop("deepstack_mergers_ms", start)
    start = timer.start()
    v = visual.merger(detail)
    timer.stop("main_merger_ms", start)
    timer.finish()
    if v.ndim != 2 or len(v) != len(keep) or any(value is None or value.shape != v.shape for value in ds):
        raise RuntimeError("Selected V/DeepStack merger streams are misaligned")
    metadata = dict(
        mode=mode, source_visual_tokens=n, kept_visual_tokens=len(keep),
        detail_patch_embed_rows=detail_count, context_patch_embed_rows=low_count,
        context_visual_tokens=low_groups, context_llm_tokens=0,
        detail_position_policy="original_source_absolute_and_rotary",
        context_position_policy="source_patch_centers_for_detail_native_low_grid_for_independent_updates",
        low_trajectory="joint_with_detail" if mode == "mixed" else "independent_native" if low_count else "absent",
        low_context_full_cost_included=True, complete_high_resolution_encoding=False,
        selector_cost_included=False, selection_audit_external_required=True,
        answer_fields_accessed=False, cost_matched_to_drop=(mode == "drop"),
        context_zero_policy="post_projection_K_and_V" if mode == "zero" else None,
        shuffle_groups=group_permutation, per_layer_work=counts,
        total_attention_query_key_pairs=sum(row["attention_query_key_pairs"] for row in counts),
        total_mlp_patch_rows=sum(row["mlp_patch_rows"] for row in counts),
    )
    return ContextEncoding(v, tuple(ds), keep, metadata)


def prefill_context(engine, prep, result: ContextEncoding):
    return engine.prefill(prep, None, None, result.keep, deepstack=True,
                          pos="mrope3d", V_sel=result.V, DS_sel=list(result.DS))
