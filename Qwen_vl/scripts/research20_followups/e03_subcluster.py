"""E03 follow-up: two mean-based partitions at the frozen receiving positions.

No model is loaded and no GPU work is launched on import.  This is a revision
of E03, not an additional research direction.  The frozen rank-one geometry
is reproduced exactly; only the construction of the two feature payloads
changes.  Audit conversion is deliberately inside this function, so a caller
must include the whole call in selector time rather than subtracting it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from scripts.research20 import representations as frozen


VARIANTS = ('pc_halves', 'spatial_halves')


def _pc_geometry(V, members):
    """Keep the frozen sketch, power iterations, extrema and tie fallback."""
    z = frozen._sketch(V[members])
    z = z - z.mean(0, keepdim=True)
    direction = F.normalize(z.square().sum(0).sqrt().clamp_min(1e-8), dim=0)
    for _ in range(4):
        direction = F.normalize(z.T @ (z @ direction), dim=0)
    values = z @ direction
    lo = values.argmin()
    hi = values.argmax()
    degenerate = bool(lo == hi)
    if degenerate:
        # This is the original behavior, including the first two source rows.
        lo = torch.tensor(0, device=V.device)
        hi = torch.tensor(1, device=V.device)
    coeff = values / values.square().mean().sqrt().clamp_min(1e-8)
    return values, coeff, lo, hi, degenerate


def _finite_or_none(value):
    # Used on the small, already-copied audit table, not on model tensors.
    import math
    return float(value) if math.isfinite(value) else None


@torch.no_grad()
def compress_features(V, DS, budget=256, *, variant='pc_halves', grid_shape=None):
    """Return ``keep,V,DS,metadata`` compatible with ``common.packet``.

    A coarse cluster with m>=2 members is stably split after floor(m/2).
    For each of the four streams, let mu be its original coarse mean and let
    d=(mean(high)-mean(low))/2.  The payload is (mu-d, mu+d), oriented to the
    original PC-extreme receiver positions.  For odd m this is a recentered
    pair, *not* the two literal subcluster means.  Equal receiver weight keeps
    the coarse mean in exact arithmetic; native casting can introduce error.

    Residual magnitudes are NOT matched to the frozen rank-one candidate.
    A positive result can therefore be caused by changed magnitude as well as
    partition/direction.  Per-stream norms, ratios and cosines expose that
    limitation; this function does not claim to remove it.
    """
    if variant not in VARIANTS:
        raise ValueError(f'Unknown E03 subcluster variant: {variant}')
    hw = frozen._check(V, DS, budget, grid_shape)
    if budget == len(V):
        raise ValueError('This follow-up requires compression; full-budget identity is a separate native control')
    if budget % 2:
        raise ValueError('Two receiving positions per coarse cluster require an even budget')
    streams = [V, *DS]
    device = V.device
    centers = frozen.uniform_anchors(len(V), budget // 2, hw, device)
    labels = frozen._spatial_assignment(len(V), centers, hw)
    xy = frozen._coords(hw, device)
    partition = torch.full((len(V),), -1, dtype=torch.int8, device=device)
    receivers = []
    output = [[] for _ in streams]
    cluster_rows = []
    stream_rows = []
    odd_clusters = degenerate_clusters = ambiguous_clusters = 0

    for c in range(len(centers)):
        members = (labels == c).nonzero().flatten()
        m = len(members)
        if m < 2:
            raise ValueError('Every frozen coarse cluster needs two distinct native positions')
        values, coeff, lo, hi, degenerate = _pc_geometry(V, members)
        receivers.extend((members[lo], members[hi]))
        if variant == 'pc_halves':
            order = values.argsort(stable=True)
            axis = -1
            sign = 1
            ambiguous = False
        else:
            local_xy = xy[members]
            # Row axis wins a span tie; stable sorting then preserves source ID.
            axis = int((local_xy.amax(0) - local_xy.amin(0)).argmax())
            order = local_xy[:, axis].argsort(stable=True)
            difference = local_xy[hi, axis] - local_xy[lo, axis]
            ambiguous = bool(difference == 0)
            # Same-axis extrema provide no geometric sign.  Source index is an
            # explicit deterministic convention, not an inferred correspondence.
            if ambiguous:
                sign = 1 if bool(members[lo] < members[hi]) else -1
            else:
                sign = 1 if bool(difference > 0) else -1
        low, high = order[:m // 2], order[m // 2:]
        partition[members[low]] = 0
        partition[members[high]] = 1
        odd_clusters += int(m % 2 != 0)
        degenerate_clusters += int(degenerate)
        ambiguous_clusters += int(ambiguous)
        cluster_rows.append(torch.stack((
            members[lo], members[hi],
            torch.tensor(axis, device=device), torch.tensor(sign, device=device),
        )))
        per_stream = []
        for j, stream in enumerate(streams):
            x = stream[members].float()
            mean = x.mean(0)
            low_mean, high_mean = x[low].mean(0), x[high].mean(0)
            residual = (high_mean - low_mean) * (0.5 * sign)
            original_residual = (x - mean).T @ coeff / m
            pair_fp32 = torch.stack((mean - residual, mean + residual))
            pair = pair_fp32.to(stream.dtype)
            output[j].append(pair)
            ref_norm = torch.linalg.vector_norm(original_residual)
            new_norm = torch.linalg.vector_norm(residual)
            nan = torch.full_like(ref_norm, float('nan'))
            ratio = torch.where(ref_norm > 0, new_norm / ref_norm, nan)
            cosine = torch.where((ref_norm > 0) & (new_norm > 0),
                                 (original_residual * residual).sum() / (ref_norm * new_norm), nan)
            per_stream.append(torch.stack((
                ref_norm, new_norm, ratio, cosine,
                (pair_fp32.mean(0) - mean).abs().amax(),
                (pair.float().mean(0) - mean).abs().amax(),
            )))
        stream_rows.append(torch.stack(per_stream))

    # These transfers and Python audit construction are real selector costs.
    geometries = torch.stack(cluster_rows).cpu().tolist()
    statistics = torch.stack(stream_rows).cpu().tolist()
    source_labels = labels.cpu().tolist()
    source_partition = partition.cpu().tolist()
    sizes = torch.bincount(labels, minlength=len(centers)).cpu().tolist()
    clusters = []
    for c, (geometry, stats, size) in enumerate(zip(geometries, statistics, sizes)):
        receiver_lo, receiver_hi, axis, sign = map(int, geometry)
        clusters.append(dict(
            cluster=c, size=int(size), low_size=int(size // 2), high_size=int(size - size // 2),
            receivers_pc_order=[receiver_lo, receiver_hi], split_axis=axis,
            payload_sign_at_pc_high=sign,
            streams=[dict(stream=name, reference_residual_l2=_finite_or_none(s[0]),
                          new_residual_l2=_finite_or_none(s[1]),
                          new_over_reference_norm=_finite_or_none(s[2]),
                          residual_cosine=_finite_or_none(s[3]),
                          pair_mean_max_error_fp32=_finite_or_none(s[4]),
                          pair_mean_max_error_native=_finite_or_none(s[5]))
                     for name, s in zip(('V', 'DS0', 'DS1', 'DS2'), stats)],
        ))
    return frozen._result(
        torch.stack(receivers), [torch.cat(x) for x in output], 'e03_subcluster_followup',
        variant=variant, original_idea=3, independent_new_direction=False,
        cluster_count=len(centers), source_tokens=len(V), output_tokens=budget,
        frozen_geometry='representations._two_representatives: same spatial clusters and PC extrema',
        split_rule='stable sort; low=floor(m/2), high=remaining',
        pair_rule='coarse_mean +/- oriented(subgroup_high_mean-subgroup_low_mean)/2',
        mathematically_preserves_equal_weight_coarse_mean=True,
        exact_native_mean_identity_claimed=False,
        odd_cluster_count=odd_clusters, odd_clusters_are_literal_submeans=False,
        pc_degenerate_cluster_count=degenerate_clusters,
        spatial_receiver_sign_ambiguous_clusters=ambiguous_clusters,
        residual_norm_matched=False, source_cluster_labels=source_labels,
        source_partition_low0_high1=source_partition, clusters=clusters,
        audit_copy_included_in_selector=True,
        interpretation='Payload grouping at fixed PC receivers; neither a complete covariance match nor a complete fine-spatial merger',
    )


def make_packet(ctx, variant, budget=256):
    """Convenience boundary; caller owns preprocessing and timing clocks."""
    from scripts.research20 import common
    return common.packet(ctx, **compress_features(ctx['V'], ctx['DS'], budget, variant=variant))
