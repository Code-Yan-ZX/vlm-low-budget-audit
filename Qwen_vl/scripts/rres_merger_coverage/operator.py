"""Aggregate frozen post-merger features by normalized grid-cell overlap."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json

import torch

from scripts.rres_merger_crossover.transport import merger_shape, nearest_centers


ARMS = ("N", "P", "U", "S")
S_DOSE_TOLERANCE = 0.01


@dataclass(frozen=True)
class Plan:
    nearest: tuple
    support_indices: tuple
    area_units: tuple
    receiver_footprint_area_units: int
    receiver_shape: tuple
    geometry: dict


def axis_overlaps(donor_count, receiver_count):
    """Intersect partitions on the common integer axis of length D * R."""
    rows = []
    for i in range(receiver_count):
        lo, hi = i * donor_count, (i + 1) * donor_count
        band = tuple((j, min(hi, (j + 1) * receiver_count) - max(lo, j * receiver_count))
                     for j in range(lo // receiver_count, (hi - 1) // receiver_count + 1))
        if sum(weight for _, weight in band) != donor_count:
            raise ValueError("The positive overlaps must partition one receiver interval")
        rows.append(band)
    return rows


def prepare(donor_grid, receiver_grid):
    """Build a CPU geometry plan from Qwen patch grids in [1, h, w] format."""
    donor_h, donor_w = merger_shape(donor_grid)
    receiver_h, receiver_w = merger_shape(receiver_grid)
    y_overlaps = axis_overlaps(donor_h, receiver_h)
    x_overlaps = axis_overlaps(donor_w, receiver_w)
    donor_k = donor_h * donor_w
    receiver_k = receiver_h * receiver_w
    nearest = tuple(nearest_centers(donor_grid, receiver_grid))
    supports, areas = [], []
    covered = [0] * donor_k
    nearest_covered = [0] * donor_k
    for y_band in y_overlaps:
        for x_band in x_overlaps:
            ids = tuple(y * donor_w + x for y, _ in y_band for x, _ in x_band)
            weights = tuple(dy * dx for _, dy in y_band for _, dx in x_band)
            if len(set(ids)) != len(ids) or min(weights) <= 0 or sum(weights) != donor_k:
                raise ValueError("Positive donor overlap must exactly cover one receiver footprint")
            picked = nearest[len(supports)]
            if picked not in ids:
                raise ValueError("The receiver's nearest donor must overlap its footprint")
            for j, overlap in zip(ids, weights, strict=True):
                covered[j] += overlap
                if j == picked:
                    nearest_covered[j] += overlap
            supports.append(ids)
            areas.append(weights)
    if any(total != receiver_k for total in covered) or any(total > receiver_k for total in nearest_covered):
        raise ValueError("The positive receiver weights must cover every donor footprint exactly once in area")

    sizes = Counter(map(len, supports))
    equal_weights = sum(min(row) == max(row) for row in areas)
    support_digest = sha256(json.dumps([supports, areas, donor_k], separators=(",", ":")).encode()).hexdigest()
    geometry = {
        "donor_grid": list(donor_grid), "receiver_grid": list(receiver_grid),
        "donor_k": donor_k, "receiver_k": receiver_k,
        "nearest_unique_donors": len(set(nearest)), "weighted_unique_donors": sum(total > 0 for total in covered),
        "positive_support_min": min(sizes), "positive_support_max": max(sizes),
        "positive_support_histogram": {str(k): v for k, v in sorted(sizes.items())},
        "overlap_sum_exact": True, "p_u_identical_positive_support": True, "weighted_source_coverage_complete": True,
        "p_u_equal_weight_rows": equal_weights, "p_u_equal_weights_all_rows": equal_weights == receiver_k,
        "nearest_full_coverage_donors": sum(n == receiver_k for n in nearest_covered),
        "nearest_partial_coverage_donors": sum(0 < n < receiver_k for n in nearest_covered),
        "nearest_zero_coverage_donors": sum(n == 0 for n in nearest_covered),
        "nearest_selected_area_fraction_of_full_image": sum(nearest_covered) / (donor_k * receiver_k),
        "roll_shift_rc": [receiver_h // 2, receiver_w // 2], "support_sha256": support_digest,
    }
    return Plan(nearest, tuple(supports), tuple(areas), donor_k, (receiver_h, receiver_w), geometry)


def weighted_features(features, plan, uniform):
    max_support = plan.geometry["positive_support_max"]
    ids, weights = [], []
    for support, areas in zip(plan.support_indices, plan.area_units, strict=True):
        padding = max_support - len(support)
        ids.append(support + (support[0],) * padding)
        positive = ([1 / len(support)] * len(support) if uniform else
                    [area / plan.receiver_footprint_area_units for area in areas])
        weights.append(positive + [0.0] * padding)
    index = torch.tensor(ids, dtype=torch.long, device=features.device)
    weight = torch.tensor(weights, dtype=torch.float32, device=features.device)
    applied = {
        "applied_weights_sha256": sha256(weight.detach().cpu().numpy().tobytes()).hexdigest(),
        "applied_indices_sha256": sha256(index.detach().cpu().numpy().tobytes()).hexdigest(),
        "applied_weight_shape": list(weight.shape),
    }
    return (features[index].float() * weight.unsqueeze(-1)).sum(dim=1), applied


def rms(values, dim=None):
    return values.square().mean(dim=dim).sqrt()


def relative_row_error(actual, reference):
    present = reference > 0
    error = torch.where(present, (actual - reference).abs() / torch.where(present, reference, 1), 0)
    return float(error.max().item())


def apply(features, plan, arm):
    """Return receiver features and exact geometry plus achieved perturbation receipts."""
    geometry = plan.geometry
    if (arm not in ARMS or features.ndim != 2 or features.shape[0] != geometry["donor_k"]
            or features.shape[1] <= 0 or not features.is_floating_point()):
        raise ValueError("Expected a valid arm and floating [donor_k, feature_dim] tensor")
    diagnostics = {"arm": arm, "geometry": geometry, "feature_dim": features.shape[1],
                   "dtype": str(features.dtype).removeprefix("torch."),
                   "fp32_delta_rms": 0.0, "actual_delta_rms": 0.0,
                   "actual_nonzero_rows": 0, "actual_nonzero_values": 0,
                   "p_actual_delta_rms": None, "s_to_p_actual_rms_ratio": None,
                   "s_nominal_max_row_relative_error": None, "s_actual_max_row_relative_error": None,
                   "s_zero_direction_rows": None, "s_fallback_active_rows": None,
                   "s_zero_reference_with_actual_dose_rows": None, "s_actual_global_rms_matched": None,
                   "applied_weights_sha256": None, "applied_indices_sha256": None, "applied_weight_shape": None}
    if geometry["donor_grid"] == geometry["receiver_grid"]:
        if arm in ("P", "S"):
            diagnostics["p_actual_delta_rms"] = 0.0
        if arm == "S":
            diagnostics.update(s_nominal_max_row_relative_error=0.0, s_actual_max_row_relative_error=0.0,
                               s_zero_direction_rows=features.shape[0], s_fallback_active_rows=0,
                               s_zero_reference_with_actual_dose_rows=0, s_actual_global_rms_matched=True)
        return features, diagnostics

    index = torch.tensor(plan.nearest, dtype=torch.long, device=features.device)
    nearest = features.index_select(0, index)
    if arm == "N":
        return nearest, diagnostics

    baseline = nearest.float()
    averaged, applied = weighted_features(features, plan, uniform=arm == "U")
    diagnostics.update(applied)
    delta = averaged - baseline
    nominal_delta = delta
    if arm == "S":
        height, width = plan.receiver_shape
        rolled = torch.roll(delta.reshape(height, width, -1), shifts=tuple(geometry["roll_shift_rc"]), dims=(0, 1))
        rolled = rolled.reshape_as(delta)
        row_reference = rms(delta, dim=1)
        row_direction = rms(rolled, dim=1)
        zero_direction = row_direction == 0
        denominator = torch.where(zero_direction, 1, row_direction).unsqueeze(-1)
        unit = torch.where(zero_direction.unsqueeze(-1), 1, rolled / denominator)
        nominal_delta = unit * row_reference.unsqueeze(-1)
        result = (baseline + nominal_delta).to(features.dtype)
        p_actual = averaged.to(features.dtype).float() - baseline
        p_rms = float(rms(p_actual).item())
        diagnostics.update(p_actual_delta_rms=p_rms,
                           s_nominal_max_row_relative_error=relative_row_error(rms(nominal_delta, dim=1), row_reference),
                           s_zero_direction_rows=int(zero_direction.sum().item()),
                           s_fallback_active_rows=int((zero_direction & (row_reference > 0)).sum().item()))
    else:
        result = averaged.to(features.dtype)

    actual_delta = result.float() - baseline
    actual_rms = float(rms(actual_delta).item())
    diagnostics.update(fp32_delta_rms=float(rms(nominal_delta).item()), actual_delta_rms=actual_rms,
                       actual_nonzero_rows=int((actual_delta != 0).any(dim=1).sum().item()),
                       actual_nonzero_values=int(actual_delta.count_nonzero().item()))
    if arm == "P":
        diagnostics["p_actual_delta_rms"] = actual_rms
    if arm == "S":
        p_rows, s_rows = rms(p_actual, dim=1), rms(actual_delta, dim=1)
        ratio = actual_rms / p_rms if p_rms else None
        diagnostics.update(s_to_p_actual_rms_ratio=ratio,
                           s_actual_max_row_relative_error=relative_row_error(s_rows, p_rows),
                           s_zero_reference_with_actual_dose_rows=int(((p_rows == 0) & (s_rows > 0)).sum().item()),
                           s_actual_global_rms_matched=(actual_rms == 0 if ratio is None else
                                                        abs(ratio - 1) <= S_DOSE_TOLERANCE))
    return result, diagnostics
