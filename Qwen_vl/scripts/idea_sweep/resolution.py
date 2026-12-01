"""Input-resolution experiments and differentiable training components.

Images returned here have explicit native Qwen3 merged-token grids (32 pixels
per token). The caller must disable processor resizing and check its actual
``image_grid_thw``; this module never substitutes nominal sizes for that check.
No detail/edge statistic is treated as evidence that an answer is readable.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

TOKEN_PIXELS = 32


def choose_grid(width: int, height: int, budget: int = 256, *, exact: bool = True,
                square: bool = False) -> tuple[int, int]:
    """Return (token rows, token columns), never exceeding ``budget``.

    Exact rectangles are genuine integer factorisations; for example 12x21
    is 252 tokens and is never reported as 256. With ``exact=False`` a fixed
    aspect-error/underfill objective trades padding against unused budget.
    """
    if min(width, height, budget) <= 0 or not all(
            isinstance(v, int) and not isinstance(v, bool) for v in (width, height, budget)):
        raise ValueError("Positive integer dimensions and token budget required")
    if square:
        side = math.isqrt(budget)
        if exact and side * side != budget:
            raise ValueError("Exact square budget must be a perfect square")
        return side, side
    aspect = width / height
    choices = []
    for rows in range(1, budget + 1):
        cols_range = [budget // rows] if exact else range(1, budget // rows + 1)
        for cols in cols_range:
            count = rows * cols
            if exact and count != budget:
                continue
            objective = abs(math.log((cols / rows) / aspect)) + 2 * math.log(budget / count)
            choices.append((objective, -count, rows, cols))
    _, _, rows, cols = min(choices)
    return rows, cols


def _validate_grid(grid: tuple[int, int], budget: int, exact: bool) -> tuple[int, int]:
    if len(grid) != 2 or any(type(v) is not int or v <= 0 for v in grid):
        raise ValueError("Grid must contain two positive integers (rows, columns)")
    if grid[0] * grid[1] > budget or (exact and grid[0] * grid[1] != budget):
        raise ValueError("Grid does not meet the declared budget")
    return grid


def _fit_once(image: Image.Image, output_size: tuple[int, int], background: tuple[int, int, int],
              shift: tuple[int, int] = (0, 0), interpolation: str = "bicubic") -> tuple[Image.Image, dict[str, Any]]:
    """One original-to-content resize, followed only by integer placement."""
    width, height = image.size
    out_w, out_h = output_size
    scale = min(out_w / width, out_h / height)
    content_w = min(out_w, max(1, round(width * scale)))
    content_h = min(out_h, max(1, round(height * scale)))
    left = (out_w - content_w) // 2 + int(shift[0])
    top = (out_h - content_h) // 2 + int(shift[1])
    out = Image.new("RGB", output_size, background)
    kernels = {"bicubic": Image.Resampling.BICUBIC, "lanczos": Image.Resampling.LANCZOS,
               "bilinear": Image.Resampling.BILINEAR, "nearest": Image.Resampling.NEAREST}
    if interpolation not in kernels:
        raise ValueError(f"Unsupported interpolation kernel: {interpolation}")
    content = image.resize((content_w, content_h), kernels[interpolation])
    out.paste(content, (left, top))
    visible_w = max(0, min(out_w, left + content_w) - max(0, left))
    visible_h = max(0, min(out_h, top + content_h) - max(0, top))
    return out, {
        "source_to_output": [[content_w / width, 0, left], [0, content_h / height, top], [0, 0, 1]],
        "content_bbox": [left, top, left + content_w, top + content_h],
        "padding_fraction": 1 - visible_w * visible_h / (out_w * out_h),
        "source_clipped": visible_w * visible_h != content_w * content_h,
        "resampling_count": 1, "interpolation": f"PIL_{interpolation.upper()}", "shift_xy": list(shift),
    }


def monotone_coordinates(density: np.ndarray, output_length: int, *, strength: float = 1.0,
                         max_density_ratio: float = 3.0) -> np.ndarray:
    """Inverse-CDF samples in [0, 1]; uniform density gives regular pixel centres.

    A uniform floor bounds compression. Coordinates are strictly increasing,
    preserving order, although local geometry can change and requires QA checks.
    """
    density = np.asarray(density, dtype=np.float64)
    if density.ndim != 1 or not density.size or not np.isfinite(density).all():
        raise ValueError("Density must be a finite nonempty vector")
    if output_length < 1 or strength < 0 or max_density_ratio < 1 or (density < 0).any():
        raise ValueError("Invalid sampling constraint")
    maximum = float(density.max())
    normalized = density / maximum if maximum else np.zeros_like(density)
    # strength is bounded independently of the input's arbitrary numeric scale.
    mass = 1 + min(strength, max_density_ratio - 1) * normalized
    cdf = np.r_[0., np.cumsum(mass)]
    cdf /= cdf[-1]
    quantiles = (np.arange(output_length, dtype=np.float64) + .5) / output_length
    return np.interp(quantiles, cdf, np.linspace(0, 1, density.size + 1))


def image_density(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Cheap image-only gradients; returns row and column density proxies."""
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255
    dx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    dy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    detail = dx + dy
    return detail.mean(axis=1), detail.mean(axis=0)


def _sample_separable(image: Image.Image, x: np.ndarray, y: np.ndarray) -> Image.Image:
    """Sample original pixels exactly once, with bilinear interpolation."""
    arr = np.asarray(image, dtype=np.float32)
    px = np.clip(x * image.width - .5, 0, image.width - 1)
    py = np.clip(y * image.height - .5, 0, image.height - 1)
    x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
    x1, y1 = np.minimum(x0 + 1, image.width - 1), np.minimum(y0 + 1, image.height - 1)
    wx, wy = (px - x0)[None, :, None], (py - y0)[:, None, None]
    top = arr[y0[:, None], x0] * (1 - wx) + arr[y0[:, None], x1] * wx
    bottom = arr[y1[:, None], x0] * (1 - wx) + arr[y1[:, None], x1] * wx
    return Image.fromarray(np.rint(top * (1 - wy) + bottom * wy).clip(0, 255).astype(np.uint8))


def transform_image(image: Image.Image, variant: str, *, budget: int = 256,
                    exact_budget: bool = True, grid: tuple[int, int] | None = None,
                    background: tuple[int, int, int] = (255, 255, 255),
                    shift: tuple[int, int] = (8, 8), density: tuple[np.ndarray, np.ndarray] | None = None,
                    strength: float = 1.0, max_density_ratio: float = 3.0,
                    resizer: nn.Module | None = None, interpolation: str = "bicubic") -> tuple[Image.Image, dict[str, Any]]:
    """Implement ideas 1/2/3/4/6/8 as original-image transforms.

    Variants: ``once`` / ``once_bicubic`` (single resize into square), ``rectangular`` (factor-grid
    fit), ``monotone`` (bounded order-preserving whole-image sampling), ``shift``
    (single-resize square plus translation), ``intermediate`` (square budget
    e.g. 576 or 784), and ``learned`` (explicit trained module required).
    Intermediate encoding is only the input half of idea 8: the caller must run
    the actual student and retain its declared final K256 set.
    """
    if variant in {"once_bicubic", "once_lanczos"}:
        interpolation = variant.removeprefix("once_")
        variant = "once"
    aliases = {"direct": "once", "rect": "rectangular", "density": "monotone", "translate": "shift"}
    variant = aliases.get(variant, variant)
    if variant not in {"once", "rectangular", "monotone", "shift", "intermediate", "learned"}:
        raise ValueError(f"Unknown image variant: {variant}")
    image = image.convert("RGB")
    rows, cols = (_validate_grid(tuple(grid), budget, exact_budget) if grid is not None else
                  choose_grid(image.width, image.height, budget, exact=exact_budget,
                              square=variant in {"once", "shift", "intermediate", "learned"}))
    out_size = (cols * TOKEN_PIXELS, rows * TOKEN_PIXELS)
    meta: dict[str, Any] = {"variant": variant, "source_size": list(image.size),
                            "output_size": list(out_size), "merged_grid_hw": [rows, cols],
                            "requested_budget": budget, "actual_input_tokens": rows * cols,
                            "exact_budget": exact_budget, "answer_dependent": False}
    if variant in {"once", "rectangular", "shift", "intermediate"}:
        out, fit = _fit_once(image, out_size, background, shift if variant == "shift" else (0, 0), interpolation)
        meta.update(fit)
    elif variant == "monotone":
        row_density, col_density = image_density(image) if density is None else density
        if len(row_density) != image.height or len(col_density) != image.width:
            raise ValueError("Density vectors must match original height and width")
        xs = monotone_coordinates(col_density, out_size[0], strength=strength, max_density_ratio=max_density_ratio)
        ys = monotone_coordinates(row_density, out_size[1], strength=strength, max_density_ratio=max_density_ratio)
        out = _sample_separable(image, xs, ys)
        meta.update(sampling_x=xs.tolist(), sampling_y=ys.tolist(), resampling_count=1,
                    interpolation="bilinear_original_pixels", padding_fraction=0.,
                    density_source="image_gradients" if density is None else "caller_supplied",
                    max_density_ratio=max_density_ratio, strength=strength,
                    geometry_warning="monotone sampling preserves order; local metric geometry changes")
    else:
        if resizer is None:
            raise ValueError("learned requires an explicit resizer; no untrained fallback")
        try:
            parameter = next(resizer.parameters())
            device, dtype = parameter.device, parameter.dtype
        except StopIteration:
            device, dtype = torch.device("cpu"), torch.float32
        tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype) / 255
        with torch.no_grad():
            output = resizer(tensor, (out_size[1], out_size[0]))
        if tuple(output.shape) != (1, 3, out_size[1], out_size[0]) or not torch.isfinite(output).all():
            raise ValueError("Resizer returned an invalid image")
        out = Image.fromarray(output[0].detach().float().cpu().permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().numpy())
        meta.update(interpolation="torch_bilinear_antialias_plus_learned_residual", trained_weights_required=True,
                    padding_fraction=0., source_to_output=[[out_size[0] / image.width, 0, 0],
                                                          [0, out_size[1] / image.height, 0], [0, 0, 1]])
    return out, meta


def transform_points(points: np.ndarray, source_to_output: list[list[float]] | np.ndarray) -> np.ndarray:
    """Map source edge coordinates to output edge coordinates."""
    points = np.asarray(points, dtype=float)
    matrix = np.asarray(source_to_output, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or matrix.shape != (3, 3):
        raise ValueError("Expected Nx2 points and a 3x3 matrix")
    mapped = np.c_[points, np.ones(len(points))] @ matrix.T
    if not np.isfinite(mapped).all() or np.any(mapped[:, 2] == 0):
        raise ValueError("Invalid coordinate transform")
    return mapped[:, :2] / mapped[:, 2:]


def coordinate_consistency_loss(reference: torch.Tensor, transformed: torch.Tensor,
                                reference_to_transformed: torch.Tensor,
                                image_size: tuple[int, int], *, evidence_mask: torch.Tensor | None = None
                                ) -> dict[str, torch.Tensor]:
    """Align transformed utility to reference locations, excluding out-of-frame points.

    The matrix maps *reference output-image* edge coordinates into transformed
    output-image coordinates. Evidence eligibility must come from independent
    QA/readability checks; passing no mask is a geometric diagnostic only.
    """
    if reference.ndim != 3 or transformed.shape != reference.shape:
        raise ValueError("Both utility maps must have shape B,H,W")
    batch, rows, cols = reference.shape
    width, height = image_size
    if min(width, height) <= 0:
        raise ValueError("Positive image dimensions required")
    matrix = torch.as_tensor(reference_to_transformed, device=reference.device, dtype=reference.dtype)
    if matrix.shape == (3, 3):
        matrix = matrix.expand(batch, -1, -1)
    if matrix.shape != (batch, 3, 3):
        raise ValueError("Expected one 3x3 transform per batch element")
    yy, xx = torch.meshgrid((torch.arange(rows, device=reference.device, dtype=reference.dtype) + .5) * height / rows,
                            (torch.arange(cols, device=reference.device, dtype=reference.dtype) + .5) * width / cols,
                            indexing="ij")
    points = torch.stack([xx, yy, torch.ones_like(xx)], -1).reshape(1, -1, 3).expand(batch, -1, -1)
    mapped = torch.bmm(points, matrix.transpose(1, 2))
    denom = mapped[..., 2:]
    if not torch.isfinite(matrix).all() or (denom.abs() < 1e-8).any():
        raise ValueError("Nonfinite or singular coordinate transform")
    xy = mapped[..., :2] / denom
    normalized = torch.stack([2 * xy[..., 0] / width - 1, 2 * xy[..., 1] / height - 1], -1)
    valid = ((normalized.abs() <= 1).all(-1)).reshape(batch, rows, cols)
    if evidence_mask is not None:
        if evidence_mask.shape != valid.shape or evidence_mask.dtype != torch.bool:
            raise ValueError("Independent evidence_mask must be boolean B,H,W")
        valid = valid & evidence_mask
    aligned = F.grid_sample(transformed.unsqueeze(1), normalized.reshape(batch, rows, cols, 2),
                            mode="bilinear", padding_mode="border", align_corners=False)[:, 0]
    weight = valid.to(reference.dtype)
    loss = ((reference - aligned).square() * weight).sum() / weight.sum().clamp_min(1)
    return {"loss": loss, "aligned": aligned, "valid_mask": valid}


def detail_loss_features(image: Image.Image, low_image: Image.Image | None = None, *, budget: int = 256,
                         cells: tuple[int, int] = (16, 16),
                         evidence_mask: np.ndarray | None = None) -> dict[str, Any]:
    """Image-only loss-of-detail proxies; ``evidence_mask`` is externally supplied.

    low_image must depict the same complete image without padding or warping.
    This avoids comparing different coordinates. The default diagnostic uses
    direct uniform resizing. No result field is a readability label.
    """
    image = image.convert("RGB")
    if low_image is None:
        rows, cols = choose_grid(image.width, image.height, budget, exact=True)
        low_image = image.resize((cols * TOKEN_PIXELS, rows * TOKEN_PIXELS), Image.Resampling.LANCZOS)
    recovered = low_image.convert("RGB").resize(image.size, Image.Resampling.BILINEAR)
    original = np.asarray(image, dtype=np.float32) / 255
    residual = np.abs(original - np.asarray(recovered, dtype=np.float32) / 255).mean(-1)
    rows, cols = cells
    if min(rows, cols) < 1:
        raise ValueError("Positive residual grid dimensions required")
    # Area reduction handles cells smaller or larger than the original.
    pooled = np.asarray(Image.fromarray(residual).resize((cols, rows), Image.Resampling.BOX)).copy()
    rd, cd = image_density(image)
    scalars = {"residual_mean": float(residual.mean()), "residual_p90": float(np.quantile(residual, .9)),
               "residual_max": float(residual.max()), "detail_mean": float((rd.mean() + cd.mean()) / 2),
               "original_aspect_log": float(math.log(image.width / image.height))}
    if evidence_mask is not None:
        evidence_mask = np.asarray(evidence_mask)
        if evidence_mask.shape != residual.shape or evidence_mask.dtype != np.bool_ or not evidence_mask.any():
            raise ValueError("Independent evidence mask must be a nonempty boolean original-size map")
        scalars["evidence_residual_mean"] = float(residual[evidence_mask].mean())
    return {"features": scalars, "residual_grid": pooled, "label_source": "none_proxy_only"}


class TinyEvidenceResizer(nn.Module):
    """Identity-initialised learned prefilter that reads actual original pixels.

    Initial output equals torch antialiased bilinear resizing exactly. Training
    must use real QA supervision or independently verified evidence targets;
    pixel losses alone do not establish improved text readability.
    """
    def __init__(self, hidden: int = 12, correction_scale: float = .1):
        super().__init__()
        if hidden < 1 or correction_scale <= 0:
            raise ValueError("Positive hidden size and correction scale required")
        self.prefilter = nn.Sequential(nn.Conv2d(3, hidden, 3, padding=1), nn.GELU(),
                                       nn.Conv2d(hidden, 3, 3, padding=1))
        nn.init.zeros_(self.prefilter[-1].weight)
        nn.init.zeros_(self.prefilter[-1].bias)
        self.correction_scale = correction_scale

    def forward(self, image: torch.Tensor, output_hw: tuple[int, int]) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 3 or min(output_hw) <= 0:
            raise ValueError("Expected B,3,H,W input and positive output dimensions")
        base = F.interpolate(image, size=output_hw, mode="bilinear", align_corners=False, antialias=True)
        correction = F.interpolate(self.prefilter(image), size=output_hw, mode="bilinear",
                                    align_corners=False, antialias=True)
        return (base + self.correction_scale * correction.tanh()).clamp(0, 1)


class IdentityAdapter(nn.Module):
    """A zero-output residual feature adapter; initial forward is exactly identity."""
    def __init__(self, dimension: int, bottleneck: int = 32):
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.down = nn.Linear(dimension, bottleneck)
        self.up = nn.Linear(bottleneck, dimension)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.up(F.gelu(self.down(self.norm(features))))


class DetailRiskHead(nn.Module):
    """Question-conditioned image-proxy classifier, trained with independent labels."""
    def __init__(self, feature_dimension: int, question_dimension: int, hidden: int = 32):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(feature_dimension + question_dimension, hidden), nn.GELU(),
                                     nn.Linear(hidden, 1))

    def forward(self, features: torch.Tensor, question_embedding: torch.Tensor) -> torch.Tensor:
        if features.shape[:-1] != question_embedding.shape[:-1]:
            raise ValueError("Image features and question embeddings must share batch dimensions")
        return self.network(torch.cat([features, question_embedding], -1)).squeeze(-1)

    @staticmethod
    def loss(logits: torch.Tensor, independently_verified_failure: torch.Tensor) -> torch.Tensor:
        if independently_verified_failure.dtype != torch.bool or independently_verified_failure.shape != logits.shape:
            raise ValueError("Independent boolean failure labels matching logits are required")
        return F.binary_cross_entropy_with_logits(logits, independently_verified_failure.to(logits.dtype))


def discernibility_gated_kd(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                            independently_verified_discernible: torch.Tensor, *,
                            labels: torch.Tensor | None = None, token_mask: torch.Tensor | None = None,
                            temperature: float = 1., kd_weight: float = 1., ce_weight: float = 1.,
                            ambiguous_targets: torch.Tensor | None = None,
                            ambiguity_weight: float = 1.) -> dict[str, torch.Tensor]:
    """Idea 5: supervise identifiable examples, avoiding contradictory hard targets.

    ``discernible`` MUST be an independent human/controlled-edit/verified label;
    edge energy, teacher correctness and low-resolution confidence are not valid
    automatic substitutes. Non-discernible examples receive no confident
    teacher/hard-label supervision. Optional externally specified ambiguity
    distributions can supervise them without choosing one arbitrary answer.
    Shapes are B,V or B,T,V; all masks broadcast only across the token axis.
    """
    if student_logits.shape != teacher_logits.shape or student_logits.ndim not in (2, 3):
        raise ValueError("Matching B,V or B,T,V logits required")
    if temperature <= 0 or min(kd_weight, ce_weight, ambiguity_weight) < 0:
        raise ValueError("Positive temperature and nonnegative weights required")
    shape = student_logits.shape[:-1]
    gate = independently_verified_discernible
    if gate.dtype != torch.bool:
        raise ValueError("Independent discernibility labels must be boolean")
    if tuple(gate.shape) == (shape[0],) and len(shape) == 2:
        gate = gate[:, None].expand(shape)
    if tuple(gate.shape) != tuple(shape):
        raise ValueError("Discernibility labels must match examples or example/token axes")
    gate = gate.to(student_logits.device)
    valid = torch.ones(shape, dtype=torch.bool, device=student_logits.device)
    if token_mask is not None:
        if token_mask.dtype != torch.bool or token_mask.shape != valid.shape:
            raise ValueError("token_mask must be boolean and match non-vocabulary axes")
        valid = valid & token_mask.to(valid.device)
    if labels is not None:
        if labels.shape != valid.shape or labels.dtype != torch.long:
            raise ValueError("Labels must be int64 and match non-vocabulary axes")
        valid = valid & labels.to(valid.device).ne(-100)
    reliable = (valid & gate).to(student_logits.dtype)
    log_student = F.log_softmax(student_logits / temperature, -1)
    teacher_prob = F.softmax(teacher_logits.detach() / temperature, -1)
    kl = F.kl_div(log_student, teacher_prob, reduction="none").sum(-1) * temperature ** 2
    kd = (kl * reliable).sum() / reliable.sum().clamp_min(1)
    zero = student_logits.sum() * 0
    ce = zero
    if labels is not None:
        per_token = F.cross_entropy(student_logits.reshape(-1, student_logits.shape[-1]),
                                   labels.to(student_logits.device).reshape(-1), ignore_index=-100,
                                   reduction="none").reshape(shape)
        ce = (per_token * reliable).sum() / reliable.sum().clamp_min(1)
    ambiguity = zero
    if ambiguous_targets is not None:
        target = ambiguous_targets.detach().to(student_logits.device)
        if target.shape != student_logits.shape or not torch.isfinite(target).all() or (target < 0).any():
            raise ValueError("Ambiguity targets must be finite distributions matching logits")
        if not torch.allclose(target.sum(-1), torch.ones_like(target.sum(-1)), atol=1e-5):
            raise ValueError("Ambiguity target probabilities must sum to one")
        uncertain = (valid & ~gate).to(student_logits.dtype)
        ambiguous_kl = F.kl_div(F.log_softmax(student_logits, -1), target, reduction="none").sum(-1)
        ambiguity = (ambiguous_kl * uncertain).sum() / uncertain.sum().clamp_min(1)
    return {"loss": kd_weight * kd + ce_weight * ce + ambiguity_weight * ambiguity,
            "kd": kd, "ce": ce, "ambiguity": ambiguity,
            "discernible_tokens": reliable.sum(), "valid_tokens": valid.sum()}


def evidence_pixel_loss(output: torch.Tensor, verified_target: torch.Tensor,
                         independent_evidence_mask: torch.Tensor, *,
                         baseline: torch.Tensor | None = None, distortion_weight: float = .1) -> torch.Tensor:
    """Optional resizer loss with externally verified targets and evidence masks.

    This optimises evidence pixels, not a readability claim. Real QA/KD loss
    can be backpropagated through TinyEvidenceResizer directly in the caller.
    """
    if output.shape != verified_target.shape or output.ndim != 4:
        raise ValueError("Expected matching B,C,H,W output and verified target")
    if independent_evidence_mask.dtype != torch.bool or independent_evidence_mask.shape != (output.shape[0], 1, *output.shape[2:]):
        raise ValueError("Independent evidence mask must be boolean B,1,H,W")
    if not independent_evidence_mask.any() or distortion_weight < 0:
        raise ValueError("Nonempty verified evidence mask and nonnegative distortion weight required")
    weight = independent_evidence_mask.to(output.dtype).expand_as(output)
    loss = ((output - verified_target.detach()).abs() * weight).sum() / weight.sum()
    if baseline is not None:
        if baseline.shape != output.shape:
            raise ValueError("Baseline shape must match output")
        loss = loss + distortion_weight * F.mse_loss(output, baseline.detach())
    return loss
