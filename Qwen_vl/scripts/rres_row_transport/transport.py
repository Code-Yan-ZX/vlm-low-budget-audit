"""Bounded vertical pixel reallocation for all small horizontal text bands."""

import math
import time

import numpy as np
from PIL import Image

from scripts.rres_auto_roi.locator import Locator, _components
from scripts.rres_keep_where.selector import THUMBNAIL_EDGE


BINS = 32
MIN_SLOPE, MAX_SLOPE = .85, 1.25
MIN_HEIGHT, MAX_HEIGHT = 5., 16.
MAX_COVERAGE = .55
MIN_BAND_GAIN = .10
BAND_MIX = .50
ALL_ONES = np.ones(BINS, dtype=np.float64)


def constrained_density(profile):
    """Adjust normalizing scalar so the monotone map has mean slope 1."""
    raw = 1. + BAND_MIX * profile
    a, b = 0.0, 1.0
    for _ in range(48):
        middle = (a + b) * .5
        mean = np.clip(raw * middle, MIN_SLOPE, MAX_SLOPE).mean()
        if mean < 1.0:
            a = middle
        else:
            b = middle
    density = np.clip(raw * ((a + b) * .5), MIN_SLOPE, MAX_SLOPE)
    density /= density.mean()
    if not (np.isfinite(density).all() and np.isclose(density.mean(), 1.)
            and density.min() >= MIN_SLOPE - 1e-12 and density.max() <= MAX_SLOPE + 1e-12):
        raise FloatingPointError("The vertical warp violated its fixed local-slope bounds")
    return density


def choose_density(spans, preview_size, native_height):
    preview_width, preview_height = preview_size
    support = np.zeros(BINS, dtype=np.float64)
    chosen = []
    for span in spans:
        x0, y0, x1, y1 = span["pixel_box"]
        width, height = x1 - x0, y1 - y0
        native_pixels = height * native_height / preview_height
        if width < 2 * height or width > .85 * preview_width or not MIN_HEIGHT <= native_pixels <= MAX_HEIGHT:
            continue
        weight = span["confidence"] * (MAX_HEIGHT + 1.0 - native_pixels) / (MAX_HEIGHT + 1.0 - MIN_HEIGHT)
        lo = max(0, math.floor((y0 - .35 * height) * BINS / preview_height))
        hi = min(BINS, math.ceil((y1 + .35 * height) * BINS / preview_height))
        support[lo:hi] = np.maximum(support[lo:hi], weight)
        chosen.append({"box": span["pixel_box"], "native_height_px": native_pixels,
                       "confidence": span["confidence"], "bins": [lo, hi], "weight": weight})
    covered = support > 0.0
    coverage = float(covered.mean())
    evidence = {"accepted_spans": chosen, "coverage": coverage, "band_weights": support.tolist()}
    if not chosen:
        return None, evidence | {"reason": "no_small_horizontal_text"}
    if coverage > MAX_COVERAGE:
        return None, evidence | {"reason": "insufficient_low_text_rows"}
    smooth = np.convolve(np.pad(support, (1, 1), mode="edge"), [.25, .50, .25], mode="valid")
    density = constrained_density(smooth)
    gain = float(np.average(density[covered] - 1, weights=support[covered]))
    evidence["content_weighted_slope_gain"] = gain
    if gain < MIN_BAND_GAIN:
        return None, evidence | {"reason": "small_predicted_vertical_gain"}
    return density, evidence | {"reason": "eligible_small_horizontal_text"}


def shift_density(density, band_weights):
    """Give the same slope dose to rows with the least predicted text support."""
    weights = np.asarray(band_weights, dtype=np.float64)
    if not np.any(weights > 0) or weights.shape != (BINS,):
        raise ValueError("Shifted control needs accepted text-band weights")
    offset = min(range(1, BINS), key=lambda shift: (float(np.dot(np.roll(density, shift), weights)),
                                                   abs(shift - BINS // 2), shift))
    shifted = np.roll(density, offset)
    support = weights > 0
    return shifted, {"row_shift_bins": offset,
                     "boosted_band_overlap": float(np.mean(shifted[support] > 1.0 + 1e-9)),
                     "shifted_content_weighted_slope_gain": float(np.average(shifted - 1.0, weights=weights))}


def bands(density, target_height):
    """Map output row boundaries through a continuous piecewise-linear inverse CDF."""
    if (len(density) != BINS or not np.isfinite(density).all() or np.min(density) <= 0
            or not np.isclose(np.mean(density), 1.0)):
        raise ValueError("Expected a positive native-height-preserving row density")
    source = np.linspace(0.0, 1.0, BINS + 1)
    continuous = np.r_[0.0, np.cumsum(density, dtype=np.float64)] * target_height / BINS
    continuous[-1] = target_height
    ends = np.rint(continuous).astype(int)
    ends = np.unique(np.r_[0, ends, target_height])
    origins = np.interp(ends, continuous, source)
    return [(int(top), int(bottom), float(lo), float(hi))
            for top, bottom, lo, hi in zip(ends, ends[1:], origins, origins[1:])]


def render(source, size, density):
    """Keep the whole scene horizontally uniform and antialias each vertical band."""
    width, height = size
    if np.array_equal(density, ALL_ONES):
        return source.resize((width, height))
    output = Image.new("RGB", (width, height))
    for top, bottom, lo, hi in bands(density, height):
        piece = source.resize((width, bottom - top), resample=Image.Resampling.BICUBIC,
                              box=(0., lo * source.height, float(source.width), hi * source.height))
        output.paste(piece, (0, top))
    return output


class Transport:
    def __init__(self):
        self.locator = Locator()

    def plan(self, source, target_height):
        before = time.perf_counter()
        fraction = min(1., THUMBNAIL_EDGE / max(source.size))
        size = tuple(max(32, round(side * fraction / 32) * 32) for side in source.size)
        thumb = source.resize(size, Image.Resampling.BOX)
        pixels = np.asarray(thumb, dtype=np.float32) / 255.
        from scripts.rres_auto_roi.locator import _MEAN, _STD

        network_input = np.ascontiguousarray(((pixels[..., ::-1] - _MEAN) / _STD).transpose(2, 0, 1)[None])
        raw, = self.locator.session.run(None, {self.locator.input_name: network_input})
        if raw.shape != (1, 1, size[1], size[0]) or not np.isfinite(raw).all():
            raise RuntimeError(f"Unexpected pinned detector output shape: {raw.shape}")
        spans = _components(raw[0, 0], self.locator.cv2)
        density, evidence = choose_density(spans, size, target_height)
        return density, evidence | {"preview_wh": list(size), "detected_components": len(spans),
                                    "detector_calls": 1, "plan_ms": 1000 * (time.perf_counter() - before)}
