"""Source-supported narrow-stroke contrast redistribution at native R-res size."""

from __future__ import annotations

import numpy as np
from PIL import Image


_SOURCE_MIN_CONTRAST = 18
_MAX_STOCK_CONTRAST = 26
_MAX_CHROMA = 42
_MAX_PIXEL_STEP = 12

# Each cell accepts at most one pair, so adjustments have disjoint support.
_PAIRS = (
    ((0, 0), (0, 1), 0),
    ((1, 0), (1, 1), 0),
    ((0, 0), (1, 0), 1),
    ((0, 1), (1, 1), 1),
)


def _narrow_responses(gray):
    """Return signed local ridge and gap strength along the horizontal normal."""
    middle = gray[:, 2:-2]
    left = middle - gray[:, :-4]
    right = middle - gray[:, 4:]
    positive = np.minimum(left, right)
    negative = -np.maximum(left, right)
    ridge = np.zeros_like(gray)
    gap = np.zeros_like(gray)

    # Both opposite flanks must agree and a second sample along the tangent
    # must support the same extremum. Isolated pixels and step edges do not vote.
    for strength, result in ((positive, ridge), (negative, gap)):
        continued = np.minimum(strength[1:-1], np.maximum(strength[:-2], strength[2:]))
        result[1:-1, 2:-2] = np.maximum(continued, 0)
    return ridge, gap


def _max_pool_two(array):
    even = np.maximum(array[::2, ::2], array[::2, 1::2])
    odd = np.maximum(array[1::2, ::2], array[1::2, 1::2])
    return np.maximum(even, odd)


def _stock_grid_signal(ridge, gap):
    # Mixed signs within the same pixel cancel for ambiguous contours.
    return _max_pool_two(ridge) - _max_pool_two(gap)


def _cell_view(array, pixel, height, width):
    row, column = pixel
    return array[row:height:2, column:width:2]


def _select_pairs(rgb, gray, signals):
    height, width = (size - size % 2 for size in gray.shape)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    color_min = np.minimum(np.minimum(red, green), blue)
    color_max = np.maximum(np.maximum(red, green), blue)
    chroma = color_max - color_min
    # Keep both possible polarities in gamut for exactly matched control energy.
    headroom = np.minimum(color_min, 255 - color_max)
    cell_shape = (height // 2, width // 2)
    selected = np.full(cell_shape, -1, dtype=np.int8)
    best = np.zeros(cell_shape, dtype=np.int16)
    magnitude = np.zeros(cell_shape, dtype=np.int8)
    source_sign = np.zeros(cell_shape, dtype=np.int8)
    control_sign = np.zeros(cell_shape, dtype=np.int8)

    for index, (a, b, axis) in enumerate(_PAIRS):
        def cell(value, pixel):
            return _cell_view(value, pixel, height, width)

        first, second = cell(signals[axis], a), cell(signals[axis], b)
        source = first - second
        contrast = cell(gray, a) - cell(gray, b)
        preference = np.sign(source)
        contrast_deficit = np.abs(source) - np.maximum(preference * contrast, 0)
        source_strength = np.maximum(np.abs(first), np.abs(second))
        separated = ((first >= 0) & (second <= 0)) | ((first <= 0) & (second >= 0))
        eligible = (
            (source_strength >= _SOURCE_MIN_CONTRAST)
            & (contrast_deficit >= _SOURCE_MIN_CONTRAST)
            & separated
            & (contrast != 0)
            & (np.abs(contrast) <= _MAX_STOCK_CONTRAST)
            & (cell(chroma, a) <= _MAX_CHROMA)
            & (cell(chroma, b) <= _MAX_CHROMA)
        )
        step = np.minimum(contrast_deficit // 3, _MAX_PIXEL_STEP)
        step = np.minimum(step, np.minimum(cell(headroom, a), cell(headroom, b)))
        take = eligible & (step > 0) & (contrast_deficit > best)
        selected[take] = index
        best[take] = contrast_deficit[take]
        magnitude[take] = step[take]
        source_sign[take] = preference[take]
        control_sign[take] = np.sign(contrast[take])
    return selected, magnitude, source_sign, control_sign


def render(source_rgb: Image.Image, low_rgb: Image.Image, variant: str) -> tuple[Image.Image, dict]:
    """Render a conservative source-aware or amplitude-matched sharpened image.

    The stock image sets the output grid and all color channels. Adjustments
    exchange equal gray levels within a cell, keeping its RGB sums, per-pixel
    channel differences, and the RGB values of protected pixels exact.
    """
    if variant not in ('strokes', 'stroke_control'):
        raise ValueError(f'Unexpected stroke-rendering variant {variant!r}')
    if source_rgb.mode != 'RGB' or low_rgb.mode != 'RGB':
        raise ValueError('Stroke rendering requires RGB inputs')
    width, height = low_rgb.size
    facts = {
        'variant': variant,
        'source_size': list(source_rgb.size),
        'low_size': [width, height],
        'max_chroma': _MAX_CHROMA,
        'source_min_contrast': _SOURCE_MIN_CONTRAST,
        'max_stock_contrast': _MAX_STOCK_CONTRAST,
        'max_pixel_step': _MAX_PIXEL_STEP,
        'changed_pixels': 0,
        'changed_fraction': 0.0,
        'applied_pairs': 0,
        'source_control_different_pairs': 0,
        'source_control_different_fraction': 0.0,
        'rgb_l1_delta': 0,
        'rgb_squared_delta': 0,
        'chroma_preserved_exact': True,
        'cell_rgb_mean_preserved_exact': True,
    }
    if min(width, height) < 4:
        return low_rgb, facts | {'status': 'size_below_minimum'}
    if source_rgb.width <= width or source_rgb.height <= height:
        return low_rgb, facts | {'status': 'source_not_larger_on_both_axes'}

    # BOX reads the source-area average on a fixed 2× helper grid and has no
    # ringing overshoot. No second vision-encoder pass is used.
    helper = source_rgb.convert('L').resize((2 * width, 2 * height), Image.Resampling.BOX)
    source_gray = np.asarray(helper, dtype=np.int16)
    ridge_x, gap_x = _narrow_responses(source_gray)
    ridge_y, gap_y = _narrow_responses(source_gray.T)
    signals = (
        _stock_grid_signal(ridge_x, gap_x),
        _stock_grid_signal(ridge_y.T, gap_y.T),
    )
    rgb = np.asarray(low_rgb)
    gray = np.asarray(low_rgb.convert('L'), dtype=np.int16)
    pairs, magnitude, source_sign, control_sign = _select_pairs(rgb, gray, signals)
    count = int(np.count_nonzero(magnitude))
    if not count:
        return low_rgb, facts | {'status': 'no_supported_pairs'}

    step = magnitude * (source_sign if variant == 'strokes' else control_sign)
    delta = np.zeros((height, width), dtype=np.int8)
    even_height = height - height % 2
    even_width = width - width % 2
    for index, (a, b, _) in enumerate(_PAIRS):
        selected = pairs == index
        _cell_view(delta, a, even_height, even_width)[selected] = step[selected]
        _cell_view(delta, b, even_height, even_width)[selected] = -step[selected]
    output = (rgb.astype(np.int16) + delta[..., None]).astype(np.uint8)
    different = int(np.count_nonzero(source_sign != control_sign))
    squared = np.square(magnitude, dtype=np.int16).sum(dtype=np.int64)
    return Image.fromarray(output), facts | {
        'status': 'applied',
        'changed_pixels': 2 * count,
        'changed_fraction': 2 * count / (height * width),
        'applied_pairs': count,
        'source_control_different_pairs': different,
        'source_control_different_fraction': different / count,
        'rgb_l1_delta': 6 * int(magnitude.sum(dtype=np.int64)),
        'rgb_squared_delta': 6 * int(squared),
    }
