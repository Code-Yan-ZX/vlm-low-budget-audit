"""Allocate a fixed visual canvas by resampling a separable source grid."""

import math
from numbers import Integral

from PIL import Image


OUTSIDE_FLOOR = 0.55
_PIXEL_EPSILON = 1e-9


def _axis(lo, hi, size, gain):
    source = (0.0, lo, hi, 1.0)
    left, inner, right = (b - a for a, b in zip(source, source[1:]))
    outside = left + right
    if gain == 1.0 or outside == 0.0:
        # No integer breakpoints are necessary for an undistorted axis.
        continuous = [p * size for p in source]
        return {
            "source_edges": list(source), "destination_edges": continuous,
            "continuous_destination_edges": continuous, "box_pixels": inner * size,
            "inner_gain": 1.0, "outside_gains": [1.0 if width else None for width in (left, right)],
            "axis_identity": True,
        }

    continuous_inner = min(gain * inner * size, size * (1.0 - OUTSIDE_FLOOR * outside))
    continuous_left = (size - continuous_inner) * (left / outside)
    continuous = [0.0, continuous_left, continuous_left + continuous_inner, float(size)]

    def minimum(band):
        if band == 0.0:
            return 0
        return max(1, math.ceil(OUTSIDE_FLOOR * band * size - _PIXEL_EPSILON))

    min_left, min_right = minimum(left), minimum(right)
    if min_left + min_right >= size:
        raise ValueError("Canvas is too small for a nonempty band and the outside scale floor")
    # Rounding both outer bands independently can require one extra pixel.
    # Reserve it based on total outer width so equal spans have equal inner
    # allocations even when their locations and edge-touch patterns differ.
    outer_reserve = min(size - 1, math.ceil(OUTSIDE_FLOOR * outside * size - _PIXEL_EPSILON) + 1)
    inner_pixels = min(size - max(outer_reserve, min_left + min_right),
                       max(1, math.floor(continuous_inner + _PIXEL_EPSILON)))
    outer_pixels = size - inner_pixels
    if left == 0:
        left_pixels = 0
    elif right == 0:
        left_pixels = outer_pixels
    else:
        preferred_left = math.floor(outer_pixels * (left / outside) + 0.5)
        left_pixels = min(max(preferred_left, min_left), outer_pixels - min_right)
    right_pixels = outer_pixels - left_pixels

    return {
        "source_edges": list(source),
        "destination_edges": [0, left_pixels, left_pixels + inner_pixels, size],
        "continuous_destination_edges": continuous,
        "box_pixels": inner_pixels,
        "inner_gain": inner_pixels / (inner * size),
        "outside_gains": [pixels / (length * size) if length else None
                          for pixels, length in ((left_pixels, left), (right_pixels, right))],
        "axis_identity": False,
    }


def plan(box, target_wh, gain=1.6):
    """Plan a warp for a normalized (left, top, right, bottom) source box.

    Preserve all source bands. Compress the rest of an axis in proportion to
    their source spans, reserving at least 55% of their ordinary scale. The
    inner band's allocation is rounded down except where a subpixel interval
    needs one pixel to remain represented.
    """
    x0, y0, x1, y1 = (float(v) for v in box)
    width, height = target_wh
    gain = float(gain)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError("The normalized source box must have positive area inside the image")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v <= 0 for v in (width, height)):
        raise ValueError("The canvas must have positive integer dimensions")
    if not math.isfinite(gain) or gain < 1.0:
        raise ValueError("Requested magnification must be finite and at least 1")
    width, height = int(width), int(height)
    axes = {"x": _axis(x0, x1, width, gain), "y": _axis(y0, y1, height, gain)}
    return {
        "source_box": [x0, y0, x1, y1], "target_wh": [width, height], "requested_gain": gain,
        "outside_scale_floor": OUTSIDE_FLOOR,
        "identity": all(axis["axis_identity"] for axis in axes.values()),
        "axes": axes,
    }


def _bands(axis, source_size, output_size):
    if axis["axis_identity"]:
        return [(0.0, float(source_size), 0, output_size)]
    source = [p * source_size for p in axis["source_edges"]]
    destination = axis["destination_edges"]
    return [(s0, s1, d0, d1) for s0, s1, d0, d1 in zip(source, source[1:], destination, destination[1:])
            if d1 > d0]


def render(image, warp):
    """Paste a partition of bicubic-resampled tiles into one native canvas."""
    if image.mode == "RGBA":
        rgb = Image.new("RGB", image.size, (255, 255, 255))
        rgb.paste(image, mask=image.getchannel("A"))
    else:
        rgb = image if image.mode == "RGB" else image.convert("RGB")
    width, height = warp["target_wh"]
    if warp["identity"]:
        return rgb.resize((width, height), resample=Image.Resampling.BICUBIC)

    x_bands = _bands(warp["axes"]["x"], rgb.width, width)
    y_bands = _bands(warp["axes"]["y"], rgb.height, height)
    canvas = Image.new("RGB", (width, height))
    for x0, x1, left, right in x_bands:
        for y0, y1, top, bottom in y_bands:
            tile = rgb.resize((right - left, bottom - top), resample=Image.Resampling.BICUBIC,
                              box=(x0, y0, x1, y1))
            canvas.paste(tile, (left, top))
    return canvas
