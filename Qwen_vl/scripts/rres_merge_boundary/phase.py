"""Patch permutation and label-free phase selection at the native RGB size."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np


PHASES = ('native', 'left', 'up', 'left_up')
OFFSETS = {'native': (0, 0), 'left': (0, -1), 'up': (-1, 0), 'left_up': (-1, -1)}
ARMS = PHASES + ('within_group',)
PATCH = 14


@dataclass(frozen=True)
class Layout:
    height: int
    width: int
    window: tuple[int, ...]

    def __post_init__(self):
        if min(self.height, self.width) < 4 or self.height % 2 or self.width % 2:
            raise ValueError('Expected an even, nondegenerate single-image patch grid')
        if sorted(self.window) != list(range(self.tokens)):
            raise ValueError('Native window order must be a permutation of merged cells')

    @property
    def tokens(self):
        return self.height * self.width // 4

    def patch_order(self, arm):
        # Visual blocks leave groups in window order, then the visual tower
        # reverses that order after merger. Reindex only the input to merger.
        inverse = np.argsort(self.window)
        stock = np.arange(self.tokens * 4).reshape(self.tokens, 4)[inverse]
        stock = stock.reshape(self.height // 2, self.width // 2, 2, 2)
        if arm == 'within_group':
            return stock[:, :, ::-1, ::-1].reshape(self.tokens, 4)[list(self.window)].reshape(-1)
        dy, dx = OFFSETS[arm]
        raster = stock.transpose(0, 2, 1, 3).reshape(self.height, self.width)
        raster = np.roll(raster, shift=(-dy, -dx), axis=(0, 1))
        by_group = raster.reshape(self.height // 2, 2, self.width // 2, 2)
        return by_group.transpose(0, 2, 1, 3).reshape(self.tokens, 4)[list(self.window)].reshape(-1)

    def crossing(self, rectangle, arm):
        x0, y0, x1, y1 = rectangle
        dy, dx = OFFSETS[arm]
        px0, px1 = int(x0) // PATCH, int(np.ceil(x1) - 1) // PATCH
        py0, py1 = int(y0) // PATCH, int(np.ceil(y1) - 1) // PATCH
        return (px0 - dx) // 2 != (px1 - dx) // 2, (py0 - dy) // 2 != (py1 - dy) // 2


def blind_phase(parent):
    digest = hashlib.sha256(('merge-random-v1:' + parent).encode()).digest()
    return PHASES[1 + int.from_bytes(digest[:8], 'big') % 3]


def choose_phase(image):
    """Avoid cutting high-contrast strips on interior seams using low-res pixels."""
    gray = np.asarray(image.convert('L'), dtype=np.int16)
    if gray.ndim != 2 or any(size % 28 for size in gray.shape):
        raise ValueError('Phase selector needs the actual low-resolution 28-pixel grid')

    def axis_cost(pixels):
        gradient = np.abs(np.diff(pixels, axis=1))
        width = pixels.shape[1]
        costs = []
        for parity in range(2):
            starts = range(28 + (14 if parity else 0), width - 27, 28)
            cost = [gradient[:, position - 3:position + 2].mean() for position in starts]
            costs.append(float(np.mean(cost)) if cost else 0.)
        return costs

    x = axis_cost(gray)
    y = axis_cost(gray.T)
    shift_x = x[1] < x[0]
    shift_y = y[1] < y[0]
    return PHASES[int(shift_x) + 2 * int(shift_y)], {'x': x, 'y': y}
