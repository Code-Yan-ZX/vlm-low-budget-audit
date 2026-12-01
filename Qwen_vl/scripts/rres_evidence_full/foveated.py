"""Question-independent fixed-budget cell actions on the R-res raster.

These nine controls transfer the paper's action space to the project's
single-canvas sampler. The published learned merger works on a full ViT
sequence and is run separately by foveated_official.py.
"""

import re

from PIL import Image

from scripts.rres_foveated_canvas import warp


CELL_MODES = tuple(f"foveated_canvas_cell{i}" for i in range(9))


def cell_box(cell):
    """Return the normalized row-major 3 x 3 source region."""
    if type(cell) is not int or not 0 <= cell < 9:
        raise ValueError(f"Invalid nine-cell index {cell!r}")
    row, column = divmod(cell, 3)
    return [column / 3, row / 3, (column + 1) / 3, (row + 1) / 3]


def build(engine, assets, mode):
    match = re.fullmatch(r"foveated_canvas_cell([0-8])", mode)
    if match is None:
        raise ValueError(f"Unknown canvas condition {mode!r}")
    cell = int(match.group(1))
    box = cell_box(cell)

    def run(source_rgb: Image.Image, question: str, native_rgb: Image.Image):
        plan = warp.plan(box, native_rgb.size, gain=1.6)
        result = warp.render(source_rgb, plan)
        return result, {
            "method": "rres_pixel_canvas",
            "cell": cell,
            "box": box,
            "plan": plan,
            "used_question": False,
        }

    return run
