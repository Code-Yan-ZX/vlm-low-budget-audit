"""Render and audit synthetic two-field edits at the native and +18% grids."""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import inspect
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version

from scripts.rres_foveated_canvas.data import geometry_fields
from scripts.rres_repair.common import UPSTREAM, sha


CELL = 28
COUNT = 24
SALT = "rres-merger-readout-synthetic-v1"
GLYPH_HEIGHTS = (6, 10, 16, 24)
HARD_COUNT = 12
HARD_SALT = "rres-merger-readout-synthetic-hard-v1"
HARD_GLYPH_HEIGHTS = (2, 3, 4, 5)
PHASES = (
    (0.00, 0.00), (-0.24, 0.00), (0.24, 0.00),
    (0.00, -0.24), (0.00, 0.24), (0.24, -0.24),
)
FONT_ROOT = Path("/usr/share/fonts/truetype")
LABEL_FONT = FONT_ROOT / "dejavu/DejaVuSans-Bold.ttf"
DIGIT_FONTS = tuple(FONT_ROOT / name for name in (
    "dejavu/DejaVuSans.ttf", "dejavu/DejaVuSerif.ttf",
    "dejavu/DejaVuSansMono-Bold.ttf", "dejavu/DejaVuSansCondensed-Bold.ttf",
    "liberation2/LiberationSerif-Regular.ttf", "liberation2/LiberationMono-Regular.ttf",
))
PALETTES = (
    ((204, 192, 167), (239, 225, 194), (36, 28, 26), (119, 77, 47)),
    ((97, 137, 152), (29, 57, 73), (229, 239, 233), (137, 190, 182)),
    ((128, 141, 114), (227, 239, 206), (35, 55, 38), (77, 112, 66)),
    ((150, 112, 124), (66, 29, 47), (250, 224, 216), (208, 141, 155)),
    ((113, 115, 138), (232, 229, 240), (33, 34, 73), (88, 93, 150)),
    ((167, 138, 99), (67, 49, 34), (247, 229, 174), (203, 170, 95)),
)
STREAMS = ("native", "same_pixels", "source")
VARIANTS = ("00", "10", "01", "11")
EDGES = {
    "left": (("00", "10"), ("01", "11")),
    "right": (("00", "01"), ("10", "11")),
}


def qwen_sizing():
    runtime = UPSTREAM / ".runtime/python"
    if not runtime.is_dir():
        raise FileNotFoundError(f"Historical Qwen runtime used for stock sizing: {runtime}")
    sys.path.insert(0, str(runtime))
    from qwen_vl_utils import smart_resize

    return smart_resize


def grid_views(resize, raw_wh):
    fields = geometry_fields(resize, raw_wh)
    views = {}
    for stream, key in (("native", "A"), ("source", "C")):
        grid = fields[f"{key}_grid"]
        _, patch_rows, patch_cols = grid
        wh = (patch_cols * 14, patch_rows * 14)
        width, height = wh
        actual_area = width * height
        if resize(height, width, factor=CELL, min_pixels=actual_area, max_pixels=actual_area) != (height, width):
            raise ValueError(f"Materialized raster would change size when reloaded: {wh}")
        views[stream] = {
            "grid": grid,
            "wh": wh,
            "requested_pixels": fields[f"{key}_pixels"],
            "actual_pixels": actual_area,
            "tokens": patch_rows * patch_cols // 4,
        }
    views["same_pixels"] = dict(views["source"])
    if sum(views["native"]["wh"]) >= sum(views["source"]["wh"]):
        raise ValueError(f"Stock +18% did not enlarge this synthetic canvas: {raw_wh}")
    return views


def spatial_cells(roi, wh):
    x0, y0, x1, y1 = roi
    cols, rows = (side // CELL for side in wh)
    xs = [x for x in range(cols) if x0 <= (x + 0.5) / cols < x1]
    ys = [y for y in range(rows) if y0 <= (y + 0.5) / rows < y1]
    if not xs or not ys:
        raise ValueError(f"ROI selects no merger cells: {roi}, {wh}")
    return {
        "cell_box_xyxy": [xs[0], ys[0], xs[-1] + 1, ys[-1] + 1],
        "pixel_box_xyxy": [xs[0] * CELL, ys[0] * CELL, (xs[-1] + 1) * CELL, (ys[-1] + 1) * CELL],
        "row_major_indices": [y * cols + x for y in ys for x in xs],
    }


def contains(outer, inner):
    return all((outer[0] <= inner[0], outer[1] <= inner[1], inner[2] <= outer[2], inner[3] <= outer[3]))


def field_geometry(views, rng, phase, glyph_height):
    native_width, native_height = views["native"]["wh"]
    cols, rows = (side // CELL for side in (native_width, native_height))
    x_phase, y_phase = phase
    y_index = round(rng.uniform(0.425, 0.585) * rows - 0.5 - y_phase)
    y = (y_index + 0.5 + y_phase) / rows
    targets = (rng.uniform(0.23, 0.33), rng.uniform(0.67, 0.77))
    anchors = [
        sorted((index for index in range(3, cols - 3) if lo <= (index + 0.5 + x_phase) / cols <= hi),
               key=lambda index: abs((index + 0.5 + x_phase) / cols - preferred))
        for preferred, (lo, hi) in zip(targets, ((0.18, 0.38), (0.62, 0.82)), strict=True)
    ]
    for half_cells, left_idx, right_idx in product((1.12, 1.36, 1.58), *anchors):
        centers = {
            "left": ((left_idx + 0.5 + x_phase) / cols, y),
            "right": ((right_idx + 0.5 + x_phase) / cols, y),
        }
        half_x, half_y = half_cells / cols, half_cells / rows
        rois = {
            side: (x - half_x, y - half_y, x + half_x, y + half_y) for side, (x, y) in centers.items()
        }
        ownership = {
            stream: {side: spatial_cells(roi, view["wh"]) for side, roi in rois.items()}
            for stream, view in views.items()
        }
        legal = True
        for stream, ownership_by_side in ownership.items():
            left = ownership_by_side["left"]["row_major_indices"]
            right = ownership_by_side["right"]["row_major_indices"]
            legal &= len(left) == len(right) and not set(left).intersection(right)
            width, height = views[stream]["wh"]
            for side, (x, y) in centers.items():
                # The measured audit below checks the rasters themselves. This
                # conservative envelope keeps glyph and bicubic halo in bounds.
                radius = glyph_height * 0.6 + 5
                extent_x, extent_y = radius / native_width, radius / native_height
                rect = ((x - extent_x) * width, (y - extent_y) * height,
                        (x + extent_x) * width, (y + extent_y) * height)
                legal &= contains(ownership_by_side[side]["pixel_box_xyxy"], rect)
        if legal:
            return centers, rois, ownership
    raise ValueError(f"No equal-shaped and spatially independent readout regions: {views}")


def digit_mask(font_path, value, height):
    font = ImageFont.truetype(str(font_path), max(64, height * 2))
    x0, y0, x1, y1 = font.getbbox(value)
    canvas = Image.new("L", (x1 - x0, y1 - y0))
    ImageDraw.Draw(canvas).text((-x0, -y0), value, font=font, fill=255)
    canvas = canvas.crop(canvas.getbbox())
    width = max(1, round(height * canvas.width / canvas.height))
    return canvas.resize((width, height), Image.Resampling.LANCZOS)


def support_box(rgb_a, rgb_b):
    changed = np.any(np.asarray(rgb_a) != np.asarray(rgb_b), axis=2)
    ys, xs = np.nonzero(changed)
    if not len(xs):
        raise ValueError("Edit is invisible at this resolution")
    return (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)), len(xs)


def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", compress_level=3)
    return {"sha256": sha(path), "rgb_sha256": sha256(image.tobytes()).hexdigest()}


def draw_background(wh, centers, rois, native_wh, rng, palette, style):
    width, height = wh
    background, panel, ink, accent = palette
    coarse = np.clip(np.asarray(background) + rng.integers(-18, 19, (19, 27, 1)), 0, 255)
    texture = Image.fromarray(coarse.astype(np.uint8)).resize(wh, Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(texture)
    inset = round(0.06 * min(wh))
    for ratio in (0.15, 0.85):
        y = round(height * ratio)
        draw.line((inset, y, width - inset, y), fill=accent, width=max(2, inset // 7))
    if style in (1, 3, 5):
        draw.rounded_rectangle(
            (inset, inset, width - inset, height - inset),
            radius=inset // 2, outline=accent, width=max(2, inset // 8),
        )
    label_size = round(height / native_wh[1] * 24)
    label_font = ImageFont.truetype(str(LABEL_FONT), label_size)
    label_above = style % 3 != 2
    for side, (x, y) in centers.items():
        x0, y0, x1, y1 = rois[side]
        top = y0 - 0.11 if label_above else y0 - 0.025
        bottom = y1 + 0.025 if label_above else y1 + 0.11
        panel_box = (int((x0 - 0.035) * width), int(top * height),
                     int((x1 + 0.035) * width), int(bottom * height))
        if style in (0, 3):
            draw.rectangle(panel_box, fill=panel, outline=accent, width=max(2, inset // 8))
        else:
            draw.rounded_rectangle(panel_box, radius=inset // 2, fill=panel,
                                   outline=accent, width=max(2, inset // 8))
        label_y = y0 - 0.052 if label_above else y1 + 0.052
        draw.text((round(x * width), round(label_y * height)), side.upper(),
                  anchor="mm", font=label_font, fill=ink)
    return texture


def family(directory, ordinal, resize, panel):
    hard = panel == "hard"
    prefix, salt = ("hard", HARD_SALT) if hard else ("synthetic", SALT)
    uid = f"{prefix}_{ordinal:03d}"
    seed = int.from_bytes(sha256(f"{salt}/{uid}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    geometry_index = 2 * ordinal + 1 if hard else ordinal
    width = 950 + 27 * geometry_index + (9 if hard else 0)
    height = 676 + (73 * geometry_index + (11 if hard else 0)) % 414
    raw_wh = (width, height)
    views = grid_views(resize, raw_wh)
    heights = HARD_GLYPH_HEIGHTS if hard else GLYPH_HEIGHTS
    height_idx = ordinal % len(heights)
    glyph_height = heights[height_idx]
    group = ordinal // len(heights)
    phase_idx = ((2 * group + height_idx) if hard else group) % len(PHASES)
    centers, rois, ownership = field_geometry(views, rng, PHASES[phase_idx], glyph_height)
    font_index = ordinal if hard else phase_idx + height_idx
    font_path = DIGIT_FONTS[font_index % len(DIGIT_FONTS)]
    style = int(rng.integers(len(PALETTES)))
    palette = PALETTES[style]
    native_wh = views["native"]["wh"]
    background = draw_background(raw_wh, centers, rois, native_wh, rng, palette, style)
    a, b = map(str, rng.choice(10, size=2, replace=False))
    actual_raw_glyph_height = round(glyph_height * raw_wh[1] / native_wh[1])
    masks = {digit: digit_mask(font_path, digit, actual_raw_glyph_height) for digit in (a, b)}
    variants, frames = {}, {}
    for code in VARIANTS:
        labels = {"left": b if code[0] == "1" else a, "right": a if code[1] == "1" else b}
        raw = background.copy()
        for side, digit in labels.items():
            mask = masks[digit]
            center = (round(centers[side][0] * raw.width), round(centers[side][1] * raw.height))
            x0, y0 = (center[0] - mask.width // 2, center[1] - mask.height // 2)
            raw.paste(palette[2], (x0, y0, x0 + mask.width, y0 + mask.height), mask)
        native = raw.resize(native_wh, Image.Resampling.BICUBIC)
        higher_wh = views["source"]["wh"]
        frames[code] = {
            "raw": raw,
            "native": native,
            "same_pixels": native.resize(higher_wh, Image.Resampling.BICUBIC),
            "source": raw.resize(higher_wh, Image.Resampling.BICUBIC),
        }
        paths, digests = {}, {}
        for stream, image in frames[code].items():
            relative = Path("images") / uid / f"{code}_{stream}.png"
            digests[stream] = write_image(directory / relative, image)
            paths[stream] = str(relative)
        raw_path = paths.pop("raw")
        variants[code] = {**labels, "images": paths, "raw_image": raw_path, "hashes": digests}
    audit = {}
    for side, edges in EDGES.items():
        audit[side] = {}
        for stream in ("raw", *STREAMS):
            outer = ([coord * raw_wh[axis % 2] for axis, coord in enumerate(rois[side])]
                     if stream == "raw" else ownership[stream][side]["pixel_box_xyxy"])
            witnesses = []
            for start, end in edges:
                edit_box, pixels = support_box(frames[start][stream], frames[end][stream])
                if not contains(outer, edit_box):
                    raise ValueError(f"{uid}/{side}/{stream}: edit {edit_box} escaped {outer}")
                witnesses.append({"variants": [start, end], "bbox_xyxy": edit_box, "changed_pixels": pixels})
            x0, y0, x1, y1 = witnesses[0]["bbox_xyxy"]
            same_pixels = all(
                frames[first][stream].crop((x0, y0, x1, y1)).tobytes()
                == frames[second][stream].crop((x0, y0, x1, y1)).tobytes()
                for first, second in zip(*edges, strict=True)
            )
            if witnesses[0]["bbox_xyxy"] != witnesses[1]["bbox_xyxy"] or not same_pixels:
                raise ValueError(f"{uid}/{side}/{stream}: the other field altered edit support")
            audit[side][stream] = witnesses
    return {
        "id": uid,
        "rois": rois,
        "variants": variants,
        "synthetic": {
            "seed": seed,
            "source_wh": raw_wh,
            "nominal_native_glyph_height_px": glyph_height,
            "rendered_source_glyph_height_px": actual_raw_glyph_height,
            "font": str(font_path),
            "palette_layout": style,
            "native_merger_cell_center_offset_xy": PHASES[phase_idx],
            "glyph_centers_normalized_xy": centers,
            "unchanging_background_rgb_sha256": sha256(background.tobytes()).hexdigest(),
        },
        "views": views,
        "roi_ownership": ownership,
        "edit_audit": audit,
    }


def prepare(output, count=None, panel="standard"):
    if panel not in ("standard", "hard"):
        raise ValueError(f"Unregistered synthetic panel: {panel}")
    hard = panel == "hard"
    if count is None:
        count = HARD_COUNT if hard else COUNT
    if count < 1 or (hard and count != HARD_COUNT):
        raise ValueError(f"The hard panel is fixed at {HARD_COUNT} families; standard count must be positive")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing data directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    resize = qwen_sizing()
    resize_source = Path(inspect.getsourcefile(resize)).resolve()
    with TemporaryDirectory(dir=output.parent, prefix=".merger-data-") as temporary:
        stage = Path(temporary) / "data"
        stage.mkdir()
        families = [family(stage, ordinal, resize, panel) for ordinal in range(count)]
        backgrounds = {row["synthetic"]["unchanging_background_rgb_sha256"] for row in families}
        if len(backgrounds) != count:
            raise ValueError("Synthetic templates must have different backgrounds")
        manifest = {
            "schema": 1,
            "source_type": "synthetic independent templates",
            "generator_source_sha256": sha(Path(__file__)),
            "template_seed_namespace": HARD_SALT if hard else SALT,
            "qwen_sizing_source": {"path": str(resize_source), "sha256": sha(resize_source)},
            "font_sha256": {str(path): sha(path) for path in (LABEL_FONT, *DIGIT_FONTS)},
            "software": {"numpy": np.__version__, "pillow": pillow_version},
            "roi_format": "half-open normalized x0,y0,x1,y1; selects row-major merger-cell centers",
            "raster_recipe": {
                "native": "original RGB bicubic to stock R-res geometry",
                "same_pixels": "native RGB bicubic to stock +18% geometry",
                "source": "original RGB bicubic to stock +18% geometry",
            },
            "families": families,
        }
        if hard:
            manifest["panel"] = "hard"
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return output / "manifest.json"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", choices=("standard", "hard"), default="standard")
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    if args.count is not None and (args.count < 1 or (args.panel == "hard" and args.count != HARD_COUNT)):
        parser.error(f"--count must be positive and equal {HARD_COUNT} for the hard panel")
    print(prepare(args.output, args.count, args.panel))
