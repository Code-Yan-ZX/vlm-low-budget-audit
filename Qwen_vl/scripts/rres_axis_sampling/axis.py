"""Put the available stock +18 lattice budget along one whole-image axis."""

from PIL import Image

from scripts.rres_auto_roi.locator import question_hints


CELL = 28
MIN_SOURCE_AXIS_GAIN_PERCENT = 5
MAX_PAIRWISE_TOKEN_GAP_PERCENT = 3
STOCK, HIGH = "rres20", "uniform118"


def grid_cells(geometry):
    time, height, width = geometry["grid"]
    if time != 1 or height % 2 or width % 2 or height * width != 4 * geometry["tokens"]:
        raise ValueError(f"Expected one valid stock image grid: {geometry}")
    return width // 2, height // 2


def view(width, height):
    return {"wh": [CELL * width, CELL * height], "grid": [1, 2 * height, 2 * width],
            "tokens": width * height, "pixels": CELL**2 * width * height}


def choose_plan(source_wh, native, higher):
    """Retain the native orthogonal axis and round to the nearest available grid."""
    width_native, height_native = grid_cells(native)
    width_high, height_high = grid_cells(higher)
    cap = higher["tokens"]
    width_x, height_y = round(cap / height_native), round(cap / width_native)
    if (width_x <= width_high or height_y <= height_high
            or width_native > width_high or height_native > height_high):
        return None, "no_separate_axis_gain"
    horizontal = view(width_x, height_native)
    vertical = view(width_native, height_y)
    tokens = [horizontal["tokens"], vertical["tokens"], cap]
    if 100 * (max(tokens) - min(tokens)) > MAX_PAIRWISE_TOKEN_GAP_PERCENT * cap:
        return None, "no_near_matched_token_grid"
    source_w, source_h = source_wh
    x_high, x_wide = min(source_w, width_high * CELL), min(source_w, width_x * CELL)
    y_high, y_tall = min(source_h, height_high * CELL), min(source_h, height_y * CELL)
    if (100 * x_wide < (100 + MIN_SOURCE_AXIS_GAIN_PERCENT) * x_high
            or 100 * y_tall < (100 + MIN_SOURCE_AXIS_GAIN_PERCENT) * y_high):
        return None, "insufficient_original_pixel_headroom"
    plan = {"horizontal": horizontal, "vertical": vertical,
            "uniform118_tokens": cap, "source_wh": list(source_wh),
            "max_token_gap_ratio": (max(tokens) - min(tokens)) / cap,
            "horizontal_nominal_x_gain": width_x / width_high - 1,
            "horizontal_nominal_y_change": height_native / height_high - 1,
            "vertical_nominal_y_gain": height_y / height_high - 1,
            "vertical_nominal_x_change": width_native / width_high - 1,
            "horizontal_source_capped_x_gain": x_wide / x_high - 1,
            "vertical_source_capped_y_gain": y_tall / y_high - 1}
    return plan, "matched_whole_image_axes"


def policy(item):
    readout = question_hints(item["question"])["text_readout"]
    if not readout:
        return STOCK, False, None, "question_rule_native"
    native, high = (item["geometry"][key] for key in (STOCK, HIGH))
    plan, reason = choose_plan(item["source_wh"], native, high)
    return HIGH, True, plan, reason


def raster(source, geometry):
    if source.mode != "RGB":
        raise ValueError(f"Expected Qwen RGB source, got {source.mode}")
    return source.resize(geometry["wh"], Image.Resampling.BICUBIC)
