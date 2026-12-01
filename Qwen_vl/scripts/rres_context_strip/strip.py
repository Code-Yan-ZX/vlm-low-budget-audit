"""Append one budgeted detail band without modifying the native thumbnail."""

import math
import time

import numpy as np
from PIL import Image

from scripts.rres_auto_roi.locator import (
    Locator, _MEAN, _STD, _candidate_scores, _components, _decide, question_hints,
)


PREVIEW_EDGE = 192
MIN_CONFIDENCE = .65
MIN_RANK = .58
MIN_MARGIN = .035
MIN_NATIVE_TEXT_HEIGHT = 5.
MAX_NATIVE_TEXT_HEIGHT = 20.
MIN_RENDER_GAIN = 1.35
MIN_SOURCE_GAIN = 1.10
MARGIN = 4
FILL = (245, 245, 245)


def stock_size(geo):
    return geo["grid"][2] * 14, geo["grid"][1] * 14


def canvas_budget(native, high):
    width, height = stock_size(native)
    extra = (high["tokens"] - native["tokens"]) // (width // 28)
    if extra < 1:
        return None
    size = [width, height + 28 * extra]
    tokens = size[0] * size[1] // 784
    if not native["tokens"] < tokens <= high["tokens"]:
        raise ValueError("Detail canvas exceeds same-question +18% visual token count")
    return {"wh": size, "grid": [1, size[1] // 14, size[0] // 14], "tokens": tokens,
            "pixels": size[0] * size[1], "added_rows": extra, "added_height": 28 * extra}


def disjoint(a, b):
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def offset_box(box):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    options = [(x, y, x + width, y + height) for x in (0., 1. - width) for y in (0., 1. - height)]
    options = [b for b in options if disjoint(box, b)]
    if not options:
        return None
    return list(max(options, key=lambda b: ((b[0] - left)**2 + (b[1] - top)**2, -b[1], -b[0])))


def choose_plan(spans, preview, hints, source_size, native, canvas):
    ranked = _candidate_scores(spans, preview, hints)
    chosen, reason, _ = _decide(ranked)
    evidence = {"rank_reason": reason, "candidate_count": len(ranked)}
    if chosen is None:
        return None, evidence | {"reason": "detector_rejected"}
    best = ranked[0]
    separation = next((row for row in ranked[1:] if disjoint(best["roi"], row["roi"])), None)
    margin = best["score"] - separation["score"] if separation else None
    evidence.update(detector_confidence=best["confidence"], rank_score=best["score"],
                    rank_margin=margin, preview_box=best["pixel_box"])
    if (best["confidence"] < MIN_CONFIDENCE or best["score"] < MIN_RANK
            or (margin is not None and margin < MIN_MARGIN)):
        return None, evidence | {"reason": "confidence_or_margin_rejected"}
    preview_text_height = best["pixel_box"][3] - best["pixel_box"][1]
    width, height = stock_size(native)
    native_text = preview_text_height / preview[1] * height
    evidence["predicted_native_text_height_px"] = native_text
    if not MIN_NATIVE_TEXT_HEIGHT <= native_text <= MAX_NATIVE_TEXT_HEIGHT:
        return None, evidence | {"reason": "not_small_credible_type"}
    box = list(chosen)
    shifted = offset_box(box)
    if shifted is None:
        return None, evidence | {"reason": "no_disjoint_same_shape_box"}
    frac_w, frac_h = box[2] - box[0], box[3] - box[1]
    original_w, original_h = source_size
    crop_w, crop_h = original_w * frac_w, original_h * frac_h
    # Render proportionally from original source pixel geometry, then reuse
    # these exact destination dimensions for both of the controls.
    available_h = canvas["added_height"] - 2 * MARGIN
    factor = min((width - 2 * MARGIN) / crop_w, available_h / crop_h)
    out_w, out_h = round(crop_w * factor), round(crop_h * factor)
    gain = out_h / (frac_h * height)
    source_gain = min(original_w / width, original_h / height)
    evidence.update(nominal_vertical_render_gain=gain, original_over_native_sampling=source_gain)
    if gain < MIN_RENDER_GAIN or source_gain < MIN_SOURCE_GAIN or min(out_w, out_h) < 2:
        return None, evidence | {"reason": "insufficient_real_crop_sampling_gain"}
    ox, oy = (width - out_w) // 2, height + (canvas["added_height"] - out_h) // 2
    destination = [ox, oy, ox + out_w, oy + out_h]
    plan = {"roi": box, "offset_roi": shifted, "dst_xyxy": destination,
            "canvas": canvas, "native_wh": [width, height]}
    return plan, evidence | {"reason": "selected_confident_detail"}


def render(source, thumbnail, plan, control="original"):
    """Leave everything outside the appended rectangle byte-identical."""
    width, height = plan["native_wh"]
    left, top, right, bottom = plan["dst_xyxy"]
    if list(thumbnail.size) != [width, height] or top < height or source.mode != "RGB":
        raise ValueError("The registered thumbnail or detail rectangle changed geometry")
    roi = plan["offset_roi"] if control == "shifted" else plan["roi"]
    raster = thumbnail if control == "same_low" else source
    x0, y0, x1, y1 = (roi[0] * raster.width, roi[1] * raster.height,
                      roi[2] * raster.width, roi[3] * raster.height)
    detail = raster.resize((right - left, bottom - top), Image.Resampling.BICUBIC, box=(x0, y0, x1, y1))
    image = Image.new("RGB", plan["canvas"]["wh"], FILL)
    image.paste(thumbnail, (0, 0))
    image.paste(detail, (left, top))
    return image, detail


class Strip:
    def __init__(self):
        self.locator = Locator()

    def plan(self, source, question, native, high):
        before = time.perf_counter()
        canvas = canvas_budget(native, high)
        if canvas is None:
            return None, {"reason": "no_28px_budget_headroom", "detector_calls": 0}
        scale = min(1.0, PREVIEW_EDGE / max(source.size))
        preview = tuple(max(32, round(side * scale / 32) * 32) for side in source.size)
        small = source.resize(preview, Image.Resampling.BOX)
        pixels = np.asarray(small, dtype=np.float32) / 255.
        network_input = np.ascontiguousarray(((pixels[..., ::-1] - _MEAN) / _STD).transpose(2, 0, 1)[None])
        raw, = self.locator.session.run(None, {self.locator.input_name: network_input})
        if raw.shape != (1, 1, preview[1], preview[0]) or not np.isfinite(raw).all():
            raise ValueError(f"Wrong frozen CPU detector grid or output: {raw.shape}")
        spans = _components(raw[0, 0], self.locator.cv2)
        plan, evidence = choose_plan(spans, preview, question_hints(question), source.size, native, canvas)
        return plan, evidence | {"preview_wh": list(preview), "detector_calls": 1,
                                 "detected_components": len(spans),
                                 "plan_ms": (time.perf_counter() - before) * 1000}
