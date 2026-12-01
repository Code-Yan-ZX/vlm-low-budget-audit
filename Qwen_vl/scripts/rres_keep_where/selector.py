"""Predict signed answer-score changes for fixed single-canvas actions."""

from __future__ import annotations

import math
import re

import numpy as np
from PIL import Image

from scripts.rres_auto_roi import locator


THUMBNAIL_EDGE = 192
RIDGE_PENALTY_PER_PARENT = 0.25
THRESHOLDS = (0.0, 0.005, 0.010, 0.020, 0.040, 0.060, 0.100, None)

_APPEARANCE = re.compile(r"\b(?:colou?r|shape|pattern|material|wearing|looks? like)\b")
_QUANTITY = re.compile(r"\b(?:how many|how much|amount|total)\b")
_RELATION = re.compile(r"\b(?:next to|above|below|behind|in front of|between|under|over|beside|"
                       r"closest|furthest|left of|right of)\b")
_CHARACTERS = re.compile(r"\b(?:first|last|letter|letters|digit|digits|initial|initials|spell\w*)\b")
_YES_NO = re.compile(r"^(?:is|are|does|do|did|has|have|can|was|were)\b")
_COLOR = re.compile(r"\b(?:red|orange|yellow|green|blue|purple|pink|black|white|gr[ae]y|brown)\b")
_HUE_COLORS = {
    "red": (0.00, .065), "orange": (.083, .040), "yellow": (.16, .048), "green": (.33, .135),
    "blue": (.62, .120), "purple": (.76, .095), "pink": (.91, .085), "brown": (.072, .055),
}

_GEOMETRY_NAMES = (
    "source_log_pixels", "source_log_aspect", "center_x", "center_y", "off_center",
    "hint_x_present", "hint_y_present", "hint_x_overlap", "hint_y_overlap",
)
_QUESTION_NAMES = (
    "text_readout", "numeric_field", "short_text_field", "log_question_length", "appearance_question",
    "quantity_question", "relational_question", "character_question", "yes_no_question",
    "one_named_color",
)
_IMAGE_NAMES = (
    "luma", "horizontal_gradient", "vertical_gradient", "edge_density", "strong_edge_density",
    "half_scale_residual", "chroma", "ocr_probability", "ocr_support", "question_color_support",
)
_INTERACTION_NAMES = (
    "readout_x_local_residual", "readout_x_relative_residual", "readout_x_relative_edges",
    "numeric_x_local_ocr", "short_text_x_local_ocr", "characters_x_local_ocr",
    "hint_x_relative_ocr", "appearance_x_relative_chroma", "relation_x_relative_edges",
)
FEATURE_NAMES = (_GEOMETRY_NAMES + _QUESTION_NAMES
                 + tuple(f"image_{name}" for name in _IMAGE_NAMES)
                 + tuple(f"box_{name}" for name in _IMAGE_NAMES)
                 + tuple(f"relative_{name}" for name in _IMAGE_NAMES)
                 + _INTERACTION_NAMES)


def detector_dependencies():
    """List the pinned CPU assets used via the existing local OCR detector."""
    return locator.dependency_paths()


def _rgb(image):
    if image.mode == "RGB":
        return image
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, "white")
        background.paste(image, mask=image.getchannel("A"))
        return background
    return image.convert("RGB")


def _named_color(question):
    colors = {word.replace("grey", "gray") for word in _COLOR.findall(question)}
    return next(iter(colors)) if len(colors) == 1 else None


def _color_support(thumb, color, zero):
    if color is None:
        return zero
    hsv = np.asarray(thumb.convert("HSV"), dtype=np.float32) / 255.0
    saturation, value = hsv[..., 1], hsv[..., 2]
    if color == "black":
        return value < .25
    if color == "white":
        return (value > .8) & (saturation < .23)
    if color == "gray":
        return (value >= .25) & (value <= .8) & (saturation < .23)
    center, radius = _HUE_COLORS[color]
    hue_distance = np.abs(hsv[..., 0] - center)
    support = (np.minimum(hue_distance, 1 - hue_distance) <= radius) & (saturation > .24)
    if color == "brown":
        support &= value < .60
    return support


def _overlap_hint(position, low, high):
    if position is None:
        return 0.0
    distance = max(low - position, position - high, 0.0)
    return math.exp(-18.0 * distance**2)


class Extractor:
    """One small thumbnail, cheap spatial features, and at most one CPU OCR map."""

    def __init__(self):
        self.detector = locator.Locator()

    @property
    def metadata(self):
        shared_keys = ("backend", "onnxruntime", "cv2", "cpu_threads", "model_path", "model_sha256",
                       "model_url", "model_source", "uses_text_recognition")
        return {key: self.detector.metadata[key] for key in shared_keys} | {
            "thumbnail_edge": THUMBNAIL_EDGE,
            "ocr_condition": "frozen question_hints.text_readout",
            "uses_full_probability_map": True,
            "ocr_support_threshold": .30,
            "features": list(FEATURE_NAMES),
        }

    def _ocr(self, pixels, enabled):
        height, width, _ = pixels.shape
        if not enabled:
            return np.zeros((height, width), dtype=np.float32)
        detector = self.detector
        bgr = pixels[..., ::-1]
        tensor = np.ascontiguousarray(((bgr - locator._MEAN) / locator._STD).transpose(2, 0, 1)[None])
        result, = detector.session.run(None, {detector.input_name: tensor})
        if result.shape != (1, 1, height, width) or not np.isfinite(result).all():
            raise RuntimeError(f"Unexpected detector output {result.shape}")
        return result[0, 0]

    def features(self, image, question, boxes):
        """Return [local action, feature] from the image, question and boxes only."""
        raw_question = question.split("\nAnswer the question", 1)[0].lower().strip()
        hints = locator.question_hints(raw_question)
        color = _named_color(raw_question)
        reading = hints["text_readout"]
        numeric = hints["field"] == "numeric"
        short = hints["field"] == "short_text"
        appearance = bool(_APPEARANCE.search(raw_question))
        relational = bool(_RELATION.search(raw_question))
        characters = bool(_CHARACTERS.search(raw_question))
        question_features = (
            reading, numeric, short, math.log1p(len(raw_question.split())), appearance,
            bool(_QUANTITY.search(raw_question)), relational, characters,
            bool(_YES_NO.search(raw_question)), color is not None,
        )

        source = _rgb(image)
        fraction = min(1.0, THUMBNAIL_EDGE / max(source.size))
        width, height = (max(32, round(n * fraction / 32) * 32) for n in source.size)
        thumb = source.resize((width, height), Image.Resampling.BOX)
        pixels = np.asarray(thumb, dtype=np.float32) / 255.0
        gray = thumb.convert("L")
        luma = np.asarray(gray, dtype=np.float32) / 255.0
        dx = np.abs(np.diff(luma, axis=1, append=luma[:, -1:]))
        dy = np.abs(np.diff(luma, axis=0, append=luma[-1:, :]))
        magnitude = np.maximum(dx, dy)
        half = gray.resize((width // 2, height // 2), Image.Resampling.BOX)
        half = half.resize(gray.size, Image.Resampling.BILINEAR)
        residual = np.abs(luma - np.asarray(half, dtype=np.float32) / 255.0)
        red, green, blue = pixels.transpose(2, 0, 1)
        chroma = np.maximum(np.maximum(red, green), blue) - np.minimum(np.minimum(red, green), blue)
        ocr = self._ocr(pixels, reading)
        named_color = _color_support(thumb, color, np.zeros_like(luma))
        maps = np.stack((luma, dx, dy, magnitude > .10, magnitude > .25, residual,
                         chroma, ocr, ocr > .30, named_color))
        global_features = maps.mean(axis=(1, 2), dtype=np.float64)
        source_geometry = (math.log(source.width * source.height), math.log(source.width / source.height))

        rows = []
        for x0, y0, x1, y1 in boxes:
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError("Expected a positive normalized xyxy box")
            center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
            hint_x = _overlap_hint(hints["x"], x0, x1)
            hint_y = _overlap_hint(hints["y"], y0, y1)
            geometry = (*source_geometry, center_x - .5, center_y - .5,
                        math.hypot(center_x - .5, center_y - .5),
                        hints["x"] is not None, hints["y"] is not None, hint_x, hint_y)
            region = maps[:, math.floor(y0 * height):math.ceil(y1 * height),
                          math.floor(x0 * width):math.ceil(x1 * width)]
            local_features = region.mean(axis=(1, 2), dtype=np.float64)
            relative = local_features - global_features
            interactions = (
                reading * local_features[5], reading * relative[5], reading * relative[3],
                numeric * local_features[7], short * local_features[7], characters * local_features[7],
                max(hint_x, hint_y) * relative[7], appearance * relative[6], relational * relative[3],
            )
            rows.append((*geometry, *question_features, *global_features, *local_features,
                         *relative, *interactions))
        if not rows:
            raise ValueError("Need at least one local action")
        return np.asarray(rows, dtype=np.float64)


def _matrix(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if (x.ndim != 3 or x.shape[2] != len(FEATURE_NAMES) or y.shape != x.shape[:2]
            or not x.shape[0] or not x.shape[1]):
        raise ValueError("Expected [parent, action, feature] inputs and [parent, action] signed deltas")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (np.abs(y) > 1 + 1e-12).any():
        raise ValueError("Expected finite features and score differences in [-1, 1]")
    return x, y


def predicted_deltas(model, action_features):
    """Predict changes relative to the full thumbnail's zero delta."""
    x = np.asarray(action_features, dtype=np.float64)
    expected_shape = (model["local_action_count"], model["feature_count"])
    if x.shape != expected_shape or not np.isfinite(x).all():
        raise ValueError(f"Expected finite local action rows of shape {expected_shape}")
    return np.sum(x * model["weights"], axis=1) + model["intercept"]


def _action(deltas, threshold):
    action = int(np.argmax(deltas))
    return 1 + action if threshold is not None and deltas[action] > threshold else 0


def select_from_deltas(model, deltas):
    """Apply the frozen decision threshold to already computed predictions."""
    deltas = np.asarray(deltas, dtype=np.float64)
    if deltas.shape != (model["local_action_count"],) or not np.isfinite(deltas).all():
        raise ValueError("Expected a finite predicted delta for each local action")
    return _action(deltas, model["threshold"])


def select(model, action_features):
    """Return 0 for the original thumbnail, or a 1-based local action index."""
    return select_from_deltas(model, predicted_deltas(model, action_features))


def _regression(x, y):
    parents, actions, features = x.shape
    x = x.reshape(-1, features)
    y = y.reshape(-1)
    mean, spread = x.mean(axis=0), x.std(axis=0)
    scale = np.where(spread > 1e-8, spread, 1.0)
    z = (x - mean) / scale
    penalty = RIDGE_PENALTY_PER_PARENT * parents
    weights = np.linalg.solve(z.T @ z + penalty * np.eye(features), z.T @ (y - y.mean())) / scale
    return weights, float(y.mean() - mean @ weights)


def fit(features_fit, signed_deltas_fit, features_dev, signed_deltas_dev):
    """Fit one shared regularized reward model, then choose abstention on dev.

    Every signed delta contributes equally, including ties and negative changes.
    For equally good dev mean reward, prefer the more conservative threshold.
    Return only JSON primitives; None means never use a local action.
    """
    xf, yf = _matrix(features_fit, signed_deltas_fit)
    xd, yd = _matrix(features_dev, signed_deltas_dev)
    if xf.shape[1:] != xd.shape[1:]:
        raise ValueError("Fit and dev must share the ordered local action bank")
    weights, intercept = _regression(xf, yf)
    model = {
        "model": "shared_ridge_signed_thumbnail_score_delta",
        "feature_names": list(FEATURE_NAMES), "feature_count": len(FEATURE_NAMES),
        "parameter_count": len(FEATURE_NAMES) + 1, "local_action_count": xf.shape[1],
        "ridge_penalty_per_fit_parent": RIDGE_PENALTY_PER_PARENT,
        "fit_parent_count": xf.shape[0], "dev_parent_count": xd.shape[0],
        "fit_delta_counts": {"positive": int((yf > 1e-12).sum()), "negative": int((yf < -1e-12).sum()),
                             "tied": int((np.abs(yf) <= 1e-12).sum())},
        "weights": weights.tolist(), "intercept": intercept,
    }
    predictions = [predicted_deltas(model, features) for features in xd]
    target = np.pad(yd, ((0, 0), (1, 0)))
    parents = np.arange(len(yd))
    dev_table = []
    best_value = -math.inf
    for threshold in THRESHOLDS:
        actions = [_action(predicted, threshold) for predicted in predictions]
        values = target[parents, actions]
        value = float(values.mean())
        dev_table.append({"threshold": threshold, "mean_delta": value,
                          "local_selected": sum(action != 0 for action in actions),
                          "gain_count": int((values > 1e-12).sum()),
                          "loss_count": int((values < -1e-12).sum())})
        if value >= best_value - 1e-12:
            model["threshold"] = threshold
            best_value = max(value, best_value)
    model["dev_threshold_audit"] = dev_table
    return model
