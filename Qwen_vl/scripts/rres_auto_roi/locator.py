"""Select at most one source-frame text region before running the VLM."""

import hashlib
import importlib
import math
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from PIL import Image


ROOT = Path("/media/disk2/YZX/research/EADP")
MODEL_PATH = ROOT / "Qwen_vl/outputs/rres_auto_roi/locator_assets/en_PP-OCRv3_det_mobile.onnx"
MODEL_SHA256 = "ea07c15d38ac40cd69da3c493444ec75b44ff23840553ff8ba102c1219ed39c2"
MODEL_URL = ("https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/"
             "onnx/PP-OCRv4/det/en_PP-OCRv3_det_mobile.onnx")
MODEL_SOURCE = "https://github.com/RapidAI/RapidOCR/blob/v3.10.0/python/rapidocr/default_models.yaml"
ORT_ROOT = Path("/home/dell/miniconda3/envs/bisheng/lib/python3.10/site-packages")
CV_ROOT = Path("/home/dell/miniconda3/envs/qwen3vl_clean/lib/python3.10/site-packages")
THUMBNAIL_EDGE = 384
CPU_THREADS = 3
MAP_THRESHOLD = 0.30
MIN_COMPONENT_SCORE = 0.60
MIN_RANK_SCORE = 0.56
MIN_MARGIN = 0.025
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_READOUT = re.compile(
    r"\b(read|says?|say(?:ing)?|written|spell\w*|words?|letters?|numbers?|digits?|"
    r"names?|brands?|company|manufacturer|logo|initials?|price|cost|year|dates?|"
    r"time|clock|address|phone|telephone|email|website|link|license|licence|"
    r"registration|slogan|phrase|text|title|author|labeled|labelled|label|"
    r"printed|displayed|caption|headlines?|serial|edition|model|volume)\b"
)
_NUMERIC = re.compile(
    r"\b(numbers?|digits?|price|cost|year|dates?|time|clock|address|phone|telephone|"
    r"license|licence|registration|serial|volume|how much|how many)\b"
)
_QUANTITY_UNITS = re.compile(
    r"\bhow (?:many|much) (?:degrees|square|cubic|feet|met(?:er|re)s?|yards?|miles?|"
    r"kilomet(?:er|re)s?|centimet(?:er|re)s?|millimet(?:er|re)s?|inches|pounds?|"
    r"kilograms?|ounces?|grams?|calories|percent|dollars?|euros?)\b"
)
_SHORT = re.compile(r"\b(logo|name|brands?|company|author|initials?|letters?)\b")
_LEFT = re.compile(r"\b(?:on (?:the )?|to the |from the |upper |lower |top |bottom )left\b|\bleft(?:most|[- ]hand| side)\b")
_RIGHT = re.compile(r"\b(?:on (?:the )?|to the |from the |upper |lower |top |bottom )right\b|\bright(?:most|[- ]hand| side)\b")
_TOP = re.compile(r"\b(?:at (?:the )?|on (?:the )?|from the )top\b|\b(?:top|upper)(?:most| side| left| right| line| row| corner| part| edge)\b")
_BOTTOM = re.compile(r"\b(?:at (?:the )?|on (?:the )?|from the )bottom\b|\b(?:bottom|lower)(?:most| side| left| right| line| row| corner| part| edge)\b")
_CENTER = re.compile(r"\b(?:in|at|from) the (?:middle|cent(?:er|re))\b|\bmiddle (?:line|row|part)\b")


def dependency_paths(model_path=MODEL_PATH):
    """Return the local detector file and the pinned runtime package files."""
    roots = [ORT_ROOT / "onnxruntime", CV_ROOT / "cv2", CV_ROOT / "opencv_python.libs"]
    files = {Path(model_path).resolve()}
    for package in roots:
        files.update(path.resolve() for path in package.rglob("*")
                     if path.is_file() and (path.suffix == ".py" or ".so" in path.name))
    return sorted(files)


def _pinned_module(name, parent, version):
    sys.path.insert(0, str(parent))
    try:
        module = importlib.import_module(name)
    finally:
        sys.path.pop(0)
    if not Path(module.__file__).resolve().is_relative_to(parent / name) or module.__version__ != version:
        raise RuntimeError(f"Unexpected locator dependency {name}: {module.__file__}, {module.__version__}")
    return module


def question_hints(question):
    text = question.split("\nAnswer the question", 1)[0].lower()
    left, right = bool(_LEFT.search(text)), bool(_RIGHT.search(text))
    top, bottom = bool(_TOP.search(text)), bool(_BOTTOM.search(text))
    x = 0.14 if left and not right else 0.86 if right and not left else None
    y = 0.14 if top and not bottom else 0.86 if bottom and not top else None
    if x is None and y is None and _CENTER.search(text):
        x, y = 0.5, 0.5
    field = "numeric" if _NUMERIC.search(text) else "short_text" if _SHORT.search(text) else "line"
    return {"text_readout": bool(_READOUT.search(text) or _QUANTITY_UNITS.search(text)),
            "field": field, "x": x, "y": y}


def _thumbnail(image, cv2):
    if image.mode == "RGBA":
        rgb = Image.new("RGB", image.size, (255, 255, 255))
        rgb.paste(image, mask=image.getchannel("A"))
    else:
        rgb = image if image.mode == "RGB" else image.convert("RGB")
    fraction = min(1.0, THUMBNAIL_EDGE / max(rgb.size))
    size = tuple(max(32, int(round(n * fraction / 32)) * 32) for n in rgb.size)
    # Thumbnail axes represent the whole image, so normalized coordinates map
    # back to the unmodified original even after the network's stride rounding.
    return cv2.resize(np.asarray(rgb), size, interpolation=cv2.INTER_AREA)


def _components(probabilities, cv2):
    mask = (probabilities > MAP_THRESHOLD).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    height, width = probabilities.shape
    weights = np.bincount(labels.ravel(), probabilities.ravel(), minlength=count)
    spans = []
    for i, row in enumerate(stats[1:], start=1):
        x, y, w, h, area = map(int, row)
        if min(w, h) < 3 or area < 15 or w * h > width * height * .24:
            continue
        confidence = float(weights[i] / area)
        if confidence < MIN_COMPONENT_SCORE:
            continue
        spans.append({"pixel_box": [x, y, x + w, y + h], "confidence": confidence,
                      "fill": area / (w * h)})
    spans.sort(key=lambda span: (-span["confidence"], -span["fill"], span["pixel_box"]))
    return spans[:64]


def _candidate_scores(spans, size, hints):
    width, height = size
    ranked = []
    ideal_aspect = {"numeric": 2.3, "short_text": 2.8, "line": 4.0}[hints["field"]]
    anchored = any(hints[key] is not None for key in ("x", "y"))
    for span in spans:
        x0, y0, x1, y1 = span["pixel_box"]
        w, h = x1 - x0, y1 - y0
        text_scale = h / height
        if text_scale > .28 or w / width > .85:
            continue
        scale = 1 / (1 + abs(math.log(text_scale / .05)))
        aspect = 1 / (1 + .45 * abs(math.log((w / h) / ideal_aspect)))
        center = ((x0 + x1) / (2 * width), (y0 + y1) / (2 * height))
        if anchored:
            distances = [abs(hints[key] - point) for key, point in zip(("x", "y"), center) if hints[key] is not None]
            proximity = math.exp(-4 * sum(value**2 for value in distances) / len(distances))
            score = .50 * span["confidence"] + .15 * scale + .10 * aspect + .25 * proximity
        else:
            proximity = math.exp(-3 * sum((v - .5)**2 for v in center))
            score = .62 * span["confidence"] + .16 * scale + .12 * aspect + .10 * proximity
        dx = max(.018 * width, .50 * h)
        dy = max(.018 * height, .80 * h)
        roi = [max(0., (x0 - dx) / width), max(0., (y0 - dy) / height),
               min(1., (x1 + dx) / width), min(1., (y1 + dy) / height)]
        if (roi[2] - roi[0]) * (roi[3] - roi[1]) > .33:
            continue
        ranked.append({**span, "score": score, "scale": scale, "aspect": aspect,
                       "proximity": proximity, "roi": roi})
    ranked.sort(key=lambda row: (-row["score"], -row["confidence"], row["pixel_box"]))
    return ranked


def _overlap(a, b):
    common = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return common / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def _decide(ranked):
    if not ranked:
        return None, "no_confident_text_component", None
    top = ranked[0]
    runner_up = next((row for row in ranked[1:] if _overlap(top["roi"], row["roi"]) < .30), None)
    margin = top["score"] - runner_up["score"] if runner_up is not None else None
    if top["score"] < MIN_RANK_SCORE:
        return None, "weak_top_component", margin
    if margin is not None and margin < MIN_MARGIN:
        return None, "ambiguous_separated_components", margin
    return top["roi"], "text_component", margin


class Locator:
    def __init__(self, model_path=MODEL_PATH):
        path = Path(model_path).resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != MODEL_SHA256:
            raise ValueError(f"Unexpected RapidOCR detector bytes: {path}")
        ort = _pinned_module("onnxruntime", ORT_ROOT, "1.22.0")
        self.cv2 = _pinned_module("cv2", CV_ROOT, "5.0.0")
        self.cv2.setNumThreads(1)
        options = ort.SessionOptions()
        options.intra_op_num_threads = CPU_THREADS
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("Expected CPU-only execution")
        self.input_name = self.session.get_inputs()[0].name
        self.metadata = {"backend": "CPUExecutionProvider", "onnxruntime": ort.__version__,
                         "cv2": self.cv2.__version__, "cpu_threads": CPU_THREADS,
                         "model_path": str(path), "model_sha256": digest, "model_url": MODEL_URL,
                         "model_source": MODEL_SOURCE, "thumbnail_edge": THUMBNAIL_EDGE,
                         "map_threshold": MAP_THRESHOLD, "min_component_score": MIN_COMPONENT_SCORE,
                         "min_rank_score": MIN_RANK_SCORE, "min_margin": MIN_MARGIN,
                         "uses_text_recognition": False}

    def locate(self, image, question):
        started = perf_counter()
        hints = question_hints(question)
        if not hints["text_readout"]:
            return {"roi": None, "reason": "question_no_text_cue", "hints": hints,
                    "thumbnail_wh": None, "candidate_count": 0, "candidates": [], "margin": None,
                    "detector_calls": 0, "elapsed_ms": 1000 * (perf_counter() - started)}
        thumb = _thumbnail(image, self.cv2)
        height, width = thumb.shape[:2]
        bgr = thumb[..., ::-1].astype(np.float32) / 255.
        tensor = np.ascontiguousarray(((bgr - _MEAN) / _STD).transpose(2, 0, 1)[None])
        scores = self.session.run(None, {self.input_name: tensor})[0]
        if scores.shape != (1, 1, height, width) or not np.isfinite(scores).all():
            raise ValueError(f"Unexpected text probability map shape or values: {scores.shape}")
        spans = _components(scores[0, 0], self.cv2)
        ranked = _candidate_scores(spans, (width, height), hints)
        roi, reason, margin = _decide(ranked)
        return {"roi": roi, "reason": reason, "hints": hints, "thumbnail_wh": [width, height],
                "candidate_count": len(ranked), "candidates": ranked[:5], "margin": margin,
                "detector_calls": 1, "elapsed_ms": 1000 * (perf_counter() - started)}
