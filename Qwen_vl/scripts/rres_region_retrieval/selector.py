"""Question-conditioned thumbnail retrieval and bounded source-pixel features."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from huggingface_hub.constants import HF_HUB_CACHE
from PIL import Image
from torch.nn.functional import normalize
from transformers import CLIPConfig, CLIPModel, CLIPTokenizerFast


MODEL_ID = "openai/clip-vit-large-patch14-336"
MODEL_CONFIG_REVISION = "ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
MODEL_WEIGHTS_REVISION = "55ac000197133e202aa4e8bafcd01bf5a7da6e49"
MODEL_WEIGHTS_SHA256 = "f51cb7b04a2afb04828b1b8e0edc34bbf082080d098b9874f5756e7b7ba8c807"
SEMANTIC_IMAGE_SIZE = 112
_PROBE_SIZE = 32
_MEAN = (0.48145466, 0.4578275, 0.40821073)
_STD = (0.26862954, 0.26130258, 0.27577711)
_PADDING = tuple(round(255 * value) for value in _MEAN)
_CONFIG_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
)
_QUESTION_PATTERNS = {
    "text_cue": r"\b(?:say|says|read|written|writes|writing|text|word|letters?|spell|name)\b",
    "numeric_cue": r"\b(?:how many|how much|number|digit|total|percent|difference|amount)\b",
    "spatial_cue": r"\b(?:left|right|top|bottom|upper|lower|next|above|below|behind|front)\b",
    "color_cue": r"\b(?:colou?r|red|blue|green|yellow|black|white|orange|pink|purple|brown|gr[ae]y)\b",
}
FEATURE_NAMES = (
    "semantic_cosine",
    "semantic_relative_to_best",
    "box_center_x",
    "box_center_y",
    "box_area_fraction",
    "box_log_aspect_ratio",
    "source_to_context_log_area_ratio",
    "question_log_word_count",
    *_QUESTION_PATTERNS,
    "source_probe_gradient",
    "thumbnail_probe_gradient",
    "source_minus_thumbnail_gradient",
    "source_thumbnail_rgb_delta",
    "source_thumbnail_rgb_delta_p90",
)

Box = tuple[int, int, int, int]


def selector_dependency_files() -> tuple[Path, ...]:
    """Return the pinned metadata and tensor paths used by the local loader."""
    snapshots = Path(HF_HUB_CACHE) / f"models--{MODEL_ID.replace('/', '--')}" / "snapshots"
    metadata = snapshots / MODEL_CONFIG_REVISION
    weights = snapshots / MODEL_WEIGHTS_REVISION / "model.safetensors"
    return (*(metadata / name for name in _CONFIG_FILES), weights)


def _validate_context(context: Image.Image, boxes: Sequence[Box]) -> None:
    if context.mode != "RGB" or not boxes:
        raise ValueError("Selector requires an RGB thumbnail and at least one candidate box")
    for x0, y0, x1, y1 in boxes:
        if not (0 <= x0 < x1 <= context.width and 0 <= y0 < y1 <= context.height):
            raise ValueError(f"Candidate box lies outside the thumbnail: {(x0, y0, x1, y1)}")


def _letterbox(image: Image.Image) -> np.ndarray:
    # Preserve the full candidate region for elongated text and chart rows.
    scale = SEMANTIC_IMAGE_SIZE / max(image.size)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    image = image.resize(size, Image.Resampling.BICUBIC)
    square = Image.new("RGB", (SEMANTIC_IMAGE_SIZE, SEMANTIC_IMAGE_SIZE), _PADDING)
    square.paste(image, ((square.width - image.width) // 2, (square.height - image.height) // 2))
    return np.asarray(square, dtype=np.float32).transpose(2, 0, 1) / 255.0


def _sample(image: Image.Image, bounds: tuple[float, float, float, float]) -> np.ndarray:
    sample = image.transform(
        (_PROBE_SIZE, _PROBE_SIZE), Image.Transform.EXTENT, bounds, Image.Resampling.BICUBIC
    )
    return np.asarray(sample, dtype=np.float32) / 255.0


def _gradient(array: np.ndarray) -> float:
    return float(
        (np.abs(np.diff(array, axis=1)).mean() + np.abs(np.diff(array, axis=2)).mean()) / 2
    )


def _probe_features(source: Image.Image, context: Image.Image, box: Box) -> list[float]:
    x0, y0, x1, y1 = box
    sx, sy = source.width / context.width, source.height / context.height
    # Four fixed windows capped at 32 source pixels per side, sampled at the
    # same coordinates in both images. The semantic encoder never sees these.
    half_w = min((x1 - x0) * 0.20, _PROBE_SIZE / (2 * sx))
    half_h = min((y1 - y0) * 0.20, _PROBE_SIZE / (2 * sy))
    original_samples = []
    thumbnail_samples = []
    for relative_y in (0.25, 0.75):
        for relative_x in (0.25, 0.75):
            cx = x0 + (x1 - x0) * relative_x
            cy = y0 + (y1 - y0) * relative_y
            bounds = (cx - half_w, cy - half_h, cx + half_w, cy + half_h)
            mapped = (bounds[0] * sx, bounds[1] * sy, bounds[2] * sx, bounds[3] * sy)
            original_samples.append(_sample(source, mapped))
            thumbnail_samples.append(_sample(context, bounds))
    original = np.stack(original_samples)
    thumbnail = np.stack(thumbnail_samples)
    original_gradient, thumbnail_gradient = _gradient(original), _gradient(thumbnail)
    delta = np.abs(original - thumbnail)
    return [
        original_gradient,
        thumbnail_gradient,
        original_gradient - thumbnail_gradient,
        float(delta.mean()),
        float(np.quantile(delta, 0.9)),
    ]


class Selector:
    def __init__(self, device: torch.device | str):
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        paths = selector_dependency_files()
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Pinned local selector dependency missing: {path}")
        metadata = paths[0].parent
        config = CLIPConfig.from_pretrained(metadata, local_files_only=True)
        self.model = CLIPModel.from_pretrained(
            str(paths[-1]),
            config=config,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=self.dtype,
            attn_implementation="sdpa",
        ).eval().requires_grad_(False).to(self.device)
        self.tokenizer = CLIPTokenizerFast.from_pretrained(metadata, local_files_only=True)
        self.mean = torch.tensor(_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def semantic_scores(self, context: Image.Image, question: str, boxes: Sequence[Box]) -> list[float]:
        _validate_context(context, boxes)
        pixels = torch.from_numpy(np.stack([_letterbox(context.crop(box)) for box in boxes]))
        pixels = ((pixels.to(self.device) - self.mean) / self.std).to(self.dtype)
        query = self.tokenizer(
            question,
            max_length=self.model.config.text_config.max_position_embeddings,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        visions = self.model.vision_model(pixel_values=pixels, interpolate_pos_encoding=True)
        words = self.model.text_model(**query)
        visual = normalize(self.model.visual_projection(visions.pooler_output).float(), dim=-1)
        text = normalize(self.model.text_projection(words.pooler_output).float(), dim=-1)
        return (visual * text).sum(dim=-1).cpu().tolist()

    def features(
        self,
        source: Image.Image,
        context: Image.Image,
        question: str,
        boxes: Sequence[Box],
        *,
        semantic_only: bool = False,
    ) -> dict[str, list]:
        semantic = self.semantic_scores(context, question, boxes)
        if semantic_only:
            return {"semantic": semantic, "features": [[] for _ in boxes]}
        if source.mode != "RGB":
            raise ValueError("Selector requires an RGB source image")
        best_semantic = max(semantic)
        question_features = [
            math.log1p(len(question.split())),
            *(float(bool(re.search(pattern, question, re.IGNORECASE))) for pattern in _QUESTION_PATTERNS.values()),
        ]
        scale = math.log((source.width * source.height) / (context.width * context.height))
        rows = []
        for box, similarity in zip(boxes, semantic, strict=True):
            x0, y0, x1, y1 = box
            width, height = x1 - x0, y1 - y0
            rows.append([
                similarity,
                similarity - best_semantic,
                (x0 + x1) / (2 * context.width),
                (y0 + y1) / (2 * context.height),
                width * height / (context.width * context.height),
                math.log(width / height),
                scale,
                *question_features,
                *_probe_features(source, context, box),
            ])
        return {"semantic": semantic, "features": rows}
