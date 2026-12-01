"""Question-conditioned pooling of the same signal used by global resolution routing."""

from __future__ import annotations

import math
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image


GRID_STEP = 28
GENERIC_QUESTION = "text in this image"
_READING = re.compile(r"\b(?:says?|reads?|written|writes?|writing|printed|shows?|text|"
                      r"words?|letters?|spell(?:ed)?|brand|name|numbers?|digits?|year|date|price)\b", re.I)
_LOCATION = re.compile(r"\b(?:left|right|top|bottom|upper|lower|center|middle|next to|"
                       r"above|below|behind|front|corner|side)\b", re.I)
_CLIP_REPOSITORY = "models--openai--clip-vit-large-patch14-336"
_CLIP_CONFIG = "ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
_CLIP_WEIGHTS = "55ac000197133e202aa4e8bafcd01bf5a7da6e49"
_CLIP_METADATA = ("config.json", "tokenizer.json", "tokenizer_config.json",
                  "special_tokens_map.json", "vocab.json", "merges.txt")

Box = tuple[int, int, int, int]


def selector_dependency_files() -> tuple[Path, ...]:
    """Resolve pinned assets without importing Transformers before the VLM engine."""
    from huggingface_hub.constants import HF_HUB_CACHE

    root = Path(HF_HUB_CACHE) / _CLIP_REPOSITORY / "snapshots"
    return (*(root / _CLIP_CONFIG / name for name in _CLIP_METADATA),
            root / _CLIP_WEIGHTS / "model.safetensors")


def question_score(question: str) -> int:
    """Rank questions with an explicit reading cue and a location cue highest."""
    reading = _READING.search(question) is not None
    location = _LOCATION.search(question) is not None
    return 2 * reading + location


def window_boxes(low_wh: tuple[int, int]) -> list[Box]:
    """Cover the low-resolution canvas with nine equal-sized overlapping windows."""
    width, height = low_wh
    extents = []
    starts = []
    for size in (width, height):
        extent = math.ceil(size * 0.4)
        end = size - extent
        extents.append(extent)
        starts.append((0, end // 2, end))
    window_width, window_height = extents
    return [(x, y, x + window_width, y + window_height) for y in starts[1] for x in starts[0]]


def _residual(source: Image.Image, low_wh: tuple[int, int], high_wh: tuple[int, int]) -> np.ndarray:
    for size in (low_wh, high_wh):
        if len(size) != 2 or any(dimension < GRID_STEP or dimension % GRID_STEP for dimension in size):
            raise ValueError(f"Expected positive native {GRID_STEP}-pixel image grid, got {size}")
    luma = source.convert("L")
    low = luma.resize(low_wh, Image.Resampling.BICUBIC)
    large = luma.resize(high_wh, Image.Resampling.BICUBIC)
    upscaled = low.resize(high_wh, Image.Resampling.BICUBIC)
    delta = np.abs(np.asarray(large, dtype=np.int16) - np.asarray(upscaled, dtype=np.int16))
    columns, rows = (side // GRID_STEP for side in high_wh)
    return delta.reshape(rows, GRID_STEP, columns, GRID_STEP).mean(axis=(1, 3))


def top_tail(tile_mae: np.ndarray) -> float:
    """Mean of the ceil(10%) highest tile errors, in 8-bit luma levels."""
    values = tile_mae.reshape(-1)
    count = math.ceil(0.10 * values.size)
    return float(np.partition(values, values.size - count)[-count:].mean())


def _tile_indices(origin: int, end: int, source_extent: int, count: int) -> np.ndarray:
    centers = (np.arange(count) + 0.5) * (source_extent / count)
    indices = np.flatnonzero((centers >= origin) & (centers < end))
    if not indices.size:
        # A native axis can have just one tile. Use the nearest center in that case.
        indices = np.array([abs(centers - (origin + end) / 2).argmin()])
    return indices


def roi_tiles(tile_mae: np.ndarray, box: Box, low_wh: tuple[int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    rows, columns = tile_mae.shape
    row_indices = _tile_indices(y0, y1, low_wh[1], rows)
    column_indices = _tile_indices(x0, x1, low_wh[0], columns)
    return tile_mae[np.ix_(row_indices, column_indices)]


def pixel_scores(source: Image.Image, low_wh: tuple[int, int], high_wh: tuple[int, int]) -> dict:
    """Run the matched global arm with no question or auxiliary encoder."""
    started = time.perf_counter()
    tiles = _residual(source, tuple(low_wh), tuple(high_wh))
    score = top_tail(tiles)
    return {"global_score": score, "tile_grid_hw": list(tiles.shape),
            "tile_mae": tiles.tolist(), "timing_ms": {"pixel": (time.perf_counter() - started) * 1000}}


class Selector:
    """Use the frozen 112-pixel CLIP crop encoder and scored query or sham text."""

    def __init__(self, device):
        # Import after Engine installs the pinned HAWK Transformers runtime.
        import torch
        from scripts.rres_region_retrieval import selector as clip

        if tuple(clip.selector_dependency_files()) != selector_dependency_files():
            raise RuntimeError("Routing and retrieval selectors resolved different CLIP assets")
        self._clip = clip.Selector(device)
        self._letterbox = clip._letterbox
        self._torch = torch

    def semantic_scores(self, low: Image.Image, boxes: list[Box], questions: list[str]) -> np.ndarray:
        torch, clip = self._torch, self._clip
        with torch.inference_mode():
            crop_pixels = np.stack([self._letterbox(low.crop(box)) for box in boxes])
            pixels = torch.from_numpy(crop_pixels).to(clip.device)
            pixels = ((pixels - clip.mean) / clip.std).to(clip.dtype)
            images = clip.model.vision_model(pixel_values=pixels, interpolate_pos_encoding=True)
            image_features = torch.nn.functional.normalize(clip.model.visual_projection(images.pooler_output).float(), dim=-1)
            rows = []
            for question in questions:
                # Real query embeddings and similarities are independent of whether
                # the sham is requested, including input sequence padding and kernel shape.
                tokens = clip.tokenizer(question, truncation=True, return_tensors="pt",
                                        max_length=clip.model.config.text_config.max_position_embeddings).to(clip.device)
                words = clip.model.text_model(**tokens)
                text_features = torch.nn.functional.normalize(
                    clip.model.text_projection(words.pooler_output).float(), dim=-1)
                rows.append((text_features * image_features).sum(dim=-1))
            return torch.stack(rows).cpu().numpy()

    def select(self, source: Image.Image, low_wh: tuple[int, int], high_wh: tuple[int, int],
               question: str, *, mismatched_question: str | None = None) -> dict:
        """Compute local/global scores on one shared tile map and bounded crop bank."""
        if source.mode != "RGB":
            raise ValueError("Routing requires the stock RGB-converted source image")
        started = time.perf_counter()
        low_wh, high_wh = tuple(low_wh), tuple(high_wh)
        tiles = _residual(source, low_wh, high_wh)
        pixel_finished = time.perf_counter()
        low = source.resize(low_wh, Image.Resampling.BICUBIC)
        boxes = window_boxes(low_wh)
        queries = [question] if mismatched_question is None else [question, mismatched_question]
        similarities = self.semantic_scores(low, boxes, queries)
        if similarities.shape != (len(queries), len(boxes)) or not np.isfinite(similarities).all():
            raise ValueError("Expected finite CLIP similarities for every query/window")
        semantic_finished = time.perf_counter()
        selected = int(similarities[0].argmax())
        selected_tiles = roi_tiles(tiles, boxes[selected], low_wh)
        result = {
            "global_score": top_tail(tiles), "local_score": top_tail(selected_tiles),
            "question_score": question_score(question), "box": list(boxes[selected]), "box_index": selected,
            "window_boxes": [list(box) for box in boxes], "tile_grid_hw": list(tiles.shape),
            "local_tile_count": int(selected_tiles.size), "semantic_scores": similarities[0].tolist(),
        }
        if mismatched_question is not None:
            control = int(similarities[1].argmax())
            control_tiles = roi_tiles(tiles, boxes[control], low_wh)
            result.update(control_score=top_tail(control_tiles), control_box=list(boxes[control]),
                          control_box_index=control, control_tile_count=int(control_tiles.size),
                          control_semantic_scores=similarities[1].tolist(), control_question=mismatched_question)
        finished = time.perf_counter()
        result["timing_ms"] = {"pixel": (pixel_finished - started) * 1000,
                               "semantic": (semantic_finished - pixel_finished) * 1000,
                               "pool": (finished - semantic_finished) * 1000,
                               "total": (finished - started) * 1000}
        return result
