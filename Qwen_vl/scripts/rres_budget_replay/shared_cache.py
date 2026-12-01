"""Pair-local visual embedding reuse through the stock Qwen2.5 image interface."""
from contextlib import contextmanager
from hashlib import sha256
from math import prod
from pathlib import Path
from struct import pack
from threading import Lock, get_ident
from time import perf_counter
from unittest.mock import patch
from weakref import WeakSet

import torch


_claimed_models = WeakSet()
_claim_lock = Lock()


def rgb_signature(image):
    if image.mode != "RGB":
        raise ValueError("Expected one actual stock RGB processor image")
    digest = sha256(pack(">II", *image.size))
    digest.update(image.tobytes())
    return digest.hexdigest()


class PairVisualCache:
    """Keep model-local features for at most two sequential standalone requests."""

    def __init__(self, engine):
        self.engine = engine
        self.core = engine.model.model
        self.entries = {}
        self.owner = None
        self.request_open = False
        self.requests = 0
        self.peak_bytes = 0

    def __enter__(self):
        with _claim_lock:
            if self.core in _claimed_models or self.owner is not None:
                raise RuntimeError("A Qwen model may serve only one serial image pair at a time")
            _claimed_models.add(self.core)
            self.owner = get_ident()
            self.requests = 0
            self.peak_bytes = 0
        return self

    def __exit__(self, _type, _error, _traceback):
        self.entries.clear()
        with _claim_lock:
            _claimed_models.remove(self.core)
            self.owner = None

    @contextmanager
    def request(self, *, keep_for_next):
        if self.owner != get_ident() or self.request_open or self.requests >= 2:
            raise RuntimeError("The pair cache requires at most two serial requests from its owning thread")
        self.request_open = True
        self.requests += 1
        original_get_features = self.core.get_image_features
        original_process = self.engine.process_vision_info
        trace = {"image_feature_calls": 0, "vision_encoder_calls": 0, "cache_hit": False}

        def process(batch):
            if self.owner != get_ident() or "rgb_sha256" in trace:
                raise RuntimeError("The image pair uses one processor image per request on its owning thread")
            images, videos = original_process(batch)
            if images is None or len(images) != 1 or videos:
                raise ValueError("Pair visual reuse expects one image and no videos")
            trace["rgb_sha256"] = rgb_signature(images[0])
            return images, videos

        def image_features(pixel_values, image_grid_thw=None):
            if (self.owner != get_ident() or trace["image_feature_calls"] or "rgb_sha256" not in trace
                    or image_grid_thw is None or image_grid_thw.shape != (1, 3) or torch.is_grad_enabled()):
                raise RuntimeError("Expected one native image feature request under serial inference")
            grid = tuple(image_grid_thw[0].tolist())
            time, height, width = grid
            cell = self.core.config.vision_config.spatial_merge_size
            if (time != 1 or min(height, width) < cell or height % cell or width % cell
                    or pixel_values.ndim != 2 or pixel_values.shape[0] != prod(grid)):
                raise ValueError("Actual image grid and packed patch rows do not match")
            key = (trace["rgb_sha256"], grid, tuple(pixel_values.shape), pixel_values.device, pixel_values.dtype)
            feature = self.entries.get(key)
            trace.update(image_feature_calls=1, actual_grid=list(grid), cache_hit=feature is not None)
            if feature is None:
                feature = original_get_features(pixel_values, image_grid_thw)
                trace["vision_encoder_calls"] = 1
                if feature.ndim != 2 or feature.shape[0] != prod(grid) // (cell**2):
                    raise ValueError("Expected the native post-merger image embeddings")
            if keep_for_next:
                self.entries[key] = feature.detach()
                self.peak_bytes = max(self.peak_bytes, sum(t.numel() * t.element_size() for t in self.entries.values()))
            else:
                self.entries.pop(key, None)
            trace.update(embedding_shape=list(feature.shape), embedding_dtype=str(feature.dtype),
                         embedding_bytes=feature.numel() * feature.element_size())
            return feature

        try:
            with patch.object(self.engine, "process_vision_info", new=process), \
                    patch.object(self.core, "get_image_features", new=image_features):
                yield trace
        finally:
            self.request_open = False
        if trace["image_feature_calls"] != 1:
            raise RuntimeError("Stock Qwen did not consume precisely one image feature request")


def answer_pair(engine, plan):
    """Measure both standalone Engine.answer calls with an initially cold visual cache.

    The callable plan is evaluated inside the clock. It returns two dictionaries
    for the same original image, each with image_path, prompt, options, and whether
    the first request should retain its image embeddings for the second.
    """
    engine._sync()
    started = perf_counter()
    requests = list(plan())
    if len(requests) != 2 or len({Path(request["image_path"]).resolve() for request in requests}) != 1:
        raise ValueError("Exactly two previously known prompts for the same source image are required")
    if requests[1]["keep_for_next"]:
        raise ValueError("The final request may never retain visual features beyond its pair")
    results = []
    with PairVisualCache(engine) as cache:
        for request in requests:
            with cache.request(keep_for_next=request["keep_for_next"]) as trace:
                result = engine.answer(request["image_path"], request["prompt"], **request["options"])
            if result["status"] != "complete" or result["deadline_exceeded_on_return"]:
                raise RuntimeError("A standalone generation failed within the image pair")
            results.append({"request": result, "cache": trace, "answer_ready_seconds": perf_counter() - started})
    engine._sync()
    return {"requests": results, "pair_elapsed_seconds": perf_counter() - started,
            "peak_cached_bytes": cache.peak_bytes,
            "vision_encoder_calls": sum(item["cache"]["vision_encoder_calls"] for item in results),
            "peak_allocated_bytes": max(item["request"]["peak_allocated_bytes"] for item in results)}
