"""Byte-capped exact-grid image prefixes for serial requests on pinned Qwen2.5."""

from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import prod
from threading import get_ident
from unittest.mock import patch

import torch

from scripts.rres_budget_replay.shared_cache import rgb_signature


@dataclass(frozen=True)
class Prefix:
    identity: tuple
    ids: torch.Tensor
    position_ids: torch.Tensor
    rope_delta: torch.Tensor
    layers: tuple
    bytes: int


class ImagePrefixCache:
    def __init__(self, engine, *, max_grids=1, byte_budget=None):
        if max_grids < 1 or (byte_budget is not None and byte_budget < 0):
            raise ValueError("The image-prefix capacity must be nonnegative and have at least one slot")
        self.engine = engine
        self.model = engine.model
        self.core = self.model.model
        self.entries = OrderedDict()
        self.max_grids = max_grids
        self.byte_budget = byte_budget
        self.owner = None
        self.open = False
        self.peak_bytes = 0

    @property
    def entry(self):
        return next(reversed(self.entries.values()), None)

    @property
    def retained_bytes(self):
        return sum(entry.bytes for entry in self.entries.values())

    def has_grid(self, grid):
        return any(entry.identity[1] == tuple(grid) for entry in self.entries.values())

    def clear(self):
        self.entries.clear()

    def store(self, entry):
        budget = self.byte_budget
        if budget is not None and entry.bytes > budget:
            return
        self.entries.pop(entry.identity, None)
        while len(self.entries) >= self.max_grids or (budget is not None and self.retained_bytes + entry.bytes > budget):
            self.entries.popitem(last=False)
        self.entries[entry.identity] = entry
        self.peak_bytes = max(self.peak_bytes, self.retained_bytes)

    def __enter__(self):
        if self.owner is not None:
            raise RuntimeError("The image prefix belongs to one active serial session")
        self.owner, self.peak_bytes = get_ident(), 0
        return self

    def __exit__(self, *_):
        self.clear()
        self.owner = None

    def packet(self, inputs, rgb):
        ids, grid, mask = (inputs[name] for name in ("input_ids", "image_grid_thw", "attention_mask"))
        pixels = inputs["pixel_values"]
        if (ids.shape[0] != 1 or grid.shape != (1, 3) or mask.shape != ids.shape
                or not bool(mask.all()) or inputs.get("pixel_values_videos") is not None):
            raise ValueError("Expected one unpadded image-first native question")
        geom = tuple(grid[0].tolist())
        cfg = self.model.config
        endings = (ids[0] == cfg.vision_end_token_id).nonzero().flatten()
        starts = (ids[0] == cfg.vision_start_token_id).nonzero().flatten()
        merged = prod(geom) // cfg.vision_config.spatial_merge_size**2
        if (len(endings) != 1 or len(starts) != 1 or geom[0] != 1
                or pixels.shape[0] != prod(geom) or int((ids == cfg.image_token_id).sum()) != merged):
            raise ValueError("The native vision prefix and processor geometry disagree")
        stop, start = int(endings[0]) + 1, int(starts[0])
        if not 0 < start < stop < ids.shape[-1] or stop - start != merged + 2:
            raise ValueError("The reusable span must stop before the question tokens")
        pos, delta = self.core.get_rope_index(ids, grid, None, None, mask)
        indices = torch.arange(stop, ids.shape[1], device=ids.device)
        if not torch.equal(pos[..., stop:], (indices[None, None, :] + delta).expand_as(pos[..., stop:])):
            raise ValueError("The suffix is not strictly stock text positions at the expected MRoPE offset")
        return (rgb, geom, tuple(pixels.shape), str(pixels.dtype), str(pixels.device)), stop, pos, delta

    @contextmanager
    def request(self, *, keep_for_next):
        if self.owner != get_ident() or self.open:
            raise RuntimeError("Requests must execute serially inside their owning prefix scope")
        self.open = True
        trace = {"prefix_hit": False, "cache_hit": False, "vision_encoder_calls": 0, "image_feature_calls": 0}
        original_process = self.engine.process_vision_info
        original_generate = self.model.generate
        previous_delta = self.core.rope_deltas

        def process(inputs):
            images, videos = original_process(inputs)
            if not images or len(images) != 1 or videos or "rgb_sha256" in trace:
                raise ValueError("One real RGB must be processed per request")
            trace["rgb_sha256"] = rgb_signature(images[0])
            return images, videos

        def generate(**inputs):
            if torch.is_grad_enabled() or "past_key_values" in inputs or "actual_grid" in trace:
                raise RuntimeError("Expected one isolated inference-mode generation request")
            key, stop, pos, delta = self.packet(inputs, trace["rgb_sha256"])
            ids = inputs["input_ids"]
            first = self.entries.get(key)
            hit = (first is not None and torch.equal(first.ids, ids[..., :stop])
                   and torch.equal(first.position_ids, pos[..., :stop]) and torch.equal(first.rope_delta, delta))
            if not hit:
                self.entries.pop(key, None)
                if self.max_grids == 1:
                    self.clear()
            trace.update(prefix_hit=hit, cache_hit=hit, actual_grid=list(key[1]), prefix_tokens=stop,
                         prefill_tokens=ids.shape[-1] - (stop if hit else 0), exact_prefill_positions=False)
            captured = None
            visual_calls = 0
            prefills = 0

            def vision(_module, _args):
                nonlocal visual_calls
                visual_calls += 1

            def prefill(_module, _args, kw):
                nonlocal prefills
                prefills += 1
                if prefills != 1:
                    return
                start = stop if hit else 0
                cache = kw.get("past_key_values")
                length = cache.get_seq_length() if cache is not None else 0
                expected_indices = torch.arange(start, ids.shape[1], device=ids.device)
                if (length != start or not torch.equal(kw["cache_position"], expected_indices)
                        or not torch.equal(kw["position_ids"], pos[..., start:])
                        or kw["inputs_embeds"].shape[1] != len(expected_indices)):
                    raise RuntimeError("A warm language suffix escaped its absolute position and cache boundary")
                trace["exact_prefill_positions"] = True

            def postfill(_module, _args, output):
                nonlocal captured
                if prefills != 1 or hit or not keep_for_next:
                    return
                layers = tuple(tuple(t[..., :stop, :].detach().clone() for t in layer)
                               for layer in output.past_key_values.to_legacy_cache())
                size = sum(t.numel() * t.element_size() for layer in layers for t in layer)
                if len(layers) != len(self.core.language_model.layers) or any(
                        t.shape[-2] != stop or t.dtype != torch.bfloat16 for layer in layers for t in layer):
                    raise RuntimeError("The retained KV contains extra text or does not have native BF16 storage")
                captured = Prefix(key, ids[..., :stop].clone(), pos[..., :stop].clone(), delta.clone(), layers, size)

            if hit:
                from transformers.cache_utils import DynamicCache

                # DynamicCache owns fresh Python lists. In the pinned runtime, appends
                # replace each tensor with torch.cat and never mutate the donor storage.
                inputs["past_key_values"] = DynamicCache.from_legacy_cache(first.layers)
                self.core.rope_deltas = delta
            language = self.core.language_model
            with ExitStack() as hooks:
                hooks.enter_context(self.core.visual.register_forward_pre_hook(vision))
                hooks.enter_context(language.register_forward_pre_hook(prefill, with_kwargs=True))
                hooks.enter_context(language.register_forward_hook(postfill))
                result = original_generate(**inputs)
            if visual_calls != int(not hit) or not trace["exact_prefill_positions"]:
                raise RuntimeError("A prefix hit still encoded the image or bypassed prefill qualification")
            if not hit and keep_for_next and captured is None:
                raise RuntimeError("Failed to capture the cold prefix")
            if not keep_for_next:
                self.clear()
            elif hit:
                self.entries.move_to_end(key)
            else:
                self.store(captured)
            trace.update(vision_encoder_calls=visual_calls, image_feature_calls=visual_calls,
                         resident_prefix_bytes=self.retained_bytes, peak_prefix_bytes=self.peak_bytes,
                         resident_grids=[list(entry.identity[1]) for entry in self.entries.values()])
            return result

        try:
            with patch.object(self.engine, "process_vision_info", process), patch.object(self.model, "generate", generate):
                yield trace
            if not trace.get("exact_prefill_positions"):
                raise RuntimeError("No qualified native prefilling was observed")
        finally:
            self.core.rope_deltas = previous_delta
            self.open = False
