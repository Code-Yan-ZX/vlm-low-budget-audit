"""Pixel-domain Haar features for one low-resolution Qwen2.5 vision pass.

The extra information comes from the *source image*, resized to twice the low
resolution in each dimension.  This is not a same-low-resolution-pixels claim.
Only the patch embedding receives a residual: the native grid, token count,
vision blocks, merger, positions and language model are untouched by this module.

Packing follows Transformers 4.52 Qwen2VLImageProcessor._preprocess exactly:
reshape [gt,tp,C,gh/m,m,p,gw/m,m,p], transpose (0,3,6,4,7,2,1,5,8).
RGBA is composited onto white, matching qwen_vl_utils.vision_process.to_rgb.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from PIL import Image
import torch
from torch import nn


@dataclass(frozen=True)
class ProcessorConfig:
    patch_size: int = 14
    temporal_patch_size: int = 2
    merge_size: int = 2
    resample: int = int(Image.Resampling.BICUBIC)
    do_rescale: bool = True
    rescale_factor: float = 1.0 / 255.0
    do_normalize: bool = True
    image_mean: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
    image_std: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)

    def __post_init__(self) -> None:
        if min(self.patch_size, self.temporal_patch_size, self.merge_size) < 1:
            raise ValueError("Patch, temporal patch and merge sizes must be positive")
        if len(self.image_mean) != 3 or len(self.image_std) != 3:
            raise ValueError("RGB mean/std must each have three channels")
        if not np.isfinite((*self.image_mean, *self.image_std, self.rescale_factor)).all():
            raise ValueError("Processor normalization must be finite")
        if any(value <= 0 for value in self.image_std):
            raise ValueError("Processor standard deviations must be positive")

    @classmethod
    def from_processor(cls, processor: Any) -> "ProcessorConfig":
        """Accept the image processor or an AutoProcessor containing it."""
        obj = getattr(processor, "image_processor", processor)
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, Mapping):
            source = obj
        else:
            source = {name: getattr(obj, name) for name in cls.__dataclass_fields__ if hasattr(obj, name)}
        defaults = cls()
        values = {name: source.get(name, getattr(defaults, name)) for name in cls.__dataclass_fields__}
        for name in ("image_mean", "image_std"):
            value = values[name]
            values[name] = tuple(float(x) for x in value) if np.ndim(value) else (float(value),) * 3
        values["resample"] = int(values["resample"])
        return cls(**values)

    @property
    def raw_patch_dim(self) -> int:
        return 3 * self.temporal_patch_size * self.patch_size**2


@dataclass(frozen=True)
class PreparedBands:
    values: torch.Tensor
    grid_thw: tuple[int, int, int]
    metadata: dict[str, Any]


def _single_grid(grid_thw: Any, config: ProcessorConfig) -> tuple[int, int, int]:
    if isinstance(grid_thw, torch.Tensor):
        array = grid_thw.detach().cpu().numpy()
    else:
        array = np.asarray(grid_thw)
    if array.shape == (1, 3):
        array = array[0]
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError("Expected exactly one finite image grid [1, gh, gw]")
    if not np.equal(array, np.floor(array)).all():
        raise ValueError("Grid dimensions must be integers")
    grid = tuple(int(x) for x in array)
    if grid[0] != 1 or min(grid) < 1:
        raise ValueError("Frequency input supports one still image, grid_t=1")
    if grid[1] % config.merge_size or grid[2] % config.merge_size:
        raise ValueError("Grid must be divisible by the native spatial merge size")
    return grid


def open_rgb(image_path: str | Path) -> Image.Image:
    """Fully load an independent RGB image, preserving native RGBA white fill."""
    with Image.open(image_path) as original:
        if original.mode == "RGBA":
            result = Image.new("RGB", original.size, (255, 255, 255))
            result.paste(original, mask=original.getchannel("A"))
        else:
            result = original.convert("RGB")
        result.load()
    return result


def _normalize_rgb(image: Image.Image, config: ProcessorConfig) -> np.ndarray:
    pixels = np.asarray(image)
    # HF rescale deliberately upcasts first (NumPy type-promotion compatibility).
    if config.do_rescale:
        pixels = (pixels.astype(np.float64) * config.rescale_factor).astype(np.float32)
    elif not np.issubdtype(pixels.dtype, np.floating):
        pixels = pixels.astype(np.float32)
    if config.do_normalize:
        mean = np.asarray(config.image_mean, dtype=pixels.dtype)
        std = np.asarray(config.image_std, dtype=pixels.dtype)
        pixels = (pixels - mean) / std
    return np.ascontiguousarray(pixels.transpose(2, 0, 1), dtype=np.float32)


def haar2d(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal 2x2 Haar: LL, horizontal, vertical and diagonal details.

    H contrasts left/right columns; V contrasts top/bottom rows.  No clipping,
    absolute value, coefficient selection or centering is applied to details.
    """
    image = np.asarray(image)
    if image.ndim < 2 or image.shape[-2] % 2 or image.shape[-1] % 2:
        raise ValueError("Haar input must have even spatial dimensions")
    if not np.issubdtype(image.dtype, np.floating):
        raise TypeError("Haar input must use floating point")
    a, b = image[..., 0::2, 0::2], image[..., 0::2, 1::2]
    c, d = image[..., 1::2, 0::2], image[..., 1::2, 1::2]
    return ((a + b + c + d) * .5, (a - b + c - d) * .5,
            (a + b - c - d) * .5, (a - b - c + d) * .5)


def inverse_haar2d(ll: np.ndarray, horizontal: np.ndarray, vertical: np.ndarray,
                   diagonal: np.ndarray) -> np.ndarray:
    if not (ll.shape == horizontal.shape == vertical.shape == diagonal.shape):
        raise ValueError("All Haar components must have the same shape")
    output = np.empty((*ll.shape[:-2], ll.shape[-2] * 2, ll.shape[-1] * 2), dtype=ll.dtype)
    output[..., 0::2, 0::2] = (ll + horizontal + vertical + diagonal) * .5
    output[..., 0::2, 1::2] = (ll - horizontal + vertical - diagonal) * .5
    output[..., 1::2, 0::2] = (ll + horizontal - vertical - diagonal) * .5
    output[..., 1::2, 1::2] = (ll - horizontal - vertical + diagonal) * .5
    return output


def pack_image(image_chw: np.ndarray, grid_thw: Any,
               config: ProcessorConfig | Any = None) -> np.ndarray:
    """Pack one CHW field in the actual processor's temporal/merge order."""
    config = ProcessorConfig() if config is None else ProcessorConfig.from_processor(config)
    gt, gh, gw = _single_grid(grid_thw, config)
    p, tp, merge = config.patch_size, config.temporal_patch_size, config.merge_size
    image_chw = np.asarray(image_chw)
    if image_chw.shape != (3, gh * p, gw * p):
        raise ValueError("CHW field dimensions do not match the native image grid")
    patches = np.repeat(image_chw[np.newaxis], tp, axis=0)
    patches = patches.reshape(gt, tp, 3, gh // merge, merge, p, gw // merge, merge, p)
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(patches.reshape(gt * gh * gw, 3 * tp * p * p), dtype=np.float32)


def prepare_bands(image_path: str | Path, grid_thw: Any,
                  processor_config: ProcessorConfig | Any = None, *,
                  mode: str = "haar") -> PreparedBands:
    """Read/resize/normalize/filter/pack on CPU; shared by inference and training.

    ``haar`` samples the original at 2H x 2W and packs its three signed detail
    bands at H x W.  ``lowpass`` independently resizes the same original to
    H x W, normalizes like the processor and repeats that RGB input three times.
    Both return [gh*gw, 3*raw_patch_dim], with the *same* low-resolution grid.
    """
    config = ProcessorConfig() if processor_config is None else ProcessorConfig.from_processor(processor_config)
    grid = _single_grid(grid_thw, config)
    if mode not in {"haar", "lowpass"}:
        raise ValueError("mode must be 'haar' or 'lowpass'")
    height, width = grid[1] * config.patch_size, grid[2] * config.patch_size
    source = open_rgb(image_path)
    original_size = source.size
    factor = 2 if mode == "haar" else 1
    resized = source.resize((width * factor, height * factor), resample=config.resample)
    normalized = _normalize_rgb(resized, config)
    if mode == "haar":
        _, horizontal, vertical, diagonal = haar2d(normalized)
        fields = (horizontal, vertical, diagonal)
    else:
        fields = (normalized, normalized, normalized)
    values = np.concatenate([pack_image(field, grid, config) for field in fields], axis=1)
    if not np.isfinite(values).all():
        raise ValueError("Prepared pixel-domain features must be finite")
    metadata = {"mode": mode, "grid_thw": list(grid), "original_size_wh": list(original_size),
                "sampled_size_hw": [height * factor, width * factor],
                "low_resolution_size_hw": [height, width], "raw_patch_count": grid[1] * grid[2],
                "input_dim": int(values.shape[1]), "haar_normalization": "orthonormal_2x2_divide_by_2",
                "source_information": "original RGB; cheap prefilter, not same low-resolution pixels",
                "packing": "Qwen2VLImageProcessor transpose(0,3,6,4,7,2,1,5,8)",
                "rgba": "white composite matching qwen_vl_utils.to_rgb"}
    return PreparedBands(torch.from_numpy(values), grid, metadata)


class FrequencyAdapter(nn.Module):
    """Trainable B(A(x)) residual with zero B: exactly native at initialization."""
    def __init__(self, hidden_dim: int, input_dim: int = 3528, rank: int = 16) -> None:
        super().__init__()
        if min(hidden_dim, input_dim, rank) < 1:
            raise ValueError("Adapter dimensions and rank must be positive")
        self.hidden_dim, self.input_dim, self.rank = int(hidden_dim), int(input_dim), int(rank)
        self.down = nn.Linear(input_dim, rank, bias=False)
        self.up = nn.Linear(rank, hidden_dim, bias=False)
        nn.init.normal_(self.down.weight, std=input_dim**-.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, features: torch.Tensor, *, output_dtype: torch.dtype | None = None) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError("Adapter features must be [raw_patch_count, input_dim]")
        value = features.to(device=self.down.weight.device, dtype=self.down.weight.dtype)
        residual = self.up(self.down(value))
        return residual if output_dtype is None else residual.to(dtype=output_dtype)


@dataclass
class _Request:
    image_path: str | Path | None = None
    grid_thw: Any = None
    config: Any = None
    mode: str = "haar"
    prepared: PreparedBands | None = None
    calls: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)


class FrequencyAdapterHook:
    """Scoped hook; source preparation occurs *inside* patch_embed.forward.

    The adapter remains a separate module: callers own its optimizer/checkpoint
    and must freeze the pretrained model themselves.  Attach moves the adapter
    to the patch projection device without changing its floating point dtype.
    """
    def __init__(self, visual: nn.Module, adapter: FrequencyAdapter) -> None:
        patch_embed = visual.patch_embed
        embed_dim = getattr(patch_embed, "embed_dim", None)
        if embed_dim is None:
            embed_dim = patch_embed.proj.out_channels
        if adapter.hidden_dim != int(embed_dim):
            raise ValueError("Adapter hidden_dim must equal visual.patch_embed output dimension")
        adapter.to(device=next(patch_embed.parameters()).device)
        self.adapter = adapter
        self._request: ContextVar[_Request | None] = ContextVar(f"frequency_adapter_{id(self)}", default=None)
        self._grid_handle = visual.register_forward_pre_hook(self._visual_pre_hook, with_kwargs=True)
        self._handle = patch_embed.register_forward_hook(self._forward_hook)

    def _visual_pre_hook(self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        request = self._request.get()
        if request is None:
            return
        native_grid = kwargs.get("grid_thw", args[1] if len(args) > 1 else None)
        if native_grid is None:
            raise ValueError("Native vision forward did not supply grid_thw")
        if request.prepared is not None:
            config = ProcessorConfig() if request.config is None else ProcessorConfig.from_processor(request.config)
            if _single_grid(native_grid, config) != request.prepared.grid_thw:
                raise ValueError("Prepared training features disagree with the actual native image grid")
            return
        if request.grid_thw is None:
            request.grid_thw = native_grid
        else:
            config = ProcessorConfig() if request.config is None else ProcessorConfig.from_processor(request.config)
            if _single_grid(request.grid_thw, config) != _single_grid(native_grid, config):
                raise ValueError("Explicit preparation grid differs from the actual native vision grid")

    def _forward_hook(self, module: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        request = self._request.get()
        if request is None:
            return output
        request.calls += 1
        if request.calls != 1:
            raise RuntimeError("A frequency request must perform exactly one low-resolution patch embedding")
        prepared = request.prepared
        if prepared is None:
            if request.grid_thw is None:
                raise ValueError("The native vision grid must be observed before patch embedding")
            prepared = prepare_bands(request.image_path, request.grid_thw, request.config, mode=request.mode)
        if not isinstance(output, torch.Tensor) or output.ndim != 2:
            raise ValueError("Expected native patch_embed output [raw_patch_count, vision_hidden]")
        if output.shape != (prepared.values.shape[0], self.adapter.hidden_dim):
            raise ValueError("Prepared residual token count/dimension disagrees with native patch embedding")
        if self.adapter.down.weight.device != output.device:
            raise ValueError("Move the adapter to the native patch embedding device before forwarding")
        request.diagnostics.update(prepared.metadata)
        request.diagnostics.update(patch_embed_calls=request.calls, output_dtype=str(output.dtype),
                                   output_shape=list(output.shape), adapter_rank=self.adapter.rank)
        return output + self.adapter(prepared.values, output_dtype=output.dtype)

    @contextlib.contextmanager
    def _activate(self, request: _Request) -> Iterator[dict[str, Any]]:
        if self._request.get() is not None:
            raise RuntimeError("Nested frequency requests are unsupported")
        token = self._request.set(request)
        try:
            yield request.diagnostics
            if request.calls != 1:
                raise RuntimeError("Frequency request did not run exactly one native patch embedding")
        finally:
            self._request.reset(token)

    def activate(self, image_path: str | Path, grid_thw: Any = None, processor_config: Any = None,
                 *, mode: str = "haar") -> contextlib.AbstractContextManager:
        return self._activate(_Request(image_path=image_path, grid_thw=grid_thw,
                                       config=processor_config, mode=mode))

    def activate_prepared(self, prepared: PreparedBands) -> contextlib.AbstractContextManager:
        """Training-only convenience; inference cost must use activate(path,...)."""
        return self._activate(_Request(prepared=prepared))

    def remove(self) -> None:
        self._handle.remove()
        self._grid_handle.remove()


def attach_frequency_adapter(visual: nn.Module, adapter: FrequencyAdapter) -> FrequencyAdapterHook:
    return FrequencyAdapterHook(visual, adapter)
