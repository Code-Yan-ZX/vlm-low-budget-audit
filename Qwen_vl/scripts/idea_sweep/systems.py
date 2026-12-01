"""Executable system experiments 25--30; importing this module runs no model.

Image variants are real pixel crops, not subsets of full-image ViT features.
Depth compression explicitly labels offline selection costs and answer access.
The visual cache never stores a prompt, prefill state, or language-model KV.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CropVariant:
    images: tuple[Image.Image, ...]
    metadata: dict[str, Any]


def _grid(grid: Sequence[int]) -> tuple[int, int]:
    if len(grid) != 2 or any(isinstance(x, bool) or int(x) != x or x <= 0 for x in grid):
        raise ValueError("Grid must be two positive integer merged-token counts (height, width)")
    return int(grid[0]), int(grid[1])


def _crop_box(image: Image.Image, box, normalized: bool) -> tuple[int, int, int, int]:
    if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        raise ValueError("Expected finite xyxy box")
    x0, y0, x1, y1 = map(float, box)
    if normalized:
        x0, x1 = x0 * image.width, x1 * image.width
        y0, y1 = y0 * image.height, y1 * image.height
    if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
        raise ValueError("Crop must be nonempty and inside the source image")
    return math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)


def _render_view(image, box, grid, merge_pixels, name):
    """Letterbox one source crop, with exact invertible content coordinates."""
    gh, gw = _grid(grid)
    ow, oh = gw * merge_pixels, gh * merge_pixels
    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    scale = min(ow / cw, oh / ch)
    rw, rh = max(1, min(ow, round(cw * scale))), max(1, min(oh, round(ch * scale)))
    left, top = (ow - rw) // 2, (oh - rh) // 2
    crop = image.crop(box).resize((rw, rh), Image.Resampling.BICUBIC)
    result = Image.new("RGB", (ow, oh), (127, 127, 127))
    result.paste(crop, (left, top))
    # Pixel-edge convention: source_x = ax * output_x + bx, inside content_box.
    ax, ay = cw / rw, ch / rh
    meta = dict(name=name, source_box_xyxy=list(box), source_size_wh=list(image.size),
                output_size_wh=[ow, oh], merged_grid_hw=[gh, gw], visual_tokens=gh * gw,
                content_box_xyxy=[left, top, left + rw, top + rh],
                output_to_source_affine=[[ax, 0.0, x0 - ax * left],
                                         [0.0, ay, y0 - ay * top]],
                coordinate_convention="pixel_edges; affine valid inside content_box only")
    return result, meta


def build_crop_variants(image: Image.Image, box_xyxy, *, detail_grid=(12, 16),
                        global_grid=(8, 8), single_grid=(16, 16), halo_fraction=0.15,
                        normalized=False, merge_pixels=32) -> dict[str, CropVariant]:
    """Real crop/halo and global+crop views, all with an equal total token budget.

    The consumer MUST preserve each image's output dimensions in its processor.
    NativeEngine's existing square wrapper cannot be used unchanged for mixed
    views. Metadata declares expected tokens so its adapter can enforce them.
    ``halo_fraction`` expands each side by that fraction of the original box.
    """
    if not isinstance(image, Image.Image) or image.width <= 0 or image.height <= 0:
        raise ValueError("A nonempty PIL image is required")
    if not math.isfinite(halo_fraction) or halo_fraction < 0:
        raise ValueError("halo_fraction must be finite and nonnegative")
    if isinstance(merge_pixels, bool) or int(merge_pixels) != merge_pixels or merge_pixels <= 0:
        raise ValueError("merge_pixels must be a positive integer")
    detail_grid, global_grid, single_grid = map(_grid, (detail_grid, global_grid, single_grid))
    budget = math.prod(single_grid)
    if math.prod(detail_grid) + math.prod(global_grid) != budget:
        raise ValueError("Single and mixed views must have identical total visual-token budgets")
    image = image.convert("RGB")
    box = _crop_box(image, box_xyxy, normalized)
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * halo_fraction, (y1 - y0) * halo_fraction
    halo = (max(0, math.floor(x0 - dx)), max(0, math.floor(y0 - dy)),
            min(image.width, math.ceil(x1 + dx)), min(image.height, math.ceil(y1 + dy)))
    whole = (0, 0, image.width, image.height)
    specs = {
        "crop": [("detail", box, single_grid)],
        "halo": [("detail_halo", halo, single_grid)],
        "global_plus_crop": [("global", whole, global_grid), ("detail", box, detail_grid)],
        "global_plus_halo": [("global", whole, global_grid), ("detail_halo", halo, detail_grid)],
    }
    out = {}
    for name, views in specs.items():
        rendered = [_render_view(image, b, g, int(merge_pixels), label) for label, b, g in views]
        out[name] = CropVariant(tuple(v[0] for v in rendered), dict(
            action=name, total_visual_tokens=budget, views=[v[1] for v in rendered],
            original_box_xyxy=list(box), halo_box_xyxy=list(halo),
            requires_dimension_preserving_processor=True,
            requires_multi_image_visual_slot_handling=len(rendered) > 1,
            pixel_crop_before_encoder=True, full_image_features_reused=False))
    return out


@dataclass(frozen=True)
class BudgetPlan:
    actions: tuple[str, ...]
    counts: dict[str, int]
    batches: dict[str, tuple[int, ...]]
    cost_ms: float
    utility: float


def _batch_partitions(table: Mapping[int, float], n: int):
    if not table:
        raise ValueError("Every action requires measured batch costs")
    costs = {}
    for size, cost in table.items():
        if isinstance(size, bool) or int(size) != size or size <= 0:
            raise ValueError("Measured batch sizes must be positive integers")
        if not math.isfinite(float(cost)) or cost <= 0:
            raise ValueError("Measured batch costs must be positive finite milliseconds")
        costs[int(size)] = float(cost)
    best = [(0.0, ())] + [(math.inf, ()) for _ in range(n)]
    for count in range(1, n + 1):
        choices = [(best[count - size][0] + cost, best[count - size][1] + (size,))
                   for size, cost in sorted(costs.items()) if size <= count]
        if choices:
            best[count] = min(choices)
    return best


def allocate_batch_budget(utilities: Sequence[Mapping[str, float]],
                          measured_costs: Mapping[str, Mapping[int, float]],
                          budget_ms: float, *, max_states=250000) -> BudgetPlan:
    """Exact count-state DP with nonlinear, measured per-action batch costs.

    Utilities must be predictions from a frozen policy, or the result must be
    labelled an oracle. Different actions execute serially; costs must include
    whatever stages are being budgeted. No unmeasured batch size is inferred.
    """
    if not math.isfinite(float(budget_ms)) or budget_ms < 0:
        raise ValueError("budget_ms must be finite and nonnegative")
    names = tuple(sorted(measured_costs))
    if not names:
        raise ValueError("No measured actions")
    n = len(utilities)
    tables = [_batch_partitions(measured_costs[a], n) for a in names]
    states = {(0,) * len(names): (0.0, ())}
    for row in utilities:
        if not row or any(a not in measured_costs for a in row):
            raise ValueError("Each query needs known available actions")
        if not all(math.isfinite(float(v)) for v in row.values()):
            raise ValueError("Utilities must be finite")
        updated = {}
        for counts, (value, assignment) in states.items():
            for i, action in enumerate(names):
                if action not in row:
                    continue
                c = list(counts)
                c[i] += 1
                key, candidate = tuple(c), (value + float(row[action]), assignment + (action,))
                old = updated.get(key)
                if old is None or candidate[0] > old[0] or (candidate[0] == old[0] and candidate[1] < old[1]):
                    updated[key] = candidate
        if len(updated) > max_states:
            raise ValueError("Exact budget DP exceeds max_states; reduce the request batch or action count")
        states = updated
    feasible = []
    for counts, (value, assignment) in states.items():
        cost = sum(tables[i][c][0] for i, c in enumerate(counts))
        if cost <= budget_ms + 1e-9:
            feasible.append((-value, cost, assignment, counts))
    if not feasible:
        raise ValueError("No complete assignment fits measured costs and budget")
    negative_value, cost, assignment, counts = min(feasible)
    return BudgetPlan(assignment, dict(zip(names, counts)),
                      {a: tables[i][counts[i]][1] for i, a in enumerate(names)},
                      cost, -negative_value)


@dataclass(frozen=True)
class EncodedSelection:
    V: torch.Tensor
    DS: tuple[torch.Tensor, ...]
    keep: torch.Tensor
    metadata: dict[str, Any]


def _load_m13():
    """Lazy reuse of the existing implementation, restoring import search paths."""
    root = Path(__file__).resolve().parents[2]
    previous_path = sys.path[:]
    try:
        sys.path[:0] = [str(root), str(root / "scripts" / "m13")]
        # The reused forward imports this lazily. Preload it before restoring
        # sys.path so callers need not have bootstrapped the old model package.
        importlib.import_module("model.retinagate")
        return importlib.import_module("m13_common")
    finally:
        sys.path[:] = previous_path


def _valid_indices(keep, n, device):
    keep = torch.as_tensor(keep, device=device)
    if keep.ndim != 1 or keep.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("keep must be a one-dimensional integer index vector")
    keep = keep.long().sort().values
    if keep.numel() == 0 or int(keep[0]) < 0 or int(keep[-1]) >= n or keep.unique().numel() != keep.numel():
        raise ValueError("keep must be nonempty, unique, and inside the native merged grid")
    return keep


@torch.no_grad()
def encode_at_depth(engine, prep, keep_groups, depth: int, *, mode="drop",
                    teacher_answer_dependent=True, selection_source="offline_teacher") -> EncodedSelection:
    """Encode a supplied strong keep set at depth L using M13, without a teacher call.

    This is an offline depth oracle by default. Selector/teacher runtime is not
    included and MUST NOT be presented as end-to-end deployment latency.
    """
    visual = engine.inner.visual
    if len(visual.blocks) != 27 or tuple(visual.deepstack_visual_indexes) != (8, 16, 24) or visual.spatial_merge_size != 2:
        raise ValueError("M13 wrapper requires Qwen3 27-layer, 2x2-merge, DS(8,16,24) architecture")
    if isinstance(depth, bool) or not isinstance(depth, int) or not 0 <= depth <= 27:
        raise ValueError("depth must be an integer in [0,27]")
    if mode not in ("drop", "merge"):
        raise ValueError("mode must be drop or merge")
    grid = prep["gthw"]
    if tuple(grid.shape) != (1, 3) or int(grid[0, 0]) != 1 or bool((grid[0, 1:] % 2).any()):
        raise ValueError("This wrapper supports one static image on a native even patch grid")
    n = int(grid.prod()) // 4
    if n != int(prep["n_vis"]):
        raise ValueError("Grid and visual-token counts differ")
    keep = _valid_indices(keep_groups, n, prep["pv"].device)
    m13 = _load_m13()
    V, DS = m13.depth_sparse_forward(visual, prep["pv"], grid, L=depth,
                                     keep_groups=keep, mode=mode, partner=None, timings=None)
    if V.ndim != 2 or V.shape[0] != len(keep) or len(DS) != 3 or any(d.shape != V.shape for d in DS):
        raise RuntimeError("M13 returned misaligned V/DeepStack streams")
    return EncodedSelection(V, tuple(DS), keep, dict(
        depth=depth, mode=mode, source_visual_tokens=n, kept_visual_tokens=len(keep),
        selection_source=str(selection_source), answer_in_selection=bool(teacher_answer_dependent),
        selection_cost_included=False, original_positions_preserved=True))


def prefill_depth_selection(engine, prep, selection: EncodedSelection):
    return engine.prefill(prep, None, None, selection.keep, deepstack=True, pos="mrope3d",
                          V_sel=selection.V, DS_sel=list(selection.DS))


def group_mask_to_patch_mask(group_mask, merge_size=2):
    mask = torch.as_tensor(group_mask)
    if mask.ndim != 1 or mask.dtype != torch.bool or merge_size <= 0 or int(merge_size) != merge_size:
        raise ValueError("Expected a boolean group mask and positive integer merge size")
    return mask.repeat_interleave(int(merge_size) ** 2)


def _mlp_indices(spec, n, device):
    mask = torch.as_tensor(spec, device=device)
    if mask.ndim != 1:
        raise ValueError("MLP mask/index must be one-dimensional")
    if mask.dtype == torch.bool:
        if len(mask) != n:
            raise ValueError("MLP mask length must equal the complete patch sequence")
        return mask.nonzero(as_tuple=True)[0]
    if mask.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    return _valid_indices(mask, n, device)


@contextmanager
def sparse_mlp_context(visual, masks: Mapping[int, Any]):
    """Only selected patch rows execute FFN; attention still receives every row.

    Masks address *patch* rows in native group-major order, not merged tokens.
    All-true masks call the original MLP unmodified for bitwise identity.
    This temporarily patches module instances and is not thread-safe.
    """
    missing = object()
    saved, audit = [], {}
    try:
        for layer, spec in masks.items():
            if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < len(visual.blocks):
                raise ValueError("MLP layer out of range")
            mlp = visual.blocks[layer].mlp
            if getattr(mlp, "_idea_sweep_sparse", False):
                raise ValueError("Nested sparse MLP patches are not supported")
            old_forward = mlp.__dict__.get("forward", missing)
            old_marker = mlp.__dict__.get("_idea_sweep_sparse", missing)
            original = mlp.forward
            frozen_spec = torch.as_tensor(spec).detach().clone()
            record = dict(calls=0, full_calls=0, dense_patch_rows=0, executed_patch_rows=0)
            audit[layer] = record

            def make_forward(original, frozen_spec, record):
                def forward(x, *args, **kwargs):
                    if x.ndim != 2:
                        raise ValueError("Qwen3 vision FFN must receive [patches, hidden]")
                    indices = _mlp_indices(frozen_spec, len(x), x.device)
                    record["calls"] += 1
                    record["dense_patch_rows"] += len(x)
                    record["executed_patch_rows"] += len(indices)
                    if len(indices) == len(x):
                        record["full_calls"] += 1
                        return original(x, *args, **kwargs)
                    if len(indices) == 0:
                        return torch.zeros_like(x)
                    result = original(x.index_select(0, indices), *args, **kwargs)
                    if result.shape != (len(indices), x.shape[-1]):
                        raise RuntimeError("Vision FFN must preserve hidden size")
                    return torch.zeros_like(x).index_copy(0, indices, result)
                return forward

            saved.append((mlp, old_forward, old_marker))
            mlp.forward = make_forward(original, frozen_spec, record)
            mlp._idea_sweep_sparse = True
        yield audit
    finally:
        for mlp, old_forward, old_marker in reversed(saved):
            if old_forward is missing:
                delattr(mlp, "forward")
            else:
                mlp.forward = old_forward
            if old_marker is missing:
                delattr(mlp, "_idea_sweep_sparse")
            else:
                mlp._idea_sweep_sparse = old_marker


def _tensors(value):
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (tuple, list)):
        return [t for item in value for t in _tensors(item)]
    if isinstance(value, Mapping):
        return [t for key in sorted(value) for t in _tensors(value[key])]
    raise TypeError("Unsupported vision output structure in identity gate")


@torch.no_grad()
def sparse_mlp_identity_gate(visual, pv, gthw):
    if visual.training:
        raise ValueError("Identity gate requires an eval-mode vision encoder")
    baseline = _tensors(visual(pv, grid_thw=gthw))
    mask = torch.ones(int(gthw.prod(-1).sum()), dtype=torch.bool, device=pv.device)
    with sparse_mlp_context(visual, {i: mask for i in range(len(visual.blocks))}) as audit:
        candidate = _tensors(visual(pv, grid_thw=gthw))
    passed = len(baseline) == len(candidate) and all(
        a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)
        for a, b in zip(baseline, candidate))
    if not passed:
        raise RuntimeError("Sparse-MLP all-token identity gate failed")
    return dict(passed=True, tensor_count=len(baseline), layers=audit)


def _sync_tensor(value):
    if isinstance(value, torch.Tensor) and value.device.type == "cuda":
        torch.cuda.synchronize(value.device)


def _vision_signature(prep):
    h = hashlib.sha256()
    for name in ("pv", "gthw"):
        tensor = prep[name].detach().contiguous().cpu()
        h.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}:".encode())
        h.update(tensor.view(torch.uint8).numpy().tobytes())
    h.update(str(int(prep["n_vis"])).encode())
    return h.hexdigest()


@dataclass(frozen=True)
class CachedVision:
    prep: dict[str, Any]
    V: torch.Tensor
    DS: tuple[torch.Tensor, ...]
    hit: bool
    timings: dict[str, float]


@dataclass(frozen=True)
class _FeatureEntry:
    signature: str
    engine_id: int
    V: torch.Tensor
    DS: tuple[torch.Tensor, ...]


class VisualFeatureCache:
    """Bounded, per-model cache; frozen model parameters are a caller contract.

    The explicit key should include source-image identity and preprocessing
    configuration. Actual pixel tensors are hashed too, so stale keys fail
    instead of silently reusing features for another image. Returned feature
    tensors are borrowed read-only. CPU hashing and transfers are timed.
    """
    def __init__(self, max_entries=4):
        if isinstance(max_entries, bool) or int(max_entries) != max_entries or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        self.max_entries = int(max_entries)
        self._entries: OrderedDict[Any, _FeatureEntry] = OrderedDict()
        self._timings: list[dict[str, float]] = []
        self._answers: list[dict[str, float]] = []

    def clear(self):
        self._entries.clear()

    @torch.no_grad()
    def prepare(self, engine, message, dataset, cache_key) -> CachedVision:
        start = time.perf_counter()
        prep = engine.prepare(message, dataset)
        if not prep.get("has_image", True) or prep.get("pv") is None:
            raise ValueError("Visual caching requires image inputs")
        _sync_tensor(prep["pv"])
        prepared = time.perf_counter()
        signature = _vision_signature(prep)
        entry = self._entries.get(cache_key)
        hit = entry is not None
        if hit and (entry.signature != signature or entry.engine_id != id(engine)):
            raise ValueError("Cache key reused for different visual inputs or another engine")
        lookup_done = time.perf_counter()
        if not hit:
            V, DS = engine.encode(prep)
            if V.ndim != 2 or V.shape[0] != prep["n_vis"] or len(DS) != 3 or any(d.shape != V.shape for d in DS):
                raise RuntimeError("Cannot cache unaligned V/DeepStack features")
            entry = _FeatureEntry(signature, id(engine), V.detach(), tuple(d.detach() for d in DS))
            self._entries[cache_key] = entry
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        self._entries.move_to_end(cache_key)
        _sync_tensor(entry.V)
        end = time.perf_counter()
        timings = dict(prepare_ms=(prepared - start) * 1000,
                       cache_validation_ms=(lookup_done - prepared) * 1000,
                       encode_or_fetch_ms=(end - lookup_done) * 1000,
                       total_ms=(end - start) * 1000, cache_hit=float(hit))
        self._timings.append(timings)
        return CachedVision(prep, entry.V, entry.DS, hit, timings)

    def summary(self):
        n = len(self._timings)
        result = dict(requests=n, hits=sum(int(t["cache_hit"]) for t in self._timings),
                      stored_images=len(self._entries), language_kv_cached=False,
                      scope="fresh preprocessing and visual encode/cache validation")
        for key in ("prepare_ms", "cache_validation_ms", "encode_or_fetch_ms", "total_ms"):
            total = sum(t[key] for t in self._timings)
            result[key] = total
            result["amortized_" + key] = total / n if n else None
        if self._answers:
            result["complete_requests"] = len(self._answers)
            result["amortized_complete_ms"] = sum(t["total_ms"] for t in self._answers) / len(self._answers)
        return result


@torch.no_grad()
def run_cached_question(cache, engine, message, dataset, cache_key, *, selector=None, max_new_tokens=128):
    """Fresh question-specific prefill and decode; never store their state."""
    start = time.perf_counter()
    item = cache.prepare(engine, message, dataset, cache_key)
    keep = None if selector is None else selector(item)
    _sync_tensor(item.V)
    prefill_start = time.perf_counter()
    state = engine.prefill(item.prep, item.V, list(item.DS), keep, deepstack=True, pos="mrope3d")
    _sync_tensor(item.V)
    decode_start = time.perf_counter()
    token_ids, prediction = engine.decode(state, max_new_tokens)
    _sync_tensor(item.V)
    end = time.perf_counter()
    timings = dict(item.timings, prefill_ms=(decode_start - prefill_start) * 1000,
                   decode_ms=(end - decode_start) * 1000, total_ms=(end - start) * 1000)
    cache._answers.append(timings)
    return dict(prediction=prediction, token_ids=token_ids, cache_hit=item.hit, timings=timings,
                fresh_prefill=True, language_kv_cached=False)


class RepairBreakRouter(nn.Module):
    """Predict expected repair magnitude and break magnitude from answer-free features."""
    def __init__(self, feature_dim: int, hidden_dim=32):
        super().__init__()
        if feature_dim <= 0 or hidden_dim <= 0:
            raise ValueError("Router dimensions must be positive")
        self.network = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.GELU(),
                                     nn.Linear(hidden_dim, 2))

    def forward(self, features):
        return self.network(features)


def router_targets(base_score, repair_score):
    base_score, repair_score = torch.broadcast_tensors(torch.as_tensor(base_score), torch.as_tensor(repair_score))
    if not bool(torch.isfinite(base_score).all() and torch.isfinite(repair_score).all()):
        raise ValueError("Router training scores must be finite")
    if bool(((base_score < 0) | (base_score > 1) | (repair_score < 0) | (repair_score > 1)).any()):
        raise ValueError("Use native per-example scores normalized to [0,1]")
    delta = repair_score - base_score
    return torch.stack((delta.clamp_min(0), (-delta).clamp_min(0)), dim=-1).float()


def router_loss(logits, base_score, repair_score, *, reduction="mean"):
    target = router_targets(base_score, repair_score).to(logits.device, logits.dtype)
    if target.shape != logits.shape:
        raise ValueError("Router logits and target shapes differ")
    return F.binary_cross_entropy_with_logits(logits, target, reduction=reduction)


def router_decision(logits, extra_cost_ms, *, cost_weight=0.0, min_net_gain=0.0):
    """Choose repair if E[repair] - E[break] exceeds cost and frozen margin.

    cost_weight is score units per millisecond, chosen on development data.
    A repair must not be chosen using reference answers at inference time.
    """
    if logits.shape[-1] != 2 or not bool(torch.isfinite(logits).all()):
        raise ValueError("Expected finite two-head router logits")
    if not math.isfinite(cost_weight) or cost_weight < 0 or not math.isfinite(min_net_gain):
        raise ValueError("Invalid decision cost or margin")
    costs = torch.as_tensor(extra_cost_ms, device=logits.device, dtype=logits.dtype)
    if not bool(torch.isfinite(costs).all()) or bool((costs < 0).any()):
        raise ValueError("Additional cost must be nonnegative finite milliseconds")
    probabilities = logits.sigmoid()
    expected_gain = probabilities[..., 0] - probabilities[..., 1]
    try:
        costs = torch.broadcast_to(costs, expected_gain.shape)
    except RuntimeError as exc:
        raise ValueError("Additional costs do not match router batch") from exc
    net_gain = expected_gain - cost_weight * costs
    return dict(use_repair=net_gain > min_net_gain, expected_repair=probabilities[..., 0],
                expected_break=probabilities[..., 1], expected_gain=expected_gain,
                net_gain=net_gain, extra_cost_ms=costs)


@torch.inference_mode(False)
@torch.enable_grad()
def train_router(features, base_score, repair_score, *, steps=200, learning_rate=0.01,
                 hidden_dim=32, seed=11):
    """Fit on an explicitly supplied TRAIN split; no automatic checkpoint selection."""
    features = torch.as_tensor(features, dtype=torch.float32)
    if features.ndim != 2 or len(features) == 0 or not bool(torch.isfinite(features).all()):
        raise ValueError("Router features must be a nonempty finite [examples, channels] tensor")
    if steps < 1 or int(steps) != steps or learning_rate <= 0:
        raise ValueError("Invalid router training schedule")
    targets = router_targets(base_score, repair_score).to(features.device)
    if targets.shape != (len(features), 2):
        raise ValueError("One pair of scores is required per training example")
    # Isolate initialization RNG. Training uses no stochastic layers or sampling.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = RepairBreakRouter(features.shape[1], hidden_dim).to(features.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for _ in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(features), targets)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    model.eval()
    return model, history
