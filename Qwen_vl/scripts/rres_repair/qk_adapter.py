"""Grouped-query Q/K adapters and gradient saliency; no model/GPU loading.

One unit is (decoder_layer, KV_group). It owns all query heads sharing that
key head, and the corresponding key head. Each Q/K unit has its own rank-r
A/B pair, with B initialized to zero and scaling 1 (LoRA alpha = rank).

Adapters compute their residual in FP32, casting it to the native projection
output dtype. Merging rounds the dense update to the base weight dtype, so
trained BF16 merged/unmerged paths are numerically, not bitwise, equivalent.
Unmerge restores saved rows exactly rather than subtracting a rounded delta.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F

Unit = tuple[int, int]
SCHEMA = "rres_repair_gqa_qk_lora_v1"


def _layers(model):
    for path in (("model", "language_model", "layers"), ("language_model", "layers")):
        value = model
        try:
            for name in path:
                value = getattr(value, name)
            return value
        except AttributeError:
            pass
    raise ValueError("Expected model.model.language_model.layers")


def _layout(attention):
    config = getattr(attention, "config", None)
    heads = getattr(attention, "num_heads", getattr(config, "num_attention_heads", None))
    kv_heads = getattr(attention, "num_key_value_heads", getattr(config, "num_key_value_heads", None))
    if not isinstance(heads, int) or not isinstance(kv_heads, int) or not heads or not kv_heads:
        raise ValueError("Attention must expose num_heads and num_key_value_heads/config")
    if heads % kv_heads:
        raise ValueError("Query heads must divide into complete GQA groups")
    q, k = attention.q_proj, attention.k_proj
    if q.out_features % heads:
        raise ValueError("Q output dimension does not divide into heads")
    dim = q.out_features // heads
    if k.out_features != kv_heads * dim or q.in_features != k.in_features:
        raise ValueError("Q/K shapes do not match the reported GQA geometry")
    if getattr(attention, "head_dim", dim) != dim:
        raise ValueError("Attention head_dim disagrees with projection shapes")
    return dict(num_heads=heads, num_key_value_heads=kv_heads,
                queries_per_group=heads // kv_heads, head_dim=dim,
                in_features=q.in_features)


def _units(units: Iterable[Unit]):
    result = []
    for unit in units:
        if len(unit) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in unit):
            raise ValueError("Each unit must contain two integer indices")
        result.append(tuple(unit))
    if not result or len(set(result)) != len(result):
        raise ValueError("Nonempty, unique units required")
    return tuple(sorted(result))


def available_units(model):
    return [(layer, group) for layer, decoder in enumerate(_layers(model))
            for group in range(_layout(decoder.self_attn)["num_key_value_heads"])]


def matched_random_units(model, units, seed: int, *, disjoint: bool = False):
    """Match the number of units in EACH layer, hence exactly match parameters.

    disjoint=True additionally excludes target groups; impossible requests fail.
    No global RNG state is changed.
    """
    target = _units(units)
    available = set(available_units(model))
    if not set(target) <= available:
        raise ValueError("Target unit outside model")
    rng = random.Random(seed)
    selected = []
    for layer, count in sorted(Counter(layer for layer, _ in target).items()):
        pool = sorted(u for u in available if u[0] == layer and (not disjoint or u not in target))
        if len(pool) < count:
            raise ValueError(f"Not enough disjoint groups in layer {layer}")
        selected.extend(rng.sample(pool, count))
    return sorted(selected)


class _UnitLoRA(nn.Module):
    def __init__(self, in_features, rows, rank, device):
        super().__init__()
        self.register_buffer("rows", torch.tensor(rows, dtype=torch.long, device=device), persistent=False)
        self.A = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32, device=device))
        self.B = nn.Parameter(torch.zeros(len(rows), rank, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.A, a=5 ** .5)

    def forward(self, x):
        return F.linear(F.linear(x.to(self.A.dtype), self.A), self.B)


class _RowLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, groups, rank):
        super().__init__()
        self.base = base
        self.adapters = nn.ModuleDict({str(group): _UnitLoRA(base.in_features, rows, rank, base.weight.device)
                                      for group, rows in sorted(groups.items())})
        self.merged = False
        self.register_buffer("_merge_rows", torch.empty(0, dtype=torch.long, device=base.weight.device), persistent=False)
        self.register_buffer("_merge_backup", torch.empty(0, device=base.weight.device, dtype=base.weight.dtype), persistent=False)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        result = self.base(x)
        if not self.merged:
            for adapter in self.adapters.values():
                result = result.index_add(-1, adapter.rows, adapter(x).to(result.dtype))
        return result

    @torch.no_grad()
    def merge(self):
        if self.merged:
            raise RuntimeError("Already merged")
        rows = torch.cat([adapter.rows for adapter in self.adapters.values()])
        self._merge_rows = rows.clone()
        self._merge_backup = self.base.weight.index_select(0, rows).clone()
        for adapter in self.adapters.values():
            updated = self.base.weight.index_select(0, adapter.rows).float() + adapter.B @ adapter.A
            self.base.weight.index_copy_(0, adapter.rows, updated.to(self.base.weight.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if not self.merged:
            raise RuntimeError("Not merged")
        self.base.weight.index_copy_(0, self._merge_rows, self._merge_backup)
        self._merge_rows = self._merge_rows.new_empty(0)
        self._merge_backup = self._merge_backup.new_empty(0)
        self.merged = False


class AdapterBank:
    """Controller; parameters()/state_dict() intentionally contain only LoRA."""
    def __init__(self, units, rank, wrappers, layouts, owners):
        self.units, self.rank = units, rank
        self.wrappers, self.layouts = wrappers, layouts
        self._owners, self.closed = owners, False

    def named_parameters(self):
        for (layer, projection), wrapper in sorted(self.wrappers.items()):
            for group, adapter in wrapper.adapters.items():
                for name in ("A", "B"):
                    yield f"layer_{layer}.{projection}.group_{group}.{name}", getattr(adapter, name)

    def parameters(self):
        return (parameter for _, parameter in self.named_parameters())

    @property
    def metadata(self):
        unit_rows = []
        for layer, group in self.units:
            layout = self.layouts[layer]
            qh = list(range(group * layout["queries_per_group"], (group + 1) * layout["queries_per_group"]))
            count = sum(p.numel() for name, p in self.named_parameters()
                        if name.startswith(f"layer_{layer}.") and f".group_{group}." in name)
            unit_rows.append(dict(layer=layer, kv_group=group, query_heads=qh, key_head=group,
                                  query_head_count=len(qh), key_head_count=1, parameter_count=count))
        return dict(schema=SCHEMA, units=[list(u) for u in self.units], rank=self.rank,
                    lora_scale=1.0, lora_alpha=self.rank, adapter_dtype="float32",
                    initialization="A Kaiming uniform; B zeros", unit_count=len(self.units),
                    query_head_count=sum(r["query_head_count"] for r in unit_rows),
                    key_head_count=len(self.units), parameter_count=sum(p.numel() for p in self.parameters()),
                    per_unit=unit_rows, layouts={str(k): v for k, v in sorted(self.layouts.items())},
                    merged=self.merged, closed=self.closed,
                    merge_numerics="Native weight rounding; unmerge restores exact saved rows")

    @property
    def merged(self):
        states = {wrapper.merged for wrapper in self.wrappers.values()}
        if len(states) != 1:
            raise RuntimeError("Partially merged bank")
        return states.pop()

    def merge(self):
        if self.closed:
            raise RuntimeError("Adapter bank was closed")
        if self.merged:
            raise RuntimeError("Already merged")
        try:
            for wrapper in self.wrappers.values():
                wrapper.merge()
        except BaseException:
            for wrapper in self.wrappers.values():
                if wrapper.merged:
                    wrapper.unmerge()
            raise
        return self

    def unmerge(self):
        if not self.merged:
            raise RuntimeError("Not merged")
        for wrapper in self.wrappers.values():
            wrapper.unmerge()
        return self

    def adapter_state_dict(self):
        return dict(schema=SCHEMA, units=[list(u) for u in self.units], rank=self.rank,
                    lora_scale=1.0, layouts=self.metadata["layouts"],
                    parameters={name: p.detach().cpu().clone() for name, p in self.named_parameters()})

    state_dict = adapter_state_dict

    @torch.no_grad()
    def load_adapter_state_dict(self, state):
        if self.merged:
            raise RuntimeError("Unmerge before loading adapter state")
        expected = self.adapter_state_dict()
        for field in ("schema", "units", "rank", "lora_scale", "layouts"):
            if state.get(field) != expected[field]:
                raise ValueError(f"Adapter contract mismatch: {field}")
        values = state.get("parameters", {})
        if set(values) != set(expected["parameters"]):
            raise ValueError("Adapter parameter keys do not match")
        parameters = dict(self.named_parameters())
        for name, value in values.items():
            if not isinstance(value, torch.Tensor) or value.shape != parameters[name].shape:
                raise ValueError(f"Adapter tensor shape mismatch: {name}")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"Nonfinite adapter tensor: {name}")
        for name, value in values.items():
            parameters[name].copy_(value.to(parameters[name]))
        return self

    load_state_dict = load_adapter_state_dict

    def save(self, path, *, overwrite=False):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb" if overwrite else "xb") as stream:
            torch.save(self.adapter_state_dict(), stream)

    def load(self, path):
        return self.load_adapter_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    def close(self):
        """Restore original Linear objects and base rows; safe to call twice.

        A merged bank is first unmerged. Base requires_grad remains False,
        matching install's frozen-backbone contract.
        """
        if self.closed:
            return
        for key, wrapper in self.wrappers.items():
            layer, projection = key
            if getattr(self._owners[key], projection + "_proj") is not wrapper:
                raise RuntimeError(f"Projection was replaced outside adapter bank: {(layer, projection)}")
        if self.merged:
            self.unmerge()
        for key, wrapper in self.wrappers.items():
            setattr(self._owners[key], key[1] + "_proj", wrapper.base)
        self.closed = True


def install(model, units, rank=8):
    """Freeze the base model and install independent Q/K LoRAs for GQA units.

    Any number of valid units is accepted for CPU tests; the experiment owner
    freezes the required eight-unit roster. Installation consumes the caller's
    torch RNG for A initialization. Double installation is rejected.
    """
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError("Positive integer rank required")
    units = _units(units)
    layers = _layers(model)
    layouts, groups = {}, {}
    for layer, group in units:
        if not 0 <= layer < len(layers):
            raise ValueError(f"Layer outside model: {layer}")
        attention = layers[layer].self_attn
        layout = _layout(attention)
        if not 0 <= group < layout["num_key_value_heads"]:
            raise ValueError(f"KV group outside layer: {(layer, group)}")
        if not isinstance(attention.q_proj, nn.Linear) or not isinstance(attention.k_proj, nn.Linear):
            raise ValueError("Q/K projections must be unwrapped nn.Linear; double install is unsupported")
        layouts[layer] = layout
        dim, repeat = layout["head_dim"], layout["queries_per_group"]
        groups.setdefault((layer, "q"), {})[group] = list(range(group * repeat * dim, (group + 1) * repeat * dim))
        groups.setdefault((layer, "k"), {})[group] = list(range(group * dim, (group + 1) * dim))
    wrappers = {(layer, projection): _RowLoRALinear(getattr(layers[layer].self_attn, projection + "_proj"), rows, rank)
                for (layer, projection), rows in groups.items()}
    model.requires_grad_(False)
    for (layer, projection), wrapper in wrappers.items():
        setattr(layers[layer].self_attn, projection + "_proj", wrapper)
        for adapter in wrapper.adapters.values():
            adapter.requires_grad_(True)
    return AdapterBank(units, rank, wrappers, layouts,
                       {key: layers[key[0]].self_attn for key in wrappers})


class HeadSaliencyCollector:
    """Sum |activation * gradient| at each attention o_proj INPUT per Q head.

    Hooking the o_proj input measures the actual concatenated per-head outputs,
    before heads are mixed. Hooks return None and do not modify the forward.
    Inputs must require gradients (e.g. differentiable vision/prompt embeddings).
    token_mask can be a tensor with the input's leading shape, or a callable
    (layer_index, input_tensor) -> mask. All positions count when omitted.
    """
    def __init__(self, model, token_mask=None, *, strict=True):
        self.token_mask, self.strict = token_mask, strict
        self.layouts = {i: _layout(layer.self_attn) for i, layer in enumerate(_layers(model))}
        self._totals, self._counts = {}, {}
        self._tensor_handles, self._module_handles = set(), []
        self._closed = False
        for layer, decoder in enumerate(_layers(model)):
            self._module_handles.append(decoder.self_attn.o_proj.register_forward_pre_hook(self._prehook(layer)))

    def _prehook(self, layer):
        def collect(module, args):
            del module
            activation = args[0]
            layout = self.layouts[layer]
            if activation.shape[-1] != layout["num_heads"] * layout["head_dim"]:
                raise ValueError("o_proj input does not have concatenated query-head width")
            if not activation.requires_grad:
                if self.strict:
                    raise RuntimeError("Saliency requires differentiable o_proj inputs; enable CE gradients")
                return None
            mask = self.token_mask(layer, activation) if callable(self.token_mask) else self.token_mask
            if mask is not None:
                if tuple(mask.shape) != tuple(activation.shape[:-1]):
                    raise ValueError("Saliency token mask must match all non-channel input dimensions")
                mask = mask.detach().to(device=activation.device, dtype=torch.bool)
            saved = activation.detach()
            holder = {}

            def backward(gradient):
                with torch.no_grad():
                    values = (saved.float() * gradient.detach().float()).abs()
                    if mask is not None:
                        values = values * mask.unsqueeze(-1)
                    values = values.reshape(-1, layout["num_heads"], layout["head_dim"]).sum((0, 2))
                    count = (mask.sum() if mask is not None else values.new_tensor(saved.numel() // saved.shape[-1]))
                    if layer not in self._totals:
                        self._totals[layer] = values.clone()
                        self._counts[layer] = count.clone()
                    else:
                        self._totals[layer].add_(values)
                        self._counts[layer].add_(count)
                handle = holder["handle"]
                handle.remove()
                self._tensor_handles.discard(handle)
                return None

            handle = activation.register_hook(backward)
            holder["handle"] = handle
            self._tensor_handles.add(handle)
            return None
        return collect

    def reset(self):
        if self._tensor_handles:
            raise RuntimeError("Cannot reset saliency with unconsumed backward hooks")
        self._totals.clear()
        self._counts.clear()

    def scores(self, *, normalize=False):
        result = {}
        for layer, total in self._totals.items():
            value = total / self._counts[layer].clamp_min(1) if normalize else total
            value = value.detach().cpu().clone()
            if not bool(torch.isfinite(value).all()):
                raise ValueError("Nonfinite saliency")
            result[layer] = value
        return result

    def group_scores(self, *, normalize=False):
        result = {}
        for layer, values in self.scores(normalize=normalize).items():
            layout = self.layouts[layer]
            for group in range(layout["num_key_value_heads"]):
                start = group * layout["queries_per_group"]
                result[(layer, group)] = float(values[start:start + layout["queries_per_group"]].sum())
        return result

    def close(self):
        for handle in self._module_handles:
            handle.remove()
        for handle in self._tensor_handles:
            handle.remove()
        self._module_handles.clear()
        self._tensor_handles.clear()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def select_top_units(group_scores, count=8):
    """Stable group selection; only the supplied offline scores are consumed."""
    if not 1 <= count <= len(group_scores):
        raise ValueError("Invalid selected-unit count")
    if any(not torch.isfinite(torch.tensor(float(v))) for v in group_scores.values()):
        raise ValueError("Nonfinite group saliency")
    return sorted(sorted(group_scores, key=lambda u: (-group_scores[u], u))[:count])
