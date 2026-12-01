"""Optional residency adapter around the frozen cached-student input loader.

This module does not change sampling, labels, batch construction or arithmetic.
It neither loads a VLM nor starts work on import. Callers remain responsible for
verifying their cache manifest/checksums and recording this execution policy in
the new phase's provenance.
"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
import time

import torch

from .student_training import _CachedRows


class CacheCapacityError(MemoryError):
    """A requested residency limit would be exceeded; no fallback is applied."""


def _tensor_storages(value):
    """Return unique live storages, counting aliases/views only once."""
    storages, visited = {}, set()

    def visit(node):
        if isinstance(node, torch.Tensor):
            if node.layout != torch.strided:
                raise ValueError("execution cache requires ordinary strided tensors")
            storage = node.untyped_storage()
            identity = (str(node.device), storage.data_ptr(), storage.nbytes())
            storages[identity] = storage.nbytes()
        elif isinstance(node, (Mapping, list, tuple)):
            if id(node) in visited:
                return
            visited.add(id(node))
            for child in (node.values() if isinstance(node, Mapping) else node):
                visit(child)

    visit(value)
    return storages


def _storage_totals(storages):
    cpu = sum(size for (device, _, _), size in storages.items() if device == "cpu")
    gpu = sum(size for (device, _, _), size in storages.items() if device.startswith("cuda:"))
    return cpu, gpu


def _validate_limit(value, name):
    if value is not None and (isinstance(value, bool) or not isinstance(value, Integral) or value < 0):
        raise ValueError(f"{name} must be a nonnegative integer byte count or None")


def _check_capacity(cpu_bytes, gpu_bytes, max_cpu_bytes, max_gpu_bytes):
    if max_cpu_bytes is not None and cpu_bytes > max_cpu_bytes:
        raise CacheCapacityError(f"CPU tensor residency {cpu_bytes} exceeds limit {max_cpu_bytes}")
    if max_gpu_bytes is not None and gpu_bytes > max_gpu_bytes:
        raise CacheCapacityError(f"GPU tensor residency {gpu_bytes} exceeds limit {max_gpu_bytes}")


def materialize_rows(entries, device=None, gpu_features=False, *,
                     max_cpu_bytes=None, max_gpu_bytes=None):
    """Return ``(rows, audit)`` with original loader views/overrides applied once.

    CPU mode preserves every dtype and tensor, apart from the original loader's
    deserialization. GPU mode requires an explicit CUDA device and BF16 source
    ``features[S,N,D]``. Only this *flat* field is copied; teacher/alias maps,
    questions, augmented features and nested variant metadata stay on CPU.
    Source mappings are not modified. A CPU alias of the original features is
    retained only when an existing other field references its storage.

    Limits count unique live tensor storage, not allocator reservation, Python
    objects or model/optimizer memory. They are checked before retaining each
    next row and before its CUDA allocation. Loading one source row necessarily
    precedes this check, so callers must also allow a transient source-row
    buffer. No CPU/GPU placement, dtype, batch size or roster fallback occurs.
    CUDA allocation errors propagate. No training or GPU timing runs here.
    """
    _validate_limit(max_cpu_bytes, "max_cpu_bytes")
    _validate_limit(max_gpu_bytes, "max_gpu_bytes")
    destination = None
    if gpu_features:
        if device is None:
            raise ValueError("gpu_features requires an explicit CUDA device")
        destination = torch.device(device)
        if destination.type != "cuda":
            raise ValueError("gpu_features requires a CUDA device")
    source_entries = list(entries)
    if not source_entries:
        raise ValueError("cannot materialize an empty cache roster")
    start = time.perf_counter()
    # Every entry is visited exactly once; retaining a second LRU copy of all
    # CPU feature tensors would defeat GPU-only residency of the flat field.
    loader = _CachedRows(source_entries, cache_size=1)
    rows, load_seconds, transfer_seconds = [], 0., 0.
    loaded_from_disk = 0
    feature_bytes = 0
    cpu_storages = {}
    gpu_bytes = 0
    for index, entry in enumerate(source_entries):
        before_load = time.perf_counter()
        row = dict(loader[index])
        load_seconds += time.perf_counter() - before_load
        loaded_from_disk += not (isinstance(entry, Mapping) and "features" in entry)
        if row.get("role") not in ("fit", "val"):
            raise ValueError("execution cache accepts only fit/val rows")
        features = row.get("features")
        if not isinstance(features, torch.Tensor) or features.ndim != 3:
            raise ValueError("features must be a tensor [S,N,D]")
        original_storages = _tensor_storages(row)
        if any(device_name != "cpu" for device_name, _, _ in original_storages):
            raise ValueError("source cache tensors must all reside on CPU")
        if gpu_features and features.dtype != torch.bfloat16:
            raise ValueError("GPU feature residency requires BF16 source features; implicit quantization is forbidden")
        feature_bytes += features.numel() * features.element_size()
        candidate_cpu = ({key: value for key, value in row.items() if key != "features"}
                         if gpu_features else row)
        projected_cpu_storages = cpu_storages | _tensor_storages(candidate_cpu)
        projected_cpu_bytes, _ = _storage_totals(projected_cpu_storages)
        projected_gpu_bytes = gpu_bytes + (features.numel() * features.element_size() if gpu_features else 0)
        _check_capacity(projected_cpu_bytes, projected_gpu_bytes, max_cpu_bytes, max_gpu_bytes)
        if gpu_features:
            before_transfer = time.perf_counter()
            # An exact dtype-preserving copy. Frozen _cached_batch performs the
            # later BF16->FP32 conversion and stack, now on the feature device.
            row["features"] = features.to(device=destination, copy=True)
            torch.cuda.synchronize(destination)
            transfer_seconds += time.perf_counter() - before_transfer
        rows.append(row)
        cpu_storages = projected_cpu_storages
        gpu_bytes = projected_gpu_bytes
    del loader, row, features, candidate_cpu, original_storages
    resident_cpu_bytes, resident_gpu_bytes = _storage_totals(_tensor_storages(rows))
    _check_capacity(resident_cpu_bytes, resident_gpu_bytes, max_cpu_bytes, max_gpu_bytes)
    audit = dict(format_version=1, rows=len(rows), loaded_from_disk=loaded_from_disk,
        gpu_features=bool(gpu_features), feature_device=str(destination) if destination else "cpu",
        source_feature_bytes=feature_bytes,
        resident_cpu_bytes=resident_cpu_bytes, resident_gpu_bytes=resident_gpu_bytes,
        load_seconds=load_seconds, transfer_seconds=transfer_seconds,
        elapsed_seconds=time.perf_counter() - start,
        max_cpu_bytes=max_cpu_bytes, max_gpu_bytes=max_gpu_bytes,
        moved_fields=["features"] if gpu_features else [],
        memory_scope="unique tensor storage only; excludes Python objects, allocator reservation, model, optimizer and one transient source row",
        source_validation="caller must verify cache manifest/checksums before materialization",
        arithmetic="frozen _cached_batch; CPU teacher/alias pooling unchanged")
    return rows, audit
