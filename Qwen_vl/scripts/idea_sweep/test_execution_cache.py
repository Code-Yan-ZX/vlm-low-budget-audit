"""Residency contracts; optional CUDA checks require explicit opt-in."""
from copy import deepcopy
import os
import random
from unittest.mock import patch

import pytest
import torch

from scripts.idea_sweep import execution_cache as cache
from scripts.idea_sweep.student_training import _CachedRows, _cached_batch, train_cached_variant


def _fixtures(tmp_path):
    generator = torch.Generator().manual_seed(204)
    entries = []
    for index in range(5):
        features = torch.randn(4, 12, 8, generator=generator).bfloat16()
        question = torch.randn(2 + index % 3, 8, generator=generator).bfloat16()
        row = dict(features=features, question=question,
            teacher=torch.rand(12, generator=generator),
            alias_maps=torch.rand(1 + index % 3, 12, generator=generator),
            role="fit" if index < 3 else "val", group=str(index % 2),
            parent_id=f"parent{index}", item_id=f"item{index}", reliability=.5,
            variant_inputs={"edited": {"eligible": True, "aug_features": features + .25,
                                     "aug_question": question.clone()}},
            evidence={"teacher_view": None})
        row["evidence"]["teacher_view"] = row["teacher"][:3]
        path = tmp_path / f"row{index}.pt"
        torch.save(row, path)
        entries.append(dict(path=str(path), role=row["role"], parent_id=row["parent_id"],
            item_id=row["item_id"], group=row["group"], variant_view="edited",
            field_overrides={"reliability": .75}))
    return entries


def _assert_exact(left, right):
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and left.device == right.device
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_exact(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_exact(a, b)
    else:
        assert left == right


def test_cpu_materializes_each_payload_once_with_original_views_and_overrides(tmp_path):
    entries = _fixtures(tmp_path)
    unchanged = deepcopy(entries)
    original_load = torch.load
    with patch.object(cache.torch, "load", wraps=original_load) as spy:
        # A target training device is harmless when GPU residency is disabled.
        rows, audit = cache.materialize_rows(entries, device="cuda:0")
    assert spy.call_count == len(entries) == audit["loaded_from_disk"]
    assert entries == unchanged
    expected = _CachedRows(entries, cache_size=1)
    for index, row in enumerate(rows):
        _assert_exact(row, expected[index])
        assert row["reliability"] == .75
        assert row["aug_features"] is row["variant_inputs"]["edited"]["aug_features"]
        assert row["features"].dtype == torch.bfloat16
    assert audit["resident_gpu_bytes"] == 0 and audit["moved_fields"] == []
    assert audit["load_seconds"] >= 0 and audit["transfer_seconds"] == 0
    assert audit["elapsed_seconds"] >= audit["load_seconds"]
    assert audit["resident_cpu_bytes"] > audit["source_feature_bytes"] > 0


def test_direct_rows_are_not_mutated_and_storage_aliases_count_once():
    features = torch.arange(48, dtype=torch.float32).reshape(2, 3, 8)
    teacher = torch.ones(3)
    row = dict(features=features, teacher=teacher, role="fit", alias=features[:, :1],
               nested={"same": features, "same_teacher": teacher})
    rows, audit = cache.materialize_rows([row])
    assert rows[0] is not row
    assert rows[0]["features"] is features and rows[0]["nested"] is row["nested"]
    assert audit["loaded_from_disk"] == 0
    assert audit["resident_cpu_bytes"] == features.untyped_storage().nbytes() + teacher.untyped_storage().nbytes()
    assert rows[0]["features"].dtype == torch.float32


@pytest.mark.parametrize("variant", ["trainfullbag", "alias_consensus", "prompt_consistency"])
def test_materialized_cpu_training_is_bitwise_identical_to_original_loader(tmp_path, variant):
    entries = _fixtures(tmp_path)
    rows, _ = cache.materialize_rows(entries)
    kwargs = dict(seed=23, steps=3, batch_size=2, budget=4, validation_every=1,
                  model_config=dict(hidden_dim=8, num_heads=2), device="cpu")
    expected = train_cached_variant(entries, variant, **kwargs)
    actual = train_cached_variant(rows, variant, **kwargs)
    _assert_exact(actual, expected)


def test_bfloat16_cast_before_or_after_stack_is_bitwise_identical_on_cpu():
    # Include signed zero, subnormals, largest finite values and ordinary data.
    words = torch.tensor([0, -32768, 1, -32767, 32639, -129, 16256, -16512], dtype=torch.int16)
    first = words.view(torch.bfloat16).reshape(2, 2, 2)
    source = [first, first.flip(-1)]
    original = torch.stack([value.float() for value in source])
    resident = torch.stack(source).float()
    assert torch.equal(original.view(torch.int32), resident.view(torch.int32))
    for value in source:
        assert torch.equal(value.float().bfloat16().view(torch.int16), value.view(torch.int16))


def test_capacity_failures_do_not_switch_placement_or_drop_rows(tmp_path):
    entries = _fixtures(tmp_path)
    _, audit = cache.materialize_rows(entries)
    with pytest.raises(cache.CacheCapacityError, match="CPU tensor residency"):
        cache.materialize_rows(entries, max_cpu_bytes=audit["resident_cpu_bytes"] - 1)
    rows, again = cache.materialize_rows(entries, max_cpu_bytes=audit["resident_cpu_bytes"], max_gpu_bytes=0)
    assert len(rows) == len(entries) and again["resident_cpu_bytes"] == audit["resident_cpu_bytes"]
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="nonnegative integer"):
            cache.materialize_rows(entries, max_cpu_bytes=bad)


def test_gpu_limit_is_checked_before_any_cuda_allocation(tmp_path):
    entries = _fixtures(tmp_path)
    with patch.object(torch.Tensor, "to", side_effect=AssertionError("unexpected tensor transfer")):
        with pytest.raises(cache.CacheCapacityError, match="GPU tensor residency"):
            cache.materialize_rows(entries, device="cuda:0", gpu_features=True, max_gpu_bytes=0)


def test_invalid_rows_and_gpu_requests_fail_without_fallback(tmp_path):
    entries = _fixtures(tmp_path)
    with pytest.raises(ValueError, match="explicit CUDA"):
        cache.materialize_rows(entries, gpu_features=True)
    with pytest.raises(ValueError, match="CUDA device"):
        cache.materialize_rows(entries, device="cpu", gpu_features=True)
    with pytest.raises(ValueError, match="empty"):
        cache.materialize_rows([])
    row = dict(_CachedRows(entries)[0])
    row["features"] = row["features"].float()
    with pytest.raises(ValueError, match="BF16 source"):
        cache.materialize_rows([row], device="cuda:0", gpu_features=True)
    row["role"] = "confirm"
    with pytest.raises(ValueError, match="fit/val"):
        cache.materialize_rows([row])
    entry = dict(entries[0], field_overrides={"teacher": torch.ones(12)})
    with pytest.raises(ValueError, match="only explicit reliability"):
        cache.materialize_rows([entry])


@pytest.mark.skipif(os.environ.get("EADP_RUN_CUDA_CACHE_TESTS") != "1",
                    reason="explicit opt-in required; never uses a busy GPU implicitly")
def test_cuda_feature_only_residency_preserves_frozen_batches_bitwise(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    entries = _fixtures(tmp_path)
    cpu, _ = cache.materialize_rows(entries)
    gpu, audit = cache.materialize_rows(entries, device="cuda:0", gpu_features=True)
    assert audit["resident_gpu_bytes"] == sum(r["features"].numel() * 2 for r in cpu)
    for left, right in zip(cpu, gpu):
        assert right["features"].device.type == "cuda" and right["features"].dtype == torch.bfloat16
        assert torch.equal(left["features"], right["features"].cpu())
        for key in left.keys() - {"features"}:
            _assert_exact(left[key], right[key])
    for variant in ("trainfullbag", "alias_consensus", "prompt_consistency"):
        a = _cached_batch(cpu[:3], variant, "cuda:0", 4, random.Random(37))
        b = _cached_batch(gpu[:3], variant, "cuda:0", 4, random.Random(37))
        _assert_exact(a, b)
        assert torch.equal(a["features"].view(torch.int32), b["features"].view(torch.int32))
