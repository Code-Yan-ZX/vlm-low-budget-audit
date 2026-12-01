"""CPU evidence that changing only LRU capacity preserves cached training.

The synthetic feature dimensions are small. This is a numeric/IO contract,
not a CUDA performance result or evidence that every GPU backend is bitwise
deterministic. The production trainer and its batch construction stay intact.
"""
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from scripts.idea_sweep import student_training as training


def _rows_on_disk(directory):
    generator = torch.Generator().manual_seed(203)
    entries = []
    for index in range(18):
        rand = lambda *shape: torch.rand(*shape, generator=generator)
        features = rand(4, 12, 8).bfloat16()
        question = rand(2 + index % 3, 8).bfloat16()
        row = dict(features=features, question=question, teacher=rand(12),
            role="fit" if index < 14 else "val", group=str(index % 3),
            parent_id=f"parent{index}", item_id=f"item{index}",
            alias_maps=rand(1 + index % 3, 12), contrastive=rand(12),
            visual_words=rand(12), reliability=.5,
            contextual_question=rand(3, 10), question_content=question[:2],
            option_embeddings=rand(1 + index % 3, 2, 8),
            option_mask=torch.ones(1 + index % 3, 2, dtype=torch.bool),
            aug_question=question.clone(), aug_features=features.clone(),
            unchanged_mask=torch.ones(12, dtype=torch.bool), correspondence=torch.arange(12),
            budget_teachers={"2": rand(12), "4": rand(12)}, independent_labels=True)
        path = directory / f"{index}.pt"
        torch.save(row, path)
        entries.append(dict(path=str(path), role=row["role"], parent_id=row["parent_id"],
                            item_id=row["item_id"], group=row["group"]))
    return entries


def _assert_exact(left, right):
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and left.shape == right.shape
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


@pytest.mark.parametrize("variant", list(training.VARIANT_IDEAS))
def test_lru_capacity_alone_preserves_every_checkpoint_value(tmp_path, variant):
    entries = _rows_on_disk(tmp_path)
    config = dict(hidden_dim=8, num_heads=2, query_layers=1, mode_heads=1,
                  ordered=False, dropout=0.)
    results, loads, rng_states = [], [], []
    real_load = torch.load
    for capacity in (8, 180):
        with patch.object(training.torch, "load", wraps=real_load) as spy:
            results.append(training.train_cached_variant(entries, variant, seed=11,
                steps=3, batch_size=4, budget=4, device="cpu", validation_every=1,
                model_config=config, cache_size=capacity))
            loads.append(spy.call_count)
            rng_states.append(torch.random.get_rng_state().clone())
    _assert_exact(results[0], results[1])
    assert torch.equal(*rng_states)
    assert loads[1] == len(entries)
    assert loads[0] > loads[1]


def test_resident_rows_preserve_variant_view_and_override_rules(tmp_path):
    entries = _rows_on_disk(tmp_path)
    path = Path(entries[0]["path"])
    row = torch.load(path, weights_only=True)
    row["variant_inputs"] = {"changed": {"eligible": True,
        "aug_features": row["features"] + 1, "aug_question": row["question"]}}
    torch.save(row, path)
    entries[0] = dict(entries[0], variant_view="changed", field_overrides={"reliability": .75})
    a, b = training._CachedRows(entries, 8), training._CachedRows(entries, 180)
    for index in [*range(len(entries)), 0, 1, 0]:
        _assert_exact(a[index], b[index])
    assert b[0]["reliability"] == .75
    assert torch.equal(b[0]["aug_features"], row["features"] + 1)
