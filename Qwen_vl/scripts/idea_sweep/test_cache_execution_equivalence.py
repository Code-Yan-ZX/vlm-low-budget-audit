"""CPU execution equivalence checks; neither a speed claim nor a QA result.

The cache capacity is an execution setting in the frozen trainer. Increasing it
must only change disk reloads, preserving all input values and update schedules.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from scripts.idea_sweep.student_training import train_cached_variant


CONFIG = dict(feature_dim=8, streams=4, hidden_dim=8, num_heads=2,
              query_layers=1, mode_heads=1, ordered=False, dropout=0.)


def _write_rows(directory: Path):
    generator = torch.Generator().manual_seed(17)
    entries = []
    for index in range(20):
        features = torch.randn(4, 12, 8, generator=generator)
        question = torch.randn(3 + index % 2, 8, generator=generator)
        row = dict(features=features, question=question, teacher=features.square().mean((0, 2)),
            role='fit' if index < 12 else 'val', parent_id=f'parent_{index}',
            item_id=f'item_{index}', dataset='execution_fixture', group=str(index % 2),
            alias_maps=torch.rand(2, 12, generator=generator), reliability=.8,
            contextual_question=question + .1, question_content=question[:2],
            option_embeddings=torch.randn(4, 2, 8, generator=generator),
            option_mask=torch.ones(4, 2, dtype=torch.bool),
            aug_features=features + .1, aug_question=question + .2,
            correspondence=torch.arange(12), unchanged_mask=torch.ones(12, dtype=torch.bool),
            budget_teachers={'2': torch.rand(12, generator=generator),
                             '4': torch.rand(12, generator=generator)})
        path = directory / f'{index}.pt'
        torch.save(row, path)
        entries.append(dict(path=path, role=row['role'], item_id=row['item_id'], parent_id=row['parent_id']))
    return entries


@pytest.mark.parametrize('variant', ['trainfullbag', 'soft_boundary', 'alias_consensus',
                                    'equivariant', 'role_options', 'budget_conditioned'])
def test_resident_cpu_rows_only_reduce_reloads_without_changing_training(tmp_path, variant):
    entries = _write_rows(tmp_path)
    kwargs = dict(seed=23, steps=4, batch_size=4, budget=4, device='cpu',
                  validation_every=2, model_config=CONFIG)
    original_load = torch.load
    with patch('torch.load', wraps=original_load) as tracked:
        lru = train_cached_variant(entries, variant, cache_size=8, **kwargs)
        lru_loads = tracked.call_count
    with patch('torch.load', wraps=original_load) as tracked:
        resident = train_cached_variant(entries, variant, cache_size=len(entries), **kwargs)
        resident_loads = tracked.call_count
    assert resident_loads == len(entries) and lru_loads > resident_loads
    assert resident['train_history'] == lru['train_history']
    assert resident['validation_history'] == lru['validation_history']
    assert resident['selected_step'] == lru['selected_step']
    assert resident['validation_loss'] == lru['validation_loss']
    assert resident['metadata'] == lru['metadata']
    assert resident['config'] == lru['config']
    assert resident['state_dict'].keys() == lru['state_dict'].keys()
    assert all(torch.equal(value, lru['state_dict'][key])
               for key, value in resident['state_dict'].items())
