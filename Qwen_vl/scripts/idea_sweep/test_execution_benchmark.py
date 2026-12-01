import pytest
import torch

from scripts.idea_sweep.benchmark_execution import assert_identical,subset


def test_comparison_checks_weights_optimizer_history_and_dtype():
    reference=dict(state=dict(w=torch.ones(2)),history=[dict(loss=.3)],selected=100)
    assert_identical(reference,dict(state=dict(w=torch.ones(2)),history=[dict(loss=.3)],selected=100))
    with pytest.raises(AssertionError):assert_identical(reference,dict(reference,selected=200))
    with pytest.raises(AssertionError):assert_identical(reference,dict(reference,history=[dict(loss=.31)]))
    with pytest.raises(AssertionError):assert_identical(reference,dict(reference,state=dict(w=torch.ones(2,dtype=torch.bfloat16))))


def test_benchmark_panel_preserves_disjoint_training_roles_and_rejects_test():
    rows=[dict(role=role,dataset=dataset,item_id=f'{dataset}_{role}_{i}')
          for dataset in ('Doc','Text','Info') for role in ('fit','val') for i in range(20)]
    chosen=subset(rows)
    assert len(chosen)==36
    assert len({x['item_id'] for x in chosen})==36
    with pytest.raises(ValueError):subset(rows+[dict(role='confirm',dataset='Doc')])
