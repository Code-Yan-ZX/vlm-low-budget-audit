"""CPU regressions for training after NativeEngine's host disables autograd.

These call the real cached trainer and optimizer. They verify parameter updates
and context restoration, and provide no evidence of downstream QA improvement.
"""
from __future__ import annotations

import math

import pytest
import torch

from scripts.idea_sweep.student_training import train_cached_variant
from scripts.idea_sweep.routing import train_failure_head
from scripts.idea_sweep.systems import train_router
from scripts.paired_pruning.models import PruningScorer


CONFIG = dict(feature_dim=8, streams=4, hidden_dim=8, num_heads=2,
              query_layers=1, mode_heads=1, ordered=False, dropout=0.)


def _ordinary_cache():
    # Runtime caches are frozen ordinary tensors: no input needs gradients.
    with torch.inference_mode(False), torch.enable_grad():
        generator = torch.Generator().manual_seed(1287)
        rows = []
        for index in range(3):
            features = torch.randn(4, 12, 8, generator=generator)
            question = torch.randn(3, 8, generator=generator)
            rows.append(dict(features=features, question=question,
                teacher=features.square().mean((0, 2)),
                role='fit' if index < 2 else 'val', group='text', dataset='cpu_fixture',
                item_id=f'item_{index}', parent_id=f'parent_{index}'))
    return rows


@pytest.mark.parametrize('ambient', ['no_grad', 'globally_disabled', 'inference_mode'])
@pytest.mark.parametrize('variant', ['trainfullbag', 'soft_boundary'])
def test_real_cached_training_updates_parameters_inside_disabled_host_context(ambient, variant):
    rows = _ordinary_cache()
    captured = {}
    forward_contexts = []

    def factory():
        model = PruningScorer(CONFIG)
        captured['model'] = model
        captured['initial'] = {key: value.detach().clone() for key, value in model.state_dict().items()}
        model.register_forward_pre_hook(lambda module, inputs: forward_contexts.append(
            (module.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled())))
        return model

    original_grad, original_inference = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
    context = {'no_grad': torch.no_grad, 'globally_disabled': lambda: torch.set_grad_enabled(False),
               'inference_mode': torch.inference_mode}[ambient]
    with context():
        expected_grad, expected_inference = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
        assert expected_grad is False
        checkpoint = train_cached_variant(rows, variant, factory, seed=11, steps=2,
            batch_size=2, budget=4, device='cpu', validation_every=1, lr=.01)
        # The training entry point owns its differentiable context. It must
        # restore the caller's disabled state rather than flip a global switch.
        assert torch.is_grad_enabled() == expected_grad
        assert torch.is_inference_mode_enabled() == expected_inference
    assert torch.is_grad_enabled() == original_grad
    assert torch.is_inference_mode_enabled() == original_inference
    assert len(checkpoint['train_history']) == 2
    assert all(math.isfinite(row['loss']) and math.isfinite(row['gradient_norm'])
               and row['gradient_norm'] > 0 for row in checkpoint['train_history'])
    assert any(not torch.equal(value, captured['initial'][key])
               for key, value in checkpoint['state_dict'].items())
    assert any(parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
               for parameter in captured['model'].parameters())
    training = [entry for entry in forward_contexts if entry[0]]
    validation = [entry for entry in forward_contexts if not entry[0]]
    assert len(training) == 2 and all(grad and not inference for _, grad, inference in training)
    assert validation and all(not grad for _, grad, _ in validation)
    assert checkpoint['metadata']['fit_rows'] == 2 and checkpoint['metadata']['val_rows'] == 1
    assert checkpoint['metadata']['parent_overlap'] == 0


@pytest.mark.parametrize('ambient', ['no_grad', 'globally_disabled', 'inference_mode'])
def test_real_routing_training_can_backpropagate_after_host_disables_grad(ambient):
    with torch.inference_mode(False), torch.enable_grad():
        features = torch.tensor([[-2., -1.], [-1., -2.], [1., 2.], [2., 1.]])
        failure = torch.tensor([0., 0., 1., 1.])
    original_grad, original_inference = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
    context = {'no_grad': torch.no_grad, 'globally_disabled': lambda: torch.set_grad_enabled(False),
               'inference_mode': torch.inference_mode}[ambient]
    with context():
        expected_inference = torch.is_inference_mode_enabled()
        failure_model, failure_history = train_failure_head(features, failure, seed=17, steps=8)
        repair_model, repair_history = train_router(features, [1., 1., 0., 0.], [0., 0., 1., 1.],
                                                   steps=8, learning_rate=.03, seed=17)
        assert not torch.is_grad_enabled()
        assert torch.is_inference_mode_enabled() == expected_inference
        with torch.no_grad():
            final_failure_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                failure_model(features).squeeze(-1), failure).item()
        assert final_failure_loss < failure_history[0]['loss']
        assert len(repair_history) == 8 and repair_history[-1] < repair_history[0]
        for model in (failure_model, repair_model):
            assert not model.training
            assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                       and parameter.grad.abs().sum() > 0 for parameter in model.parameters())
    assert torch.is_grad_enabled() == original_grad
    assert torch.is_inference_mode_enabled() == original_inference
