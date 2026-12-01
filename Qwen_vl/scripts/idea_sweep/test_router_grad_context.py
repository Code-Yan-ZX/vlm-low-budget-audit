"""Regression for VLMEvalKit's import-time global set_grad_enabled(False)."""
import json
import math

import torch

from scripts.idea_sweep import routing
from scripts.paired_pruning.artifacts import sha256


def test_failure_head_trains_inside_ambient_no_grad_and_restores_caller_state():
    x = torch.tensor([[-2.], [-1.], [1.], [2.]])
    y = torch.tensor([0., 0., 1., 1.])
    before = torch.is_grad_enabled()
    with torch.no_grad():
        model, history = routing.train_failure_head(x, y, seed=11, steps=100)
        assert not torch.is_grad_enabled()
        predicted = model(x).squeeze(-1).sigmoid()
    assert torch.is_grad_enabled() == before
    assert torch.equal(predicted.round(), y)
    assert history[-1]["loss"] < history[0]["loss"]
    assert any(parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
               for parameter in model.parameters())


def _cached_label_panel(run):
    directory = run / "routing"
    directory.mkdir()
    splits = {"fit": [], "val": []}
    entries = {}
    for role, values in (("fit", [-2., -1., 1., 2.]), ("val", [-1.5, 1.5])):
        for ordinal, value in enumerate(values):
            identity = dict(item_id=f"{role}{ordinal}", parent_id=f"{role}_page{ordinal}",
                            role=role, dataset="DocVQA_TRAIN", image_sha256=f"source_{role}_{ordinal}")
            splits[role].append(dict(identity))
            features = torch.tensor([value, value * .5 + .2])
            low = float(value < 0)
            row = dict(identity, features={mode: features.clone() for mode in ("base", "edge", "detail")},
                       low_score=low, high={seed: {"score": 1. - low} for seed in (11, 23, 37)},
                       provenance_sha256="cpu_fixture")
            path = directory / (identity["item_id"] + ".pt")
            torch.save(row, path)
            entries[identity["item_id"]] = dict(identity=identity, path=str(path), sha256=sha256(path))
    (directory / "label_index.json").write_text(json.dumps(dict(items=entries)))
    return dict(datasets={"DocVQA_TRAIN": splits})


def test_full_router_queue_trains_both_heads_under_disabled_global_grad(tmp_path, monkeypatch):
    """All twelve actual CPU fits run; cached labels avoid model/GPU loading."""
    manifest = _cached_label_panel(tmp_path)
    monkeypatch.setattr(routing, "_provenance", lambda *args: {"sha256": "cpu_fixture"})
    before = torch.is_grad_enabled()
    with torch.no_grad():
        summary = routing.train_routers(None, tmp_path, manifest, {}, None)
        assert not torch.is_grad_enabled()
    assert torch.is_grad_enabled() == before
    assert summary["status"] == "trained" and len(summary["jobs"]) == 12
    assert summary["n_fit"] == 4 and summary["n_val"] == 2
    assert not set(summary["fit_parent_ids"]) & set(summary["validation_parent_ids"])
    for job in summary["jobs"]:
        model, checkpoint = routing.load_router(job)
        history = checkpoint["history"]
        assert all(math.isfinite(row["loss"]) for row in history)
        assert history[-1]["loss"] < history[0]["loss"]
        assert math.isfinite(checkpoint["validation_loss"])
        x = torch.tensor([[-1.5, -.55], [1.5, .95]])
        x = ((x - checkpoint["mean"]) / checkpoint["scale"]).clamp(-5, 5)
        with torch.no_grad():
            output = model(x).sigmoid()
        if checkpoint["kind"] == "repair_break":
            assert output[0, 1] > output[0, 0]
            assert output[1, 0] > output[1, 1]
        else:
            assert output[0, 0] < .5 < output[1, 0]
