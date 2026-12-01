"""Actual tiny CPU executions; no CUDA work and no production artifact writes."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from scripts.idea_sweep import benchmark_full_execution as full
from scripts.idea_sweep import train_queue as frozen
from scripts.idea_sweep.student_training import train_cached_variant


def _plan(root):
    entries = []
    generator = torch.Generator().manual_seed(208)
    for index in range(6):
        row = dict(features=torch.randn(4, 12, 8, generator=generator).bfloat16(),
            question=torch.randn(3, 8, generator=generator).bfloat16(),
            teacher=torch.rand(12, generator=generator), role="fit" if index < 4 else "val",
            group="cpu", item_id=f"item{index}", parent_id=f"parent{index}")
        path = root / f"cache{index}.pt"
        torch.save(row, path)
        entries.append(dict(path=str(path), role=row["role"], item_id=row["item_id"],
            parent_id=row["parent_id"], sha256=frozen._sha(path)))
    config = dict(steps=4, batch_size=2, budget=4, lr=3e-4, validation_every=2,
                  model_config=dict(hidden_dim=8, num_heads=2))
    references = {}
    for seed in full.SEEDS:
        checkpoint = train_cached_variant(entries, "trainfullbag", seed=seed, device="cpu", **config)
        checkpoint["metadata"].update(source_cache_hash="cache", source_code_hash="source",
            roster_sha256="roster", queue_variant="trainfullbag", acquisition={}, subset_audit=None)
        path = root / f"reference{seed}.pt"
        torch.save(checkpoint, path)
        references[f"trainfullbag__seed_{seed}"] = dict(path=str(path), sha256=frozen._sha(path), seed=seed)
    return dict(entries=entries, config=config, reference_checkpoints=references,
        receipt_files=list(references.values()), cache_files=[dict(path=e["path"], sha256=e["sha256"]) for e in entries],
        role_counts=dict(fit=4, val=2), source_cache_hash="cache", frozen_sources={},
        execution_cache_sha256="cpu_fixture")


def test_metadata_completion_never_hides_training_differences():
    native = dict(state_dict=dict(w=torch.ones(2)), metadata=dict(steps=900, matched_control="trainfullbag"),
                  selected_step=100, train_history=[dict(loss=.4)])
    reference = deepcopy(native)
    reference["metadata"].update(source_cache_hash="source", queue_variant="trainfullbag")
    completed, added = full._with_reference_metadata(native, reference)
    full.assert_identical(completed, reference)
    assert added == ["queue_variant", "source_cache_hash"]
    assert "source_cache_hash" not in native["metadata"]
    for key, value in (("steps", 800), ("matched_control", "wrong")):
        broken = deepcopy(native); broken["metadata"][key] = value
        with pytest.raises(AssertionError):
            full._with_reference_metadata(broken, reference)
    missing = deepcopy(native); del missing["metadata"]["steps"]
    with pytest.raises(AssertionError, match="Missing native"):
        full._with_reference_metadata(missing, reference)
    broken = deepcopy(native); broken["train_history"][0]["loss"] = .41
    with pytest.raises(AssertionError):
        full._with_reference_metadata(broken, reference)


def test_actual_cpu_serial_and_two_spawned_workers_match_all_three_references(tmp_path):
    torch.set_num_threads(4)
    plan = _plan(tmp_path)
    before = {path: frozen._sha(path) for path in tmp_path.glob("*.pt")}
    output = tmp_path / "benchmark"
    output.mkdir()
    result = full._execute(plan, output, device="cpu", gpu_features=False)
    assert result["status"] == "PASS" and result["checkpoint_identical"] is True
    assert result["steps"] == 4 and result["rows"] == 6
    assert result["serial_elapsed_seconds"] > 0 and result["parallel_elapsed_seconds"] > 0
    assert result["throughput_ratio"] > 0
    assert {record["seed"] for record in result["serial"]} == set(full.SEEDS)
    assert {record["seed"] for record in result["parallel"]} == set(full.SEEDS)
    for mode in ("serial", "parallel"):
        for record in result[mode]:
            assert record["checkpoint_identical"] and record["native_metadata_compared_before_copy"]
            assert record["reference_sha"] == plan["reference_checkpoints"][f"trainfullbag__seed_{record['seed']}"]["sha256"]
            assert Path(record["checkpoint"]).is_relative_to(output)
            assert record["cache_audit"]["loaded_from_disk"] == 6
            if mode == "parallel":
                assert record["actual_threads"] == 4 and record["actual_interop_threads"] == 1
    assert {path: frozen._sha(path) for path in before} == before
    assert json.loads((output / "result.json").read_text())["status"] == "PASS"
    with pytest.raises(FileExistsError):
        full._train_case(plan, 11, "serial", output, "cpu", False)


def test_existing_result_is_rejected_before_any_input_or_gpu_work(tmp_path, monkeypatch):
    output = tmp_path / "analysis/full_execution_benchmark"
    output.mkdir(parents=True)
    result = output / "result.json"
    result.write_text('{"status":"existing evidence"}')
    original = result.read_bytes()
    monkeypatch.setattr(full, "_prepare", lambda *_: pytest.fail("must refuse before preparing"))
    with pytest.raises(FileExistsError):
        full.benchmark(tmp_path)
    assert result.read_bytes() == original


def test_frozen_payload_tamper_is_rejected_without_cuda(tmp_path):
    payload = tmp_path / "source.py"
    payload.write_text("original")
    for phase in ("p0", "bootstrap", "augmented_cache"):
        value = dict(files={str(payload): frozen._sha(payload)})
        value["sha256"] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        (tmp_path / f"freeze_{phase}.json").write_text(json.dumps(value))
    assert len(full._freeze_records(tmp_path)) == 3
    payload.write_text("changed")
    with pytest.raises(ValueError, match="Frozen phase"):
        full._freeze_records(tmp_path)
