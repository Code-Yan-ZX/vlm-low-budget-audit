"""Full-roster, 900-update execution benchmark against completed checkpoints.

Only trainfullbag is rerun. All new files live under a fresh analysis directory;
no existing checkpoint, ledger, status, freeze or QA result is written. GPU work
starts only through benchmark()/the CLI, never on import.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import gc
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import time
import traceback

import torch

from .benchmark_execution import assert_identical
from .execution_cache import materialize_rows
from . import parallel_training as parallel
from . import train_queue as frozen
from .storage import verify_phase
from .student_training import train_cached_variant


SEEDS = (11, 23, 37)
PROTOCOL = dict(steps=900, batch_size=4, budget=256, lr=3e-4,
                validation_every=100, model_config={})
EXPECTED_ROLES = {"fit": 144, "val": 36}
QUEUE_METADATA = {"source_cache_hash", "source_code_hash", "roster_sha256",
                  "queue_variant", "matched_control", "acquisition", "subset_audit"}


def _freeze_records(run):
    required = {"freeze_p0.json", "freeze_bootstrap.json", "freeze_augmented_cache.json"}
    paths = sorted(run.glob("freeze_*.json"))
    if not required <= {path.name for path in paths}:
        raise ValueError("Full benchmark requires P0/bootstrap/augmented-cache freezes")
    records = {}
    for path in paths:
        value = json.loads(path.read_text())
        digest = hashlib.sha256(json.dumps({k: v for k, v in value.items() if k != "sha256"},
                                          sort_keys=True).encode()).hexdigest()
        if value.get("sha256") != digest:
            raise ValueError(f"Freeze envelope checksum changed: {path}")
        verify_phase(value)
        records[path.name] = dict(path=str(path), sha256=frozen._sha(path), files=len(value["files"]))
    return records


def _verify_receipt_files(files):
    for entry in files:
        if frozen._sha(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Benchmark source/reference changed: {entry['path']}")


def _prepare(run):
    """Read-only, complete source/cache/reference checks before CUDA startup."""
    started = time.perf_counter()
    freezes = _freeze_records(run)
    entries, cache_hash, pending = frozen._cache_index(run)
    if pending:
        raise ValueError(pending)
    roles = {role: sum(row.get("role") == role for row in entries) for role in EXPECTED_ROLES}
    if roles != EXPECTED_ROLES or sum(roles.values()) != len(entries):
        raise ValueError("Full benchmark requires all 180 original FIT/VAL rows (144/36)")
    ids = [row["item_id"] for row in entries]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate full benchmark item identity")
    parents = {role: {row["parent_id"] for row in entries if row["role"] == role} for role in roles}
    if parents["fit"] & parents["val"]:
        raise ValueError("FIT/VAL parent leakage")
    roster = [{key: entry[key] for key in ("path", "role", "parent_id", "item_id", "variant_view", "field_overrides")
               if key in entry} for entry in entries]
    roster_hash = frozen._digest(roster)
    sources, source_hash, source_files = parallel._sources()
    ledger_path = run / "training/ledger.json"
    ledger_bytes = ledger_path.read_bytes()
    ledger = json.loads(ledger_bytes)
    if ledger.get("source_cache_hash") != cache_hash or ledger.get("source_code_hash") != source_hash:
        raise ValueError("Reference ledger cache/source identity differs from current inputs")
    references = {}
    for seed in SEEDS:
        name = f"trainfullbag__seed_{seed}"
        job = ledger["jobs"][name]
        expected_config = dict(PROTOCOL, seed=seed, source_cache_hash=cache_hash,
            source_code_hash=source_hash, roster_sha256=roster_hash, acquisition_sha256=None)
        if job.get("status") != "trained" or job.get("variant") != "trainfullbag" or job.get("learner") != "trainfullbag":
            raise ValueError(f"Reference is not a completed trainfullbag job: {name}")
        assert_identical(job["config"], expected_config, name + ".config")
        assert_identical(job["roster"], roster, name + ".roster")
        if job.get("config_hash") != frozen._digest(expected_config):
            raise ValueError(f"Reference config checksum changed: {name}")
        path = Path(job["checkpoint"]).resolve()
        if path != (run / "checkpoints" / (name + ".pt")).resolve():
            raise ValueError("Reference checkpoint is outside its original queue location")
        if frozen._sha(path) != job["checkpoint_sha256"]:
            raise ValueError(f"Reference checkpoint checksum changed: {name}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("variant") != "trainfullbag" or checkpoint.get("canonical_variant") != "trainfullbag" or checkpoint.get("seed") != seed:
            raise ValueError("Reference checkpoint variant or seed differs")
        if len(checkpoint.get("train_history", [])) != PROTOCOL["steps"]:
            raise ValueError("Reference checkpoint has not completed the original update count")
        if [row["step"] for row in checkpoint["validation_history"]] != list(range(0, PROTOCOL["steps"] + 1, PROTOCOL["validation_every"])):
            raise ValueError("Reference validation schedule differs")
        for key in ("metadata", "train_history", "validation_history", "selected_step", "validation_loss"):
            assert_identical(checkpoint[key], job[key], name + "." + key)
        metadata = checkpoint["metadata"]
        for key, expected in dict(source_cache_hash=cache_hash, source_code_hash=source_hash,
                roster_sha256=roster_hash, steps=PROTOCOL["steps"], batch_size=PROTOCOL["batch_size"],
                target_budget=PROTOCOL["budget"], fit_rows=roles["fit"], val_rows=roles["val"], parent_overlap=0).items():
            if metadata.get(key) != expected:
                raise ValueError(f"Reference training metadata differs: {name}.{key}")
        references[name] = dict(path=str(path), sha256=job["checkpoint_sha256"], seed=seed)
    execution_paths = [Path(__file__).resolve(), Path(parallel.__file__).resolve(),
        Path(__file__).with_name("execution_cache.py"), Path(__file__).with_name("benchmark_execution.py")]
    execution_sources = {str(path): frozen._sha(path) for path in execution_paths}
    index_path = run / "cache/index.json"
    receipt_files = [*source_files, *[dict(path=k, sha256=v) for k, v in execution_sources.items()],
        dict(path=str(index_path), sha256=frozen._sha(index_path)), *references.values()]
    return dict(entries=entries, config=dict(PROTOCOL), reference_checkpoints=references,
        source_cache_hash=cache_hash, frozen_sources=sources, source_code_hash=source_hash,
        execution_sources=execution_sources, execution_cache_sha256=execution_sources[str(Path(__file__).with_name("execution_cache.py"))],
        cache_index_sha256=frozen._sha(index_path), cache_files=[dict(path=e["path"], sha256=e["sha256"]) for e in entries],
        roster_sha256=roster_hash, role_counts=roles, freezes=freezes, receipt_files=receipt_files,
        ledger_observed_sha256=hashlib.sha256(ledger_bytes).hexdigest(),
        ledger_scope="read-only observation; mutable ledger is not frozen and is not a subsequent validity dependency",
        verification_seconds=time.perf_counter() - started)


def _with_reference_metadata(checkpoint, reference):
    """Compare native fields first; fill only missing allowlisted queue fields."""
    produced = checkpoint["metadata"]
    expected = reference["metadata"]
    added = set(expected) - set(produced)
    if not added <= QUEUE_METADATA:
        raise AssertionError(f"Missing native training metadata: {sorted(added - QUEUE_METADATA)}")
    native_reference = dict(reference, metadata={key: value for key, value in expected.items() if key not in added})
    assert_identical(checkpoint, native_reference)
    complete = dict(checkpoint, metadata=dict(produced))
    complete["metadata"].update({key: deepcopy(expected[key]) for key in added})
    assert_identical(complete, reference)
    return complete, sorted(added)


def _train_case(plan, seed, mode, output, device="cuda:0", gpu_features=True):
    """One independently saved execution; device='cpu' is used by contracts only."""
    output = Path(output).resolve()
    folder = output / mode / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    _verify_receipt_files(plan["receipt_files"])
    parallel._check_files_once(plan["cache_files"])
    verified = time.perf_counter()
    use_cuda = torch.device(device).type == "cuda"
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    before_load = time.perf_counter()
    rows, audit = materialize_rows(plan["entries"], device=device, gpu_features=gpu_features,
        max_cpu_bytes=14 * 2**30, max_gpu_bytes=7 * 2**30)
    ready = time.perf_counter()
    config = plan["config"]
    checkpoint = train_cached_variant(rows, "trainfullbag", seed=seed, device=device,
        cache_size=len(rows), **config)
    if use_cuda:
        torch.cuda.synchronize(device)
    trained = time.perf_counter()
    peak_allocated = torch.cuda.max_memory_allocated(device) if use_cuda else 0
    peak_reserved = torch.cuda.max_memory_reserved(device) if use_cuda else 0
    reference_entry = plan["reference_checkpoints"][f"trainfullbag__seed_{seed}"]
    reference = torch.load(reference_entry["path"], map_location="cpu", weights_only=True)
    checkpoint, added = _with_reference_metadata(checkpoint, reference)
    destination = folder / "checkpoint.pt"
    frozen._atomic_torch(destination, checkpoint)
    _verify_receipt_files(plan["receipt_files"])
    parallel._check_files_once(plan["cache_files"])
    record = dict(status="PASS", mode=mode, seed=seed, worker_pid=os.getpid(),
        actual_threads=torch.get_num_threads(), actual_interop_threads=torch.get_num_interop_threads(),
        numerical_backend=parallel._backend_state(), checkpoint_identical=True,
        reference_checkpoint=reference_entry, checkpoint=str(destination), checkpoint_sha256=frozen._sha(destination),
        reference_sha=reference_entry["sha256"],
        metadata_fields_copied_from_reference=added, native_metadata_compared_before_copy=True,
        rows=len(rows), role_counts=plan["role_counts"], cache_audit=audit,
        input_verification_seconds=verified - started, resident_load_seconds=ready - before_load,
        training_seconds=trained - ready, whole_seconds=time.perf_counter() - started,
        peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        process_peak_rss_scope="process lifetime, not reset between jobs")
    frozen._atomic_json(folder / "receipt.json", record)
    del checkpoint, reference, rows
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    return record


def _execute(plan, output, *, device="cuda:0", gpu_features=True):
    """Coordinator used unchanged by the CLI and tiny CPU spawn contracts."""
    output = Path(output)
    backend = parallel._backend_state()
    result = {key: value for key, value in plan.items() if key not in ("entries", "cache_files", "receipt_files")}
    result.update(status="running", scope="execution only; TRAIN/VAL; no QA timing, model selection or deployment claim",
        workers=2, worker_threads=4, worker_interop_threads=1, seeds=list(SEEDS),
        steps=plan["config"]["steps"], batch_size=plan["config"]["batch_size"],
        budget=plan["config"]["budget"], validation_every=plan["config"]["validation_every"],
        rows=len(plan["entries"]), fit_rows=plan["role_counts"]["fit"], val_rows=plan["role_counts"]["val"],
        learner="trainfullbag", device=device, gpu_features=gpu_features,
        numerical_backend=backend, serial=[], parallel=[], checkpoint_identical=False,
        started=frozen._now())
    frozen._atomic_json(output / "progress.json", result)
    try:
        before_serial = time.perf_counter()
        for seed in SEEDS:
            record = _train_case(plan, seed, "serial", output, device, gpu_features)
            result["serial"].append(record)
            frozen._atomic_json(output / "progress.json", result)
        result["serial_elapsed_seconds"] = time.perf_counter() - before_serial
        before_parallel = time.perf_counter()
        with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn"),
                initializer=parallel._worker_init, initargs=(4, 1, os.getpid(), backend)) as pool:
            futures = [pool.submit(_train_case, plan, seed, "parallel", output, device, gpu_features) for seed in SEEDS]
            for future in as_completed(futures):
                result["parallel"].append(future.result())
                frozen._atomic_json(output / "progress.json", result)
        result["parallel_elapsed_seconds"] = time.perf_counter() - before_parallel
        result["parallel"].sort(key=lambda row: SEEDS.index(row["seed"]))
        result["throughput_ratio"] = result["serial_elapsed_seconds"] / result["parallel_elapsed_seconds"]
        result["startup_and_residency_included"] = True
        # The historical reference itself is never rewritten. Recheck the three
        # newly produced pairs independently after both execution modes finish.
        for serial, concurrent in zip(result["serial"], result["parallel"]):
            assert_identical(torch.load(serial["checkpoint"], map_location="cpu", weights_only=True),
                             torch.load(concurrent["checkpoint"], map_location="cpu", weights_only=True))
        _verify_receipt_files(plan["receipt_files"])
        parallel._check_files_once(plan["cache_files"])
        result.update(status="PASS", checkpoint_identical=True, completed=frozen._now())
    except Exception:
        result.update(status="FAIL", error=traceback.format_exc(), completed=frozen._now())
        frozen._atomic_json(output / "progress.json", result)
        frozen._atomic_json(output / "result.json", result)
        raise
    frozen._atomic_json(output / "progress.json", result)
    frozen._atomic_json(output / "result.json", result)
    return result


def benchmark(run_dir):
    run = Path(run_dir).resolve()
    output = run / "analysis/full_execution_benchmark"
    # Even a partial earlier attempt is evidence. This benchmark never resumes
    # by overwriting it; the caller must preserve it under a distinct phase.
    if output.exists():
        raise FileExistsError(f"Full execution benchmark output already exists: {output}")
    plan = _prepare(run)
    output.mkdir(parents=True, exist_ok=False)
    frozen._atomic_json(output / "inputs.json", plan)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    return _execute(plan, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    result = benchmark(args.run_dir)
    print(json.dumps({key: result[key] for key in ("status", "checkpoint_identical",
        "serial_elapsed_seconds", "parallel_elapsed_seconds", "throughput_ratio")}, indent=2), flush=True)
