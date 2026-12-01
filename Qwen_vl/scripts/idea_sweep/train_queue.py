"""Durable cached-student training queue and native held-out evaluation.

No work starts on import. GPU execution is owned by the top-level runner.
Missing evidence is recorded as pending_input; a CPU toy test is never a
completed QA experiment. Training checkpoints are selected on validation only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile
import time
import traceback
from typing import Mapping

import torch

from .student_training import (_CachedRows, _required_row_fields, _validate_cached_row,
    VARIANT_ALIASES, VARIANT_IDEAS, forward_student, load_trained_student,
    train_cached_variant)


DEFAULT_VARIANTS = ("trainfullbag", "soft_boundary", "alias_consensus", "contrastive_teacher",
    "prompt_consistency", "role_options", "balanced_groups", "reliable_teacher",
    "visual_words", "contextual_question", "budget_conditioned", "equivariant",
    "irrelevant_edit", "active_teacher")
VIEW_VARIANTS = {"equivariant": "equivariant", "irrelevant_edit": "irrelevant_consistency",
                 "irrelevant_consistency": "irrelevant_consistency", "prompt_consistency": "prompt_consistency",
                 "role_options": "role_options"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=path.name + ".",
                                     encoding="utf-8", delete=False) as handle:
        json.dump(value, handle, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno()); temporary = Path(handle.name)
    temporary.replace(path)


def _atomic_torch(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=path.name + ".", delete=False) as handle:
        torch.save(payload, handle); handle.flush(); os.fsync(handle.fileno()); temporary = Path(handle.name)
    temporary.replace(path)


def _cache_index(run):
    index_path = run / "cache/index.json"
    if not index_path.exists():
        return [], None, "cache/index.json does not exist"
    index = json.loads(index_path.read_text())
    if isinstance(index, Mapping):
        if index.get("complete") is False:
            return [], None, "cache index is explicitly incomplete"
        rows = index.get("rows")
    else:
        rows = index
    if not isinstance(rows, list) or not rows:
        return [], None, "cache index needs a nonempty rows list"
    normalized, files = [], []
    for entry in rows:
        if not isinstance(entry, Mapping) or "path" not in entry:
            raise ValueError("each cache index row requires a path")
        entry = dict(entry)
        path = Path(entry["path"])
        if not path.is_absolute():
            path = (run / path).resolve()
        if not path.is_file():
            return [], None, f"cache payload missing: {path}"
        actual = _sha(path)
        if entry.get("sha256") is not None and entry["sha256"] != actual:
            raise ValueError(f"cache SHA mismatch: {path}")
        entry["path"] = str(path)
        normalized.append(entry)
        files.append({"path": str(path), "sha256": actual})
    provenance = {"index_sha256": _sha(index_path), "files": files}
    return normalized, _digest(provenance), None


def _inspect_entries(entries):
    """Read one row at a time, retaining only field and eligibility metadata."""
    cache = _CachedRows(entries, cache_size=1)
    summary = []
    for i, entry in enumerate(entries):
        row = cache[i]
        if row.get("role") not in ("fit", "val"):
            raise ValueError("training queue rejects screen/confirm/test cache rows")
        if "parent_id" not in row:
            raise ValueError("training queue requires explicit source parent_id")
        views = {key: {"eligible": value.get("eligible") is True,
                        "fields": sorted(set(row) | set(value))}
                 for key, value in row.get("variant_inputs", {}).items() if isinstance(value, Mapping)}
        summary.append({"entry": entry, "role": row["role"], "group": str(row.get("group", "all")),
            "item_id": str(row.get("item_id", i)), "parent_id": str(row["parent_id"]),
            "fields": sorted(key for key, value in row.items() if value is not None), "views": views,
            "reliability": float(row["reliability"]) if row.get("reliability") is not None else None,
            "pending": row.get("pending", {})})
    return summary


def _job_specs(run, summaries, variants):
    all_entries = [row["entry"] for row in summaries]
    specs = []
    for requested in variants:
        canonical = VARIANT_ALIASES.get(requested, requested)
        if canonical not in VARIANT_IDEAS:
            raise ValueError(f"unsupported queue variant: {requested}")
        if canonical == "active_labels":
            path = run / "cache/active_rosters.json"
            if not path.exists():
                specs.append(dict(name=requested, learner="active_labels", entries=[],
                    pending="active_rosters.json with matched random/active FIT rosters is missing"))
                continue
            roster = json.loads(path.read_text())
            active, random_fit = roster.get("active_fit"), roster.get("random_fit")
            if not isinstance(active, list) or not isinstance(random_fit, list) or not active:
                raise ValueError("active rosters need nonempty active_fit and random_fit item lists")
            if len(set(active)) != len(active) or len(set(random_fit)) != len(random_fit):
                raise ValueError("duplicate active/random roster identities")
            if len(active) != len(random_fit) or set(active) == set(random_fit):
                raise ValueError("active/random rosters must be equal-sized different sets")
            by_id = {row["item_id"]: row for row in summaries}
            validation = set(map(str, roster.get("val", [r["item_id"] for r in summaries if r["role"] == "val"])))
            if not validation or any(key not in by_id or by_id[key]["role"] != "val" for key in validation):
                raise ValueError("active/random controls require the same nonempty validation roster")
            for job_name, selection in (("active_random_control", random_fit), (requested, active)):
                chosen = set(map(str, selection))
                if any(key not in by_id or by_id[key]["role"] != "fit" for key in chosen):
                    raise ValueError("active selection can reference FIT candidates only")
                subset = [r["entry"] for r in summaries if r["item_id"] in chosen | validation]
                specs.append(dict(name=job_name, learner="active_labels", entries=subset,
                    roster_sha256=_sha(path), matched_control="active_random_control",
                    acquisition=roster.get("selection", {})))
            continue
        if canonical == "contrastive_margin":
            eligible = [row for row in summaries if "contrastive" in row["fields"]]
            audit = dict(eligible_fit=sum(r["role"] == "fit" for r in eligible),
                eligible_val=sum(r["role"] == "val" for r in eligible),
                excluded=[dict(item_id=r["item_id"], role=r["role"],
                    reason=r["pending"].get("contrastive", "credible negative teacher unavailable"))
                    for r in summaries if "contrastive" not in r["fields"]],
                label_scope="credible silver negatives; not independently human verified")
            if not audit["eligible_fit"] or not audit["eligible_val"]:
                specs.append(dict(name=requested, learner=canonical, entries=[], subset_audit=audit,
                    pending="contrastive teacher needs labelled FIT and VAL subsets; silver negatives are not independently human verified"))
            else:
                subset = [row["entry"] for row in eligible]
                specs.append(dict(name="contrastive_subset_control", learner="trainfullbag", entries=subset,
                                  subset_audit=audit, matched_control="contrastive_subset_control"))
                specs.append(dict(name=requested, learner=canonical, entries=subset,
                                  subset_audit=audit, matched_control="contrastive_subset_control"))
            continue
        view = VIEW_VARIANTS.get(requested)
        if view:
            eligible = [row for row in summaries if row["views"].get(view, {}).get("eligible")]
            subset = [{**row["entry"], "variant_view": view} for row in eligible]
            if not any(r["role"] == "fit" for r in eligible) or not any(r["role"] == "val" for r in eligible):
                specs.append(dict(name=requested, learner=canonical, entries=[],
                    pending=f"variant_inputs.{view} needs eligible=True FIT and VAL rows"))
                continue
            control_name = view + "_subset_control"
            audit = dict(eligible_fit=sum(row["role"] == "fit" for row in eligible),
                eligible_val=sum(row["role"] == "val" for row in eligible),
                excluded=[row["item_id"] for row in summaries if row not in eligible],
                label_scope=("synthetic MCQ with FIT-pool silver distractors; not native MCQ training"
                             if view == "role_options" else "upstream independently eligible input interventions"))
            specs.append(dict(name=control_name, learner="trainfullbag", entries=subset,
                              subset_view=view, subset_audit=audit, matched_control=control_name))
            specs.append(dict(name=requested, learner=canonical, entries=subset,
                              subset_view=view, subset_audit=audit, matched_control=control_name))
            continue
        specs.append(dict(name=requested, learner=canonical, entries=all_entries,
                          matched_control="trainfullbag"))
        if canonical == "reliable_teacher":
            # Preserve the fit reliability distribution within each evidence
            # group, but remove its association with examples. Validation uses
            # the same original weights in both arms for matched selection.
            entries = [dict(row["entry"]) for row in summaries]
            for group in sorted({row["group"] for row in summaries if row["role"] == "fit"}):
                indices = [i for i, row in enumerate(summaries) if row["role"] == "fit" and row["group"] == group]
                seed = int(hashlib.sha256(("reliability_control:" + group).encode()).hexdigest()[:8], 16)
                order = torch.randperm(len(indices), generator=torch.Generator().manual_seed(seed)).tolist()
                for destination, source in zip(indices, order):
                    value = summaries[indices[source]]["reliability"]
                    if value is not None:
                        entries[destination]["field_overrides"] = {"reliability": value}
            specs.append(dict(name="reliability_random_control", learner="reliable_teacher", entries=entries,
                              matched_control="reliability_random_control"))
            specs[-2]["matched_control"] = "reliability_random_control"
        if canonical == "budget_conditioned":
            specs.append(dict(name="multibudget_shared_control", learner="multibudget_shared_control",
                              entries=all_entries, matched_control="multibudget_shared_control"))
            specs[-2]["matched_control"] = "multibudget_shared_control"
    names = [spec["name"] for spec in specs]
    if len(names) != len(set(names)):
        raise ValueError("duplicate queue jobs; do not request aliases of the same variant together")
    return specs


def _preflight(spec):
    if spec.get("pending"):
        return spec["pending"]
    cached = _CachedRows(spec["entries"], cache_size=1)
    parents, counts = {"fit": set(), "val": set()}, {"fit": 0, "val": 0}
    for i in range(len(cached)):
        row = cached[i]
        missing = _required_row_fields(spec["learner"]) - set(row)
        if missing:
            return f"{spec['learner']} missing cache fields: {', '.join(sorted(missing))}"
        # Malformed existing labels are failures, not a missing-input excuse.
        _validate_cached_row(row, spec["learner"])
        parents[row["role"]].add(str(row["parent_id"]))
        counts[row["role"]] += 1
    if not all(counts.values()):
        return "both FIT and VAL rows are required"
    if parents["fit"] & parents["val"]:
        raise ValueError("training source-parent overlap between FIT and VAL")
    return None


def train_all(run_dir, device="cuda:0", steps=900, seeds=(11, 23, 37), *,
              variants=None, budget=256, batch_size=4, validation_every=100,
              model_config=None, lr=3e-4, continue_on_error=True, progress=None):
    """Train every feasible arm/seed, save each atomically, and resume per job.

    A running job interrupted before its selected checkpoint is saved restarts
    from its original seed; completed jobs are checksum verified and skipped.
    Changing cache/source/config after a completed job requires a new run.
    """
    run = Path(run_dir).resolve(); run.mkdir(parents=True, exist_ok=True)
    path = run / "training/ledger.json"
    ledger = json.loads(path.read_text()) if path.exists() else {"format_version": 1, "jobs": {}}
    variants = tuple(DEFAULT_VARIANTS if variants is None else variants)
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a nonempty unique sequence")
    entries, cache_hash, cache_pending = _cache_index(run)
    sources = {p.name: _sha(p) for p in (Path(__file__), Path(__file__).with_name("student.py"),
                Path(__file__).with_name("student_training.py"), Path(__file__).parents[1] / "paired_pruning/models.py")}
    source_hash = _digest(sources)
    completed = any(job.get("status") == "trained" for job in ledger["jobs"].values())
    if completed and (ledger.get("source_cache_hash") != cache_hash or ledger.get("source_code_hash") != source_hash):
        raise ValueError("cache or student source changed after completed training; use a new run")
    ledger.update(source_cache_hash=cache_hash, source_code_hash=source_hash,
                  sources=sources, updated=_now(), device=str(device), requested_seeds=list(seeds),
                  scope="training_only_QA_unmeasured")
    summaries = _inspect_entries(entries) if entries else []
    specs = _job_specs(run, summaries, variants) if summaries else [
        dict(name=variant, learner=VARIANT_ALIASES.get(variant, variant), entries=[], pending=cache_pending)
        for variant in variants]
    for spec in specs:
        pending = _preflight(spec)
        roster = [{key: entry[key] for key in ("path", "role", "parent_id", "item_id", "variant_view", "field_overrides") if key in entry}
                  for entry in spec["entries"]]
        for seed in seeds:
            key = f"{spec['name']}__seed_{seed}"
            config = dict(seed=seed, steps=steps, batch_size=batch_size, budget=budget, lr=lr,
                validation_every=validation_every, model_config=dict(model_config or {}),
                source_cache_hash=cache_hash, source_code_hash=source_hash,
                roster_sha256=_digest(roster), acquisition_sha256=spec.get("roster_sha256"))
            config_hash = _digest(config)
            previous = ledger["jobs"].get(key, {})
            if previous.get("status") == "trained":
                checkpoint_path = Path(previous["checkpoint"])
                if previous.get("config_hash") != config_hash or not checkpoint_path.is_file() or _sha(checkpoint_path) != previous.get("checkpoint_sha256"):
                    raise ValueError(f"completed checkpoint/config changed: {key}")
                continue
            job = dict(variant=spec["name"], learner=spec["learner"], seed=seed,
                       config_hash=config_hash, config=config, budget=budget,
                       source_cache_hash=cache_hash, roster=roster,
                       matched_control=spec.get("matched_control"), subset_audit=spec.get("subset_audit"), updated=_now())
            ledger["jobs"][key] = job
            if pending:
                job.update(status="pending_input", reason=pending)
                _atomic_json(path, ledger)
                if progress: progress(job=key, status="pending_input", reason=pending)
                continue
            job.update(status="running", started=_now())
            _atomic_json(path, ledger)
            if progress: progress(job=key, status="running")
            try:
                checkpoint = train_cached_variant(spec["entries"], spec["learner"], seed=seed,
                    steps=steps, batch_size=batch_size, budget=budget, device=device, lr=lr,
                    validation_every=validation_every, model_config=model_config)
                checkpoint["metadata"].update(source_cache_hash=cache_hash, source_code_hash=source_hash,
                    roster_sha256=config["roster_sha256"], queue_variant=spec["name"],
                    matched_control=spec.get("matched_control"), acquisition=spec.get("acquisition", {}),
                    subset_audit=spec.get("subset_audit"))
                destination = run / "checkpoints" / (key + ".pt")
                _atomic_torch(destination, checkpoint)
                job.update(status="trained", checkpoint=str(destination), checkpoint_sha256=_sha(destination),
                    selected_step=checkpoint["selected_step"], validation_loss=checkpoint["validation_loss"],
                    train_history=checkpoint["train_history"], validation_history=checkpoint["validation_history"],
                    metadata=checkpoint["metadata"], completed=_now())
                del checkpoint
            except Exception:
                job.update(status="failed", error=traceback.format_exc(), completed=_now())
                _atomic_json(path, ledger)
                if not continue_on_error:
                    raise
            _atomic_json(path, ledger)
            if progress: progress(job=key, status=job["status"])
    statuses = [job["status"] for job in ledger["jobs"].values()]
    ledger.update(updated=_now(), status="trained" if statuses and all(s == "trained" for s in statuses) else "partial",
        counts={status: statuses.count(status) for status in sorted(set(statuses))})
    _atomic_json(path, ledger)
    return ledger


def _inference_batch(engine, public, ctx, learner, budget, input_builder=None):
    """Build tensors from public inputs and fresh context; no cached labels."""
    features = torch.stack([ctx["V"], *ctx["DS"]])[None]
    q = ctx["question_embeddings"][None]
    batch = dict(features=features, question=q,
                 question_mask=torch.ones(q.shape[:2], device=q.device, dtype=torch.bool))
    if learner == "frozen_context":
        from . import runtime
        context = runtime.contextual_question(engine, ctx["question_embeddings"])
        batch["contextual_question"] = context[None]
    if learner == "role_options":
        if input_builder is None:
            try:
                input_builder = importlib.import_module("scripts.idea_sweep.features").inference_inputs
            except (ImportError, AttributeError) as exc:
                raise ValueError("role/options evaluation needs public-input inference_inputs helper") from exc
        additions = input_builder(engine, public, ctx, learner)
        if not isinstance(additions, Mapping):
            raise ValueError("inference input helper must return a batch mapping")
        forbidden = {"answer", "answers", "teacher", "alias_maps", "gold", "label", "labels"}
        if forbidden & set(additions):
            raise ValueError("inference helper returned forbidden label fields")
        batch.update(additions)
    if learner == "budget_conditioned":
        batch["budget"] = budget
    return batch


def infer_trained(engine, public, model, learner, *, budget=256, cap=128, fixed=False,
                  input_builder=None):
    """Fresh encoder + input preparation + selector + native generation, fully timed."""
    from . import runtime
    from scripts.paired_pruning.models import select_keep
    runtime.sync(); start = time.perf_counter()
    ctx = runtime.prepare_context(engine, public)
    batch = _inference_batch(engine, public, ctx, learner, budget, input_builder)
    with torch.no_grad():
        output = forward_student(model, batch, VARIANT_IDEAS[learner], budget)
        keep = select_keep(output, budget)[0]
    result = runtime.generate(engine, ctx, keep, cap, fixed)
    elapsed = 1000 * (result.pop("generation_ready_perf_counter") - start)
    result.update(elapsed_ms=elapsed, source_visual_count=ctx["prep"]["n_vis"],
        input_preparation_included=True, selector_included=True,
        contextual_layers_included=learner == "frozen_context")
    return result


def evaluate_trained(engine, run_dir, manifest, models=None, *, roles=("screen",), job_keys=None,
                     budget=256, cap=128, input_builder=None, progress=None,
                     timing=True, timing_blocks=3, timing_warmup=2):
    """Evaluate every trained seed on every requested held-out panel item.

    Uses fresh native contexts per call, with full context/role overhead charged.
    The manifest may include answers for scoring only; runtime.public_item strips
    them before preparation/model inference. Existing results resume per call.
    """
    from . import runtime
    from .storage import Store
    run = Path(run_dir).resolve()
    ledger = json.loads((run / "training/ledger.json").read_text())
    requested = set(ledger["jobs"]) if job_keys is None else set(job_keys)
    if requested - set(ledger["jobs"]):
        raise ValueError(f"unknown evaluation jobs: {sorted(requested - set(ledger['jobs']))}")
    path = run / "training/evaluation.json"
    state = {"format_version": 1, "scope": "heldout_generation", "jobs": {}}
    if path.exists():
        state = json.loads(path.read_text())
    store = Store(run / "results.sqlite")
    try:
        for key, job in ledger["jobs"].items():
            if key not in requested:
                continue
            if job["status"] != "trained":
                state["jobs"][key] = {"status": "pending_training", "training_status": job["status"]}
                continue
            checkpoint = Path(job["checkpoint"])
            if _sha(checkpoint) != job["checkpoint_sha256"]:
                raise ValueError(f"checkpoint changed before QA: {key}")
            if models is not None and key in models:
                model = models[key]
            else:
                model, _ = load_trained_student(checkpoint, engine.model.device)
            model.eval().requires_grad_(False)
            learner = job["learner"]
            summary = {"status": "running", "checkpoint_sha256": job["checkpoint_sha256"],
                       "roles": dict(state["jobs"].get(key, {}).get("roles", {})), "budget": budget,
                       "seed": job["seed"], "selection": "all_preregistered_seeds_without_best_seed_selection"}
            state["jobs"][key] = summary
            for role in roles:
                if role not in ("screen", "confirm"):
                    raise ValueError("student QA accepts only screen and confirm roles")
                for dataset, splits in manifest["datasets"].items():
                    items = splits.get(role, [])
                    for item in items:
                        if store.has(role, item["item_id"], key, cap):
                            continue
                        result = infer_trained(engine, runtime.public_item(item), model, learner,
                            budget=budget, cap=cap, input_builder=input_builder)
                        score = runtime.score_item(item, result["text"])
                        store.put(role, item["item_id"], key, dict(result, score=score,
                            dataset=dataset, parent_id=item["parent_id"], saved=_now()), cap)
                        if progress: progress(job=key, phase=role, item=item["item_id"])
                results = [r for r in store.rows(role) if r["arm"] == key and r["cap"] == cap]
                summary["roles"][role] = {dataset: {"n": len(rr), "score": sum(r["score"] for r in rr) / len(rr),
                    "truncated": sum(r["truncated"] for r in rr)} for dataset in sorted({r["dataset"] for r in results})
                    if (rr := [r for r in results if r["dataset"] == dataset])}
                _atomic_json(path, state)
            if timing:
                for dataset, splits in manifest["datasets"].items():
                    for item in splits.get("dev", []):
                        for fixed_cap in (1, 16):
                            if all(store.has("student_timing", item["item_id"], key, fixed_cap, b) for b in range(timing_blocks)):
                                continue
                            for _ in range(timing_warmup):
                                infer_trained(engine, runtime.public_item(item), model, learner, budget=budget,
                                              cap=fixed_cap, fixed=True, input_builder=input_builder)
                            for block in range(timing_blocks):
                                if store.has("student_timing", item["item_id"], key, fixed_cap, block):
                                    continue
                                result = infer_trained(engine, runtime.public_item(item), model, learner,
                                    budget=budget, cap=fixed_cap, fixed=True, input_builder=input_builder)
                                if len(result["token_ids"]) != fixed_cap or result["elapsed_ms"] <= 0:
                                    raise ValueError("invalid fixed-generation timing")
                                store.put("student_timing", item["item_id"], key, dict(result, dataset=dataset,
                                    parent_id=item["parent_id"], saved=_now()), fixed_cap, block)
            summary.update(status="complete", completed=_now())
            _atomic_json(path, state)
            del model
    finally:
        store.close()
    state.update(updated=_now(), status="complete" if all(j["status"] == "complete" for j in state["jobs"].values()) else "partial")
    _atomic_json(path, state)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=900)
    arguments = parser.parse_args()
    result = train_all(arguments.run_dir, arguments.device, arguments.steps)
    print(json.dumps({"status": result["status"], "counts": result["counts"]}), flush=True)
