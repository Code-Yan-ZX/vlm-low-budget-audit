"""Execute the frozen paired breadth panel on one Qwen2.5-VL-7B."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_repair.common import MIN_PIXELS, MAX_PIXELS, MODEL, UPSTREAM, read, status, save, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .connector import CONNECTOR_ARMS, CONNECTOR_IDENTITY_ARMS, connector_context
from .decoder import DECODER_ARMS, DECODER_IDENTITY, decoder_context
from .prepare import ordered
from .sfpruner import sfpruner_context

BASELINES = ("rres20", "uniform118", "hawk20")
SF_ARMS = ("sfpruner", "sfpruner_saliency", "sfpruner_ridge")
CANDIDATES = (*CONNECTOR_ARMS, *DECODER_ARMS, *SF_ARMS)
IDENTITIES = (*CONNECTOR_IDENTITY_ARMS, DECODER_IDENTITY)
LONG = {"connector_dense_long", "connector_sparse_long"}
TIMING_REPEATS, NATURAL_CAP, POST_LOAD_SECONDS = 2, 64, 5400
ARM_ERRORS = (RuntimeError, ValueError, TypeError, AttributeError, IndexError, KeyError)


def interface(result):
    prefill = result["runtime"]["prefill"]
    return (result["image_grid_thw"], result["input_ids_sha256"], result["actual_keep_tokens"],
            prefill["position_ids"], prefill["cache_position"],
            result["runtime"]["prefill_cache_length"], result["runtime"]["cache_sequence_length"])


class Study:
    def __init__(self, run, journal, gpu, monitor, engine):
        self.run, self.journal, self.gpu, self.monitor, self.engine = run, journal, gpu, monitor, engine
        self.deadline = time.perf_counter() + POST_LOAD_SECONDS
        self.panel = read(run / "panel.json")
        self.items = {item["id"]: item for item in self.panel["items"]}
        self.partials = {}

    def phase(self, name, **details):
        status(self.run, name, count=self.journal.counts(), **details)

    def context(self, arm, gate):
        if arm in (*CONNECTOR_ARMS, *CONNECTOR_IDENTITY_ARMS):
            return connector_context(self.engine, arm, gate=gate)
        if arm in (*DECODER_ARMS, DECODER_IDENTITY):
            return decoder_context(self.engine, arm, gate=gate)
        if arm in SF_ARMS:
            return sfpruner_context(self.engine, arm, gate=gate)
        return nullcontext({})

    def request_options(self, arm, item):
        if arm in ("hawk20", *SF_ARMS):
            return {"variant": "hawk20"}
        if arm == "uniform118":
            with self.engine.Image.open(item["image_path"]) as image:
                width, height = image.size
            native_h, native_w = self.engine.smart_resize(
                height, width, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
            nominal_k = math.ceil(.2 * (native_h * native_w // 784))
            pixels = math.ceil(1.18 * nominal_k) * 784
            return {"variant": "full", "min_pixels": pixels, "max_pixels": pixels}
        return {"variant": "rres20"}

    def call(self, uid, arm, kind, repeat=0):
        gate = kind == "gate"
        forced = kind != "qa"
        cap = (1 if gate else 16) if forced else NATURAL_CAP
        item = self.items[uid]
        key = Journal.key(kind, item, arm, repeat, cap)
        existing = self.journal.db.execute(
            "SELECT payload_json FROM records WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?", key
        ).fetchone()
        if existing:
            return json.loads(existing[0])
        for _ in range(3 if forced else 1):
            left = self.deadline - time.perf_counter()
            if left <= 0:
                raise TimeoutError("Post-load budget exhausted")
            before = self.monitor.sample()
            if GPU.external(before, os.getpid()):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + left, allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                tick = time.perf_counter()
                options = self.request_options(arm, item)
                with self.context(arm, gate) as audit:
                    result = self.engine.answer(
                        item["image_path"], item["prompt"], **options, max_new_tokens=cap,
                        force_length=forced, gate_mode=gate, deadline=self.deadline,
                        seed=20261124, return_first_logits=gate,
                    )
                request_ms = (time.perf_counter() - tick) * 1000
                after = self.monitor.sample()
                resource = self.monitor.competition(before["unix"], after["unix"])
                first = result.pop("first_logits_cpu", None)
                if first is not None:
                    torch = self.engine.torch
                    result["first_logits_finite"] = bool(torch.isfinite(first).all())
                    result["first_logits_sha256"] = hashlib.sha256(
                        first.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                result.update(id=uid, parent=item["parent"], dataset=item["dataset"], resource=resource,
                              arm_operator=audit, complete_wall_ms=request_ms)
            except Exception as error:
                self.journal.finish(attempt, key, item,
                                    {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, result, "returned_unvalidated", False)
            valid = (
                result["status"] == "complete" and not result["deadline_exceeded_on_return"]
                and all(result["runtime_integrity"].values()) and 0 < result["generated_tokens"] <= cap
                and (not forced or result["generated_tokens"] == cap)
                and (not gate or result["first_logits_finite"])
            )
            if not valid:
                self.journal.mark_unqualified(attempt, "runtime_or_budget_check_failed")
                raise ValueError(f"Invalid request {key}")
            if forced and resource["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return result
        raise RuntimeError(f"No clean fixed-length sample for {key}")

    def gates(self):
        stock = {uid: self.call(uid, "rres20", "gate") for uid in self.panel["gates"]}
        checks, qualified, long_controls = {}, ["rres20"], {}
        for arm in (*IDENTITIES, *BASELINES[1:], *CANDIDATES):
            try:
                rows = {}
                for uid, reference in stock.items():
                    row = self.call(uid, arm, "gate")
                    if arm in IDENTITIES:
                        if (interface(row), row["first_logits_sha256"], row["raw_generated_ids"]) != (
                            interface(reference), reference["first_logits_sha256"], reference["raw_generated_ids"]
                        ):
                            raise ValueError("Identity gate changed output or native interface")
                    if arm in (*CONNECTOR_ARMS, *DECODER_ARMS) and arm not in LONG:
                        if interface(row) != interface(reference):
                            raise ValueError("Short intervention changed IDs, positions or cache length")
                    if arm in LONG:
                        _, h, w = reference["image_grid_thw"][0]
                        if row["image_grid_thw"] != [[1, 2 * h, 2 * w]]:
                            raise ValueError("Long intervention did not double both grid axes")
                        paired = long_controls.setdefault(uid, interface(row))
                        if paired != interface(row):
                            raise ValueError("Long crossover controls do not share interface")
                    rows[uid] = {"grid": row["image_grid_thw"], "k": row["actual_keep_tokens"],
                                 "same_logits_as_stock": row["first_logits_sha256"] == reference["first_logits_sha256"],
                                 "operator": row["arm_operator"]}
                checks[arm] = {"passed": True, "items": rows}
                if arm not in IDENTITIES:
                    qualified.append(arm)
            except ARM_ERRORS as error:
                checks[arm] = {"passed": False, "error": repr(error), "traceback": traceback.format_exc()}
                self.engine.torch.cuda.empty_cache()
            save(self.run / "gpu_gates.json", checks)
        for arm in SF_ARMS:
            if arm in qualified and any(checks[arm]["items"][uid]["k"] != checks["hawk20"]["items"][uid]["k"]
                                        for uid in stock):
                qualified.remove(arm)
                self.journal.event("gate_k_mismatch", {"arm": arm})
        disabled = set()
        if not all(checks[arm]["passed"] for arm in CONNECTOR_IDENTITY_ARMS):
            disabled.update(CONNECTOR_ARMS)
        if not checks[DECODER_IDENTITY]["passed"]:
            disabled.update(DECODER_ARMS)
        if not all(arm in qualified for arm in BASELINES):
            raise RuntimeError("One or more shared reference gates failed")
        return [arm for arm in qualified if arm not in disabled]

    def stages(self):
        self.phase("gpu_gates")
        arms = self.gates()
        self.journal.put("qualified_arms", arms, immutable=True)
        self.phase("warmup", arms=arms)
        for arm in arms:
            self.try_call(self.panel["timing"][0], arm, "warmup")
        self.phase("timing", arms=arms)
        for repeat in range(TIMING_REPEATS):
            for uid in ordered(self.panel["timing"], f"timing/{repeat}"):
                for arm in ordered(arms, f"timing/{repeat}/{uid}"):
                    self.try_call(uid, arm, "timing", repeat)
            self.phase("timing", arms=arms, interrupted_arms=self.partials)
        self.phase("qa", arms=arms, interrupted_arms=self.partials)
        for i, uid in enumerate(ordered(self.items, "qa"), 1):
            for arm in ordered(arms, f"qa/{uid}"):
                self.try_call(uid, arm, "qa")
            if i % 8 == 0:
                self.phase("qa", arms=arms, interrupted_arms=self.partials)
        return arms

    def try_call(self, uid, arm, kind, repeat=0):
        if arm in self.partials:
            return
        try:
            self.call(uid, arm, kind, repeat)
        except ARM_ERRORS as error:
            if arm in BASELINES:
                raise
            self.partials[arm] = {"id": uid, "kind": kind, "error": repr(error)}
            self.journal.event("arm_interrupted", self.partials[arm] | {"arm": arm})
            self.engine.torch.cuda.empty_cache()


def execute(run, study_class=Study):
    with (run / "owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze = verify_freeze(run)
        if (run / "status.json").exists() and read(run / "status.json")["stage"] == "inference_complete":
            raise RuntimeError("Inference already completed")
        gpu = GPU()
        status(run, "waiting_gpu", freeze_sha256=freeze)
        wait_clear(gpu, owner=-1, deadline=time.time() + 1800, minimum_free_bytes=38 * 2**30,
                   allow_ollama_unload=False)
        journal = Journal(run / "requests.sqlite")
        monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
        try:
            journal.put("freeze_sha256", freeze, immutable=True)
            journal.interrupt_orphans()
            monitor.thread.start()
            status(run, "model_loading", freeze_sha256=freeze)
            engine = Engine(MODEL, upstream_path=UPSTREAM)
            save(run / "runtime.json", engine.metadata)
            study = study_class(run, journal, gpu, monitor, engine)
            arms = study.stages()
            status(run, "inference_complete", count=journal.counts(), arms=arms,
                   interrupted_arms=study.partials, exit_code=0)
        except BaseException as error:
            status(run, "failed", error=repr(error), traceback=traceback.format_exc(),
                   count=journal.counts(), exit_code=1)
            raise
        finally:
            monitor.close()
            journal.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    execute(parser.parse_args().run.resolve())
