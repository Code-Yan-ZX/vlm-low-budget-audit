"""Evaluate three first-block controls and compare paired end-to-end latency."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_repair.common import read, save, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .protocol import (
    ALPHA, GATE_ARM_COUNT, INTERFACE, NATURAL_CAP, POST_LOAD_SECONDS, QA_ARMS,
    QUEUE_SECONDS, RUN, TIMING_ARMS, TIMING_CAP, TIMING_REPEATS, order,
)
from .runtime import Runtime


class Study:
    def __init__(self, run, runtime, monitor, gpu, journal, started):
        self.run, self.runtime, self.monitor, self.gpu, self.journal = run, runtime, monitor, gpu, journal
        self.panel = read(run / "panel.json")
        self.items = {r["id"]: r for r in read(run / self.panel["items_manifest"])["items"]}
        self.geometry = read(run / "data/geometry.json")
        self.sizes = read(run / "data/source_sizes.json")
        self.deadline = started + POST_LOAD_SECONDS
        self.expected = {"gate": len(self.panel["gates"]) * GATE_ARM_COUNT, "warmup": len(TIMING_ARMS),
                         "timing": len(self.panel["timing"]) * len(TIMING_ARMS) * TIMING_REPEATS,
                         "diagnostic": len(self.panel["timing"]), "qa": len(self.panel["main"]) * len(QA_ARMS)}
        save(run / "execution_plan.json", {"expected": self.expected, "timing_arms": TIMING_ARMS,
                                           "timing_repeats": TIMING_REPEATS})

    def phase(self, stage, **details):
        status(self.run, stage, count=self.journal.counts(), expected=self.expected, **details)

    def request_geometry(self, uid, arm):
        stock = self.geometry[uid]["rres20"]
        if arm != "uniform118":
            return stock
        pixels = math.ceil((stock["pixels"] // 784) * 1.18) * 784
        width, height = self.sizes[uid]
        resize = self.runtime.engine.smart_resize
        h, w = resize(height, width, factor=28, min_pixels=pixels, max_pixels=pixels)
        return {"pixels": pixels, "grid": [1, h // 14, w // 14], "tokens": h*w // 784}

    def call(self, uid, kind, arm, *, repeat=0, forced=False, capture=False, cap=None):
        cap = cap or (TIMING_CAP if forced else NATURAL_CAP)
        item = self.items[uid]
        plan = self.request_geometry(uid, arm)
        key = Journal.key(kind, item, arm, repeat, cap)
        options = {"uniform_pixels": plan["pixels"]} if arm == "uniform118" else {}
        method = "uniform" if options else arm
        for _ in range(3 if forced else 1):
            if time.perf_counter() >= self.deadline:
                raise TimeoutError("Post-load budget exhausted")
            before = self.monitor.sample()
            if GPU.external(before):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + self.deadline - time.perf_counter(),
                           allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                result, view = self.runtime.answer(item, method, cap, forced=forced, identity=capture,
                                                   deadline=self.deadline, **options)
            except Exception as error:
                self.journal.finish(attempt, key, item, {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            after = self.monitor.sample()
            resource = self.monitor.competition(before["unix"], after["unix"])
            logits = result.pop("first_logits_cpu", None)
            if logits is not None:
                as_bytes = logits.contiguous().view(self.runtime.torch.uint8).numpy().tobytes()
                result["first_logits_sha256"] = hashlib.sha256(as_bytes).hexdigest()
            result.update(id=uid, parent=item["parent"], dataset=item["dataset"], view=view, resource=resource)
            self.journal.finish(attempt, key, item, result, "returned_unvalidated", False)
            valid = (
                result["status"] == "complete" and not result["deadline_exceeded_on_return"]
                and bool(result.get("runtime_integrity")) and all(result["runtime_integrity"].values())
                and 0 < result["generated_tokens"] <= cap and (not forced or result["generated_tokens"] == cap)
                and result["image_grid_thw"] == [plan["grid"]]
                and result["initial_visual_tokens"] == result["actual_keep_tokens"] == plan["tokens"]
                and result["min_pixels"] == result["max_pixels"] == plan["pixels"]
                and view["vision_calls"] == 1
            )
            if not valid:
                self.journal.mark_unqualified(attempt, "native_invalid")
                raise RuntimeError(f"Interface or budget check failed: {key}")
            if forced and resource["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return result, logits
        raise RuntimeError(f"No uncontended fixed-length request after three attempts: {key}")

    def gates(self):
        with (self.run / self.panel["references"]).open(encoding="utf-8") as handle:
            wanted = set(self.panel["gates"])
            refs = {r["id"]: r for r in map(json.loads, handle) if r["id"] in wanted}
        checks = []
        torch = self.runtime.torch
        for uid in self.panel["gates"]:
            stock, stock_logits = self.call(uid, "gate", "rres20", forced=True, capture=True)
            tested = {}
            for arm in ("shallow_dense", "supplement_zero", *QA_ARMS):
                result, logits = self.call(uid, "gate", arm, forced=True, capture=True)
                op = result["view"]["operator"]
                _, h, w = stock["image_grid_thw"][0]
                trial = {
                    "input_positions_cache": all(result[k] == stock[k] for k in INTERFACE),
                    "same_low_rgb": result["view"]["low_rgb_sha256"] == stock["view"]["low_rgb_sha256"],
                    "dense_patches_match_native_processor": op["dense_input_matches_native_processor"],
                    "dense_first_block_only": (
                        op["dense_grid_thw"] == [1, h*2, w*2] and op["coarse_grid_thw"] == [1, h, w]
                        and op["dense_block0_calls"] == 1 and op["late_block_count"] == 31
                        and list(op["late_block_patch_counts"].values()) == [h*w]*31
                    ),
                    "finite_logits": bool(torch.isfinite(logits).all()),
                }
                if arm != "shallow_dense":
                    trial["reference"] = op["reference_passed"]
                    trial["native_block_called_as_specified"] = (
                        op["stock_block0_calls"] == (0 if arm == "weak_replace" else 1)
                    )
                    trial["fixed_alpha"] = op["alpha"] == (0. if arm == "supplement_zero" else ALPHA)
                if arm == "supplement_zero":
                    trial["exact_stock_logits"] = bool(torch.equal(logits, stock_logits))
                    trial["exact_stock_generation"] = result["raw_generated_ids"] == stock["raw_generated_ids"]
                tested[arm] = trial
            for arm in ("rres20", "shallow_dense"):
                fresh, _ = self.call(uid, "gate", arm)
                ref = refs[uid]
                tested[arm + "_history"] = {
                    "stock_history_answer_and_ids": (fresh["text"] == ref["predictions"][arm]
                                                     and fresh["output_token_ids"] == ref["output_ids"][arm]),
                    "stock_history_geometry": (fresh["image_grid_thw"] == ref["grids"][arm]
                                               and fresh["actual_keep_tokens"] == ref["visual_tokens"][arm]),
                }
            checks.append({"id": uid, "arms": tested})
        save(self.run / "gpu_gates.json", checks)
        if not all(all(arm.values()) for row in checks for arm in row["arms"].values()):
            raise RuntimeError("7B native, numerical or geometry gate failed")

    def run_stages(self):
        self.phase("gpu_gates")
        self.gates()
        self.phase("timing")
        for arm in TIMING_ARMS:
            self.call(self.panel["timing"][0], "warmup", arm, forced=True)
        for repeat in range(TIMING_REPEATS):
            for i, uid in enumerate(order(self.panel["timing"], f"timing-{repeat}"), 1):
                for arm in order(TIMING_ARMS, f"timing-{repeat}-{uid}"):
                    self.call(uid, "timing", arm, repeat=repeat, forced=True)
                if i % 6 == 0:
                    self.phase("timing")
        self.phase("diagnostic")
        for uid in self.panel["timing"]:
            self.call(uid, "diagnostic", "supplement", forced=True, capture=True, cap=1)
        self.phase("qa")
        for i, uid in enumerate(order(self.panel["main"], "qa"), 1):
            for arm in order(QA_ARMS, f"qa-{uid}"):
                self.call(uid, "qa", arm)
            if i % 20 == 0:
                self.phase("qa")
        count = self.journal.counts()
        if count != self.expected:
            raise RuntimeError(f"Incomplete request roster: {count}")
        return count


def execute(run):
    journal = monitor = None
    try:
        freeze = verify_freeze(run)
        gpu = GPU()
        status(run, "waiting_gpu", freeze_sha256=freeze)
        wait_clear(gpu, owner=-1, deadline=time.time() + QUEUE_SECONDS, minimum_free_bytes=38*2**30,
                   allow_ollama_unload=False)
        journal = Journal(run / "requests.sqlite")
        journal.put("freeze_sha256", freeze, immutable=True)
        monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "model_loading", freeze_sha256=freeze)
        runtime = Runtime()
        started = time.perf_counter()
        save(run / "runtime.json", runtime.engine.metadata)
        count = Study(run, runtime, monitor, gpu, journal, started).run_stages()
        monitor.close()
        monitor = None
        journal.close()
        journal = None
        status(run, "inference_complete", count=count, post_load_seconds=time.perf_counter() - started)
        return count
    except BaseException as error:
        status(run, "failed", error=repr(error), traceback=traceback.format_exc(),
               count=journal.counts() if journal else {}, exit_code=1)
        raise
    finally:
        if monitor:
            monitor.close()
        if journal:
            journal.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    execute(parser.parse_args().run.resolve())
