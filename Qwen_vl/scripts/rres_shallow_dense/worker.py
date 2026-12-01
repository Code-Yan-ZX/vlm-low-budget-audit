"""Evaluate one fixed intervention with frozen official questions and paired clocks."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import time
import traceback

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_repair.common import read, save, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .protocol import (
    BASELINES, CALIBRATION_ARMS, CANDIDATE, EXTRA_FACTORS, GATE_FIELDS, INTERFACE_FIELDS,
    MATCH_TOLERANCE, NATURAL_CAP, POST_LOAD_SECONDS, TEXT, TIMING_ARMS, TIMING_CAP,
    TIMING_REPEATS, stable_order,
)
from .runtime import Runtime


class Study:
    def __init__(self, run, panel, runtime, gpu, monitor, journal, started):
        self.run, self.panel, self.runtime = run, panel, runtime
        self.gpu, self.monitor, self.journal = gpu, monitor, journal
        self.deadline = started + POST_LOAD_SECONDS
        self.items = {row["id"]: row for row in read(run / "data/manifest.json")["items"]}
        self.geometry = read(run / "data/geometry.json")
        self.source_sizes = read(run / "data/source_sizes.json")
        self.factors = {"rres20": 1., "uniform106": 1.06, "uniform112": 1.12} | {
            f"uniform{round(factor * 100)}": factor for factor in EXTRA_FACTORS
        }

    def phase(self, name, **details):
        status(self.run, name, count=self.journal.counts(), **details)

    def request_geometry(self, uid, arm):
        if arm in (CANDIDATE, "identity"):
            return self.geometry[uid]["rres20"]
        if arm in BASELINES:
            return self.geometry[uid][arm]
        width, height = self.source_sizes[uid]
        requested = self.geometry[uid]["rres20"]["pixels"] // 784
        pixels = math.ceil(requested * self.factors[arm]) * 784
        resize = self.runtime.engine.smart_resize
        target_height, target_width = resize(height, width, factor=28, min_pixels=pixels, max_pixels=pixels)
        return {"pixels": pixels, "grid": [1, target_height // 14, target_width // 14],
                "tokens": target_height * target_width // 784}

    def call(self, uid, kind, arm, *, repeat=0, forced=False, identity=False, matched_arm=None):
        remaining = self.deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("Post-load budget exhausted")
        item = self.items[uid]
        actual_arm = matched_arm or arm
        plan = self.request_geometry(uid, actual_arm)
        cap = TIMING_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        if self.journal.has(key):
            raise ValueError(f"Duplicate request {key}")
        runtime_arm = actual_arm if actual_arm in (CANDIDATE, "rres20", "identity") else "uniform"
        options = {"uniform_pixels": plan["pixels"]} if runtime_arm == "uniform" else {}
        for _ in range(3 if forced else 1):
            before = self.monitor.sample()
            if GPU.external(before):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + self.deadline - time.perf_counter(),
                           allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                result, view = self.runtime.answer(item, runtime_arm, cap, forced=forced, identity=identity,
                                                   deadline=self.deadline, **options)
            except Exception as error:
                failure = {"error": repr(error), "traceback": traceback.format_exc()}
                self.journal.finish(attempt, key, item, failure, "request_exception", False)
                raise
            after = self.monitor.sample()
            resource = self.monitor.competition(before["unix"], after["unix"])
            logits = result.pop("first_logits_cpu", None)
            if logits is not None:
                torch = self.runtime.engine.torch
                result["first_logits_sha256"] = hashlib.sha256(
                    logits.contiguous().view(torch.uint8).numpy().tobytes()
                ).hexdigest()
            result.update(id=uid, dataset=item["dataset"], parent=item["parent"], resource=resource, view=view)
            self.journal.finish(attempt, key, item, result, "returned_unvalidated", False)
            valid = (
                result["status"] == "complete" and not result["deadline_exceeded_on_return"]
                and bool(result.get("runtime_integrity")) and all(result["runtime_integrity"].values())
                and 0 < result["generated_tokens"] <= cap
                and (not forced or result["generated_tokens"] == cap)
                and result["image_grid_thw"] == [plan["grid"]]
                and result["initial_visual_tokens"] == result["actual_keep_tokens"] == plan["tokens"]
                and result["min_pixels"] == result["max_pixels"] == plan["pixels"]
                and view["vision_calls"] == 1
            )
            if not valid:
                self.journal.mark_unqualified(attempt, "native_invalid")
                raise RuntimeError(f"Native interface or budget failed: {key}")
            if forced and resource["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return result, logits
        raise RuntimeError(f"No uncontended fixed-length request after three attempts: {key}")

    def gates(self):
        torch = self.runtime.engine.torch
        with (self.run / "data/references.jsonl").open(encoding="utf-8") as handle:
            refs = {row["id"]: row for row in map(json.loads, handle)}
        checks = []
        max_grid = max(self.items, key=lambda uid: self.geometry[uid]["rres20"]["tokens"])
        gate_ids = list(dict.fromkeys([*self.panel["gates"], max_grid]))
        for uid in gate_ids:
            stock, stock_logits = self.call(uid, "gate", "rres20", forced=True, identity=True)
            identity, identity_logits = self.call(uid, "gate", "identity", forced=True, identity=True)
            proposed, proposed_logits = self.call(uid, "gate", CANDIDATE, forced=True, identity=True)
            operator = proposed["view"]["operator"]
            grid = stock["image_grid_thw"][0]
            checks.append({"id": uid, "checks": {
                "identity_logits": bool(torch.equal(stock_logits, identity_logits)),
                "identity_output_and_cache": all(stock[k] == identity[k] for k in GATE_FIELDS),
                "candidate_finite": bool(torch.isfinite(proposed_logits).all()),
                "candidate_interface": all(stock[k] == proposed[k] for k in INTERFACE_FIELDS),
                "candidate_positions_and_cache": stock["runtime"] == proposed["runtime"],
                "candidate_same_rgb": stock["view"]["low_rgb_sha256"] == proposed["view"]["low_rgb_sha256"],
                "dense_patches_match_processor": operator["dense_input_matches_native_processor"],
                "dense_first_block_only": (
                    operator["dense_block0_calls"] == 1 and operator["stock_block0_calls"] == 0
                    and operator["dense_grid_thw"] == [1, grid[1] * 2, grid[2] * 2]
                    and operator["coarse_grid_thw"] == grid and operator["late_block_count"] == 31
                    and list(operator["late_block_patch_counts"].values()) == [grid[1] * grid[2]] * 31
                ),
            }})
            ref = refs[uid]
            for arm in BASELINES:
                result, _ = self.call(uid, "gate", arm)
                checks.append({"id": uid, "arm": arm, "checks": {
                    "historical_generated_ids": result["output_token_ids"] == ref["output_ids"][arm],
                    "historical_answer": result["text"] == ref["predictions"][arm],
                    "historical_grid": result["image_grid_thw"] == ref["grids"][arm],
                    "historical_k": result["actual_keep_tokens"] == ref["visual_tokens"][arm],
                }})
        save(self.run / "gpu_gates.json", checks)
        if not all(all(row["checks"].values()) for row in checks):
            raise RuntimeError("7B identity, historical output or A interface gate failed")
        return len(gate_ids) * 6

    def choose_latency(self):
        samples = {arm: [] for arm in CALIBRATION_ARMS}
        warm_uid = self.panel["calibration"][0]
        for arm in CALIBRATION_ARMS:
            self.call(warm_uid, "warmup", arm, forced=True)
        for uid in stable_order(self.panel["calibration"], "calibration"):
            for arm in stable_order(CALIBRATION_ARMS, f"calibration-{uid}"):
                result, _ = self.call(uid, "calibration", arm, forced=True)
                samples[arm].append(result["elapsed_ms"])
        means = {arm: mean(values) for arm, values in samples.items()}
        ratios = {arm: means[arm] / means[CANDIDATE] - 1. for arm in self.factors}
        arm = min(self.factors, key=lambda key: (abs(ratios[key]), self.factors[key]))
        choice = {"arm": "uniform_matched" if arm not in BASELINES else arm, "resize_arm": arm,
                  "factor": self.factors[arm], "is_new": arm not in BASELINES,
                  "calibration_relative_diff": ratios[arm], "calibration_means_ms": means,
                  "within_calibration_tolerance": abs(ratios[arm]) <= MATCH_TOLERANCE,
                  "max_abs_relative_diff": MATCH_TOLERANCE}
        save(self.run / "data/latency_choice.json", choice)
        return choice

    def run_stages(self):
        self.phase("gpu_gates")
        gate_count = self.gates()
        self.phase("calibration")
        choice = self.choose_latency()
        matched_arm = choice["resize_arm"] if choice["is_new"] else None
        run_matched = bool(matched_arm and choice["within_calibration_tolerance"])
        timing_arms = [*TIMING_ARMS, "uniform_matched"] if run_matched else list(TIMING_ARMS)
        matched_qa_ids = self.panel["main"][TEXT] if run_matched else []
        count = {"gate": gate_count, "warmup": len(CALIBRATION_ARMS),
                 "calibration": len(self.panel["calibration"]) * len(CALIBRATION_ARMS),
                 "timing": len(self.panel["timing"]) * len(timing_arms) * TIMING_REPEATS,
                 "qa": sum(map(len, self.panel["main"].values())) + len(matched_qa_ids)}
        save(self.run / "execution_plan.json", {"expected": count, "timing_arms": timing_arms,
                                               "timing_repeats": TIMING_REPEATS, "matched_qa_ids": matched_qa_ids})
        self.phase("timing", expected=count)
        for repeat in range(TIMING_REPEATS):
            for index, uid in enumerate(stable_order(self.panel["timing"], f"timing-{repeat}"), 1):
                for arm in stable_order(timing_arms, f"timing-{repeat}-{uid}"):
                    self.call(uid, "timing", arm, forced=True, repeat=repeat,
                              matched_arm=matched_arm if arm == "uniform_matched" else None)
                if index % 6 == 0:
                    self.phase("timing", expected=count)
        for dataset, ids in self.panel["main"].items():
            self.phase("qa", active_dataset=dataset, expected=count)
            arms = (CANDIDATE, "uniform_matched") if run_matched and dataset == TEXT else (CANDIDATE,)
            for index, uid in enumerate(ids, 1):
                for arm in stable_order(arms, f"qa-{uid}"):
                    self.call(uid, "qa", arm, matched_arm=matched_arm if arm == "uniform_matched" else None)
                if index % 25 == 0:
                    self.phase("qa", active_dataset=dataset, finished_in_domain=index, expected=count)
        actual = self.journal.counts()
        if actual != count:
            raise RuntimeError(f"Request roster incomplete: expected {count}, got {actual}")
        return actual


def execute(run):
    journal = monitor = None
    try:
        freeze = verify_freeze(run)
        panel = read(run / "panel.json")
        journal = Journal(run / "requests.sqlite")
        journal.put("freeze_sha256", freeze, immutable=True)
        gpu = GPU()
        monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "model_loading", freeze_sha256=freeze)
        runtime = Runtime()
        started = time.perf_counter()
        save(run / "runtime.json", runtime.engine.metadata)
        count = Study(run, panel, runtime, gpu, monitor, journal, started).run_stages()
        monitor.close()
        monitor = None
        journal.close()
        journal = None
        status(run, "inference_complete", count=count, post_load_seconds=time.perf_counter() - started,
               exit_code=0)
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
    parser.add_argument("--run", required=True, type=Path)
    execute(parser.parse_args().run.resolve())
