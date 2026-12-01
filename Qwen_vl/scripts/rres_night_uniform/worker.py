"""Execute only the two frozen new resolutions and independent fixed16 timing."""

from argparse import ArgumentParser
import hashlib
import os
from pathlib import Path
import time
import traceback

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_repair.common import read, save, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .common import ARMS, MODEL, NATURAL_CAP, NEW, RUN, TIMING_CAP, TIMING_REPEATS, UPSTREAM, stable_order


GATE_FIELDS = (
    "text", "output_token_ids", "raw_generated_ids", "input_ids_sha256", "image_grid_thw",
    "initial_visual_tokens", "actual_keep_tokens", "original_prompt_tokens", "runtime",
)
NATURAL_IDENTITY_FIELDS = (
    "text", "output_token_ids", "input_ids_sha256", "image_grid_thw",
    "initial_visual_tokens", "actual_keep_tokens", "original_prompt_tokens",
)


class Study:
    def __init__(self, run, engine, gpu, monitor, journal, panel, started):
        self.run, self.engine, self.gpu = run, engine, gpu
        self.monitor, self.journal, self.panel = monitor, journal, panel
        self.deadline = started + panel["post_load_seconds"]
        self.items = {row["id"]: row for row in read(panel["items_manifest"])["items"]}
        self.geo = read(run/"data/geometry.json")

    def call(self, uid, kind, arm, *, repeat=0, cap=NATURAL_CAP, forced=False, gate=False, stock=False):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError("Post-load budget exhausted")
        torch = self.engine.torch
        item, plan = self.items[uid], self.geo[uid][arm]
        record_arm = arm + "_stock" if stock else arm
        key = Journal.key(kind, item, record_arm, repeat, cap)
        if self.journal.has(key):
            raise ValueError(f"Duplicate request {key}")
        if arm == "rres20":
            options = {"variant": "rres20"}
        else:
            options = {"variant":"full", "min_pixels":plan["pixels"], "max_pixels":plan["pixels"],
                       "hawk_enabled":not stock}
        for _ in range(3 if forced else 1):
            before = self.monitor.sample()
            if GPU.external(before):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time()+self.deadline-time.perf_counter(),
                           allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                result = self.engine.answer(
                    item["image_path"], item["prompt"], **options, deadline=self.deadline,
                    max_new_tokens=cap, force_length=forced, gate_mode=gate, return_first_logits=gate)
            except Exception as error:
                self.journal.finish(attempt, key, item, {"error":repr(error), "traceback":traceback.format_exc()},
                                    "request_exception", False)
                raise
            after = self.monitor.sample()
            resource = self.monitor.competition(before["unix"], after["unix"])
            logits = result.pop("first_logits_cpu", None)
            if logits is not None:
                result["first_logits_sha256"] = hashlib.sha256(
                    logits.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            result.update(id=uid, dataset=item["dataset"], parent=item["parent"], resource=resource)
            valid = (result["status"] == "complete" and not result["deadline_exceeded_on_return"]
                     and all(result.get("runtime_integrity", {}).values()) and 0 < result["generated_tokens"] <= cap
                     and (not forced or result["generated_tokens"] == cap)
                     and result["image_grid_thw"] == [plan["grid"]]
                     and result["initial_visual_tokens"] == result["actual_keep_tokens"] == plan["tokens"]
                     and result["min_pixels"] == result["max_pixels"] == plan["pixels"])
            qualified = valid and (not forced or not resource["resource_competed"])
            state = "qualified" if qualified else "external_resource" if valid else "native_invalid"
            self.journal.finish(attempt, key, item, result, state, qualified)
            if not valid:
                raise RuntimeError(f"Native identity or budget failed: {key}")
            if qualified:
                return result, logits
        raise RuntimeError(f"No uncontended fixed-length request after three attempts: {key}")

    def gates(self):
        torch = self.engine.torch
        saved = {gate["id"]: gate for gate in read(self.run/"data/historical_gates.json")}
        history = read(self.run/"data/history.json")
        checks = []
        for uid in self.panel["gates"]:
            gate = saved.get(uid)
            if gate:
                raw = gate["reference"]
                result, logits = self.call(uid, "gate", "rres20", cap=gate["cap"], gate=True)
                reference = torch.load(raw["first_logits_path"], map_location="cpu", weights_only=True)
                trial = {key:result[key] == raw[key] for key in GATE_FIELDS}
                trial["historical_first_logits"] = bool(torch.equal(logits, reference))
            else:
                result, logits = self.call(uid, "gate", "rres20", gate=True)
                trial = {key:result[key] == history[uid]["rres20"][key] for key in NATURAL_IDENTITY_FIELDS}
                trial["fresh_first_logits_finite"] = bool(torch.isfinite(logits).all())
            checks.append({"id":uid, "arm":"rres20", "comparison":"historical", "checks":trial})
            for arm in NEW:
                inquiry, logits = self.call(uid, "gate", arm, cap=TIMING_CAP, forced=True, gate=True)
                stock, stock_logits = self.call(uid, "gate", arm, cap=TIMING_CAP, forced=True, gate=True, stock=True)
                trial = {key:inquiry[key] == stock[key] for key in GATE_FIELDS}
                trial["first_logits"] = bool(torch.equal(logits, stock_logits)) and bool(torch.isfinite(logits).all())
                checks.append({"id":uid, "arm":arm, "comparison":"stock_no_hawk", "checks":trial})
        save(self.run/"gpu_gates.json", checks)
        if not all(all(row["checks"].values()) for row in checks):
            raise ValueError("Native or historical gate failed. No main QA has run.")

    def run_stages(self):
        status(self.run, "gpu_gates", count=self.journal.counts())
        self.gates()
        status(self.run, "timing", count=self.journal.counts())
        for arm in ARMS:
            self.call(self.panel["timing"][0], "warmup", arm, cap=TIMING_CAP, forced=True)
        for repeat in range(TIMING_REPEATS):
            for index, uid in enumerate(stable_order(self.panel["timing"], f"timing-{repeat}"), 1):
                for arm in stable_order(ARMS, f"timing-{repeat}-{uid}"):
                    self.call(uid, "timing", arm, repeat=repeat, cap=TIMING_CAP, forced=True)
                if index % 8 == 0:
                    status(self.run, "timing", count=self.journal.counts())
        for dataset, ids in self.panel["main"].items():
            status(self.run, "qa", active_dataset=dataset, count=self.journal.counts())
            for index, uid in enumerate(ids, 1):
                for arm in stable_order(NEW, f"qa-{uid}"):
                    self.call(uid, "qa", arm)
                if index % 25 == 0:
                    status(self.run, "qa", active_dataset=dataset, count=self.journal.counts())
        if self.journal.counts() != self.panel["expected"]:
            raise RuntimeError(f"Request roster incomplete: {self.journal.counts()}")
        return self.journal.counts()


def execute(run):
    journal = monitor = started = None
    try:
        freeze = verify_freeze(run)
        panel = read(run/"panel.json")
        journal = Journal(run/"requests.sqlite")
        journal.put("freeze_sha256", freeze, immutable=True)
        gpu = GPU()
        monitor = Monitor(gpu, run/"resource.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "model_loading", freeze_sha256=freeze)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        save(run/"runtime.json", engine.metadata)
        count = Study(run, engine, gpu, monitor, journal, panel, started).run_stages()
        monitor.close()
        monitor = None
        journal.close()
        journal = None
        status(run, "analysis", count=count)
        from .report import analyze

        analyze(run)
        status(run, "complete", count=count, post_load_seconds=time.perf_counter()-started, exit_code=0)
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
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    execute(parser.parse_args().run.resolve())
