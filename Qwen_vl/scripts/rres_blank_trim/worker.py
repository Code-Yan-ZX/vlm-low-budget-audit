"""Run full official quality pairs and independent end-to-end fixed16 timing."""

from argparse import ArgumentParser
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import time
import traceback

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .geometry import plan_geometry
from .protocol import ARMS, NEW, NATURAL_CAP, TIMING_CAP, TIMING_REPEATS, ordered


IDENTITY = ("text", "output_token_ids", "generated_tokens", "input_ids_sha256",
            "image_grid_thw", "initial_visual_tokens", "actual_keep_tokens",
            "original_prompt_tokens")


def load_rgb(path):
    from PIL import Image
    from qwen_vl_utils.vision_process import to_rgb

    with Image.open(path) as source:
        rgb = to_rgb(source)
        rgb.load()
        return rgb.copy() if rgb is source else rgb


@contextmanager
def crop_input(engine, path, bbox, rgb):
    """Use the same native image transform with a PIL crop as its source."""
    if bbox is None:
        yield
        return
    original = engine.process_vision_info

    def process(batch):
        message = batch[0][0]
        image, question = message["content"]
        source = rgb if rgb is not None else load_rgb(path)
        return original([[message | {"content": [image | {"image": source.crop(bbox)}, question]}]])

    engine.process_vision_info = process
    try:
        yield
    finally:
        engine.process_vision_info = original


class Study:
    def __init__(self, run, panel, engine, gpu, monitor, journal, started):
        self.run = run
        self.panel = panel
        self.engine = engine
        self.gpu = gpu
        self.monitor = monitor
        self.journal = journal
        self.deadline = started + panel["post_load_seconds"]
        self.items = {row["id"]: row for row in read(run/"data/manifest.json")}
        self.plans = read(run/"data/plans.json")

    def request(self, item, arm, frozen, deadline, cap, *, forced, gate, stock, route):
        started = time.perf_counter()
        rgb = None
        if route:
            rgb = load_rgb(item["image_path"])
            fresh = plan_geometry(self.engine.smart_resize, rgb)
            if fresh != frozen:
                raise ValueError(f"Runtime geometry differs from frozen plan: {item['id']}/{arm}")
        router_ms = (time.perf_counter() - started) * 1000 if route else 0.0
        action = frozen["adaptive_action"] if arm == "guarded" else arm
        plan = frozen["actions"][action]
        box = plan["bbox"] if plan["trim_applied"] else None
        options = ({"variant": "rres20"} if action == "rres20" else
                   {"variant": "full", "hawk_enabled": not stock,
                    "min_pixels": plan["pixels"], "max_pixels": plan["pixels"]})
        with crop_input(self.engine, item["image_path"], box, rgb):
            native = self.engine.answer(item["image_path"], item["prompt"], **options, deadline=deadline,
                                        max_new_tokens=cap, force_length=forced, gate_mode=gate,
                                        return_first_logits=gate)
        returned_ms = (time.perf_counter() - started) * 1000
        elapsed_ms = returned_ms - 1000 * native["post_generation_audit_seconds"]
        return native, action, plan, elapsed_ms, router_ms

    def call(self, uid, kind, arm, *, repeat=0, cap=NATURAL_CAP, forced=False, gate=False, stock=False):
        item, frozen = self.items[uid], self.plans[uid]
        key = Journal.key(kind, item, arm + "_stock" if stock else arm, repeat, cap)
        if self.journal.has(key):
            raise ValueError(f"Repeated request: {key}")
        route = kind in ("timing", "warmup") and arm in ("trim106", "trim85", "guarded")
        for _ in range(3 if forced else 1):
            if time.perf_counter() >= self.deadline:
                raise TimeoutError("Post-load budget exhausted")
            before = self.monitor.sample()
            if GPU.external(before):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time()+self.deadline-time.perf_counter(),
                           allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                native, action, plan, elapsed_ms, router_ms = self.request(
                    item, arm, frozen, self.deadline, cap, forced=forced, gate=gate, stock=stock, route=route)
                after = self.monitor.sample()
                resource = self.monitor.competition(before["unix"], after["unix"])
                logits = native.pop("first_logits_cpu", None)
                payload = {field: item[field] for field in ("id", "dataset", "parent")}
                payload.update(native=native, action=action, elapsed_ms=elapsed_ms, router_ms=router_ms,
                               resource=resource, crop_bbox=plan["bbox"], effective_input_wh=[
                                   plan["bbox"][2]-plan["bbox"][0], plan["bbox"][3]-plan["bbox"][1]])
                if logits is not None:
                    payload["first_logits_sha256"] = hashlib.sha256(
                        logits.contiguous().view(self.engine.torch.uint8).numpy().tobytes()).hexdigest()
                width, height = plan["wh"]
                valid = (native["status"] == "complete" and not native["deadline_exceeded_on_return"]
                         and native["runtime_integrity"] and all(native["runtime_integrity"].values())
                         and 0 < native["generated_tokens"] <= cap and (not forced or native["generated_tokens"] == cap)
                         and native["image_grid_thw"] == [[1, height//14, width//14]]
                         and native["initial_visual_tokens"] == native["actual_keep_tokens"] == plan["actual_k"]
                         and native["min_pixels"] == native["max_pixels"] == plan["pixels"]
                         and native["source_image_size"] == item["source_wh"] and elapsed_ms > 0)
            except Exception as error:
                self.journal.finish(attempt, key, item, {"error":repr(error), "traceback":traceback.format_exc()},
                                    "request_exception", False)
                raise
            qualified = valid and (not forced or not resource["resource_competed"])
            state = "qualified" if qualified else "external_resource" if valid else "native_invalid"
            self.journal.finish(attempt, key, item, payload, state, qualified)
            if not valid:
                raise RuntimeError(f"Native identity or budget failed: {key}")
            if qualified:
                return native, logits
        raise RuntimeError(f"No uncontended fixed-length request after three attempts: {key}")

    def gates(self):
        torch = self.engine.torch
        checks = []
        history = read(self.run/"data/historical.json")
        for uid in self.panel["historical_gates"]:
            for arm in ("rres20", "uniform106"):
                native, logits = self.call(uid, "gate", arm, gate=True)
                reference = history[uid][arm]
                comparison = {field: native[field] == reference[field] for field in IDENTITY}
                comparison["finite_logits"] = bool(torch.isfinite(logits).all())
                checks.append({"id":uid, "arm":arm, "type":"historical", "checks":comparison})
        del history
        for uid, arm in self.panel["crop_gates"]:
            native, logits = self.call(uid, "gate", arm, cap=TIMING_CAP, forced=True, gate=True)
            stock, stock_logits = self.call(uid, "gate", arm, cap=TIMING_CAP, forced=True, gate=True, stock=True)
            comparison = {field: native[field] == stock[field] for field in (*IDENTITY, "raw_generated_ids", "runtime")}
            comparison["identical_finite_logits"] = bool(torch.equal(logits, stock_logits) and torch.isfinite(logits).all())
            checks.append({"id":uid, "arm":arm, "type":"crop_stock_keep_all", "checks":comparison})
        save(self.run/"gpu_gates.json", checks)
        if not all(all(row["checks"].values()) for row in checks):
            raise ValueError("Historical identity or crop keep-all gate failed")

    def qa(self, uid):
        actions = self.plans[uid]["actions"]
        for arm in ordered(NEW, f"qa-{uid}"):
            if arm == "uniform85" or actions[arm]["trim_applied"]:
                self.call(uid, "qa", arm)

    def stage(self, stage, **fields):
        status(self.run, stage, count=self.journal.counts(), expected=self.panel["expected"], **fields)

    def run_stages(self):
        self.stage("gpu_gates")
        self.gates()
        self.stage("qa_start")
        initial = self.panel["main"][:12]
        for uid in initial:
            self.qa(uid)
        self.stage("timing")
        for arm in ARMS:
            self.call(self.panel["warmup"], "warmup", arm, cap=TIMING_CAP, forced=True)
        for repeat in range(TIMING_REPEATS):
            for index, uid in enumerate(ordered(self.panel["timing"], f"timing-{repeat}"), 1):
                for arm in ordered(ARMS, f"timing-{repeat}-{uid}"):
                    self.call(uid, "timing", arm, repeat=repeat, cap=TIMING_CAP, forced=True)
                if index % 4 == 0:
                    self.stage("timing", repeat=repeat+1, active_questions=index)
        for index, uid in enumerate(self.panel["main"][len(initial):], len(initial)+1):
            self.qa(uid)
            if index % 25 == 0:
                self.stage("qa", processed_questions=index, active_dataset=self.items[uid]["dataset"])
        count = self.journal.counts()
        if count != self.panel["expected"]:
            raise ValueError(f"Incomplete frozen roster: {count}")
        return count


def execute(run):
    journal = monitor = None
    try:
        freeze = verify_freeze(run)
        panel = read(run/"panel.json")
        journal = Journal(run/"requests.sqlite")
        journal.put("freeze_sha256", freeze, immutable=True)
        gpu = GPU()
        monitor = Monitor(gpu, run/"resource.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "model_loading", freeze_sha256=freeze, expected=panel["expected"])
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        save(run/"runtime.json", engine.metadata)
        count = Study(run, panel, engine, gpu, monitor, journal, started).run_stages()
        monitor.close()
        monitor = None
        journal.close()
        journal = None
        del engine
        status(run, "analysis", count=count, expected=panel["expected"])
        from .report import analyze

        analyze(run)
        status(run, "complete", count=count, expected=panel["expected"],
               post_load_seconds=time.perf_counter()-started, exit_code=0)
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
    options = ArgumentParser(description=__doc__)
    options.add_argument("--run", required=True, type=Path)
    execute(options.parse_args().run.resolve())
