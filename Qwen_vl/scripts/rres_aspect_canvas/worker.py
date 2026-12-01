"""Run letterbox and matched-area controls on the native stock visual canvas."""

import argparse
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

from .protocol import ARMS, NATURAL_CAP, POST_LOAD_SECONDS, QUEUE_SECONDS, RUN, TIMING_ARMS, TIMING_CAP, TIMING_REPEATS, order
from .views import geometry, render


@contextmanager
def observe_view(engine, item, arm, canvas):
    original = engine.process_vision_info
    raster = {}

    def process(batch):
        if arm == "stock":
            images, videos = original(batch)
            if images is None or len(images) != 1 or videos:
                raise ValueError("Expected one native RGB still")
            delivered = images[0]
        else:
            with engine.Image.open(item["image_path"]) as source:
                delivered = render(source, canvas, arm)
        if delivered.size != canvas or delivered.mode != "RGB":
            raise ValueError(f"Wrong output canvas: {item['id']}/{arm}")
        raster["image"] = delivered
        return [delivered], None

    engine.process_vision_info = process
    try:
        yield raster
    finally:
        engine.process_vision_info = original


class Study:
    def __init__(self, run, engine, monitor, gpu, journal, started):
        self.run, self.engine, self.monitor, self.gpu, self.journal = run, engine, monitor, gpu, journal
        self.panel = read(run / "panel.json")
        self.items = {r["id"]: r for r in read(run / self.panel["items_manifest"])["items"]}
        self.refs = read(run / self.panel["references"])
        self.deadline = started + POST_LOAD_SECONDS
        history_gates = sum("text" in self.refs[uid]["A"] for uid in self.panel["gates"])
        self.expected = {
            "gate": len(self.panel["gates"]) * len(ARMS) + history_gates,
            "warmup": len(ARMS),
            "timing": len(self.panel["timing"]) * len(ARMS) * TIMING_REPEATS,
            "qa": 2 * len(self.panel["main"]) + len(self.panel["groups"]["text_train"]),
        }
        save(run / "execution_plan.json", {"expected": self.expected, "timing_arms": TIMING_ARMS,
                                           "timing_repeats": TIMING_REPEATS})

    def phase(self, stage, **details):
        status(self.run, stage, count=self.journal.counts(), expected=self.expected, **details)

    def request(self, uid, kind, arm, *, repeat=0, forced=False):
        item = self.items[uid]
        ref = self.refs[uid]["A"]
        grid = item["A_grid"]
        canvas = (grid[2] * 14, grid[1] * 14)
        cap = TIMING_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        for _ in range(3 if forced else 1):
            if time.perf_counter() >= self.deadline:
                raise TimeoutError("Post-load budget expired")
            before = self.monitor.sample()
            if GPU.external(before):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + self.deadline-time.perf_counter(),
                           allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                with observe_view(self.engine, item, arm, canvas) as observed:
                    result = self.engine.answer(
                        item["image_path"], item["prompt"], variant="rres20", max_new_tokens=cap,
                        deadline=self.deadline, force_length=forced,
                        gate_mode=kind == "gate", return_first_logits=kind == "gate",
                    )
                after = self.monitor.sample()
                image = observed["image"]
                view = {"delivered_rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                        "delivered_size": list(image.size), "geometry": geometry(item["source_wh"], canvas, arm)}
                logits = result.pop("first_logits_cpu", None)
                if logits is not None:
                    result["first_logits_finite"] = bool(self.engine.torch.isfinite(logits).all())
                    as_bytes = logits.contiguous().view(self.engine.torch.uint8).numpy().tobytes()
                    result["first_logits_sha256"] = hashlib.sha256(as_bytes).hexdigest()
                resource = self.monitor.competition(before["unix"], after["unix"])
                result.update(id=uid, dataset=item["dataset"], parent=item["parent"], view=view, resource=resource)
            except Exception as error:
                self.journal.finish(attempt, key, item, {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, result, "returned_unvalidated", False)
            valid = (
                result["status"] == "complete" and not result["deadline_exceeded_on_return"]
                and bool(result.get("runtime_integrity")) and all(result["runtime_integrity"].values())
                and 0 < result["generated_tokens"] <= cap and (not forced or result["generated_tokens"] == cap)
                and result["image_grid_thw"] == [grid] and result["pixel_values_shape"][0] == 936
                and result["initial_visual_tokens"] == result["actual_keep_tokens"] == 234
                and result["min_pixels"] == result["max_pixels"] == item["A_pixels"]
                and result["source_image_size"] == item["source_wh"]
                and view["delivered_rgb_sha256"] == self.refs[uid]["expected_rgb_sha256"][arm]
                and all(result[key] == ref[key] for key in ("input_ids_sha256", "rendered_prompt") if key in ref)
            )
            if not valid:
                self.journal.mark_unqualified(attempt, "native_invalid")
                raise RuntimeError(f"Frozen RGB, interface or budget mismatch: {key}")
            if forced and resource["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return result
        raise RuntimeError(f"No uncontended fixed-length request after three attempts: {key}")

    def gates(self):
        checks = []
        for uid in self.panel["gates"]:
            results = {arm: self.request(uid, "gate", arm, forced=True) for arm in ARMS}
            stock = results["stock"]
            trial = {
                "same_positions_and_cache": all(
                    row["runtime"] == stock["runtime"] and row["input_ids_sha256"] == stock["input_ids_sha256"]
                    for row in results.values()
                ) and stock["runtime"]["prefill"]["position_ids"] is not None,
                "distinct_rgb_expected": len({r["view"]["delivered_rgb_sha256"] for r in results.values()}) == 3,
                "finite_first_logits": all(r["first_logits_finite"] for r in results.values()),
            }
            ref = self.refs[uid]["A"]
            if "text" in ref:
                replay = self.request(uid, "gate", "stock")
                trial["stock_replays_history"] = all(replay[k] == ref[k] for k in ("text", "output_token_ids"))
            checks.append({"id": uid, "checks": trial})
        save(self.run / "gpu_gates.json", checks)
        if not all(all(row["checks"].values()) for row in checks):
            raise RuntimeError("Native identity or same-canvas gate failed")

    def stages(self):
        self.phase("gpu_gates")
        self.gates()
        self.phase("timing")
        for arm in ARMS:
            self.request(self.panel["timing"][0], "warmup", arm, forced=True)
        for repeat in range(TIMING_REPEATS):
            for uid in order(self.panel["timing"], f"timing-{repeat}"):
                for arm in order(ARMS, f"timing-{uid}-{repeat}"):
                    self.request(uid, "timing", arm, repeat=repeat, forced=True)
                self.phase("timing")
        self.phase("qa")
        fresh_stock = set(self.panel["groups"]["text_train"])
        for i, uid in enumerate(order(self.panel["main"], "qa"), 1):
            arms = ARMS if uid in fresh_stock else ("fit", "area_control")
            for arm in order(arms, f"qa-{uid}"):
                self.request(uid, "qa", arm)
            if i % 20 == 0:
                self.phase("qa")
        count = self.journal.counts()
        if count != self.expected:
            raise RuntimeError(f"Unexpected request roster {count} vs {self.expected}")
        return count


def execute(run):
    journal = monitor = None
    try:
        freeze = verify_freeze(run)
        gpu = GPU()
        status(run, "waiting_gpu", freeze_sha256=freeze)
        wait_clear(gpu, owner=-1, deadline=time.time() + QUEUE_SECONDS,
                   minimum_free_bytes=38*2**30, allow_ollama_unload=False)
        journal = Journal(run / "requests.sqlite")
        journal.put("freeze_sha256", freeze, immutable=True)
        monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "model_loading", freeze_sha256=freeze)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        save(run / "runtime.json", engine.metadata)
        count = Study(run, engine, monitor, gpu, journal, started).stages()
        monitor.close()
        monitor = None
        journal.close()
        journal = None
        status(run, "inference_complete", count=count, post_load_seconds=time.perf_counter()-started)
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
