"""Regrid the actual stock low RGB to the historical +18% interface."""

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

from .protocol import (
    GATE_ARMS, NATURAL_CAP, POST_LOAD_SECONDS, QUEUE_SECONDS, RUN,
    TIMING_ARMS, TIMING_CAP, TIMING_REPEATS, order,
)


def grid_wh(grid):
    _, height, width = grid
    return width * 14, height * 14


def image_hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


@contextmanager
def observe_view(engine, item, arm):
    original = engine.process_vision_info
    view = {}

    def process(batch):
        from_low = arm in ("B", "N")
        if from_low:
            message, = batch[0]
            image, question = message["content"]
            pixels = item["A_pixels"]
            low_request = image | {"min_pixels": pixels, "max_pixels": pixels}
            batch = [[message | {"content": [low_request, question]}]]
        images, videos = original(batch)
        if images is None or len(images) != 1 or videos:
            raise ValueError("Expected one RGB image and no video")
        source = images[0]
        expected_grid = item["C_grid"] if arm == "C" else item["A_grid"]
        if source.size != grid_wh(expected_grid) or source.mode != "RGB":
            raise ValueError(f"Unexpected source raster for {item['id']}/{arm}")
        if from_low:
            resampling = engine.Image.Resampling
            filter_type = resampling.BICUBIC if arm == "B" else resampling.NEAREST
            delivered = source.resize(grid_wh(item["C_grid"]), resample=filter_type)
        else:
            delivered = source
        view.update(source=source, delivered=delivered)
        return [delivered], videos

    engine.process_vision_info = process
    try:
        yield view
    finally:
        engine.process_vision_info = original


class Study:
    def __init__(self, run, engine, monitor, gpu, journal, started):
        self.run, self.engine, self.monitor, self.gpu, self.journal = run, engine, monitor, gpu, journal
        self.panel = read(run / "panel.json")
        self.items = {r["id"]: r for r in read(run / self.panel["items_manifest"])["items"]}
        self.refs = read(run / self.panel["references"])
        self.deadline = started + POST_LOAD_SECONDS
        self.expected = {
            "gate": len(self.panel["gates"]) * len(GATE_ARMS),
            "warmup": len(TIMING_ARMS),
            "timing": len(self.panel["timing"]) * len(TIMING_ARMS) * TIMING_REPEATS,
            "qa": len(self.panel["main"]) + len(self.panel["nearest_ids"]),
        }
        save(run / "execution_plan.json", {"expected": self.expected, "timing_arms": TIMING_ARMS,
                                           "timing_repeats": TIMING_REPEATS})

    def phase(self, stage, **details):
        status(self.run, stage, count=self.journal.counts(), expected=self.expected, **details)

    def request(self, uid, kind, arm, *, repeat=0, forced=False):
        item = self.items[uid]
        native_arm = "A" if arm == "A" else "C"
        reference = self.refs[uid][native_arm]
        rgb = self.refs[uid]["expected_rgb_sha256"]
        grid = item[f"{native_arm}_grid"]
        pixels = item[f"{native_arm}_pixels"]
        options = ({"variant": "rres20"} if arm == "A" else
                   {"variant": "full", "min_pixels": pixels, "max_pixels": pixels})
        cap = TIMING_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        for _ in range(3 if forced else 1):
            if time.perf_counter() >= self.deadline:
                raise TimeoutError("Post-load budget expired")
            before = self.monitor.sample()
            if GPU.external(before):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + self.deadline - time.perf_counter(),
                           allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                with observe_view(self.engine, item, arm) as view:
                    result = self.engine.answer(item["image_path"], item["prompt"], **options, max_new_tokens=cap,
                                                deadline=self.deadline, force_length=forced,
                                                gate_mode=kind == "gate", return_first_logits=kind == "gate")
                after = self.monitor.sample()
                source, delivered = view["source"], view["delivered"]
                view = {"low_rgb_sha256": image_hash(source) if arm != "C" else None,
                        "delivered_rgb_sha256": image_hash(delivered), "delivered_size": list(delivered.size)}
                logits = result.pop("first_logits_cpu", None)
                if logits is not None:
                    result["first_logits_finite"] = bool(self.engine.torch.isfinite(logits).all())
                    array = logits.contiguous().view(self.engine.torch.uint8).numpy()
                    result["first_logits_sha256"] = hashlib.sha256(array.tobytes()).hexdigest()
                resource = self.monitor.competition(before["unix"], after["unix"])
                result.update(id=uid, dataset=item["dataset"], parent=item["parent"], view=view, resource=resource)
            except Exception as error:
                self.journal.finish(attempt, key, item, {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, result, "returned_unvalidated", False)
            tokens = grid[1] * grid[2] // 4
            valid = (
                result["status"] == "complete" and not result["deadline_exceeded_on_return"]
                and bool(result.get("runtime_integrity")) and all(result["runtime_integrity"].values())
                and 0 < result["generated_tokens"] <= cap and (not forced or result["generated_tokens"] == cap)
                and result["image_grid_thw"] == [grid]
                and result["pixel_values_shape"][0] == tokens * 4
                and result["initial_visual_tokens"] == result["actual_keep_tokens"] == tokens
                and result["min_pixels"] == result["max_pixels"] == pixels
                and result["source_image_size"] == item["source_wh"] and delivered.size == grid_wh(grid)
                and result["input_ids_sha256"] == reference["input_ids_sha256"]
                and result["rendered_prompt"] == reference["rendered_prompt"]
                and view["delivered_rgb_sha256"] == rgb[arm]
                and (arm == "C" or view["low_rgb_sha256"] == rgb["A"])
            )
            if not valid:
                self.journal.mark_unqualified(attempt, "native_invalid")
                raise RuntimeError(f"Historical token interface or budget mismatch: {key}")
            if forced and resource["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return result
        raise RuntimeError(f"No uncontended fixed-length request after three attempts: {key}")

    def gates(self):
        checks = []
        for uid in self.panel["gates"]:
            results = {arm: self.request(uid, "gate", arm) for arm in GATE_ARMS}
            a, b, c, n = (results[arm] for arm in GATE_ARMS)
            trial = {
                "A_bicubic_and_nearest_use_stock_RGB": (
                    a["view"]["delivered_rgb_sha256"] == b["view"]["low_rgb_sha256"] == n["view"]["low_rgb_sha256"]
                ),
                "BCN_same_positions_and_prefill": (
                    b["runtime"]["prefill"] == c["runtime"]["prefill"] == n["runtime"]["prefill"]
                    and b["runtime"]["rope_deltas"] == c["runtime"]["rope_deltas"] == n["runtime"]["rope_deltas"]
                    and b["runtime"]["prefill"]["position_ids"] is not None
                ),
                "finite_first_logits": all(r["first_logits_finite"] for r in results.values()),
            }
            for arm in ("A", "C"):
                trial[f"{arm}_historical_answers"] = all(
                    results[arm][k] == self.refs[uid][arm][k]
                    for k in ("text", "output_token_ids", "actual_keep_tokens", "image_grid_thw")
                )
            checks.append({"id": uid, "checks": trial})
        save(self.run / "gpu_gates.json", checks)
        if not all(all(r["checks"].values()) for r in checks):
            raise RuntimeError("Pairing or native generation gate failed")

    def stages(self):
        self.phase("gpu_gates")
        self.gates()
        self.phase("timing")
        for arm in TIMING_ARMS:
            self.request(self.panel["timing"][0], "warmup", arm, forced=True)
        for repeat in range(TIMING_REPEATS):
            for uid in order(self.panel["timing"], f"timing-{repeat}"):
                pair = {arm: self.request(uid, "timing", arm, repeat=repeat, forced=True)
                        for arm in order(TIMING_ARMS, f"timing-{uid}-{repeat}")}
                if pair["A"]["view"]["delivered_rgb_sha256"] != pair["B"]["view"]["low_rgb_sha256"]:
                    raise ValueError(f"Timing pairs used different low RGB: {uid}/{repeat}")
                self.phase("timing")
        self.phase("qa")
        nearest = set(self.panel["nearest_ids"])
        for i, uid in enumerate(order(self.panel["main"], "qa"), 1):
            arms = ("B", "N") if uid in nearest else ("B",)
            sources = {self.request(uid, "qa", arm)["view"]["low_rgb_sha256"]
                       for arm in order(arms, f"qa-{uid}")}
            if len(sources) != 1:
                raise ValueError(f"Resampling paths used different low RGB: {uid}")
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
        status(run, "inference_complete", count=count, post_load_seconds=time.perf_counter() - started)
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
