"""Run fixed, resumable comparisons on the full official question panel."""

from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
import hashlib
from importlib import import_module
import os
from pathlib import Path
import time
import traceback

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_night_uniform.common import stable_order
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .panel import CAP, FIXED, HOME, REPEATS, RUN, TEXT


BASELINE = ("rres20", "uniform118", "question_uniform118")
MATCH_FIELDS = ("text", "output_token_ids", "image_grid_thw", "actual_keep_tokens",
                "input_ids_sha256", "first_logits_sha256")


@contextmanager
def raster_request(engine, item, transform):
    stock = engine.process_vision_info
    evidence = {"vision_calls": 0}

    def process(batch):
        started = time.perf_counter()
        images, videos = stock(batch)
        if videos or len(images) != 1 or "selector_ms" in evidence:
            raise RuntimeError("Expected one native thumbnail")
        with engine.Image.open(item["image_path"]) as original:
            source = engine.Image.new("RGB", original.size, (255, 255, 255))
            if original.mode == "RGBA":
                source.paste(original, mask=original.getchannel("A"))
            else:
                source = original.convert("RGB")
        before = time.perf_counter()
        raster, details = transform(source, item["question"], images[0])
        if raster.mode != "RGB" or raster.size != images[0].size:
            raise RuntimeError("Candidate did not preserve the native canvas")
        evidence.update(details, selector_ms=1000 * (time.perf_counter() - before),
                        image_ms=1000 * (time.perf_counter() - started))
        evidence["delivered"] = raster
        return [raster], None

    def tally(_module, _inputs, _output):
        evidence["vision_calls"] += 1

    engine.process_vision_info = process
    try:
        with engine.model.model.visual.register_forward_hook(tally):
            yield evidence
    finally:
        engine.process_vision_info = stock


class Study:
    def __init__(self, run, stage, engine, gpu, monitor, journal, deadline):
        self.run, self.stage, self.engine = run, stage, engine
        self.gpu, self.monitor, self.journal, self.deadline = gpu, monitor, journal, deadline
        self.config = read(stage / "stage.json")
        self.panel = read(run / "panel.json")
        self.items = read(run / "items.json")
        self.geometry = read(run / "geometry.json")
        self.references = read(run / "references.json")
        self.arms = tuple(self.config["arms"])
        self.transforms = {}
        self.adapters = {}
        for arm, spec in self.config.get("methods", {}).items():
            module = import_module(f"scripts.rres_evidence_full.{spec['module']}")
            if spec.get("answer_adapter"):
                self.adapters[arm] = module.GlanceAdapter(engine, HOME / "assets", mode=spec["mode"])
            else:
                self.transforms[arm] = module.build(engine, HOME / "assets", spec["mode"], **spec.get("options", {}))

    def phase(self, name, **data):
        status(self.stage, name, counts=self.journal.counts(), **data)

    def request(self, uid, arm, kind, repeat=0):
        item = self.items[uid]
        question = item["question"]
        forced = kind in ("gate", "warmup", "timing")
        gate = kind == "gate"
        cap = FIXED if forced else CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        if self.journal.has(key):
            payload, = self.journal.db.execute(
                "SELECT payload_json FROM records WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?", key
            ).fetchone()
            import json
            return json.loads(payload)
        for _ in range(3 if forced else 1):
            if time.perf_counter() >= self.deadline:
                raise TimeoutError("Post-load deadline exhausted")
            before = self.monitor.sample()
            if GPU.external(before, os.getpid()):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + self.deadline - time.perf_counter(),
                           allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                plan_started = time.perf_counter()
                selected = ("uniform118" if question_hints(question)["text_readout"] else "rres20"
                            ) if arm == "question_uniform118" else arm if arm in BASELINE else "rres20"
                geometry = self.geometry[uid][selected]
                options = ({"variant": "full", "min_pixels": geometry["pixels"], "max_pixels": geometry["pixels"]}
                           if selected == "uniform118" else {"variant": "rres20"})
                elapsed_selection = time.perf_counter() - plan_started
                common = dict(force_length=forced, max_new_tokens=cap, deadline=self.deadline,
                              gate_mode=gate, return_first_logits=gate)
                args = item["image_path"], item["prompt"]
                trace = {}
                if arm in self.adapters:
                    row = self.adapters[arm].answer(*args, question=question, keep_tokens=geometry["tokens"], **common)
                elif arm in self.transforms:
                    with raster_request(self.engine, item, self.transforms[arm]) as trace:
                        row = self.engine.answer(*args, **options, **common)
                else:
                    row = self.engine.answer(*args, **options, **common)
                after = self.monitor.sample()
                if "delivered" in trace:
                    trace["rgb_sha256"] = hashlib.sha256(trace.pop("delivered").tobytes()).hexdigest()
                if arm == "question_uniform118":
                    for name in ("elapsed_seconds", "first_logits_seconds", "first_token_seconds"):
                        row[name] += elapsed_selection
                    row["elapsed_ms"] = 1000 * row["elapsed_seconds"]
                    trace["selector_ms"] = 1000 * elapsed_selection
                resource = self.monitor.competition(before["unix"], after["unix"])
                row.update(id=uid, dataset=item["dataset"], parent=item["parent"], arm=arm, action=selected,
                           evidence=trace, resource=resource)
                logits = row.pop("first_logits_cpu", None)
                if logits is not None:
                    torch = self.engine.torch
                    row["first_logits_sha256"] = hashlib.sha256(
                        logits.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                    row["first_logits_finite"] = bool(torch.isfinite(logits).all())
                native_grid = arm in self.adapters or row["image_grid_thw"] == [geometry["grid"]]
                valid = (row["status"] == "complete" and not row["deadline_exceeded_on_return"]
                         and row.get("runtime_integrity") and all(row["runtime_integrity"].values())
                         and 0 < row["generated_tokens"] <= cap and (not forced or row["generated_tokens"] == cap)
                         and row["actual_keep_tokens"] == geometry["tokens"] and native_grid
                         and (not gate or row.get("first_logits_finite") is True)
                         and (not trace.get("rgb_sha256") or trace.get("vision_calls", 0) >= 1))
            except Exception as exc:
                self.journal.finish(attempt, key, item, {"error":repr(exc), "traceback":traceback.format_exc()},
                                    "request_exception", False)
                raise
            qualified = bool(valid and (not forced or not resource["resource_competed"]))
            state = "qualified" if qualified else "external_resource" if valid else "native_invalid"
            self.journal.finish(attempt, key, item, row, state, qualified)
            if not valid:
                raise RuntimeError(f"Failed request interface {key}")
            if qualified:
                return row
        raise RuntimeError(f"No uncontended request after three attempts {key}")

    def execute(self):
        self.phase("gpu_gates")
        checks = {}
        for uid in self.panel["gates"]:
            rows = {arm: self.request(uid, arm, "gate") for arm in self.arms}
            if tuple(self.arms) == BASELINE:
                route = rows["question_uniform118"]
                control = rows[route["action"]]
                replay = self.request(uid, "rres20", "replay")
                checks[uid] = {"route_identity": all(route[key] == control[key] for key in MATCH_FIELDS),
                               "original_natural_output": replay["output_token_ids"] == self.references[uid]["output_ids"]["rres20"]}
                if self.items[uid]["dataset"] == TEXT:
                    high = self.request(uid, "uniform118", "replay")
                    checks[uid]["uniform_text_natural_output"] = high["text"] == self.references[uid]["predictions"]["uniform118"]
            else:
                checks[uid] = {arm: bool(row["first_logits_finite"]) for arm, row in rows.items()}
        save(self.stage / "gpu_gates.json", checks)
        if not all(all(row.values()) for row in checks.values()):
            raise RuntimeError("Candidate interface or stock replay gate failed")
        self.phase("timing")
        for arm in self.arms:
            self.request(self.panel["timing"][0], arm, "warmup")
        for repeat in range(REPEATS):
            for i, uid in enumerate(stable_order(self.panel["timing"], f"evidence-time-{repeat}"), 1):
                for arm in stable_order(self.arms, f"evidence-time-{repeat}-{uid}"):
                    self.request(uid, arm, "timing", repeat)
                if i % 12 == 0:
                    self.phase("timing", repeat=repeat, images_done=i)
        for domain, ids in self.panel["main"].items():
            if domain not in self.config["datasets"]:
                continue
            self.phase("qa", dataset=domain, questions_done=0, questions_total=len(ids))
            for i, uid in enumerate(ids, 1):
                arms = self.arms
                if tuple(self.arms) == BASELINE:
                    arms = ("question_uniform118",) if domain == TEXT else ("question_uniform118", "uniform118")
                for arm in stable_order(arms, f"evidence-qa-{uid}"):
                    self.request(uid, arm, "qa")
                if i % 25 == 0 or i == len(ids):
                    self.phase("qa", dataset=domain, questions_done=i, questions_total=len(ids))
        expected = self.config["expected_qa"]
        if self.journal.counts().get("qa") != expected:
            raise RuntimeError(f"Expected {expected} main QA, got {self.journal.counts()}")


def execute(run, stage):
    lock = HOME / "execution.lock"
    with lock.open("a") as handle:
        status(stage, "waiting_gpu_owner")
        fcntl.flock(handle, fcntl.LOCK_EX)
        execute_locked(run, stage)


def execute_locked(run, stage):
    monitor = journal = None
    try:
        digest = verify_freeze(stage)
        panel = read(run / "panel.json")
        for name, value in panel["sha256"].items():
            if sha(run / f"{name}.json") != value:
                raise ValueError("Frozen panel contents changed")
        gpu = GPU()
        status(stage, "waiting_gpu")
        wait_clear(gpu, owner=-1, deadline=time.time()+7200, allow_ollama_unload=False)
        journal = Journal(stage / "requests.sqlite")
        journal.put("freeze_sha256", digest, immutable=True)
        journal.interrupt_orphans()
        monitor = Monitor(gpu, stage / "resource.jsonl", os.getpid())
        monitor.thread.start()
        status(stage, "model_loading")
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        run_seconds = time.perf_counter()
        save(stage / "runtime.json", engine.metadata)
        study = Study(run, stage, engine, gpu, monitor, journal, run_seconds + read(stage / "stage.json")["seconds"])
        study.execute()
        status(stage, "inference_complete", counts=journal.counts(),
               elapsed_post_load_s=time.perf_counter()-run_seconds)
    except BaseException as exc:
        status(stage, "failed", error=repr(exc), traceback=traceback.format_exc(),
               counts=journal.counts() if journal else None)
        raise
    finally:
        if monitor:
            monitor.close()
        if journal:
            journal.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--run", type=Path, default=RUN)
    options = parser.parse_args()
    execute(options.run, options.stage)
