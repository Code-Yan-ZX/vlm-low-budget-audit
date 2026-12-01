"""Run frozen patch-position raster interventions on native Qwen inference."""

from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from PIL import Image

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor


RUN = ROOT / "Qwen_vl/outputs/rres_patch_alignment/run_20261127"
LOCK = ROOT / "Qwen_vl/outputs/rres_evidence_full/execution.lock"
FIXED_CAP, NATURAL_CAP = 16, 2048
STOCK_REFERENCE = "_stock_reference"
DIRECT_REFERENCE = "_decoded_reference"
INTERFACE_FIELDS = ("input_ids_sha256", "rendered_prompt", "image_grid_thw", "actual_keep_tokens", "runtime")
IDENTITY_FIELDS = (*INTERFACE_FIELDS, "first_logits_sha256", "embeddings_sha256", "output_token_ids", "text", "rgb_sha256")


def ordered(values, salt):
    return sorted(values, key=lambda value: (hashlib.sha256(f"patch-alignment/{salt}/{value}".encode()).digest(), value))


def rgb_sha(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def tensor_sha(tensor, torch):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def budget(view):
    width, height = view["wh"]
    if (any(not isinstance(n, int) or isinstance(n, bool) or n < 28 or n % 28 for n in (width, height))
            or max(width, height) / min(width, height) > 200):
        raise ValueError(f"Invalid exact Qwen RGB canvas: {view['wh']}")
    return [1, height // 14, width // 14], width * height // 784, width * height


def input_path(view):
    path = Path(view["image_path"])
    if not path.is_absolute():
        raise ValueError(f"Frozen raster path must be absolute: {path}")
    return path


class Panel:
    def __init__(self, run):
        self.stage = read(run / "stage.json")
        self.manifest = read(run / "data/manifest.json")
        items = self.manifest["items"]
        self.items = {item["id"]: item for item in items}
        self.gates = self.manifest["gates"]
        self.timing = self.manifest.get("timing", [])
        self.timing_repeats = self.stage.get("timing_repeats", 2)
        self.timing_arms = self.stage.get("timing_arms")
        self.higher_budget_arms = set(self.stage.get("higher_budget_arms", ["upsample"]))
        if (not items or len(items) != len(self.items) or not self.gates
                or not isinstance(self.timing_repeats, int) or self.timing_repeats < 1
                or not 0 < self.stage["seconds"] <= 86400):
            raise ValueError("Invalid frozen panel, numerical cap, or study deadline")
        for roster in (self.gates, self.timing):
            if len(set(roster)) != len(roster) or not set(roster) <= self.items.keys():
                raise ValueError("Missing or duplicate IDs in a frozen gate or timing roster")
        all_arms = set()
        for item in items:
            for key in ("id", "dataset", "parent", "question", "prompt"):
                if not isinstance(item[key], str) or not item[key].strip():
                    raise ValueError(f"Missing {key} in {item['id']}")
            views = item["views"]
            if not views or set(views) & {STOCK_REFERENCE, DIRECT_REFERENCE}:
                raise ValueError(f"Invalid action roster for {item['id']}")
            all_arms.update(views)
            low = {tuple(view["wh"]) for arm, view in views.items() if arm not in self.higher_budget_arms}
            if len(low) != 1:
                raise ValueError(f"Expected one common native canvas for {item['id']}")
            for arm, view in views.items():
                grid, tokens, pixels = budget(view)
                if view.get("grid", grid) != grid or view.get("visual_tokens", tokens) != tokens:
                    raise ValueError(f"Recorded visual geometry differs from the RGB canvas: {item['id']}/{arm}")
                if arm in self.higher_budget_arms:
                    width, height = next(iter(low))
                    if pixels <= width * height:
                        raise ValueError(f"Scale reference does not increase the actual raster: {item['id']}/{arm}")
            if item.get("stock_reference") and item["stock_reference"]["arm"] not in views:
                raise ValueError(f"Stock source has no paired registered arm in {item['id']}")
        if self.timing_arms is not None and (len(self.timing_arms) != len(set(self.timing_arms))
                                             or not set(self.timing_arms) <= all_arms):
            raise ValueError("Unregistered or duplicate timing arm")
        if any(not self.timing_actions(uid) for uid in self.timing):
            raise ValueError("A timing ID has no registered timing actions")
        self.expected = {"qa": sum(len(item["views"]) for item in items),
                         "gate": sum(len(self.gate_actions(uid)) for uid in self.gates)}
        if self.timing:
            self.expected.update(
                warmup=len(self.warmups()),
                timing=self.timing_repeats * sum(len(self.timing_actions(uid)) for uid in self.timing))
        if self.stage.get("expected_counts", self.expected) != self.expected:
            raise ValueError(f"Execution counts differ from the frozen contract: {self.expected}")

    def native_arm(self, uid):
        item = self.items[uid]
        if item.get("stock_reference"):
            return item["stock_reference"]["arm"]
        views = item["views"]
        if "native" in views:
            return "native"
        return next(arm for arm in sorted(views) if arm not in self.higher_budget_arms)

    def gate_actions(self, uid):
        item = self.items[uid]
        return (*item["views"], STOCK_REFERENCE if item.get("stock_reference") else DIRECT_REFERENCE)

    def timing_actions(self, uid):
        actions = self.items[uid]["views"]
        return tuple(arm for arm in actions if self.timing_arms is None or arm in self.timing_arms)

    def warmups(self):
        pairs = {}
        for uid in self.timing:
            for arm in self.timing_actions(uid):
                pairs.setdefault(arm, uid)
        return sorted(pairs.items())

    def preflight(self):
        checked = {}
        for item in self.items.values():
            for arm, view in item["views"].items():
                path = input_path(view)
                expected = view["image_sha256"], view["rgb_sha256"], tuple(view["wh"])
                if path in checked:
                    if checked[path] != expected:
                        raise ValueError(f"Conflicting frozen image identity: {path}")
                    continue
                with Image.open(path) as image:
                    if (image.format != "PNG" or image.mode != "RGB" or image.size != tuple(view["wh"])
                            or rgb_sha(image) != view["rgb_sha256"] or sha(path) != view["image_sha256"]):
                        raise ValueError(f"Materialized raster changed: {item['id']}/{arm}")
                checked[path] = expected
            reference = item.get("stock_reference")
            if reference and sha(input_path(reference)) != reference["image_sha256"]:
                raise ValueError(f"Stock source changed for {item['id']}")
        return {"distinct_rasters": len(checked), "planned_qualified_requests": self.expected}


@contextmanager
def watch_request(engine, path, direct=False, gate=False):
    stock = engine.process_vision_info
    trace = {"vision_calls": 0}

    def process(batch):
        start = time.perf_counter()
        if "image" in trace:
            raise ValueError("Unexpected second vision processor input")
        if direct:
            with engine.Image.open(path) as source:
                image = source.copy()
        else:
            images, videos = stock(batch)
            if images is None or len(images) != 1 or videos:
                raise ValueError("Expected one stock RGB input")
            image = images[0]
        trace["image"] = image
        trace["processing_ms"] = 1000 * (time.perf_counter() - start)
        return [image], None

    def tally(_module, _inputs, output):
        trace["vision_calls"] += 1
        if gate:
            trace["embeddings"] = output

    engine.process_vision_info = process
    try:
        with engine.model.model.visual.register_forward_hook(tally):
            yield trace
    finally:
        engine.process_vision_info = stock


class Study:
    def __init__(self, run, panel, engine, gpu, monitor, journal, deadline):
        self.run, self.panel, self.engine = run, panel, engine
        self.gpu, self.monitor, self.journal, self.deadline = gpu, monitor, journal, deadline

    def phase(self, name, **details):
        status(self.run, name, counts=self.journal.counts(), **details)

    def request(self, uid, arm, kind, repeat=0):
        item = self.panel.items[uid]
        reference = arm in (STOCK_REFERENCE, DIRECT_REFERENCE)
        view_arm = self.panel.native_arm(uid) if reference else arm
        view = item["views"][view_arm]
        path = input_path(item["stock_reference"] if arm == STOCK_REFERENCE else view)
        grid, keep, pixels = budget(view)
        gate = kind == "gate"
        forced = kind != "qa"
        cap = FIXED_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        cached = self.journal.db.execute(
            "SELECT payload_json FROM records WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?", key
        ).fetchone()
        if cached is not None:
            return json.loads(cached[0])

        for _ in range(3 if forced else 1):
            left = self.deadline - time.perf_counter()
            if left <= 0:
                raise TimeoutError("Post-load experiment budget exhausted")
            before = self.monitor.sample()
            if GPU.external(before, os.getpid()):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + left, allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                options = ({"variant": "rres20"} if arm == STOCK_REFERENCE else
                           {"variant": "full", "min_pixels": pixels, "max_pixels": pixels})
                with watch_request(self.engine, path, direct=arm == DIRECT_REFERENCE, gate=gate) as trace:
                    row = self.engine.answer(path, item["prompt"], **options, max_new_tokens=cap,
                                             force_length=forced, gate_mode=gate,
                                             return_first_logits=gate, deadline=self.deadline)
                after = self.monitor.sample()
                raster = trace.get("image")
                row.update(id=uid, parent=item["parent"], dataset=item["dataset"], kind=kind, arm=arm,
                           cohort=item.get("cohort"), variant_id=item.get("variant"), repeat=repeat,
                           raster_arm=view_arm, rgb_sha256=rgb_sha(raster) if raster is not None else None,
                           image_wh=list(raster.size) if raster is not None else None,
                           vision_calls=trace["vision_calls"], vision_processor_ms=trace.get("processing_ms"),
                           resource=self.monitor.competition(before["unix"], after["unix"]))
                if gate:
                    logits = row.pop("first_logits_cpu", None)
                    embeddings = trace.get("embeddings")
                    if logits is not None and embeddings is not None:
                        torch = self.engine.torch
                        row.update(first_logits_sha256=tensor_sha(logits, torch),
                                   first_logits_finite=bool(torch.isfinite(logits).all()),
                                   embeddings_sha256=tensor_sha(embeddings, torch))
            except Exception as error:
                self.journal.finish(attempt, key, item, {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise

            self.journal.finish(attempt, key, item, row, "returned_unvalidated", False)
            valid = (row["status"] == "complete" and not row["deadline_exceeded_on_return"]
                     and row["runtime_integrity"] and all(row["runtime_integrity"].values())
                     and row["vision_calls"] == 1 and row["image_grid_thw"] == [grid]
                     and row["actual_keep_tokens"] == row["initial_visual_tokens"] == keep
                     and row["pixel_values_shape"][0] == 4 * keep
                     and row["rgb_sha256"] == view["rgb_sha256"] and row["image_wh"] == view["wh"]
                     and (arm == STOCK_REFERENCE or row["source_image_size"] == view["wh"])
                     and 0 < row["generated_tokens"] <= cap and (not forced or row["generated_tokens"] == cap)
                     and (not gate or row.get("first_logits_finite") is True))
            if not valid:
                self.journal.mark_unqualified(attempt, "native_interface_mismatch")
                raise ValueError(f"Frozen raster or native request differs: {key}")
            if forced and row["resource"]["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return row
        raise RuntimeError(f"No uncontended gate/timing attempt: {key}")

    def gates(self):
        checks = {}
        for uid in self.panel.gates:
            rows = {arm: self.request(uid, arm, "gate") for arm in self.panel.gate_actions(uid)}
            native = rows[self.panel.native_arm(uid)]
            ref = rows.get(STOCK_REFERENCE, rows.get(DIRECT_REFERENCE))
            comparable = [row for arm, row in rows.items() if arm not in self.panel.higher_budget_arms]
            checks[uid] = {
                "identity_exact": all(ref[field] == native[field] for field in IDENTITY_FIELDS),
                "same_visual_and_language_interface": all(row[field] == native[field] for row in comparable
                                                           for field in INTERFACE_FIELDS),
                "one_vision_encode": all(row["vision_calls"] == 1 for row in rows.values()),
                "all_finite": all(row["first_logits_finite"] for row in rows.values()),
                "raster_differences_reach_visual_encoder": all(
                    row["rgb_sha256"] == native["rgb_sha256"] or row["embeddings_sha256"] != native["embeddings_sha256"]
                    for row in comparable),
            }
        save(self.run / "gpu_gates.json", checks)
        if not all(all(row.values()) for row in checks.values()):
            raise ValueError(f"Real Qwen identity or interface gate failed: {checks}")

    def execute(self):
        self.phase("gpu_gates")
        self.gates()
        if self.panel.timing:
            self.phase("timing")
            for arm, uid in self.panel.warmups():
                self.request(uid, arm, "warmup")
            for repeat in range(self.panel.timing_repeats):
                for uid in ordered(self.panel.timing, f"timing/{repeat}"):
                    for arm in ordered(self.panel.timing_actions(uid), f"timing/{repeat}/{uid}"):
                        self.request(uid, arm, "timing", repeat)
        self.phase("qa", items_done=0, items_total=len(self.panel.items))
        for index, uid in enumerate(ordered(self.panel.items, "qa"), 1):
            for arm in ordered(self.panel.items[uid]["views"], f"qa/{uid}"):
                self.request(uid, arm, "qa")
            if index % 10 == 0 or index == len(self.panel.items):
                self.phase("qa", items_done=index, items_total=len(self.panel.items))
        if self.journal.counts() != self.panel.expected:
            raise ValueError(f"Missing or extra qualified requests: {self.journal.counts()}")


def execute_locked(run):
    journal = monitor = None
    try:
        frozen = verify_freeze(run)
        panel = Panel(run)
        save(run / "cpu_preflight.json", panel.preflight())
        gpu = GPU()
        status(run, "waiting_gpu")
        wait_clear(gpu, owner=-1, deadline=time.time() + 7200, allow_ollama_unload=False)
        journal = Journal(run / "requests.sqlite")
        journal.put("freeze_sha256", frozen, immutable=True)
        journal.put("expected_counts", panel.expected, immutable=True)
        journal.interrupt_orphans()
        monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "model_loading", counts=journal.counts())
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started, unix = time.perf_counter(), time.time()
        deadline_unix = journal.get("deadline_unix", unix + panel.stage["seconds"])
        journal.put("deadline_unix", deadline_unix, immutable=True)
        save(run / "runtime.json", engine.metadata)
        Study(run, panel, engine, gpu, monitor, journal, started + deadline_unix - unix).execute()
        status(run, "inference_complete", counts=journal.counts(),
               elapsed_post_load_s=time.perf_counter() - started)
    except BaseException as error:
        status(run, "failed", counts=journal.counts() if journal else None,
               error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if monitor is not None:
            monitor.close()
        if journal is not None:
            journal.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=RUN, type=Path)
    parser.add_argument("--preflight", action="store_true")
    options = parser.parse_args()
    run = options.run_dir.resolve()
    if options.preflight:
        print(json.dumps(Panel(run).preflight()))
        return
    with LOCK.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if (run / "status.json").exists() and read(run / "status.json")["stage"] == "inference_complete":
            return
        execute_locked(run)


if __name__ == "__main__":
    main()
