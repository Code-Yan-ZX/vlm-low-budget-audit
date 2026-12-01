"""Score a CPU-localized box with one native-resolution Qwen request per arm."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_foveated_canvas.run import canvas, env, ordered, rgb_sha, tensor_sha
from scripts.rres_foveated_canvas.warp import plan, render
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor


RUN = ROOT / "Qwen_vl/outputs/rres_auto_roi/run_20261126"
PRIOR = ROOT / "Qwen_vl/outputs/rres_foveated_canvas/run_20261126"
PRIOR_FREEZE_SHA = "05fad653bf5c634297a3712b79f90214324e0a04a33750af45a3f3bba4374dd3"
PACKAGE = Path("Qwen_vl/scripts/rres_auto_roi")
PROTOCOL = Path("docs/rres_auto_roi_prereg_20261126.md")
ASSETS = RUN.parent / "locator_assets"
FRESH = ("native", "auto", "known_box", "uniform118")
VAL = ("native", "auto", "uniform118")
ROLES = {"fresh": FRESH, "val": VAL}
EXPECTED = {"gate": 18, "replay": 4, "warmup": 4, "timing": 272, "qa": 6024}
POST_LOAD_S, NATURAL_CAP, FIXED_CAP = 5400, 2048, 16


def snap_box(box, size):
    x0, y0, x1, y1 = box
    width, height = (side // 28 for side in size)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 and width > 0 and height > 0):
        raise ValueError(f"Invalid locator ROI or stock canvas: {box}, {size}")
    # Account for binary rounding at exact grid boundaries.
    eps = 1e-9
    boundaries = [math.floor(x0 * width + eps), math.floor(y0 * height + eps),
                  math.ceil(x1 * width - eps), math.ceil(y1 * height - eps)]
    dims = (width, height, width, height)
    return [v / dim for v, dim in zip(boundaries, dims)]


@contextmanager
def input_view(engine, item, arm, locator, gate):
    from qwen_vl_utils.vision_process import to_rgb

    stock = engine.process_vision_info
    trace = {"vision_calls": 0}

    def process(batch):
        if "image" in trace:
            raise RuntimeError("The request loaded a second visual input")
        started = time.perf_counter()
        view = {"plan": None, "locator": None}
        size = canvas(item, arm)
        if arm in {"native", "uniform118"}:
            images, videos = stock(batch)
            if not images or len(images) != 1 or videos:
                raise ValueError("Expected the stock single image")
            rgb = images[0]
        else:
            with engine.Image.open(item["image_path"]) as source:
                original = to_rgb(source)
            if arm == "auto":
                before = time.perf_counter()
                decision = locator.locate(original, item["question"])
                view["locator"] = {**decision, "elapsed_ms": 1000 * (time.perf_counter() - before)}
                box = decision["roi"]
            else:
                box = item["known_roi"] if arm == "known_box" else (0.25, 0.25, 0.75, 0.75)
            if box is None:
                rgb = original.resize(size, resample=engine.Image.Resampling.BICUBIC)
            else:
                transform = plan(snap_box(box, size), size, gain=1.0 if arm == "identity" else 1.6)
                rgb = render(original, transform)
                view["plan"] = transform
        if rgb.size != size or rgb.mode != "RGB":
            raise ValueError(f"Unexpected delivered image: {item['id']}/{arm}")
        view.update(delivered_wh=list(size), image_process_ms=1000 * (time.perf_counter() - started))
        trace.update(image=rgb, view=view)
        return [rgb], None

    def vision_hook(_module, _inputs, output):
        trace["vision_calls"] += 1
        if gate:
            trace["embedding"] = output

    engine.process_vision_info = process
    try:
        with engine.model.model.visual.register_forward_hook(vision_hook):
            yield trace
    finally:
        engine.process_vision_info = stock


class Study:
    def __init__(self, run, engine, locator, gpu, monitor, journal, deadline, loaded):
        self.run, self.engine, self.locator, self.gpu, self.monitor, self.journal = run, engine, locator, gpu, monitor, journal
        self.deadline, self.loaded = deadline, loaded
        self.panel = read(run / "manifest.json")
        self.items = {item["id"]: item for item in self.panel["items"]}
        ordered_roles = {role: [uid for uid, item in self.items.items() if item["role"] == role] for role in ROLES}
        self.roster = ordered_roles
        self.refs = read(run / "references.json")
        if not (len(self.items) == len(self.panel["items"]) == 5256
                and len(ordered_roles["fresh"]) == len({self.items[uid]["parent"] for uid in ordered_roles["fresh"]}) == 256
                and len(ordered_roles["val"]) == 5000 and set(ordered_roles["val"]) == self.refs.keys()
                and {k: len(v) for k, v in self.panel["timing"].items()} == {"fresh": 16, "val": 24}
                and {k: len(v) for k, v in self.panel["gates"].items()} == {"fresh": 2, "val": 2}):
            raise ValueError("Frozen full and heldout roster sizes differ from the protocol")

    def phase(self, name, **extra):
        status(self.run, name, counts=self.journal.counts(), elapsed_post_load_s=time.perf_counter() - self.loaded, **extra)

    def request(self, uid, arm, kind, repeat=0):
        item = self.items[uid]
        gate = kind == "gate"
        forced = kind in ("gate", "warmup", "timing")
        cap = FIXED_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        large = arm == "uniform118"
        geom = "C" if large else "A"
        pixels = item[f"{geom}_pixels"]
        options = ({"variant": "full", "min_pixels": pixels, "max_pixels": pixels} if large else {"variant": "rres20"})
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
                with input_view(self.engine, item, arm, self.locator, gate) as traced:
                    row = self.engine.answer(item["image_path"], item["prompt"], **options, max_new_tokens=cap,
                                             force_length=forced, deadline=self.deadline, gate_mode=gate,
                                             return_first_logits=gate)
                after = self.monitor.sample()
                view = traced["view"]
                view["rgb_sha256"] = rgb_sha(traced["image"])
                row.update(id=uid, arm=arm, role=item["role"], dataset=item["dataset"], parent=item["parent"], repeat=repeat,
                           view=view, vision_calls=traced["vision_calls"],
                           resource=self.monitor.competition(before["unix"], after["unix"]))
                if gate:
                    logits, torch = row.pop("first_logits_cpu"), self.engine.torch
                    row.update(first_logits_sha256=tensor_sha(logits, torch),
                               first_logits_finite=bool(torch.isfinite(logits).all()),
                               embeddings_sha256=tensor_sha(traced["embedding"], torch))
            except Exception as exc:
                self.journal.finish(attempt, key, item, {"error": repr(exc), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, row, "returned_unvalidated", False)
            grid = item[f"{geom}_grid"]
            tokens = item[f"{geom}_tokens"]
            fallback = arm == "auto" and view["locator"]["roi"] is None
            stock_raster = arm in ("native", "identity", "uniform118") or fallback
            ref = self.refs[uid][geom] if uid in self.refs else None
            if not (row["status"] == "complete" and not row["deadline_exceeded_on_return"] and row["vision_calls"] == 1
                    and all(row["runtime_integrity"].values()) and row["image_grid_thw"] == [grid]
                    and row["actual_keep_tokens"] == row["initial_visual_tokens"] == tokens
                    and row["pixel_values_shape"][0] == 4 * tokens and row["min_pixels"] == row["max_pixels"] == pixels
                    and row["source_image_size"] == item["source_wh"] and row["prompt"] == item["prompt"]
                    and 0 < row["generated_tokens"] <= cap and (not forced or row["generated_tokens"] == cap)
                    and (not stock_raster or view["rgb_sha256"] == item["expected_rgb_sha256"][geom])
                    and (ref is None or row["input_ids_sha256"] == ref["input_ids_sha256"])
                    and (arm != "auto" or (view["plan"] is None) == fallback)):
                self.journal.mark_unqualified(attempt, "native_interface_mismatch")
                raise ValueError(f"Unexpected native interface or generation: {key}")
            if kind == "replay" and (row["text"], row["output_token_ids"]) != (ref["text"], ref["output_token_ids"]):
                self.journal.mark_unqualified(attempt, "historical_replay_mismatch")
                raise ValueError(f"Historical quality comparator did not replay: {uid}/{arm}")
            if forced and row["resource"]["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return row
        raise RuntimeError(f"No uncontended timing attempt qualified: {key}")

    def gates(self):
        checks = {}
        for role, arms in ROLES.items():
            for uid in self.panel["gates"][role]:
                rows = {arm: self.request(uid, arm, "gate") for arm in (*arms, "identity")}
                native = rows["native"]
                auto = rows["auto"]
                identity_fields = ("output_token_ids", "first_logits_sha256", "embeddings_sha256")
                checks[uid] = {
                    "finite": all(row["first_logits_finite"] for row in rows.values()),
                    "native_ids_positions_cache": all(row["runtime"] == native["runtime"]
                                                     and row["input_ids_sha256"] == native["input_ids_sha256"]
                                                     for arm, row in rows.items() if arm != "uniform118"),
                    "identity_same_pixels_logits_generation": all(rows["identity"][key] == native[key] for key in identity_fields),
                    "auto_fallback_identity": auto["view"]["plan"] is not None or
                    all(auto[key] == native[key] for key in identity_fields),
                    "known_box_alters_embedding": role == "val" or rows["known_box"]["embeddings_sha256"] != native["embeddings_sha256"],
                }
                save(self.run / "gpu_gates.json", checks)
                if not all(checks[uid].values()):
                    raise ValueError(f"GPU interface gate failed: {uid}/{checks[uid]}")
                if role == "val":
                    for arm in ("native", "uniform118"):
                        self.request(uid, arm, "replay")

    def execute(self):
        self.phase("gpu_gates")
        self.gates()
        self.phase("timing")
        for arm in ordered(FRESH, "auto_roi_warmup"):
            self.request(self.panel["timing"]["fresh"][0], arm, "warmup")
        timers = [(role, uid) for role in ROLES for uid in self.panel["timing"][role]]
        for repeat in range(2):
            for role, uid in ordered(timers, "auto_roi_timing", repeat):
                for arm in ordered(ROLES[role], "auto_roi_timing", repeat, uid):
                    self.request(uid, arm, "timing", repeat)
                self.phase("timing")
        for role, arms in (("fresh", FRESH), ("val", ("auto",))):
            stage = f"qa_{role}"
            self.phase(stage, parents_done=0, questions_total=len(self.roster[role]))
            for index, uid in enumerate(ordered(self.roster[role], "auto_roi_qa", role), 1):
                for arm in ordered(arms, "auto_roi_qa", uid):
                    self.request(uid, arm, "qa")
                if index % 10 == 0 or index == len(self.roster[role]):
                    self.phase(stage, questions_done=index, questions_total=len(self.roster[role]))
        count = self.journal.counts()
        if count != EXPECTED:
            raise RuntimeError(f"Frozen request roster incomplete: {count}")
        return count


def worker(run):
    monitor = journal = loaded = None
    try:
        digest = verify_freeze(run)
        status(run, "waiting_gpu", freeze_sha256=digest)
        gpu = GPU()
        wait_clear(gpu, owner=-1, deadline=time.time() + 1800, minimum_free_bytes=38 * 2**30,
                   allow_ollama_unload=False)
        monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
        monitor.thread.start()
        journal = Journal(run / "requests.sqlite")
        journal.put("freeze_sha256", digest, immutable=True)
        status(run, "model_loading", freeze_sha256=digest)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        loaded = time.perf_counter()
        from .locator import Locator

        locator = Locator()
        save(run / "runtime.json", {"vlm": engine.metadata, "locator_setup_s": time.perf_counter() - loaded,
                                   "locator": getattr(locator, "metadata", {})})
        study = Study(run, engine, locator, gpu, monitor, journal, loaded + POST_LOAD_S, loaded)
        counts = study.execute()
        status(run, "inference_complete", counts=counts, elapsed_post_load_s=time.perf_counter() - loaded)
    except BaseException as exc:
        status(run, "failed", counts=journal.counts() if journal else {}, error=repr(exc),
               traceback=traceback.format_exc(), elapsed_post_load_s=time.perf_counter() - loaded if loaded else 0)
        raise
    finally:
        if journal:
            journal.close()
        if monitor:
            monitor.close()


def command(module, *args):
    return [sys.executable, "-B", "-u", "-m", f"scripts.rres_auto_roi.{module}", *map(str, args)]


def freeze(run):
    from .locator import dependency_paths

    manifest = read(run / "manifest.json")
    if sha(PRIOR / "freeze.json") != PRIOR_FREEZE_SHA:
        raise ValueError("Fixed-canvas ancestor freeze changed")
    entries = {}
    copies = {PACKAGE / p.name: p for p in (ROOT / PACKAGE).glob("*.py")}
    ancestor = PRIOR / "snapshot/Qwen_vl"
    for entry in read(PRIOR / "freeze.json")["files"]:
        source = Path(entry["path"])
        if source.is_relative_to(ancestor):
            rel = source.relative_to(ancestor)
            if rel.parts[0] == "model" or rel.parts[1] in ("rres_foveated_canvas", "hawk_full", "rres_repair"):
                if sha(source) != entry["sha256"]:
                    raise ValueError(f"Historical runtime changed: {source}")
                copies[Path("Qwen_vl") / rel] = source
        if set(entry.get("roles", ())) - {"full_data"}:
            entries[source] = entry
    for document in (PROTOCOL, Path("AGENTS.md"), Path("docs/RESEARCH_CURRENT.md")):
        copies[Path("navigation") / document] = ROOT / document
    with TemporaryDirectory(prefix=".snapshot-", dir=run) as tmp:
        stage = Path(tmp) / "snapshot"
        for rel, source in copies.items():
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        code = stage / "Qwen_vl"
        with (run / "cpu_import.log").open("ab") as log:
            for module in ("run", "analyze"):
                subprocess.run(command(module, "--help"), cwd=code, env=env(code, ""), check=True,
                               stdout=log, stderr=subprocess.STDOUT)
        stage.rename(run / "snapshot")
    bind = [run / "snapshot" / rel for rel in copies]
    bind += [run / name for name in ("manifest.json", "targets_private.json", "references.json", "cpu_data_audit.json")]
    bind += [PRIOR / "freeze.json", *dependency_paths(), *sorted(p for p in ASSETS.iterdir() if p.is_file())]
    for path in bind:
        entries[path] = {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)}
    for entry in manifest["items"]:
        path = Path(entry["image_path"])
        entries[path] = {"path": str(path), "size": path.stat().st_size, "sha256": entry["image_sha256"]}
    for name, digest in manifest["dependencies"].items():
        path = Path(name)
        if path.suffix != ".parquet":
            entries[path] = {"path": name, "size": path.stat().st_size, "sha256": digest}
    save(run / "freeze.json", {"schema": 1, "files": [entries[path] for path in sorted(entries)]})
    return verify_freeze(run)


def launch(run):
    if any((run / name).exists() for name in ("launch.json", "freeze.json", "requests.sqlite")):
        raise FileExistsError(f"Preserving existing attempt: {run}")
    code = run / "snapshot/Qwen_vl"
    record = {"supervisor_pid": os.getpid(), "started_unix": time.time()}
    try:
        status(run, "freezing")
        record["freeze_sha256"] = freeze(run)
        worker_cmd = command("run", "--worker", "--run", run)
        with (run / "worker.log").open("xb", buffering=0) as log:
            child = subprocess.Popen(worker_cmd, cwd=code, env=env(code, "0"), stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT)
            record.update(stage="running", worker_pid=child.pid, command=worker_cmd)
            save(run / "launch.json", record)
            if child.wait():
                raise RuntimeError(f"GPU worker exited {child.returncode}")
        result = read(run / "status.json")
        if result["stage"] != "inference_complete":
            raise ValueError(f"Unexpected worker completion: {result}")
        status(run, "analysis", counts=result["counts"])
        with (run / "analysis.log").open("xb", buffering=0) as log:
            subprocess.run(command("analyze", "--run", run), cwd=code, env=env(code, ""), check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        record.update(stage="complete", exit_code=0, finished_unix=time.time(), worker_status=result)
        status(run, "complete", counts=result["counts"], elapsed_post_load_s=result["elapsed_post_load_s"], exit_code=0)
    except BaseException as exc:
        previous = read(run / "status.json") if (run / "status.json").exists() else {}
        if previous.get("stage") != "failed":
            status(run, "failed", error=repr(exc), previous=previous, exit_code=1)
        record.update(stage="failed", error=repr(exc), exit_code=1, finished_unix=time.time())
        raise
    finally:
        save(run / "launch.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    if args.worker:
        worker(run)
    else:
        with (run / "owner.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            launch(run)
