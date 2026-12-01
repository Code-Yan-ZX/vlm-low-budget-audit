"""Register, run and score a bounded fixed-canvas pixel allocation experiment."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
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
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .warp import plan, render


RUN = ROOT / "Qwen_vl/outputs/rres_foveated_canvas/run_20261126"
PRIOR = ROOT / "Qwen_vl/outputs/rres_uniform18_same_pixel/run_20261124"
PRIOR_FREEZE_SHA = "90f139223415c6ae4b75661f497b49e9a79a438708573ea984d5b12782f618d7"
PACKAGE = Path("Qwen_vl/scripts/rres_foveated_canvas")
PROTOCOL = Path("docs/rres_foveated_canvas_prereg_20261126.md")
ARMS = ("native", "target_hr", "control_hr", "target_lr", "uniform118")
POST_LOAD_SECONDS, NATURAL_CAP, FIXED_CAP, SEED = 900, 64, 16, 20261124


def ordered(values, *salts):
    label = "/".join(map(str, salts))
    return sorted(values, key=lambda value: hashlib.sha256(f"rres-foveated-canvas/{label}/{value}".encode()).digest())


def canvas(item, arm):
    grid = item["C_grid" if arm == "uniform118" else "A_grid"]
    return 14 * grid[2], 14 * grid[1]


def rgb_sha(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def raster(stock_process, image_module, to_rgb, batch, item, arm):
    started = time.perf_counter()
    transform = None
    size = canvas(item, arm)
    if arm in {"native", "uniform118", "target_lr"}:
        images, videos = stock_process(batch)
        if images is None or len(images) != 1 or videos:
            raise ValueError("Expected one stock image")
        source = images[0]
    else:
        with image_module.open(item["image_path"]) as original:
            source = to_rgb(original)
    if arm in {"native", "uniform118"}:
        delivered = source
    else:
        roi = item["control_roi" if arm == "control_hr" else "target_roi"]
        transform = plan(roi, size, gain=1.0 if arm == "identity" else 1.6)
        delivered = render(source, transform)
    if delivered.mode != "RGB" or delivered.size != size:
        raise ValueError(f"Wrong raster for {item['id']}/{arm}")
    return source, delivered, transform, 1000 * (time.perf_counter() - started)


def receipt(source, delivered, transform, milliseconds):
    return {"source_rgb_sha256": rgb_sha(source), "rgb_sha256": rgb_sha(delivered),
            "delivered_wh": list(delivered.size), "plan": transform, "image_process_ms": milliseconds}


def audit_views(run, manifest):
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    from qwen_vl_utils.vision_process import to_rgb

    views = {}
    for item in manifest["items"]:
        row = {}
        if sha(item["image_path"]) != item["image_sha256"]:
            raise ValueError(f"Frozen input image changed: {item['id']}")
        for arm in (*ARMS, "identity"):
            pixels = item["C_pixels" if arm == "uniform118" else "A_pixels"]
            batch = [[{"role": "user", "content": [
                {"type": "image", "image": Path(item["image_path"]).as_uri(),
                 "min_pixels": pixels, "max_pixels": pixels},
                {"type": "text", "text": item["prompt"]},
            ]}]]
            view = receipt(*raster(process_vision_info, Image, to_rgb, batch, item, arm))
            view.pop("image_process_ms")
            row[arm] = view
        a, t, c, l, u, same = (row[arm] for arm in (*ARMS, "identity"))
        same_box_pixels = all(t["plan"]["axes"][axis]["box_pixels"] == c["plan"]["axes"][axis]["box_pixels"]
                              for axis in ("x", "y"))
        if not (a["rgb_sha256"] == same["rgb_sha256"] == l["source_rgb_sha256"] == item["expected_rgb_sha256"]["A"]
                and u["rgb_sha256"] == item["expected_rgb_sha256"]["C"]
                and t["source_rgb_sha256"] == c["source_rgb_sha256"] == same["source_rgb_sha256"]
                and t["plan"] == l["plan"] and same_box_pixels
                and all(v["rgb_sha256"] != a["rgb_sha256"] for v in (t, c, l))):
            raise ValueError(f"Matched raster audit failed: {item['id']}")
        views[item["id"]] = row
    save(run / "views.json", views)


@contextmanager
def watch_input(engine, item, arm, check_vision):
    from qwen_vl_utils.vision_process import to_rgb

    stock = engine.process_vision_info
    trace = {"vision_calls": 0}

    def process(batch):
        if "raster" in trace:
            raise ValueError("Processor requested a second input view")
        trace["raster"] = raster(stock, engine.Image, to_rgb, batch, item, arm)
        return [trace["raster"][1]], None

    def vision_hook(_module, _inputs, output):
        trace["vision_calls"] += 1
        if check_vision:
            trace["vision_tensor"] = output

    engine.process_vision_info = process
    try:
        with engine.model.model.visual.register_forward_hook(vision_hook):
            yield trace
    finally:
        engine.process_vision_info = stock


def tensor_sha(tensor, torch):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


class Study:
    def __init__(self, run, engine, gpu, monitor, journal):
        self.run, self.engine, self.gpu, self.monitor, self.journal = run, engine, gpu, monitor, journal
        self.deadline = time.perf_counter() + POST_LOAD_SECONDS
        self.panel = read(run / "manifest.json")
        self.items = {item["id"]: item for item in self.panel["items"]}
        self.targets = read(run / "targets_private.json")["targets"]
        self.views = read(run / "views.json")
        if not (len(self.items) == len(self.panel["items"]) == 30 and len(self.panel["gates"]) == 2
                and len(self.panel["timing"]) == 8 and self.items.keys() == self.targets.keys() == self.views.keys()):
            raise ValueError("Unexpected frozen panel size or membership")

    def phase(self, stage):
        status(self.run, stage, counts=self.journal.counts())

    def request(self, uid, arm, kind, repeat=0):
        item = self.items[uid]
        forced, gate = kind != "qa", kind == "gate"
        cap = FIXED_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        large = arm == "uniform118"
        pixels = item["C_pixels" if large else "A_pixels"]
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
                with watch_input(self.engine, item, arm, gate) as trace:
                    row = self.engine.answer(item["image_path"], item["prompt"], **options, max_new_tokens=cap,
                                             deadline=self.deadline, force_length=forced, gate_mode=gate,
                                             return_first_logits=gate, seed=SEED)
                after = self.monitor.sample()
                row.update(id=uid, arm=arm, dataset=item["dataset"], parent=item["parent"], repeat=repeat,
                           view=receipt(*trace["raster"]), vision_calls=trace["vision_calls"],
                           resource=self.monitor.competition(before["unix"], after["unix"]))
                if gate:
                    torch = self.engine.torch
                    logits = row.pop("first_logits_cpu")
                    row.update(first_logits_sha256=tensor_sha(logits, torch),
                               first_logits_finite=bool(torch.isfinite(logits).all()),
                               embeddings_sha256=tensor_sha(trace["vision_tensor"], torch))
            except Exception as exc:
                self.journal.finish(attempt, key, item, {"error": repr(exc), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, row, "returned_unvalidated", False)
            grid = item["C_grid" if large else "A_grid"]
            tokens = grid[1] * grid[2] // 4
            expected_view = self.views[uid][arm]
            if not (row["status"] == "complete" and not row["deadline_exceeded_on_return"]
                    and all(row["runtime_integrity"].values()) and row["vision_calls"] == 1
                    and row["image_grid_thw"] == [grid] and row["pixel_values_shape"][0] == 4 * tokens
                    and row["actual_keep_tokens"] == row["initial_visual_tokens"] == tokens
                    and row["min_pixels"] == row["max_pixels"] == pixels and row["source_image_size"] == item["source_wh"]
                    and row["prompt"] == item["prompt"] and 0 < row["generated_tokens"] <= cap
                    and (not forced or row["generated_tokens"] == cap)
                    and (large or row["input_ids_sha256"] == item["input_ids_sha256"])
                    and all(row["view"][field] == expected for field, expected in expected_view.items())):
                self.journal.mark_unqualified(attempt, "native_interface_mismatch")
                raise ValueError(f"Unexpected image, input interface, or generation: {key}")
            if forced and row["resource"]["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            if kind == "qa" and arm == "native":
                reference = self.targets[uid]
                if (row["text"], row["output_token_ids"]) != (reference["baseline_answer"], reference["baseline_output_token_ids"]):
                    self.journal.mark_unqualified(attempt, "historical_replay_mismatch")
                    raise ValueError(f"Stock historical replay changed: {uid}")
            self.journal.qualify(attempt, key, item)
            return row
        raise RuntimeError(f"No uncontended timing attempt qualified: {key}")

    def gates(self):
        checks = {}
        fields = ("input_ids_sha256", "rendered_prompt", "actual_keep_tokens", "image_grid_thw")
        for uid in self.panel["gates"]:
            rows = {arm: self.request(uid, arm, "gate") for arm in (*ARMS, "identity")}
            native = rows["native"]
            checks[uid] = {
                "all_finite": all(row["first_logits_finite"] for row in rows.values()),
                "equal_canvas_io": all(row[key] == native[key] for arm, row in rows.items()
                                       if arm != "uniform118" for key in fields),
                "equal_canvas_positions_and_cache": all(row["runtime"] == native["runtime"] for arm, row in rows.items()
                                                       if arm != "uniform118"),
                "identity_exact": all(rows["identity"][key] == native[key] for key in
                                      ("output_token_ids", "first_logits_sha256", "embeddings_sha256")),
                "edited_embeddings": all(rows[arm]["embeddings_sha256"] != native["embeddings_sha256"]
                                         for arm in ("target_hr", "control_hr", "target_lr")),
            }
            save(self.run / "gpu_gates.json", checks)
            if not all(checks[uid].values()):
                raise ValueError(f"GPU interface gate failed: {uid}/{checks[uid]}")

    def execute(self):
        self.phase("gpu_gates")
        self.gates()
        self.phase("timing")
        for arm in ordered(ARMS, "warmup"):
            self.request(self.panel["timing"][0], arm, "warmup")
        for repeat in range(2):
            for uid in ordered(self.panel["timing"], "timing", repeat):
                for arm in ordered(ARMS, "timing", repeat, uid):
                    self.request(uid, arm, "timing", repeat)
                self.phase("timing")
        self.phase("qa")
        for uid in ordered(self.items, "qa"):
            for arm in ordered(ARMS, "qa", uid):
                self.request(uid, arm, "qa")
            self.phase("qa")
        expected = {"gate": 12, "warmup": 5, "timing": 80, "qa": 150}
        if self.journal.counts() != expected:
            raise RuntimeError("Frozen request roster did not complete")
        for kind in ("qa", "timing"):
            records = self.journal.db.execute("SELECT payload_json FROM records WHERE kind=? ORDER BY record_id", (kind,))
            with (self.run / f"{kind}.jsonl").open("x", encoding="utf-8") as stream:
                for (record,) in records:
                    stream.write(record + "\n")
        return expected


def worker(run):
    monitor = journal = None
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
        save(run / "runtime.json", engine.metadata)
        counts = Study(run, engine, gpu, monitor, journal).execute()
        status(run, "inference_complete", counts=counts, post_load_s=time.perf_counter() - loaded)
    except BaseException as exc:
        status(run, "failed", counts=journal.counts() if journal else {}, error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        if journal:
            journal.close()
        if monitor:
            monitor.close()


def env(code, cuda):
    return dict(os.environ, PYTHONPATH=str(code), CUDA_VISIBLE_DEVICES=cuda, PYTHONUTF8="1",
                PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")


def cmd(module, *args):
    return [sys.executable, "-B", "-u", "-m", f"scripts.rres_foveated_canvas.{module}", *map(str, args)]


def freeze(run):
    manifest = read(run / "manifest.json")
    audit_views(run, manifest)
    if sha(PRIOR / "freeze.json") != PRIOR_FREEZE_SHA:
        raise ValueError("Same-pixel ancestor freeze changed")
    copies = {PACKAGE / p.name: p for p in (ROOT / PACKAGE).glob("*.py")}
    ancestor = PRIOR / "snapshot/Qwen_vl"
    entries = {}
    for entry in read(PRIOR / "freeze.json")["files"]:
        source = Path(entry["path"])
        if source.is_relative_to(ancestor):
            rel = source.relative_to(ancestor)
            if rel.parts[0] == "model" or rel.parts[1] in ("hawk_full", "rres_repair"):
                if sha(source) != entry["sha256"]:
                    raise ValueError(f"Historical runtime changed: {source}")
                copies[Path("Qwen_vl") / rel] = source
        if set(entry.get("roles", ())) - {"full_data"}:
            entries[source] = entry
    for document in (PROTOCOL, Path("AGENTS.md"), Path("docs/RESEARCH_CURRENT.md")):
        copies[Path("navigation") / document] = ROOT / document
    snapshot = run / "snapshot"
    with TemporaryDirectory(prefix=".snapshot-", dir=run) as tmp:
        stage = Path(tmp) / "snapshot"
        for rel, source in copies.items():
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        code = stage / "Qwen_vl"
        with (run / "cpu_import.log").open("ab") as log:
            for module in ("run", "analyze"):
                subprocess.run(cmd(module, "--help"), cwd=code, env=env(code, ""), check=True,
                               stdout=log, stderr=subprocess.STDOUT)
        stage.rename(snapshot)
    bind = [snapshot / rel for rel in copies] + [run / name for name in
                                                ("manifest.json", "targets_private.json", "cpu_data_audit.json", "views.json")]
    bind.append(PRIOR / "freeze.json")
    for path in bind:
        entries[path] = {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)}
    for name, digest in manifest["dependencies"].items():
        path = Path(name)
        entries[path] = {"path": name, "size": path.stat().st_size, "sha256": digest}
    save(run / "freeze.json", {"schema": 1, "files": [entries[path] for path in sorted(entries)]})
    return verify_freeze(run)


def launch(run):
    if any((run / name).exists() for name in ("launch.json", "freeze.json", "requests.sqlite")):
        raise FileExistsError(f"Preserving previous attempt: {run}")
    code = run / "snapshot/Qwen_vl"
    record = {"supervisor_pid": os.getpid(), "started_unix": time.time()}
    try:
        record["freeze_sha256"] = freeze(run)
        worker_cmd = cmd("run", "--worker", "--run", run)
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
        with (run / "analysis.log").open("xb", buffering=0) as log:
            subprocess.run(cmd("analyze", "--run", run), cwd=code, env=env(code, ""), check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        record.update(stage="complete", exit_code=0, finished_unix=time.time(), worker_status=result)
        status(run, "complete", counts=result["counts"], post_load_s=result["post_load_s"], exit_code=0)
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
    options = parser.parse_args()
    run = options.run.resolve()
    if options.worker:
        worker(run)
    else:
        with (run / "owner.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            launch(run)
