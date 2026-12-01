"""Execute the frozen fixed-canvas TextVQA selection study on one A40."""

from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_foveated_canvas.warp import plan, render
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor


THUMBNAIL = "thumbnail"
BASELINE = "question_uniform118"
SELECTOR = "selector"
BOXES = {
    "nw": (0.00, 0.00, 0.52, 0.52),
    "ne": (0.48, 0.00, 1.00, 0.52),
    "sw": (0.00, 0.48, 0.52, 1.00),
    "se": (0.48, 0.48, 1.00, 1.00),
    "center": (0.24, 0.24, 0.76, 0.76),
}
ACTIONS = (THUMBNAIL, *BOXES)
GAIN = 1.6
NATURAL_CAP, FIXED_CAP = 2048, 16
COUNTS = {"fit": 640, "dev": 160, "test": 768}
TIMING_COUNT, TIMING_REPEATS = 48, 2
ORACLE_COUNT = 256
ORACLE_SALT = "rres-keep-where-oracle-20261127"
TIMING_ARMS = (THUMBNAIL, BASELINE, SELECTOR)
LOCK = ROOT / "Qwen_vl/outputs/rres_evidence_full/execution.lock"
NATIVE_MIN_PIXELS, NATIVE_MAX_PIXELS = 1280 * 784, 16384 * 784
IDENTITY_FIELDS = ("text", "output_token_ids", "image_grid_thw", "actual_keep_tokens", "input_ids_sha256")
GATE_FIELDS = (*IDENTITY_FIELDS, "first_logits_sha256", "embeddings_sha256", "runtime")


def ordered(values, salt):
    return sorted(values, key=lambda value: (hashlib.sha256(f"{salt}/{value}".encode()).digest(), value))


def geometry(source_wh, smart_resize):
    """Match the stock R-res settings and the fixed +18% requested-area rule."""
    width, height = source_wh
    full_height, full_width = smart_resize(height, width, factor=28, min_pixels=NATIVE_MIN_PIXELS,
                                           max_pixels=NATIVE_MAX_PIXELS)
    native_k = max(1, math.ceil(full_height * full_width // 784 * 0.2))
    result = {}
    for arm, count in (("rres20", native_k), ("uniform118", math.ceil(native_k * 1.18))):
        pixels = count * 784
        out_height, out_width = smart_resize(height, width, factor=28, min_pixels=pixels, max_pixels=pixels)
        result[arm] = {"pixels": pixels, "grid": [1, out_height // 14, out_width // 14],
                       "tokens": out_height * out_width // 784}
    return result


def rgb_sha(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def tensor_sha(tensor, torch):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


@contextmanager
def watch_input(engine, item, arm, selected_geometry, gate, extractor=None, model=None):
    """Expose the one delivered raster and count all visual-tower forwards."""
    from qwen_vl_utils.vision_process import to_rgb

    stock = engine.process_vision_info
    width = selected_geometry["grid"][2] * 14
    height = selected_geometry["grid"][1] * 14
    view = {"action": arm, "vision_calls": 0}

    def process(batch):
        started = time.perf_counter()
        if "delivered" in view:
            raise ValueError("Unexpected second processor image request")
        action = arm
        warp = None
        source = None
        if arm in (*BOXES, SELECTOR, "decoded_thumbnail"):
            with engine.Image.open(item["image_path"]) as image:
                source = to_rgb(image)
            if arm == SELECTOR:
                from .selector import predicted_deltas, select_from_deltas

                before = time.perf_counter()
                features = extractor.features(source, item["question"], tuple(BOXES.values()))
                deltas = predicted_deltas(model, features)
                action = ACTIONS[select_from_deltas(model, deltas)]
                view["predicted_deltas"] = list(map(float, deltas))
                view["selection_ms"] = (time.perf_counter() - before) * 1000
            elif arm == "decoded_thumbnail":
                action = THUMBNAIL
            if action == THUMBNAIL:
                # The pinned fetch_image uses PIL's mode-dependent default. to_rgb
                # makes this the same bicubic resize used by the stock RGB path.
                delivered = source.resize((width, height))
            else:
                warp = plan(BOXES[action], (width, height), gain=GAIN)
                delivered = render(source, warp)
        else:
            images, videos = stock(batch)
            if videos or images is None or len(images) != 1:
                raise ValueError("Expected one stock image")
            delivered = images[0]
        if delivered.mode != "RGB" or delivered.size != (width, height):
            raise ValueError("Delivered raster disagrees with the frozen Qwen grid")
        view.update(action=action, delivered=delivered, warp=warp,
                    image_process_ms=(time.perf_counter() - started) * 1000)
        return [delivered], None

    def vision_hook(_module, _inputs, output):
        view["vision_calls"] += 1
        if gate:
            view["embeddings"] = output

    engine.process_vision_info = process
    try:
        with engine.model.model.visual.register_forward_hook(vision_hook):
            yield view
    finally:
        engine.process_vision_info = stock


class Study:
    def __init__(self, run, engine, gpu, monitor, journal, deadline):
        self.run, self.engine, self.gpu = run, engine, gpu
        self.monitor, self.journal, self.deadline = monitor, journal, deadline
        self.panel = read(run / "data/manifest.json")
        self.items = {item["id"]: item for item in self.panel["items"]}
        self.ids = {role: ordered([uid for uid, item in self.items.items() if item["role"] == role],
                                 f"rres-keep-where/qa/{role}") for role in COUNTS}
        historical = read(run / "data/historical_replays.json")
        self.replay_items = {item["id"]: item for item in historical["items"]}
        self.replays = historical["references"]
        self.oracle_ids = ordered(self.ids["test"], ORACLE_SALT)[:ORACLE_COUNT]
        if (len(self.items) != sum(COUNTS.values()) or len(self.panel["items"]) != len(self.items)
                or self.panel["counts"] != COUNTS or set(self.items) & set(self.replay_items)
                or set(self.replay_items) != set(self.replays) or len(self.replays) != 4
                or len({item["parent"] for item in self.items.values()}) != len(self.items)
                or any(len(self.ids[key]) != count for key, count in COUNTS.items())
                or len(set(self.panel["timing"])) != TIMING_COUNT or len(self.panel["timing"]) != TIMING_COUNT
                or not set(self.panel["timing"]) <= set(self.ids["test"])
                or len(self.panel["gates"]) != len(set(self.panel["gates"])) or len(self.panel["gates"]) != 4
                or not set(self.panel["gates"]) <= set(self.ids["fit"])):
            raise ValueError("Frozen panel membership differs from the declared experiment")
        for item in (*self.items.values(), *self.replay_items.values()):
            if item["geometry"] != geometry(item["source_wh"], self.engine.smart_resize):
                raise ValueError(f"Frozen geometry differs from the pinned Qwen calculation: {item['id']}")
        self.extractor = self.model = None

    def phase(self, name, **details):
        status(self.run, name, counts=self.journal.counts(), **details)

    def stored(self, key):
        row = self.journal.db.execute(
            "SELECT payload_json FROM records WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?", key
        ).fetchone()
        return json.loads(row[0]) if row else None

    def request(self, uid, arm, kind, repeat=0):
        item = self.replay_items[uid] if kind == "historical_replay" else self.items[uid]
        gate = kind in ("gate", "selector_gate")
        forced = gate or kind in ("warmup", "timing")
        cap = FIXED_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        prior = self.stored(key)
        if prior is not None:
            return prior
        for _ in range(3 if forced else 1):
            left = self.deadline - time.perf_counter()
            if left <= 0:
                raise TimeoutError("Post-load study budget exhausted")
            before = self.monitor.sample()
            if GPU.external(before, os.getpid()):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + left, allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                started = time.perf_counter()
                route = ("uniform118" if question_hints(item["question"])["text_readout"] else "rres20"
                         ) if arm == BASELINE else "uniform118" if arm == "uniform118" else "rres20"
                route_seconds = time.perf_counter() - started
                expected = item["geometry"][route]
                options = ({"variant": "full", "min_pixels": expected["pixels"], "max_pixels": expected["pixels"]}
                           if route == "uniform118" else {"variant": "rres20"})
                watched_arm = route if arm == BASELINE else arm
                with watch_input(self.engine, item, watched_arm, expected, gate, self.extractor, self.model) as view:
                    row = self.engine.answer(item["image_path"], item["prompt"], **options, max_new_tokens=cap,
                                             deadline=self.deadline, force_length=forced, gate_mode=gate,
                                             return_first_logits=gate)
                after = self.monitor.sample()
                action = view.pop("action")
                calls = view.pop("vision_calls")
                delivered = view.pop("delivered", None)
                if delivered is not None:
                    view.update(rgb_sha256=rgb_sha(delivered), delivered_wh=list(delivered.size))
                if arm == BASELINE:
                    for name in ("elapsed_seconds", "first_logits_seconds", "first_token_seconds"):
                        if row.get(name) is not None:
                            row[name] += route_seconds
                    row["elapsed_ms"] = row["elapsed_seconds"] * 1000
                    view["selection_ms"] = route_seconds * 1000
                if gate:
                    torch = self.engine.torch
                    logits = row.pop("first_logits_cpu", None)
                    embeddings = view.pop("embeddings", None)
                    if logits is not None and embeddings is not None:
                        row.update(first_logits_sha256=tensor_sha(logits, torch),
                                   first_logits_finite=bool(torch.isfinite(logits).all()),
                                   embeddings_sha256=tensor_sha(embeddings, torch))
                row.update(id=uid, dataset=item["dataset"], parent=item["parent"], role=item["role"], arm=arm,
                           kind=kind, repeat=repeat, action=action, vision_calls=calls, view=view,
                           resource=self.monitor.competition(before["unix"], after["unix"]))
                if arm == SELECTOR:
                    row["selector_sha256"] = self.journal.get("selector_sha256")
            except Exception as exc:
                self.journal.finish(attempt, key, item, {"error": repr(exc), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, row, "returned_unvalidated", False)
            if not self.valid(row, item, expected, cap, forced, gate):
                self.journal.mark_unqualified(attempt, "native_interface_mismatch")
                raise ValueError(f"Unexpected image, native interface, or generation: {key}")
            if forced and row["resource"]["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return row
        raise RuntimeError(f"No uncontended attempt qualified: {key}")

    @staticmethod
    def valid(row, item, expected, cap, forced, gate):
        tokens = expected["tokens"]
        return (row["status"] == "complete" and not row["deadline_exceeded_on_return"]
                and all(row["runtime_integrity"].values()) and row["vision_calls"] == 1
                and row["image_grid_thw"] == [expected["grid"]] and row["pixel_values_shape"][0] == 4 * tokens
                and row["actual_keep_tokens"] == row["initial_visual_tokens"] == tokens
                and row["min_pixels"] == row["max_pixels"] == expected["pixels"]
                and row["source_image_size"] == item["source_wh"] and row["prompt"] == item["prompt"]
                and 0 < row["generated_tokens"] <= cap and (not forced or row["generated_tokens"] == cap)
                and (not gate or row.get("first_logits_finite") is True)
                and bool(row["view"].get("rgb_sha256")))

    def gates(self):
        checks = {}
        for uid in self.panel["gates"]:
            arms = (*ACTIONS, "decoded_thumbnail", BASELINE, "uniform118")
            rows = {arm: self.request(uid, arm, "gate") for arm in arms}
            native = rows[THUMBNAIL]
            decoded = rows["decoded_thumbnail"]
            route = rows[BASELINE]
            control = native if route["action"] == "rres20" else rows["uniform118"]
            position_fields = ("input_ids_sha256", "rendered_prompt", "actual_keep_tokens", "image_grid_thw", "runtime")
            checks[uid] = {
                "decoded_thumbnail_exact": all(decoded[key] == native[key] for key in GATE_FIELDS)
                    and decoded["view"]["rgb_sha256"] == native["view"]["rgb_sha256"],
                "baseline_exact": all(route[key] == control[key] for key in GATE_FIELDS)
                    and route["view"]["rgb_sha256"] == control["view"]["rgb_sha256"],
                "local_actions_same_interface": all(rows[arm][key] == native[key]
                                                    for arm in BOXES for key in position_fields),
                "local_actions_change_raster_and_embedding": all(
                    rows[arm]["view"]["rgb_sha256"] != native["view"]["rgb_sha256"]
                    and rows[arm]["embeddings_sha256"] != native["embeddings_sha256"] for arm in BOXES),
                "local_actions_equal_box_allocation": all(
                    len({rows[arm]["view"]["warp"]["axes"][axis]["box_pixels"] for arm in BOXES}) == 1
                    for axis in ("x", "y")),
            }
        for uid, reference in self.replays.items():
            replay = self.request(uid, BASELINE, "historical_replay")
            checks[uid] = {"historical_natural_replay_exact": all(replay[key] == reference[key]
                           for key in (*IDENTITY_FIELDS, "action"))}
        save(self.run / "gpu_gates.json", checks)
        if not all(all(row.values()) for row in checks.values()):
            raise ValueError(f"GPU interface or historical replay failed: {checks}")

    def run_panel(self, ids, arms, kind):
        self.phase(kind, questions_done=0, questions_total=len(ids))
        for index, uid in enumerate(ids, 1):
            for arm in ordered(arms, f"rres-keep-where/{kind}/{uid}"):
                row = self.request(uid, arm, kind)
                if kind == "oracle_qa":
                    key = Journal.key("heldout_qa", self.items[uid], SELECTOR, 0, NATURAL_CAP)
                    policy = self.stored(key)
                    if policy is None:
                        raise ValueError("Oracle QA attempted before the deployed selector prediction")
                    if policy["action"] == arm and not (
                            all(policy[field] == row[field] for field in IDENTITY_FIELDS)
                            and policy["view"]["rgb_sha256"] == row["view"]["rgb_sha256"]):
                        raise ValueError(f"Held-out routed request did not replay the selected action: {uid}/{arm}")
            if index % 25 == 0 or index == len(ids):
                self.phase(kind, questions_done=index, questions_total=len(ids))

    def train_selector(self):
        import numpy as np
        from scripts.hawk_full.analyze_full import OfficialMetrics
        from qwen_vl_utils.vision_process import to_rgb
        from .selector import Extractor, fit

        self.extractor = Extractor()
        path = self.run / "selector.json"
        locked_hash = self.journal.get("selector_sha256")
        if locked_hash is not None:
            if sha(path) != locked_hash:
                raise ValueError("Sealed selector artifact was modified")
            artifact = read(path)
            if sha(self.run / "fit_dev_scores.json") != artifact["score_rows_sha256"]:
                raise ValueError("Sealed selector training scores were modified")
            self.model = artifact["model"]
            return
        self.phase("cpu_fit")
        metrics = OfficialMetrics()
        targets = read(self.run / "data/fit_dev_targets_private.json")["targets"]
        if set(targets) != set(self.ids["fit"]) | set(self.ids["dev"]):
            raise ValueError("Fit/dev vote ledger contains inconsistent IDs")
        features, deltas = {}, {}
        score_rows = {}
        for role in ("fit", "dev"):
            features[role], deltas[role] = [], []
            for uid in self.ids[role]:
                item = self.items[uid]
                with self.engine.Image.open(item["image_path"]) as image:
                    source = to_rgb(image)
                features[role].append(self.extractor.features(source, item["question"], tuple(BOXES.values())))
                scores = []
                for arm in ACTIONS:
                    key = Journal.key(f"{role}_qa", item, arm, 0, NATURAL_CAP)
                    row = self.stored(key)
                    if row is None:
                        raise ValueError(f"Missing offline supervision response: {uid}/{arm}")
                    scores.append(metrics.score("TextVQA_VAL", row["text"], targets[uid])["raw_score"])
                deltas[role].append(np.subtract(scores[1:], scores[0]))
                score_rows[uid] = dict(zip(ACTIONS, scores))
            features[role] = np.stack(features[role])
            deltas[role] = np.stack(deltas[role])
        self.model = fit(features["fit"], deltas["fit"], features["dev"], deltas["dev"])
        save(self.run / "fit_dev_scores.json", score_rows)
        save(path, {
            "model": self.model, "actions": list(ACTIONS), "box_xyxy": BOXES,
            "extractor": self.extractor.metadata,
            "fit_ids": self.ids["fit"], "dev_ids": self.ids["dev"],
            "extractor_metadata": self.extractor.metadata,
            "training_targets_sha256": sha(self.run / "data/fit_dev_targets_private.json"),
            "score_rows_sha256": sha(self.run / "fit_dev_scores.json"),
        })
        self.journal.put("selector_sha256", sha(path), immutable=True)

    def check_fitted_path(self):
        checks = {}
        for uid in self.panel["gates"]:
            row = self.request(uid, SELECTOR, "selector_gate")
            action = self.request(uid, row["action"], "gate")
            checks[uid] = {"action": row["action"],
                           "exact": all(row[key] == action[key] for key in GATE_FIELDS)
                               and row["view"]["rgb_sha256"] == action["view"]["rgb_sha256"]}
        save(self.run / "selector_gates.json", checks)
        if not all(row["exact"] for row in checks.values()):
            raise ValueError(f"Selector did not replay its chosen action: {checks}")

    def timing(self):
        self.phase("timing")
        for arm in TIMING_ARMS:
            self.request(self.panel["timing"][0], arm, "warmup")
        for repeat in range(TIMING_REPEATS):
            for index, uid in enumerate(ordered(self.panel["timing"], f"rres-keep-where/timing/{repeat}"), 1):
                for arm in ordered(TIMING_ARMS, f"rres-keep-where/timing/{repeat}/{uid}"):
                    self.request(uid, arm, "timing", repeat)
                if index % 12 == 0 or index == TIMING_COUNT:
                    self.phase("timing", repeat=repeat, images_done=index)

    def execute(self):
        self.phase("gpu_gates")
        self.gates()
        self.run_panel(self.ids["fit"], (*ACTIONS, BASELINE), "fit_qa")
        self.run_panel(self.ids["dev"], (*ACTIONS, BASELINE), "dev_qa")
        self.train_selector()
        self.phase("selector_gates")
        self.check_fitted_path()
        self.timing()
        self.run_panel(self.ids["test"], (SELECTOR, BASELINE), "heldout_qa")
        self.run_panel(self.oracle_ids, ACTIONS, "oracle_qa")
        expected = {"gate": 36, "historical_replay": 4, "selector_gate": 4, "warmup": 3, "timing": 288,
                    "fit_qa": 4480, "dev_qa": 1120, "heldout_qa": 1536, "oracle_qa": 1536}
        if self.journal.counts() != expected:
            raise ValueError(f"Qualified ledger differs from the frozen counts: {self.journal.counts()}")


def execute_locked(run):
    journal = monitor = None
    try:
        frozen = verify_freeze(run)
        config = read(run / "stage.json")
        seconds = config["seconds"]
        if not isinstance(seconds, (float, int)) or seconds <= 0 or config.get("oracle_count", 256) != ORACLE_COUNT:
            raise ValueError("Invalid frozen study time or oracle budget")
        gpu = GPU()
        status(run, "waiting_gpu")
        wait_clear(gpu, owner=-1, deadline=time.time() + 7200, allow_ollama_unload=False)
        journal = Journal(run / "requests.sqlite")
        journal.put("freeze_sha256", frozen, immutable=True)
        journal.interrupt_orphans()
        monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "model_loading", counts=journal.counts())
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        started_unix = time.time()
        deadline_unix = journal.get("deadline_unix", started_unix + seconds)
        journal.put("deadline_unix", deadline_unix, immutable=True)
        deadline = started + deadline_unix - started_unix
        save(run / "runtime.json", engine.metadata)
        Study(run, engine, gpu, monitor, journal, deadline).execute()
        status(run, "inference_complete", counts=journal.counts(),
               elapsed_session_post_load_s=time.perf_counter() - started)
    except BaseException as exc:
        status(run, "failed", error=repr(exc), traceback=traceback.format_exc(),
               counts=journal.counts() if journal else None)
        raise
    finally:
        if monitor:
            monitor.close()
        if journal:
            journal.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    run = parser.parse_args().run_dir.resolve()
    with LOCK.open("a") as handle:
        if (run / "status.json").exists() and read(run / "status.json")["stage"] == "inference_complete":
            return
        status(run, "waiting_gpu_owner")
        fcntl.flock(handle, fcntl.LOCK_EX)
        if read(run / "status.json")["stage"] == "inference_complete":
            return
        execute_locked(run)


if __name__ == "__main__":
    main()
