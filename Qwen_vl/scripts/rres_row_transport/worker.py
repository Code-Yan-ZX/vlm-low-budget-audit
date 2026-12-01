"""Run row-transport qualification and same-image timing at the stock Qwen interface."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
from PIL import Image

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_keep_where.runner import geometry
from scripts.rres_patch_alignment.worker import (
    FIXED_CAP, LOCK, NATURAL_CAP, input_path, ordered, rgb_sha, tensor_sha, watch_request,
)
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .transport import ALL_ONES, BINS, THUMBNAIL_EDGE, Transport, bands, choose_density, render, shift_density


RUN = ROOT / "Qwen_vl/outputs/rres_row_transport/run_20261127"
STOCK, HIGH = "rres20", "uniform118"
BASELINE, POLICY = "question_uniform118", "row_transport"
SHAM, LOW = "row_shifted", "row_low_pixels"
ACTIVE = "row_native"
EXPLICIT = "row_explicit"
DIAGNOSTICS = (SHAM, LOW)
ARMS = (BASELINE, POLICY)
GATE_ARMS = (STOCK, HIGH, BASELINE, POLICY, EXPLICIT)
REPLAY_FIELDS = ("text", "output_token_ids", "actual_keep_tokens", "image_grid_thw", "input_ids_sha256")
IDENTITY_FIELDS = (*REPLAY_FIELDS, "rgb_sha256", "first_logits_sha256", "embeddings_sha256", "runtime")


def size_for(geometry_row):
    grid = geometry_row["grid"]
    return grid[2] * 14, grid[1] * 14


def basic_gate():
    rng = np.random.default_rng(20261127)
    sample = Image.fromarray(rng.integers(0, 256, (713, 533, 3), dtype=np.uint8))
    size = (364, 476)
    spans = [{"pixel_box": [48, 29, 97, 32], "confidence": .95},
             {"pixel_box": [13, 81, 64, 84], "confidence": .93}]
    density, evidence = choose_density(spans, (160, 192), size[1])
    if density is None:
        raise ValueError("The frozen multi-band CPU fixture should activate")
    shifted, shift = shift_density(density, evidence["band_weights"])
    pieces = bands(density, size[1])
    slopes = [(bottom - top) / ((hi - lo) * size[1]) for top, bottom, lo, hi in pieces]
    candidate, control = render(sample, size, density), render(sample, size, shifted)
    results = {
        "detector_preview_long_edge": THUMBNAIL_EDGE,
        "two_horizontal_bands": len(evidence["accepted_spans"]) == 2,
        "uniform_stock_bicubic_exact": rgb_sha(render(sample, size, ALL_ONES)) == rgb_sha(sample.resize(size)),
        "whole_source_mapped_in_order": (pieces[0][0] == 0 and pieces[0][2] == 0.
            and pieces[-1][1] == size[1] and pieces[-1][3] == 1.
            and all(bottom > top and hi > lo for top, bottom, lo, hi in pieces)),
        "all_realized_slopes_within_bounds": min(slopes) >= .85 - 1e-12 and max(slopes) <= 1.25 + 1e-12,
        "same_histogram_row_control": np.array_equal(np.sort(shifted), np.sort(density)),
        "row_shift_reduces_alignment": shift["shifted_content_weighted_slope_gain"] < evidence["content_weighted_slope_gain"],
        "candidate_and_control_rasters_exact_native_dimensions": candidate.size == control.size == size,
        "active_raster_differs": rgb_sha(candidate) != rgb_sha(control) and rgb_sha(candidate) != rgb_sha(sample.resize(size)),
    }
    if THUMBNAIL_EDGE != 192 or not all(value for key, value in results.items() if key != "detector_preview_long_edge"):
        raise ValueError(f"CPU row mechanism gate failed: {results}")
    return results


class Panel:
    def __init__(self, run):
        self.stage = read(run / "stage.json")
        self.manifest = read(run / "data/manifest.json")
        self.items = {item["id"]: item for item in self.manifest["items"]}
        self.dev = [uid for uid, item in self.items.items() if item["role"] == "dev"]
        self.test = [uid for uid, item in self.items.items() if item["role"] == "test"]
        self.gates = list(self.manifest["gates"])
        self.timing = self.manifest["timing"]
        self.repeats = self.stage.get("timing_repeats", 2)
        self.diagnostic_cap = self.stage.get("diagnostic_cap", 256)
        self.active_gate = self.stage["active_gate"]
        if self.active_gate not in self.gates:
            native_gate = next((uid for uid in reversed(self.gates)
                                if not question_hints(self.items[uid]["question"])["text_readout"]), None)
            if native_gate is None:
                raise ValueError("No ordinary-stock gate slot is available for the active raster")
            self.gates[self.gates.index(native_gate)] = self.active_gate
        counts = {"dev": len(self.dev), "test": len(self.test)}
        if (len(self.items) != len(self.manifest["items"]) or len(self.items) != sum(counts.values())
                or self.manifest["counts"] != counts or counts != {"dev": 256, "test": 512}
                or len({item["parent"] for item in self.items.values()}) != len(self.items)
                or not 0 < self.stage["seconds"] <= 86400 or self.repeats != 2
                or not isinstance(self.diagnostic_cap, int) or not 1 <= self.diagnostic_cap <= len(self.dev)
                or len(self.gates) != 4 or len(self.timing) != 32):
            raise ValueError("Input panel or finite run duration differs from the protocol")
        if (not set(self.gates) <= set(self.dev) or len(set(self.gates)) != len(self.gates)
                or not set(self.timing) <= set(self.test) or len(set(self.timing)) != len(self.timing)):
            raise ValueError("Wrong independent timing or interface roster")
        self.diagnostic_roster = ordered(self.dev, "row-transport/diagnostic")[:self.diagnostic_cap]
        self.expected_no_diagnostics = {"gate": 20, "historical_replay": 4, "timing": 128,
                                        "warmup": 2, "dev_qa": 256, "qa": 1024}
        if self.stage.get("expected_counts", self.expected_no_diagnostics) != self.expected_no_diagnostics:
            raise ValueError(f"Wrong preregistered request counts: {self.expected_no_diagnostics}")
        self.references = read(run / "data/dev_references.json")["items"]
        if set(self.references) != set(self.dev):
            raise ValueError("Previous same-image comparison ledger does not match the exploratory panel")

    def preflight(self):
        test = basic_gate()
        images = set()
        for uid, item in self.items.items():
            if not all(isinstance(item[key], str) and item[key].strip()
                       for key in ("id", "parent", "dataset", "question", "prompt")):
                raise ValueError(f"Missing frozen QA identity: {uid}")
            path = input_path(item)
            with Image.open(path) as image:
                if (list(image.size) != item["source_wh"]
                        or sha(path) != item["image_sha256"] or item["image_sha256"] in images):
                    raise ValueError(f"Frozen original raster changed or duplicates another parent: {uid}")
            images.add(item["image_sha256"])
        return {"role_counts": {"dev": len(self.dev), "test": len(self.test)}, "cpu_mechanism_gate": test,
                "gate_roster": self.gates, "source_qualified_active_gate": self.active_gate,
                "planned_requests": self.expected_no_diagnostics, "up_to_diagnostic_calls": 2 * self.diagnostic_cap}


class Study:
    def __init__(self, run, panel, engine, gpu, monitor, journal, deadline):
        self.run, self.panel, self.engine, self.gpu = run, panel, engine, gpu
        self.monitor, self.journal, self.deadline = monitor, journal, deadline
        for uid, item in panel.items.items():
            if item["geometry"] != geometry(item["source_wh"], engine.smart_resize):
                raise ValueError(f"Exact stock and +18% grid rounding changed: {uid}")
        self.transport = Transport()

    def phase(self, name, **detail):
        status(self.run, name, counts=self.journal.counts(), **detail)

    def lookup(self, key):
        row = self.journal.db.execute(
            "SELECT payload_json FROM records WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?", key
        ).fetchone()
        return json.loads(row[0]) if row else None

    def build_view(self, item, arm, parent_plan):
        from qwen_vl_utils.vision_process import to_rgb

        before = time.perf_counter()
        path = input_path(item)
        stock_geo = item["geometry"][STOCK]
        native_size = size_for(stock_geo)
        trigger = None
        image, evidence = None, {}
        if arm in (STOCK, HIGH):
            action = arm
        elif arm == BASELINE:
            trigger = question_hints(item["question"])["text_readout"]
            action = HIGH if trigger else STOCK
        elif arm == POLICY:
            trigger = question_hints(item["question"])["text_readout"]
            if not trigger:
                action = STOCK
                evidence = {"reason": "question_rule_native", "detector_calls": 0}
            else:
                with self.engine.Image.open(path) as source:
                    raw = to_rgb(source)
                density, evidence = self.transport.plan(raw, native_size[1])
                resample_begin = time.perf_counter()
                if density is None:
                    action = HIGH
                    image = raw.resize(size_for(item["geometry"][HIGH]))
                else:
                    action = ACTIVE
                    image = render(raw, native_size, density)
                    evidence.update(density=density.tolist())
                evidence["resample_ms"] = (time.perf_counter() - resample_begin) * 1000
        else:
            action = parent_plan["action"]
            evidence = {"reason": "explicit_replay", "detector_calls": 0}
            if action == ACTIVE:
                declared = parent_plan["view"]
                density = np.asarray(declared["density"], dtype=np.float64)
                with self.engine.Image.open(path) as source:
                    raw = to_rgb(source)
                if arm == SHAM:
                    density, shift = shift_density(density, declared["band_weights"])
                    evidence.update(shift, reason="row_density_shifted")
                if arm == LOW:
                    raw = raw.resize(native_size)
                    evidence.update(reason="same_density_from_stock_native_RGB", source_rgb_sha256=rgb_sha(raw))
                resample_begin = time.perf_counter()
                image = render(raw, native_size, density)
                evidence.update(density=density.tolist(), resample_ms=(time.perf_counter() - resample_begin) * 1000)
            elif arm in DIAGNOSTICS:
                raise ValueError("Mechanism comparison requires a genuinely activated policy")
        front = time.perf_counter() - before if arm in (BASELINE, POLICY) else 0.0
        return action, trigger, image, evidence, front

    def request(self, uid, arm, kind, repeat=0, parent_plan=None):
        item = self.panel.items[uid]
        path = input_path(item)
        forced = kind in ("gate", "timing", "warmup")
        gate = kind == "gate"
        cap = FIXED_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        result = self.lookup(key)
        if result is not None:
            return result
        for _ in range(3 if forced else 1):
            left = self.deadline - time.perf_counter()
            if left <= 0:
                raise TimeoutError("Bounded row transport evaluation expired")
            before = self.monitor.sample()
            if GPU.external(before, os.getpid()):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + left, allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                action, trigger, raster, evidence, front = self.build_view(item, arm, parent_plan)
                geo = item["geometry"][HIGH if action == HIGH else STOCK]
                area = geo["pixels"]
                kwargs = ({"variant": "full", "min_pixels": area, "max_pixels": area}
                          if action == HIGH else {"variant": "rres20"})
                stock_qwen = self.engine.process_vision_info
                if raster is not None:
                    self.engine.process_vision_info = lambda _batch: ([raster], None)
                try:
                    with watch_request(self.engine, path, gate=gate) as trace:
                        result = self.engine.answer(path, item["prompt"], **kwargs, max_new_tokens=cap,
                                                    deadline=self.deadline, force_length=forced, gate_mode=gate,
                                                    return_first_logits=gate)
                finally:
                    self.engine.process_vision_info = stock_qwen
                after = self.monitor.sample()
                for name in ("elapsed_seconds", "first_token_seconds", "first_logits_seconds"):
                    if result.get(name) is not None:
                        result[name] += front
                result["elapsed_ms"] = 1000 * result["elapsed_seconds"]
                delivered = trace.get("image")
                if gate:
                    torch = self.engine.torch
                    first = result.pop("first_logits_cpu", None)
                    embedding = trace.get("embeddings")
                    if first is not None and embedding is not None:
                        result.update(first_logits_sha256=tensor_sha(first, torch),
                                      first_logits_finite=bool(torch.isfinite(first).all()),
                                      embeddings_sha256=tensor_sha(embedding, torch))
                result.update(id=uid, dataset=item["dataset"], parent=item["parent"], role=item["role"], arm=arm,
                              kind=kind, repeat=repeat, action=action, text_readout=trigger,
                              vision_calls=trace["vision_calls"], rgb_sha256=rgb_sha(delivered) if delivered is not None else None,
                              image_wh=list(delivered.size) if delivered is not None else None,
                              view=evidence | {"selection_ms": front * 1000},
                              resource=self.monitor.competition(before["unix"], after["unix"]))
            except Exception as error:
                self.journal.finish(attempt, key, item, {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, result, "returned_unvalidated", False)
            valid = (result["status"] == "complete" and not result["deadline_exceeded_on_return"]
                     and result["runtime_integrity"] and all(result["runtime_integrity"].values())
                     and result["vision_calls"] == 1 and result["image_grid_thw"] == [geo["grid"]]
                     and result["initial_visual_tokens"] == result["actual_keep_tokens"] == geo["tokens"]
                     and result["pixel_values_shape"][0] == 4 * geo["tokens"]
                     and result["source_image_size"] == item["source_wh"] and result["rgb_sha256"]
                     and result["image_wh"] == list(size_for(geo))
                     and result["min_pixels"] == result["max_pixels"] == area
                     and 0 < result["generated_tokens"] <= cap and (not forced or result["generated_tokens"] == cap)
                     and (not gate or result.get("first_logits_finite") is True))
            if not valid:
                self.journal.mark_unqualified(attempt, "native_interface_mismatch")
                raise ValueError(f"Actual one-encode native geometry or output changed for {key}")
            if forced and result["resource"]["resource_competed"]:
                self.journal.mark_unqualified(attempt, "timing_competed")
                continue
            self.journal.qualify(attempt, key, item)
            return result
        raise RuntimeError(f"Unable to obtain an uncontended bounded fixed request: {key}")

    def gates(self):
        evidence = {}
        for uid in self.panel.gates:
            rows = {arm: self.request(uid, arm, "gate") for arm in GATE_ARMS if arm != EXPLICIT}
            policy = rows[POLICY]
            explicit = self.request(uid, EXPLICIT, "gate", parent_plan=policy)
            replay = self.request(uid, BASELINE, "historical_replay")
            previous = self.panel.references[uid][BASELINE]
            rows[EXPLICIT] = explicit
            strong = rows[BASELINE]
            chosen = rows[strong["action"]]
            checks = {"question_rule_exact": all(strong[name] == chosen[name] for name in IDENTITY_FIELDS),
                      "historical_natural_replay_exact": all(replay[name] == previous[name] for name in REPLAY_FIELDS),
                      "candidate_explicit_replay_exact": all(policy[name] == explicit[name] for name in IDENTITY_FIELDS),
                      "all_one_visual_encode": all(row["vision_calls"] == 1 for row in rows.values())}
            if uid == self.panel.active_gate:
                checks["cpu_qualified_active_policy"] = policy["action"] == ACTIVE
            if policy["action"] != ACTIVE:
                fallback = rows[policy["action"]]
                checks["candidate_fallback_exact"] = all(policy[name] == fallback[name] for name in IDENTITY_FIELDS)
            else:
                checks["active_candidate_same_native_grid"] = all(
                    policy[name] == rows[STOCK][name] for name in ("input_ids_sha256", "image_grid_thw", "actual_keep_tokens"))
                checks["active_candidate_routes_distinct_rgb"] = policy["rgb_sha256"] != rows[STOCK]["rgb_sha256"]
            evidence[uid] = {"selected_action": policy["action"], "checks": checks}
            save(self.run / "gpu_gates.json", evidence)
            if not all(checks.values()):
                raise RuntimeError(f"Native explicit path or recorded baseline replay disagrees: {uid}/{checks}")

    @staticmethod
    def check_fallback(policy, baseline):
        if policy["action"] != ACTIVE and any(policy[name] != baseline[name] for name in (*REPLAY_FIELDS, "rgb_sha256")):
            raise RuntimeError(f"Fallback differed from same-question stock rule: {policy['id']}")

    def execute(self):
        self.phase("gpu_gates")
        self.gates()
        self.phase("dev_qa", done=0, total=len(self.panel.dev))
        proposals = {}
        for index, uid in enumerate(ordered(self.panel.dev, "row-transport/dev"), 1):
            policy = self.request(uid, POLICY, "dev_qa")
            self.check_fallback(policy, self.panel.references[uid][BASELINE])
            proposals[uid] = policy
            if index % 16 == 0 or index == len(self.panel.dev):
                self.phase("dev_qa", done=index, total=len(self.panel.dev))
        diagnostic = [uid for uid in self.panel.diagnostic_roster if proposals[uid]["action"] == ACTIVE]
        save(self.run / "diagnostic_roster.json", {"frozen_candidates": self.panel.diagnostic_roster,
                                                  "active_ids": diagnostic,
                                                  "controls": list(DIAGNOSTICS)})
        self.phase("diagnostic_qa", done=0, total=len(diagnostic))
        for index, uid in enumerate(diagnostic, 1):
            for arm in ordered(DIAGNOSTICS, f"row-transport/diagnostic/{uid}"):
                self.request(uid, arm, "diagnostic_qa", parent_plan=proposals[uid])
            if index % 12 == 0 or index == len(diagnostic):
                self.phase("diagnostic_qa", done=index, total=len(diagnostic))
        self.phase("timing")
        for arm in ARMS:
            self.request(self.panel.timing[0], arm, "warmup")
        for repeat in range(self.panel.repeats):
            for index, uid in enumerate(ordered(self.panel.timing, f"row-transport/time/{repeat}"), 1):
                rows = {arm: self.request(uid, arm, "timing", repeat)
                        for arm in ordered(ARMS, f"row-transport/time/{repeat}/{uid}")}
                self.check_fallback(rows[POLICY], rows[BASELINE])
                if index % 8 == 0 or index == len(self.panel.timing):
                    self.phase("timing", repeat=repeat, done=index, total=len(self.panel.timing))
        self.phase("qa", done=0, total=len(self.panel.test))
        for index, uid in enumerate(ordered(self.panel.test, "row-transport/test"), 1):
            rows = {arm: self.request(uid, arm, "qa") for arm in ordered(ARMS, f"row-transport/test/{uid}")}
            self.check_fallback(rows[POLICY], rows[BASELINE])
            if index % 16 == 0 or index == len(self.panel.test):
                self.phase("qa", done=index, total=len(self.panel.test))
        expected = self.panel.expected_no_diagnostics | (
            {"diagnostic_qa": len(diagnostic) * len(DIAGNOSTICS)} if diagnostic else {})
        if self.journal.counts() != expected:
            raise ValueError(f"Unqualified or extra requests: {self.journal.counts()}")


def execute_locked(run):
    journal = monitor = None
    try:
        freeze = verify_freeze(run)
        panel = Panel(run)
        save(run / "cpu_preflight.json", panel.preflight())
        gpu = GPU()
        status(run, "waiting_gpu")
        wait_clear(gpu, owner=-1, deadline=time.time() + 7200, allow_ollama_unload=False)
        journal = Journal(run / "requests.sqlite")
        journal.put("freeze_sha256", freeze, immutable=True)
        journal.interrupt_orphans()
        monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "model_loading", counts=journal.counts())
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started, wall = time.perf_counter(), time.time()
        deadline_wall = journal.get("deadline_unix", wall + panel.stage["seconds"])
        journal.put("deadline_unix", deadline_wall, immutable=True)
        save(run / "runtime.json", engine.metadata)
        Study(run, panel, engine, gpu, monitor, journal, started + deadline_wall - wall).execute()
        status(run, "inference_complete", counts=journal.counts(), elapsed_post_load_s=time.perf_counter() - started)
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
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.preflight:
        print(json.dumps(Panel(run).preflight()))
        return
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (run / "status.json").exists() and read(run / "status.json")["stage"] == "inference_complete":
            return
        execute_locked(run)


if __name__ == "__main__":
    main()
