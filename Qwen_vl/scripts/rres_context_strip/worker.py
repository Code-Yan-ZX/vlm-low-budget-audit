"""Compare one-image context strips with the exact question-resolution rule."""

from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
from PIL import Image, ImageChops

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_keep_where.runner import geometry
from scripts.rres_patch_alignment.worker import (
    FIXED_CAP, LOCK, NATURAL_CAP, input_path, ordered, rgb_sha, tensor_sha, watch_request,
)
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor
from scripts.rres_row_transport.worker import (
    BASELINE, HIGH, IDENTITY_FIELDS, REPLAY_FIELDS, STOCK,
    Panel as RegisteredPanel, Study as LedgerStudy,
)

from .strip import PREVIEW_EDGE, Strip, canvas_budget, choose_plan, disjoint, render, stock_size


RUN = ROOT / "Qwen_vl/outputs/rres_context_strip/run_20261127"
POLICY, ACTIVE, EXPLICIT = "context_strip", "strip_active", "strip_explicit"
LOW, SHIFT = "strip_low_pixels", "strip_shifted"
ARMS = (BASELINE, POLICY)
DIAGNOSTICS = (LOW, SHIFT)
GATE_ARMS = (STOCK, HIGH, BASELINE, POLICY, EXPLICIT)


def basic_gate():
    rng = np.random.default_rng(20261127)
    source = Image.fromarray(rng.integers(0, 256, (817, 1103, 3), dtype=np.uint8))
    native = {"grid": [1, 26, 36], "tokens": 234}
    high = {"grid": [1, 30, 40], "tokens": 300}
    hint = question_hints("What is the brand name in the middle?")
    canvas = canvas_budget(native, high)
    spans = [{"pixel_box": [74, 52, 107, 56], "confidence": .94, "fill": .87}]
    plan, evidence = choose_plan(spans, (192, 128), hint, source.size, native, canvas)
    if plan is None:
        raise RuntimeError(f"Controlled strip CPU fixture did not activate: {evidence}")
    thumb = source.resize(stock_size(native))
    actual = {kind: render(source, thumb, plan, kind)[0] for kind in ("original", "same_low", "shifted")}
    upper_box = (0, 0, *thumb.size)
    altered = ImageChops.difference(actual["original"], actual["shifted"]).getbbox()
    left, top, right, bottom = plan["dst_xyxy"]
    checks = {
        "natively_aligned_seam": thumb.height % 28 == 0 and canvas["added_height"] % 28 == 0,
        "actual_budget_no_larger_than_question_118": native["tokens"] < canvas["tokens"] <= high["tokens"],
        "exact_native_rgb_preserved_in_three_arms": all(
            rgb_sha(image.crop(upper_box)) == rgb_sha(thumb) for image in actual.values()),
        "all_arms_same_canvas_dimensions": all(list(image.size) == canvas["wh"] for image in actual.values()),
        "shifted_source_box_disjoint": disjoint(plan["roi"], plan["offset_roi"]),
        "only_detail_rectangle_changes": (altered is not None and left <= altered[0] < altered[2] <= right
                                           and top <= altered[1] < altered[3] <= bottom),
        "source_pixels_change_detail": rgb_sha(actual["original"]) != rgb_sha(actual["same_low"]),
        "detector_preview_fixed": PREVIEW_EDGE == 192,
    }
    if not all(checks.values()):
        raise RuntimeError(f"CPU contrast or whole-scene preservation failed: {checks}")
    return checks


class Panel(RegisteredPanel):
    def preflight(self):
        result = super().preflight()
        result["cpu_mechanism_gate"] = basic_gate()
        return result


class Study(LedgerStudy):
    def __init__(self, run, panel, engine, gpu, monitor, journal, deadline):
        self.run, self.panel, self.engine, self.gpu = run, panel, engine, gpu
        self.monitor, self.journal, self.deadline = monitor, journal, deadline
        self.strip = Strip()
        for uid, item in panel.items.items():
            if item["geometry"] != geometry(item["source_wh"], engine.smart_resize):
                raise ValueError(f"Stock baseline integer geometry differs from the frozen input: {uid}")

    def build_view(self, item, arm, source_plan):
        from qwen_vl_utils.vision_process import to_rgb

        started = time.perf_counter()
        path = input_path(item)
        native, high = (item["geometry"][key] for key in (STOCK, HIGH))
        selected, raster, evidence = None, None, {}
        if arm in (STOCK, HIGH):
            action = arm
        elif arm == BASELINE:
            selected = question_hints(item["question"])["text_readout"]
            action = HIGH if selected else STOCK
        elif arm == POLICY:
            selected = question_hints(item["question"])["text_readout"]
            if not selected:
                action = STOCK
                evidence = {"reason": "question_rule_native", "detector_calls": 0}
            elif canvas_budget(native, high) is None:
                action = HIGH
                evidence = {"reason": "no_28px_budget_headroom", "detector_calls": 0}
            else:
                with self.engine.Image.open(path) as source:
                    rgb = to_rgb(source)
                plan, evidence = self.strip.plan(rgb, item["question"], native, high)
                action = ACTIVE if plan is not None else HIGH
                render_started = time.perf_counter()
                if plan is None:
                    raster = rgb.resize(stock_size(high))
                else:
                    thumbnail = rgb.resize(stock_size(native))
                    raster, detail = render(rgb, thumbnail, plan)
                    evidence.update(plan=plan, native_thumbnail_rgb_sha256=rgb_sha(thumbnail),
                                    detail_rgb_sha256=rgb_sha(detail), crop_pixel_source="original",
                                    preserved_overview_rgb_sha256=rgb_sha(raster.crop((0, 0, *thumbnail.size))))
                evidence["resample_ms"] = (time.perf_counter() - render_started) * 1000
        else:
            action = source_plan["action"]
            evidence = {"reason": "explicit_replay", "detector_calls": 0}
            if action == ACTIVE:
                plan = source_plan["view"]["plan"]
                with self.engine.Image.open(path) as source:
                    rgb = to_rgb(source)
                thumbnail = rgb.resize(stock_size(native))
                control = "same_low" if arm == LOW else "shifted" if arm == SHIFT else "original"
                raster, detail = render(rgb, thumbnail, plan, control)
                evidence.update(plan=plan, native_thumbnail_rgb_sha256=rgb_sha(thumbnail),
                                detail_rgb_sha256=rgb_sha(detail), crop_pixel_source=control,
                                preserved_overview_rgb_sha256=rgb_sha(raster.crop((0, 0, *thumbnail.size))))
            elif arm in DIAGNOSTICS:
                raise ValueError("A mechanism comparison requires a live activated strip")
        front = time.perf_counter() - started if arm in (POLICY, BASELINE) else 0.0
        if action == ACTIVE:
            if evidence["native_thumbnail_rgb_sha256"] != evidence["preserved_overview_rgb_sha256"]:
                raise ValueError("The context strip changed original native overview pixels")
            geo = evidence["plan"]["canvas"]
        else:
            geo = item["geometry"][action]
        return action, selected, raster, evidence, front, geo

    @contextmanager
    def image_packet(self, path, raster, gate):
        stock = self.engine.process_vision_info
        if raster is not None:
            self.engine.process_vision_info = lambda _messages: ([raster], None)
        try:
            with watch_request(self.engine, path, gate=gate) as trace:
                yield trace
        finally:
            self.engine.process_vision_info = stock

    def request(self, uid, arm, kind, repeat=0, source_plan=None):
        item = self.panel.items[uid]
        forced = kind in ("gate", "timing", "warmup")
        gate = kind == "gate"
        cap = FIXED_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        cached = self.lookup(key)
        if cached is not None:
            return cached
        for _ in range(3 if forced else 1):
            left = self.deadline - time.perf_counter()
            if left <= 0:
                raise TimeoutError("Bounded context strip post-load budget expired")
            before = self.monitor.sample()
            if GPU.external(before, os.getpid()):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + left, allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                action, selected, raster, view, frontend, geo = self.build_view(item, arm, source_plan)
                area = geo["pixels"]
                options = ({"variant": "rres20"} if action == STOCK else
                           {"variant": "full", "min_pixels": area, "max_pixels": area})
                path = input_path(item)
                with self.image_packet(path, raster, gate) as capture:
                    row = self.engine.answer(path, item["prompt"], **options, max_new_tokens=cap,
                                             deadline=self.deadline, force_length=forced, gate_mode=gate,
                                             return_first_logits=gate)
                after = self.monitor.sample()
                for clock in ("elapsed_seconds", "first_token_seconds", "first_logits_seconds"):
                    if row.get(clock) is not None:
                        row[clock] += frontend
                row["elapsed_ms"] = 1000 * row["elapsed_seconds"]
                delivered = capture.get("image")
                if gate:
                    torch = self.engine.torch
                    first = row.pop("first_logits_cpu", None)
                    embeddings = capture.get("embeddings")
                    if first is not None and embeddings is not None:
                        row.update(first_logits_sha256=tensor_sha(first, torch),
                                   first_logits_finite=bool(torch.isfinite(first).all()),
                                   embeddings_sha256=tensor_sha(embeddings, torch))
                prompts = row.get("rendered_prompt") or []
                image_slots = sum(prompt.count("<|vision_start|><|image_pad|><|vision_end|>")
                                  for prompt in prompts)
                row.update(id=uid, parent=item["parent"], dataset=item["dataset"], role=item["role"],
                           kind=kind, arm=arm, repeat=repeat, action=action, text_readout=selected,
                           vision_calls=capture["vision_calls"], image_slots=image_slots,
                           rgb_sha256=rgb_sha(delivered) if delivered is not None else None,
                           image_wh=list(delivered.size) if delivered is not None else None,
                           view=view | {"selection_ms": frontend * 1000},
                           resource=self.monitor.competition(before["unix"], after["unix"]))
            except Exception as error:
                self.journal.finish(attempt, key, item, {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, row, "returned_unvalidated", False)
            valid = (row["status"] == "complete" and not row["deadline_exceeded_on_return"]
                     and row["runtime_integrity"] and all(row["runtime_integrity"].values())
                     and row["vision_calls"] == row["image_slots"] == 1 and row["image_grid_thw"] == [geo["grid"]]
                     and row["actual_keep_tokens"] == row["initial_visual_tokens"] == geo["tokens"]
                     and row["pixel_values_shape"][0] == 4 * geo["tokens"] and row["source_image_size"] == item["source_wh"]
                     and row["min_pixels"] == row["max_pixels"] == area and row["rgb_sha256"]
                     and row["image_wh"] == list(stock_size(geo)) and 0 < row["generated_tokens"] <= cap
                     and (not forced or row["generated_tokens"] == cap)
                     and (not gate or row.get("first_logits_finite") is True))
            if not valid:
                self.journal.mark_unqualified(attempt, "native_interface_mismatch")
                raise ValueError(f"Actual one-image/one-encode visual interface differs: {key}")
            if forced and row["resource"]["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return row
        raise RuntimeError(f"No uncontended fixed-length request: {key}")

    def gates(self):
        checks = {}
        for uid in self.panel.gates:
            rows = {arm: self.request(uid, arm, "gate") for arm in (STOCK, HIGH, BASELINE, POLICY)}
            candidate, baseline = rows[POLICY], rows[BASELINE]
            direct = self.request(uid, EXPLICIT, "gate", source_plan=candidate)
            replay = self.request(uid, BASELINE, "historical_replay")
            old = self.panel.references[uid][BASELINE]
            result = {"baseline_matches_explicit_geometry": all(baseline[key] == rows[baseline["action"]][key]
                                                                for key in IDENTITY_FIELDS),
                      "historical_baseline_replay": all(replay[key] == old[key] for key in REPLAY_FIELDS),
                      "candidate_matches_explicit_raster": all(candidate[key] == direct[key] for key in IDENTITY_FIELDS),
                      "one_vision_encode_per_call": all(row["vision_calls"] == 1 for row in (*rows.values(), direct, replay)),
                      "one_image_template_slot_per_call": all(row["image_slots"] == 1
                                                              for row in (*rows.values(), direct, replay))}
            if uid == self.panel.active_gate:
                result["source_gate_still_activates"] = candidate["action"] == ACTIVE
            if candidate["action"] == ACTIVE:
                evidence = candidate["view"]
                result.update(exact_native_thumbnail_inside_active_raster=(
                                  evidence["native_thumbnail_rgb_sha256"] == rows[STOCK]["rgb_sha256"]
                                  == evidence["preserved_overview_rgb_sha256"]),
                              budget_bounded_by_actual_same_question_118=(
                                  rows[STOCK]["actual_keep_tokens"] < candidate["actual_keep_tokens"]
                                  <= rows[HIGH]["actual_keep_tokens"]))
            else:
                expected = rows[candidate["action"]]
                result["candidate_fallback_exact"] = all(candidate[key] == expected[key] for key in IDENTITY_FIELDS)
            checks[uid] = {"selected_action": candidate["action"], "checks": result}
            save(self.run / "gpu_gates.json", checks)
            if not all(result.values()):
                raise RuntimeError(f"Context strip real GPU scope gate failed: {uid}/{result}")

    @staticmethod
    def check_fallback(policy, baseline):
        if policy["action"] != ACTIVE and any(policy[key] != baseline[key] for key in (*REPLAY_FIELDS, "rgb_sha256")):
            raise RuntimeError(f"Unactivated request must replay exact old question rule: {policy['id']}")

    def execute(self):
        self.phase("gpu_gates")
        self.gates()
        self.phase("dev_qa")
        proposals = {}
        for index, uid in enumerate(ordered(self.panel.dev, "context-strip/dev"), 1):
            policy = self.request(uid, POLICY, "dev_qa")
            self.check_fallback(policy, self.panel.references[uid][BASELINE])
            proposals[uid] = policy
            if index % 16 == 0 or index == len(self.panel.dev):
                self.phase("dev_qa", done=index, total=len(self.panel.dev))
        diagnostic = [uid for uid in self.panel.diagnostic_roster if proposals[uid]["action"] == ACTIVE]
        save(self.run / "diagnostic_roster.json", {"frozen_candidates": self.panel.diagnostic_roster,
                                                  "active_ids": diagnostic, "controls": list(DIAGNOSTICS)})
        self.phase("diagnostic_qa")
        for index, uid in enumerate(diagnostic, 1):
            for arm in ordered(DIAGNOSTICS, f"context-strip/diagnostic/{uid}"):
                self.request(uid, arm, "diagnostic_qa", source_plan=proposals[uid])
            if index % 12 == 0 or index == len(diagnostic):
                self.phase("diagnostic_qa", done=index, total=len(diagnostic))
        self.phase("timing")
        for arm in ARMS:
            self.request(self.panel.timing[0], arm, "warmup")
        for repeat in range(self.panel.repeats):
            for index, uid in enumerate(ordered(self.panel.timing, f"context-strip/timing/{repeat}"), 1):
                rows = {arm: self.request(uid, arm, "timing", repeat)
                        for arm in ordered(ARMS, f"context-strip/timing/{repeat}/{uid}")}
                self.check_fallback(rows[POLICY], rows[BASELINE])
                if index % 8 == 0 or index == len(self.panel.timing):
                    self.phase("timing", repeat=repeat, done=index, total=len(self.panel.timing))
        self.phase("qa")
        for index, uid in enumerate(ordered(self.panel.test, "context-strip/test"), 1):
            rows = {arm: self.request(uid, arm, "qa") for arm in ordered(ARMS, f"context-strip/test/{uid}")}
            self.check_fallback(rows[POLICY], rows[BASELINE])
            if index % 16 == 0 or index == len(self.panel.test):
                self.phase("qa", done=index, total=len(self.panel.test))
        expected = self.panel.expected_no_diagnostics | (
            {"diagnostic_qa": len(diagnostic) * len(DIAGNOSTICS)} if diagnostic else {})
        if expected != self.journal.counts():
            raise ValueError(f"Final qualified ledger differs from declared study: {self.journal.counts()}")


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
