"""Measure whole-image axis sampling against the fixed question +18% route."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
from statistics import median
import time
import traceback

import numpy as np
from PIL import Image

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_context_strip.worker import Study as ImageStudy
from scripts.rres_keep_where.runner import geometry
from scripts.rres_patch_alignment.worker import LOCK, input_path, ordered, rgb_sha
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor
from scripts.rres_row_transport.worker import BASELINE, IDENTITY_FIELDS, REPLAY_FIELDS
from scripts.rres_row_transport.worker import Panel as SharedPanel

from .axis import HIGH, STOCK, choose_plan, policy, raster


RUN = ROOT / "Qwen_vl/outputs/rres_axis_sampling/run_20261127"
POLICY, VERTICAL, EXPLICIT = "axis_horizontal", "axis_vertical", "axis_explicit"
AXIS_X, AXIS_Y = "axis_x", "axis_y"
ARMS = (BASELINE, POLICY)


def mechanism_gate():
    native = {"grid": [1, 26, 36], "tokens": 234}
    high = {"grid": [1, 30, 40], "tokens": 300}
    rng = np.random.default_rng(20261127)
    image = Image.fromarray(rng.integers(0, 256, (817, 1103, 3), dtype=np.uint8))
    plan, reason = choose_plan(image.size, native, high)
    if plan is None:
        raise ValueError(f"Expected two nearby lattices with distinct axes: {reason}")
    transposed, _ = choose_plan(image.size[::-1],
                                native | {"grid": [1, 36, 26]}, high | {"grid": [1, 40, 30]})
    horizontal, vertical = (plan[axis] for axis in ("horizontal", "vertical"))
    x_image, y_image = (raster(image, axis) for axis in (horizontal, vertical))
    checks = {
        "near_matched_axis_geometry": horizontal["grid"] == [1, 26, 46]
                                      and vertical["grid"] == [1, 34, 36]
                                      and [horizontal["tokens"], vertical["tokens"]] == [299, 306],
        "y_is_transpose_of_x_rule": transposed is not None
                                    and transposed["horizontal"]["wh"] == vertical["wh"][::-1]
                                    and transposed["vertical"]["wh"] == horizontal["wh"][::-1],
        "source_resolution_limited_fallback": choose_plan((560, 420), native, high)[0] is None,
        "exact_direct_bicubic": rgb_sha(x_image) == rgb_sha(image.resize(horizontal["wh"]))
                                and rgb_sha(y_image) == rgb_sha(image.resize(vertical["wh"])),
        "distinct_visual_inputs": len({rgb_sha(x_image), rgb_sha(y_image),
                                      rgb_sha(image.resize((560, 420)))}) == 3,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Whole-image axis CPU gate failed: {checks}")
    return checks


def source_only(manifest):
    """Qualify geometry on development questions and images before reading references."""
    dev = {item["id"]: item for item in manifest["items"] if item["role"] == "dev"}
    plans = {uid: policy(item) for uid, item in dev.items()}
    active = {uid: plan for uid, (_, _, plan, _) in plans.items() if plan is not None}
    actions = Counter(AXIS_X if plan is not None else action for action, _, plan, _ in plans.values())
    active_gate = next((uid for uid in manifest["gates"] if uid in active), None)
    if active and active_gate is None:
        active_gate = ordered(active, "axis-sampling/active-gate")[0]
    names = ("max_token_gap_ratio", "horizontal_nominal_x_gain", "horizontal_nominal_y_change",
             "vertical_nominal_y_gain", "vertical_nominal_x_change",
             "horizontal_source_capped_x_gain", "vertical_source_capped_y_gain")
    return {"dev_count": len(dev), "actions": dict(actions), "active_gate": active_gate,
            "active_ids": ordered(active, "axis-sampling/source-audit"),
            "reasons": dict(Counter(reason for _, _, _, reason in plans.values())),
            "medians_active": {name: median(plan[name] for plan in active.values()) for name in names} if active else {}}


class Panel(SharedPanel):
    def preflight(self):
        source_check = source_only(self.manifest)
        if (source_check["active_gate"] != self.active_gate
                or not any(policy(self.items[uid])[0] == STOCK for uid in self.gates)
                or not any(policy(self.items[uid])[0] == HIGH and policy(self.items[uid])[2] is None
                           for uid in self.gates)):
            raise ValueError("Frozen gates must cover both baseline paths and the prequalified active lattice")
        images = set()
        for uid, item in self.items.items():
            if not all(isinstance(item[key], str) and item[key].strip()
                       for key in ("id", "parent", "dataset", "question", "prompt")):
                raise ValueError(f"Missing frozen QA identity: {uid}")
            path = input_path(item)
            checksum = sha(path)
            with Image.open(path) as image:
                if list(image.size) != item["source_wh"] or checksum != item["image_sha256"] or checksum in images:
                    raise ValueError(f"Changed or duplicated frozen source: {uid}")
            images.add(checksum)
        return {"role_counts": self.manifest["counts"], "cpu_mechanism_gate": mechanism_gate(),
                "gate_roster": self.gates, "source_qualification": source_check,
                "planned_requests": self.expected_no_diagnostics, "up_to_diagnostic_calls": self.diagnostic_cap}


class Study(ImageStudy):
    def __init__(self, run, panel, engine, gpu, monitor, journal, deadline):
        self.run, self.panel, self.engine, self.gpu = run, panel, engine, gpu
        self.monitor, self.journal, self.deadline = monitor, journal, deadline
        for uid, item in panel.items.items():
            if item["geometry"] != geometry(item["source_wh"], engine.smart_resize):
                raise ValueError(f"Stock image grid rounding changed: {uid}")

    def build_view(self, item, arm, source_plan):
        from qwen_vl_utils.vision_process import to_rgb

        started = time.perf_counter()
        selected, image, evidence = None, None, {}
        plan = None
        if arm in (STOCK, HIGH):
            action = arm
        elif arm == BASELINE:
            selected = question_hints(item["question"])["text_readout"]
            action = HIGH if selected else STOCK
        elif arm == EXPLICIT:
            action = source_plan["action"]
            plan = source_plan["view"].get("plan")
            evidence = {"reason": "explicit_geometry", "detector_calls": 0}
        elif arm in (POLICY, VERTICAL):
            action, selected, plan, reason = policy(item)
            evidence = {"reason": reason, "detector_calls": 0}
            if plan is not None:
                action = AXIS_X if arm == POLICY else AXIS_Y
            elif arm == VERTICAL:
                raise ValueError("Vertical control requires a qualified horizontal counterpart")
        else:
            raise ValueError(f"Unknown image arm: {arm}")
        if action in (AXIS_X, AXIS_Y):
            axis = "horizontal" if action == AXIS_X else "vertical"
            geo = plan[axis]
            draw_start = time.perf_counter()
            with self.engine.Image.open(input_path(item)) as original:
                image = raster(to_rgb(original), geo)
            evidence.update(plan=plan, axis=axis, resample_ms=1000 * (time.perf_counter() - draw_start))
        else:
            geo = item["geometry"][action]
        frontend = time.perf_counter() - started if arm in (POLICY, BASELINE) else 0.0
        return action, selected, image, evidence, frontend, geo

    @staticmethod
    def check_fallback(policy_row, baseline):
        if policy_row["action"] != AXIS_X and any(
                policy_row[key] != baseline[key] for key in (*REPLAY_FIELDS, "rgb_sha256")):
            raise RuntimeError(f"Unactivated request differs from exact question rule: {policy_row['id']}")

    def gates(self):
        checks = {}
        for uid in self.panel.gates:
            rows = {arm: self.request(uid, arm, "gate") for arm in (STOCK, HIGH, BASELINE, POLICY)}
            candidate, baseline = rows[POLICY], rows[BASELINE]
            direct = self.request(uid, EXPLICIT, "gate", source_plan=candidate)
            historical = self.request(uid, BASELINE, "historical_replay")
            old = self.panel.references[uid][BASELINE]
            result = {
                "baseline_matches_exact_stock_arm": all(baseline[key] == rows[baseline["action"]][key]
                                                         for key in IDENTITY_FIELDS),
                "historical_question_rule_replay": all(historical[key] == old[key] for key in REPLAY_FIELDS),
                "candidate_matches_explicit_raster": all(candidate[key] == direct[key] for key in IDENTITY_FIELDS),
                "one_vision_encode_and_one_image_slot": all(row["vision_calls"] == row["image_slots"] == 1
                                                            for row in (*rows.values(), direct, historical)),
            }
            if uid == self.panel.active_gate:
                result["source_gate_still_activates"] = candidate["action"] == AXIS_X
            if candidate["action"] == AXIS_X:
                plan = candidate["view"]["plan"]
                result.update(whole_image_horizontal_grid=(candidate["image_wh"] == plan["horizontal"]["wh"]
                              and candidate["image_wh"][1] == rows[STOCK]["image_wh"][1]
                              and candidate["image_wh"][0] > rows[HIGH]["image_wh"][0]),
                              matched_actual_token_budget=(100 * abs(candidate["actual_keep_tokens"]
                              - rows[HIGH]["actual_keep_tokens"]) <= 3 * rows[HIGH]["actual_keep_tokens"]))
            else:
                result["candidate_fallback_exact"] = all(candidate[key] == baseline[key] for key in IDENTITY_FIELDS)
            checks[uid] = {"selected_action": candidate["action"], "checks": result}
            save(self.run / "gpu_gates.json", checks)
            if not all(result.values()):
                raise RuntimeError(f"Whole-image axis GPU gate failed: {uid}/{result}")

    def execute(self):
        self.phase("gpu_gates")
        self.gates()
        self.phase("dev_qa")
        proposals = {}
        for index, uid in enumerate(ordered(self.panel.dev, "axis-sampling/dev"), 1):
            actual = self.request(uid, POLICY, "dev_qa")
            self.check_fallback(actual, self.panel.references[uid][BASELINE])
            proposals[uid] = actual
            if index % 16 == 0 or index == len(self.panel.dev):
                self.phase("dev_qa", done=index, total=len(self.panel.dev))
        roster = ordered(self.panel.dev, "axis-sampling/diagnostic")[:self.panel.diagnostic_cap]
        active = [uid for uid in roster if proposals[uid]["action"] == AXIS_X]
        save(self.run / "diagnostic_roster.json", {"frozen_candidates": roster, "active_ids": active,
                                                  "controls": [VERTICAL]})
        self.phase("diagnostic_qa")
        for index, uid in enumerate(active, 1):
            row = self.request(uid, VERTICAL, "diagnostic_qa")
            if row["view"]["plan"] != proposals[uid]["view"]["plan"] or row["action"] != AXIS_Y:
                raise ValueError(f"Paired vertical control changed its source-only plan: {uid}")
            if index % 16 == 0 or index == len(active):
                self.phase("diagnostic_qa", done=index, total=len(active))
        self.phase("timing")
        for arm in ARMS:
            self.request(self.panel.timing[0], arm, "warmup")
        for repeat in range(self.panel.repeats):
            for index, uid in enumerate(ordered(self.panel.timing, f"axis-sampling/timing/{repeat}"), 1):
                rows = {arm: self.request(uid, arm, "timing", repeat)
                        for arm in ordered(ARMS, f"axis-sampling/timing/{repeat}/{uid}")}
                self.check_fallback(rows[POLICY], rows[BASELINE])
                if index % 8 == 0 or index == len(self.panel.timing):
                    self.phase("timing", repeat=repeat, done=index, total=len(self.panel.timing))
        self.phase("qa")
        for index, uid in enumerate(ordered(self.panel.test, "axis-sampling/test"), 1):
            rows = {arm: self.request(uid, arm, "qa") for arm in ordered(ARMS, f"axis-sampling/test/{uid}")}
            self.check_fallback(rows[POLICY], rows[BASELINE])
            if index % 16 == 0 or index == len(self.panel.test):
                self.phase("qa", done=index, total=len(self.panel.test))
        expected = self.panel.expected_no_diagnostics | ({"diagnostic_qa": len(active)} if active else {})
        if expected != self.journal.counts():
            raise ValueError(f"Ledger differs from the frozen roster: {self.journal.counts()}")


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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.source_only:
        print(json.dumps(source_only(read(run / "data/manifest.json"))))
        return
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
