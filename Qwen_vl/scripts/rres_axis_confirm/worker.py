"""Confirm the fixed whole-image horizontal sampler on newly released questions."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import time
import traceback

from PIL import Image

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_axis_sampling import axis, worker as prior_worker
from scripts.rres_axis_sampling.worker import (
    ARMS, AXIS_X, BASELINE, EXPLICIT, HIGH, IDENTITY_FIELDS, POLICY, STOCK, Study as AxisStudy,
)
from scripts.rres_patch_alignment.worker import LOCK, input_path, ordered
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor


RUN = ROOT / "Qwen_vl/outputs/rres_axis_confirm/run_20261127"
REFERENCE = ROOT / "Qwen_vl/outputs/rres_axis_sampling/run_20261127/freeze.json"
REFERENCE_SHA256 = "af1c1922a954b0d8041d7058f54ce5bc121debe5ec271c1512ccaee166acbef0"
AXIS_SOURCE_SHA256 = {
    "axis.py": "dabbeece5411769b3bcfb8f8528a0128bbca632fd659b65a83bbf259bb6c0a41",
    "worker.py": "00e67b809aa9abcafe10cd6ad7e4bd940747ce5cce331c16295a46326c732f6a",
}
PREDECESSOR_STATUS = ROOT / "Qwen_vl/outputs/rres_conditional_decode/run_20261127/status.json"
TEST_COUNT, TIMING_COUNT, REPEATS = 2048, 64, 2
GATE_ARMS = (STOCK, HIGH, BASELINE, POLICY, EXPLICIT)
EXPECTED = {"gate": 4 * len(GATE_ARMS), "qa": TEST_COUNT * len(ARMS),
            "timing": TIMING_COUNT * REPEATS * len(ARMS), "warmup": len(ARMS)}


def source_check():
    found = {Path(module.__file__).name: sha(module.__file__) for module in (axis, prior_worker)}
    if found != AXIS_SOURCE_SHA256 or sha(REFERENCE) != REFERENCE_SHA256:
        raise ValueError("Executing method differs from the registered 512-image axis study")
    return found


def proposed_action(item):
    fallback, _, plan, _ = axis.policy(item)
    return AXIS_X if plan is not None else fallback


class Panel:
    def __init__(self, run):
        self.stage = read(run / "stage.json")
        manifest = read(run / "data/manifest.json")
        self.items = {item["id"]: item for item in manifest["items"]}
        self.test = list(self.items)
        self.gates, self.timing = manifest["gates"], manifest["timing"]
        if (len(manifest["items"]) != TEST_COUNT or len(self.items) != TEST_COUNT
                or manifest["counts"] != {"test": TEST_COUNT}
                or any(item["role"] != "test" for item in self.items.values())
                or len({item["parent"] for item in self.items.values()}) != TEST_COUNT):
            raise ValueError("Confirmation requires one frozen natural question per new source parent")
        if (len(self.gates) != 4 or len(set(self.gates)) != 4 or len(self.timing) != TIMING_COUNT
                or len(set(self.timing)) != TIMING_COUNT or set(self.gates).intersection(self.timing)
                or not set(self.gates + self.timing) <= self.items.keys()):
            raise ValueError("Gate and timing rosters must be separate subsets of the confirmation panel")
        if (self.stage["expected_counts"] != EXPECTED or self.stage["timing_repeats"] != REPEATS
                or self.stage["predecessor_status"] != str(PREDECESSOR_STATUS)
                or not 0 < self.stage["seconds"] <= 86400 or not 0 < self.stage["wait_seconds"] <= 86400):
            raise ValueError("Resources or call counts differ from the registered confirmation")
        self.action = {uid: proposed_action(item) for uid, item in self.items.items()}
        if set(self.action[uid] for uid in self.gates) != {AXIS_X, HIGH, STOCK}:
            raise ValueError("Source-only gates must cover activation and both exact fallback paths")

    def preflight(self):
        source = source_check()
        image_hashes = set()
        for uid, item in self.items.items():
            if not all(isinstance(item[key], str) and item[key].strip()
                       for key in ("id", "parent", "dataset", "question", "prompt")):
                raise ValueError(f"Missing frozen QA identity: {uid}")
            path = input_path(item)
            digest = sha(path)
            with Image.open(path) as image:
                if list(image.size) != item["source_wh"] or digest != item["image_sha256"] or digest in image_hashes:
                    raise ValueError(f"Changed or duplicated frozen source: {uid}")
            image_hashes.add(digest)
        return {"source_sha256": source, "reference_freeze_sha256": REFERENCE_SHA256,
                "cpu_mechanism_gate": prior_worker.mechanism_gate(), "planned_requests": EXPECTED,
                "gate_actions": {uid: self.action[uid] for uid in self.gates},
                "test_actions": dict(Counter(self.action.values())),
                "timing_actions": dict(Counter(self.action[uid] for uid in self.timing))}


class Study(AxisStudy):
    def gates(self):
        checks = {}
        for uid in self.panel.gates:
            rows = {arm: self.request(uid, arm, "gate") for arm in GATE_ARMS if arm != EXPLICIT}
            candidate, baseline = rows[POLICY], rows[BASELINE]
            rows[EXPLICIT] = self.request(uid, EXPLICIT, "gate", source_plan=candidate)
            result = {
                "frozen_action": candidate["action"] == self.panel.action[uid],
                "baseline_matches_exact_stock_arm": all(baseline[key] == rows[baseline["action"]][key]
                                                         for key in IDENTITY_FIELDS),
                "candidate_matches_explicit_raster": all(candidate[key] == rows[EXPLICIT][key]
                                                         for key in IDENTITY_FIELDS),
                "one_vision_encode_and_one_image_slot": all(row["vision_calls"] == row["image_slots"] == 1
                                                            for row in rows.values()),
            }
            if candidate["action"] == AXIS_X:
                plan = candidate["view"]["plan"]
                result["whole_image_horizontal_grid"] = (candidate["image_wh"] == plan["horizontal"]["wh"]
                    and candidate["image_wh"][1] == rows[STOCK]["image_wh"][1]
                    and candidate["image_wh"][0] > rows[HIGH]["image_wh"][0])
                result["matched_actual_token_budget"] = (100 * abs(candidate["actual_keep_tokens"]
                    - rows[HIGH]["actual_keep_tokens"]) <= 3 * rows[HIGH]["actual_keep_tokens"])
            else:
                result["candidate_fallback_exact"] = all(candidate[key] == baseline[key] for key in IDENTITY_FIELDS)
            checks[uid] = {"selected_action": candidate["action"], "checks": result}
            save(self.run / "gpu_gates.json", checks)
            if not all(result.values()):
                raise RuntimeError(f"Confirmation identity gate failed: {uid}/{result}")

    def run_pairs(self, kind, roster, repeat):
        for index, uid in enumerate(ordered(roster, f"axis-confirm/{kind}/{repeat}"), 1):
            rows = {arm: self.request(uid, arm, kind, repeat)
                    for arm in ordered(ARMS, f"axis-confirm/{kind}/{repeat}/{uid}")}
            candidate = rows[POLICY]
            if candidate["action"] != self.panel.action[uid]:
                raise ValueError(f"Live axis policy differs from source-only plan: {uid}")
            self.check_fallback(candidate, rows[BASELINE])
            if index % 16 == 0 or index == len(roster):
                self.phase(kind, repeat=repeat, done=index, total=len(roster))

    def execute(self):
        self.phase("gpu_gates")
        self.gates()
        self.phase("timing")
        for arm in ARMS:
            self.request(self.panel.timing[0], arm, "warmup")
        for repeat in range(REPEATS):
            self.run_pairs("timing", self.panel.timing, repeat)
        self.phase("qa")
        self.run_pairs("qa", self.panel.test, 0)
        if EXPECTED != self.journal.counts():
            raise ValueError(f"Final ledger differs from the frozen request roster: {self.journal.counts()}")


def wait_and_lock(run, handle, wait_deadline):
    status(run, "waiting_predecessor", predecessor=str(PREDECESSOR_STATUS))
    while time.time() < wait_deadline:
        if PREDECESSOR_STATUS.exists():
            phase = read(PREDECESSOR_STATUS)["stage"]
            if phase == "inference_complete":
                break
            if phase == "failed":
                raise RuntimeError(f"Preceding diagnostic failed: {PREDECESSOR_STATUS}")
        time.sleep(5)
    else:
        raise TimeoutError("The registered predecessor did not finish before the wait limit")
    status(run, "waiting_shared_a40_lock")
    while time.time() < wait_deadline:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            time.sleep(2)
    raise TimeoutError("The shared execution lock did not clear before the wait limit")


def execute_locked(run, panel, freeze, wait_deadline):
    gpu = GPU()
    status(run, "waiting_gpu")
    wait_clear(gpu, owner=-1, deadline=wait_deadline, allow_ollama_unload=False)
    journal = Journal(run / "requests.sqlite")
    monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
    try:
        journal.put("freeze_sha256", freeze, immutable=True)
        journal.put("method_reference_sha256", REFERENCE_SHA256, immutable=True)
        journal.interrupt_orphans()
        monitor.thread.start()
        status(run, "model_loading", counts=journal.counts())
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started, wall = time.perf_counter(), time.time()
        deadline_wall = journal.get("deadline_unix", wall + panel.stage["seconds"])
        journal.put("deadline_unix", deadline_wall, immutable=True)
        save(run / "runtime.json", engine.metadata)
        Study(run, panel, engine, gpu, monitor, journal, started + deadline_wall - wall).execute()
        status(run, "inference_complete", counts=journal.counts(), elapsed_post_load_s=time.perf_counter() - started)
    finally:
        if monitor.thread.ident is not None:
            monitor.close()
        journal.close()


def run_worker(run):
    state = run / "status.json"
    if state.exists() and read(state)["stage"] == "inference_complete":
        return
    try:
        digest = verify_freeze(run)
        panel = Panel(run)
        save(run / "cpu_preflight.json", panel.preflight())
        wait_deadline = time.time() + panel.stage["wait_seconds"]
        with LOCK.open("a") as lock:
            wait_and_lock(run, lock, wait_deadline)
            execute_locked(run, panel, digest, wait_deadline)
    except BaseException as error:
        status(run, "failed", error=repr(error), traceback=traceback.format_exc())
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.preflight:
        print(json.dumps(Panel(run).preflight()))
    else:
        run_worker(run)


if __name__ == "__main__":
    main()
