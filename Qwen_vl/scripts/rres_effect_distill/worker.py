"""Run offline effect supervision and evaluate native single-encode checkpoints."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import fcntl
import json
import math
import os
from pathlib import Path
import time
import traceback

from PIL import Image

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_counterfactual_train.training import pair_labels, projection_digest
from scripts.rres_counterfactual_train.worker import (
    BASELINE, DEFAULT_TRAIN, HIGH, INTERFACE, ROUNDTRIP, ROLES, STOCK, Study as NativeStudy,
)
from scripts.rres_keep_where.runner import geometry
from scripts.rres_patch_alignment.worker import (
    FIXED_CAP, LOCK, NATURAL_CAP, budget, input_path, ordered, rgb_sha, tensor_sha, watch_request,
)
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .training import TRAINED, Runtime, edit_geometry, gap_at, mixed_inputs, scoped_logits, splice, train_all


RUN = ROOT / "Qwen_vl/outputs/rres_effect_distill/run_20261127"
ARMS = (STOCK, *TRAINED, BASELINE)
FIT_ROLES = ("fit_edit", "fit_natural")
EFFECT_DEFAULTS = {"teacher_temperature": 2.0, "effect_weight": .15}


class Panel:
    def __init__(self, run):
        self.stage = read(run / "stage.json")
        self.train = DEFAULT_TRAIN | EFFECT_DEFAULTS | self.stage.get("train", {})
        self.manifest = read(run / "data/manifest.json")
        rows = self.manifest["items"]
        self.items = {item["id"]: item for item in rows}
        self.gates = self.manifest["gates"]
        self.timing = self.manifest["timing"]
        self.repeats = self.stage.get("timing_repeats", 2)
        self.exact = {}
        if (len(self.items) != len(rows) or not rows or not 0 < self.stage["seconds"] <= 86400
                or not isinstance(self.repeats, int) or self.repeats < 1
                or any(not isinstance(self.train[key], int) or self.train[key] < 1
                       for key in ("epochs", "seed", "checkpoint_interval"))
                or any(not math.isfinite(self.train[key]) or self.train[key] <= 0
                       for key in ("learning_rate", "teacher_temperature", "effect_weight"))):
            raise ValueError("Invalid bounded run or training settings")
        by_parent = defaultdict(list)
        for item in rows:
            role = item["role"]
            if (role not in ROLES or not all(isinstance(item[key], str) and item[key].strip()
                                             for key in ("id", "parent", "dataset", "prompt", "question"))):
                raise ValueError(f"Wrong input contract: {item['id']}")
            by_parent[item["parent"]].append(item)
            if role == "fit_edit":
                view = item["view"]
                path = input_path(item).resolve()
                shape, keep, _ = budget(view)
                if (item["native_kind"] != "literal" or view["wh"] != item["source_wh"]
                        or input_path(view).resolve() != path or view["grid"] != shape
                        or view["image_sha256"] != item["image_sha256"] or view["visual_tokens"] != keep
                        or str(path) in self.exact):
                    raise ValueError(f"Malformed exact native training raster: {item['id']}")
                self.exact[str(path)] = view
            elif item["native_kind"] != "stock" or item["variant"] != "base":
                raise ValueError(f"Expected an original natural input source: {item['id']}")
        self.fit_groups, self.pairs, self.dev, self.test = {}, {}, [], set()
        for parent, siblings in by_parent.items():
            siblings.sort(key=lambda row: row["variant"])
            first = siblings[0]
            role = first["role"]
            ids = [row["id"] for row in siblings]
            if any(row["role"] != role for row in siblings):
                raise ValueError(f"An input parent crosses fitting and evaluation roles: {parent}")
            if role == "fit_edit":
                if ([row["variant"] for row in siblings] != ["a", "b"]
                        or any(siblings[0][key] != siblings[1][key]
                               for key in ("prompt", "question", "dataset", "source_wh", "source_image_sha256"))):
                    raise ValueError(f"A fitting parent lacks a matched A/B edit: {parent}")
                self.pairs[parent] = ids
            elif len(siblings) != 1:
                raise ValueError(f"Natural split repeats the same parent: {parent}")
            if role in FIT_ROLES:
                self.fit_groups[parent] = ids
            elif role == "dev_natural":
                self.dev.append(first)
            elif role == "test_natural":
                self.test.add(first["id"])
        if (not all((self.pairs, self.dev, self.test, self.timing, self.gates))
                or len(self.gates) != len(set(self.gates)) or len(self.timing) != len(set(self.timing))
                or not set(self.timing) <= self.test or not set(self.gates) <= self.items.keys()
                or not any(self.items[uid]["role"] == "fit_edit" for uid in self.gates)):
            raise ValueError("Incomplete independent eval/timing or CPU/GPU gate roster")
        self.fit_file = run / "data/fit_targets_private.json"
        self.dev_file = run / "data/dev_targets_private.json"
        self.expected = {"qa": len(self.test) * len(ARMS), "warmup": len(ARMS),
                         "timing": len(self.timing) * len(ARMS) * self.repeats,
                         "gate": sum(len(self.pre_gate_arms(uid)) + len(TRAINED) for uid in self.gates)}
        if self.stage.get("expected_counts", self.expected) != self.expected:
            raise ValueError(f"Declared counts differ from the data and arms: {self.expected}")

    def pre_gate_arms(self, uid):
        return ((STOCK, HIGH, BASELINE, ROUNDTRIP) if self.items[uid]["native_kind"] == "stock"
                else (STOCK, ROUNDTRIP))

    def load_supervision(self):
        self.fit_targets = read(self.fit_file)["targets"]
        self.dev_targets = read(self.dev_file)["targets"]
        if (self.fit_targets.keys() != {uid for ids in self.fit_groups.values() for uid in ids}
                or self.dev_targets.keys() != {item["id"] for item in self.dev}):
            raise ValueError("Fit and development targets cross the declared label boundary")

    def preflight(self):
        seen = set()
        for uid, item in self.items.items():
            path = input_path(item)
            with Image.open(path) as image:
                if (list(image.size) != item["source_wh"] or sha(path) != item["image_sha256"]
                        or (item["native_kind"] == "literal"
                            and (image.mode != "RGB" or image.format != "PNG"
                                 or rgb_sha(image) != item["view"]["rgb_sha256"]))):
                    raise ValueError(f"Frozen input bytes or exact raster changed: {uid}")
            if item["image_sha256"] in seen:
                raise ValueError(f"An encoded input is duplicated: {uid}")
            seen.add(item["image_sha256"])
        self.edits = edit_geometry(self.items, self.pairs)
        return {"role_counts": dict(Counter(item["role"] for item in self.items.values())),
                "pairs": len(self.pairs), "planned_inference_requests": self.expected,
                "planned_teacher_forwards": 8 * len(self.pairs), "epochs": self.train["epochs"],
                "planned_optimizer_updates_per_arm": len(self.fit_groups) * self.train["epochs"]}


class Study(NativeStudy):
    def __init__(self, run, panel, engine, gpu, monitor, journal, deadline):
        self.run, self.panel, self.engine = run, panel, engine
        self.gpu, self.monitor, self.journal, self.deadline = gpu, monitor, journal, deadline
        self.runtime = Runtime(engine, panel.exact)
        self.active, self.trained, self.receipts = STOCK, {}, {}
        for item in panel.items.values():
            if item["native_kind"] == "stock" and item["geometry"] != geometry(item["source_wh"], engine.smart_resize):
                raise ValueError(f"Exact original sizing rule changed: {item['id']}")

    def activate(self, arm):
        target = arm if arm in TRAINED else STOCK
        if target != self.active:
            if target == STOCK:
                self.runtime.restore_projection()
            else:
                self.runtime.load_projection(self.trained[target])
            self.active = target

    def request(self, uid, arm, kind, repeat=0):
        item = self.panel.items[uid]
        gate, forced = kind == "gate", kind != "qa"
        cap = FIXED_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        cached = self.record(key)
        if cached is not None:
            return cached
        self.activate(arm)
        for _ in range(3 if forced else 1):
            begin = self.check()
            attempt = self.journal.begin(key)
            try:
                route_start = time.perf_counter()
                action = (HIGH if question_hints(item["question"])["text_readout"] else STOCK) if arm == BASELINE else (
                    HIGH if arm == HIGH else STOCK)
                route = time.perf_counter() - route_start if arm == BASELINE else 0.0
                if item["native_kind"] == "literal":
                    grid, count, area = budget(item["view"])
                    options = {"variant": "full", "min_pixels": area, "max_pixels": area}
                else:
                    geo = item["geometry"][action]
                    grid, count, area = geo["grid"], geo["tokens"], geo["pixels"]
                    options = ({"variant": "full", "min_pixels": area, "max_pixels": area}
                               if action == HIGH else {"variant": "rres20"})
                path = input_path(item)
                with watch_request(self.engine, path, gate=gate) as trace:
                    row = self.engine.answer(path, item["prompt"], **options, max_new_tokens=cap,
                                             deadline=self.deadline, force_length=forced, gate_mode=gate,
                                             return_first_logits=gate)
                end = self.monitor.sample()
                if route:
                    for field in ("elapsed_seconds", "first_logits_seconds", "first_token_seconds"):
                        if row.get(field) is not None:
                            row[field] += route
                    row["elapsed_ms"] = 1000 * row["elapsed_seconds"]
                image = trace.get("image")
                row.update(id=uid, dataset=item["dataset"], parent=item["parent"], role=item["role"], arm=arm,
                           kind=kind, repeat=repeat, action=action, vision_calls=trace["vision_calls"],
                           rgb_sha256=rgb_sha(image) if image is not None else None,
                           image_wh=list(image.size) if image is not None else None, selection_ms=route * 1000,
                           checkpoint_sha256=self.receipts[arm]["checkpoint_sha256"] if arm in TRAINED else None,
                           resource=self.monitor.competition(begin["unix"], end["unix"]))
                if gate:
                    torch = self.engine.torch
                    logits = row.pop("first_logits_cpu", None)
                    features = trace.get("embeddings")
                    if logits is not None and features is not None:
                        row.update(first_logits_sha256=tensor_sha(logits, torch),
                                   first_logits_finite=bool(torch.isfinite(logits).all()),
                                   embeddings_sha256=tensor_sha(features, torch))
            except Exception as error:
                self.journal.finish(attempt, key, item, {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, row, "returned_unvalidated", False)
            valid = (row["status"] == "complete" and not row["deadline_exceeded_on_return"]
                     and row["runtime_integrity"] and all(row["runtime_integrity"].values())
                     and row["vision_calls"] == 1 and row["image_grid_thw"] == [grid]
                     and row["actual_keep_tokens"] == row["initial_visual_tokens"] == count
                     and row["pixel_values_shape"][0] == 4 * count and row["source_image_size"] == item["source_wh"]
                     and row["image_wh"] == [grid[2] * 14, grid[1] * 14]
                     and row["min_pixels"] == row["max_pixels"] == area and row["rgb_sha256"]
                     and (item["native_kind"] == "stock" or row["rgb_sha256"] == item["view"]["rgb_sha256"])
                     and 0 < row["generated_tokens"] <= cap and (not forced or row["generated_tokens"] == cap)
                     and (not gate or row.get("first_logits_finite") is True))
            if not valid:
                self.journal.mark_unqualified(attempt, "native_interface_mismatch")
                raise ValueError(f"Frozen stock interface differs: {key}")
            if forced and row["resource"]["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return row
        raise RuntimeError(f"No uncontended request qualified: {key}")

    def local_effect_gate(self):
        """Verify that the switched logit gap backpropagates only via donor target rows."""
        torch, runtime = self.engine.torch, self.runtime
        _, contrasts = pair_labels(runtime, self.panel.fit_targets, self.panel.fit_groups)
        gate = next(uid for uid in self.panel.gates if uid in contrasts)
        parent = self.panel.items[gate]["parent"]
        a, b = self.panel.pairs[parent]
        traces = {}
        prior = projection_digest(runtime, runtime.projection_state())
        runtime.start_projection_training()
        try:
            with torch.inference_mode(False), torch.enable_grad():
                cached = {}
                indices = self.panel.edits[parent]["low_indices"]
                with torch.no_grad():
                    for uid in (a, b):
                        self.check()
                        prepared = runtime.prepare(self.panel.items[uid],
                                                   answer=self.panel.fit_targets[uid]["training_answer"])
                        logits, trace = scoped_logits(runtime, prepared)
                        cached[uid] = {"prepared": prepared, "context": trace["raw"].detach(),
                                       "gap": float(gap_at(prepared, logits, contrasts[uid]))}
                        del logits, trace
                for receiver, donor in ((a, b), (b, a)):
                    self.check()
                    fixed = cached[receiver]["context"]
                    prepared = mixed_inputs(cached[receiver]["prepared"], cached[donor]["prepared"])
                    changed, evidence = scoped_logits(runtime, prepared,
                                                      lambda live: splice(torch, fixed, live, indices))
                    mixed_gap = gap_at(prepared, changed, contrasts[receiver])
                    gradient, = torch.autograd.grad(mixed_gap, evidence["raw"])
                    outside = torch.ones(gradient.shape[0], dtype=torch.bool, device=gradient.device)
                    outside[indices] = False
                    after = evidence["sent"]
                    target_gradient = float(gradient[~outside].float().norm())
                    non_target_gradient = float(gradient[outside].float().norm())
                    traces[receiver] = {
                        "donor": donor, "contrast": contrasts[receiver], "target_indices": indices,
                        "clean_gap": cached[receiver]["gap"], "mixed_gap": float(mixed_gap.detach()),
                        "target_gradient_norm": target_gradient, "non_target_gradient_norm": non_target_gradient,
                        "checks": {"one_visual_encode": evidence["calls"] == 1,
                                   "fixed_non_target_rows": bool(torch.equal(after[outside], fixed[outside])),
                                   "exact_live_donor_rows": bool(torch.equal(after[~outside], evidence["raw"][~outside])),
                                   "native_donor_replay": bool(torch.equal(evidence["raw"], cached[donor]["context"])),
                                   "gradient_confined_to_target": (0 < target_gradient < math.inf
                                                                  and non_target_gradient == 0.0)},
                    }
                    del prepared, changed, mixed_gap, gradient, evidence
                runtime.assert_frozen()
        finally:
            runtime.end_projection_training()
        after_restore = projection_digest(runtime, runtime.projection_state())
        save(self.run / "effect_gpu_gate.json", {"parent": parent, "directions": traces,
                                               "zero_update_identity": prior == after_restore})
        if prior != after_restore or not all(all(row["checks"].values()) for row in traces.values()):
            raise RuntimeError(f"Local effect gradient or ROI identity failed: {traces}")

    def train_models(self):
        self.receipts = train_all(self.runtime, self.run, self.panel, self.check)
        torch = self.engine.torch
        for arm, receipt in self.receipts.items():
            if sha(receipt["checkpoint"]) != receipt["checkpoint_sha256"]:
                raise ValueError(f"Completed checkpoint changed: {arm}")
            weights = torch.load(receipt["checkpoint"], map_location="cpu", weights_only=True)
            if (not all(value.dtype == torch.bfloat16 for value in weights.values())
                    or projection_digest(self.runtime, weights) != receipt["final_projection_sha256"]):
                raise ValueError(f"Invalid native BF16 projection: {arm}")
            self.trained[arm] = weights
            self.journal.put(f"{arm}_checkpoint_sha256", receipt["checkpoint_sha256"], immutable=True)

    def execute(self):
        gates = self.gate_before_training()
        self.phase("effect_gradient_gate")
        self.local_effect_gate()
        self.train_models()
        self.phase("gpu_gates_after_train")
        for uid in self.panel.gates:
            stock = self.request(uid, STOCK, "gate")
            for arm in TRAINED:
                row = self.request(uid, arm, "gate")
                checks = gates[uid]["checks"]
                checks[f"{arm}_native_interface"] = all(stock[key] == row[key] for key in INTERFACE)
                checks[f"{arm}_actually_changes_embeddings"] = stock["embeddings_sha256"] != row["embeddings_sha256"]
            save(self.run / "gpu_gates.json", gates)
            if not all(gates[uid]["checks"].values()):
                raise RuntimeError(f"Native checkpoint did not retain its interface: {uid}")
        self.phase("timing")
        for arm in ARMS:
            self.request(self.panel.timing[0], arm, "warmup")
        for repeat in range(self.panel.repeats):
            ids = ordered(self.panel.timing, f"effects/timing/{repeat}")
            for index, uid in enumerate(ids, 1):
                for arm in ordered(ARMS, f"effects/timing/{repeat}/{uid}"):
                    self.request(uid, arm, "timing", repeat)
                if index % 8 == 0 or index == len(ids):
                    self.phase("timing", repeat=repeat, done=index, total=len(ids))
        self.phase("qa", done=0, total=len(self.panel.test))
        for index, uid in enumerate(ordered(self.panel.test, "effects/qa"), 1):
            for arm in ordered(ARMS, f"effects/qa/{uid}"):
                self.request(uid, arm, "qa")
            if index % 10 == 0 or index == len(self.panel.test):
                self.phase("qa", done=index, total=len(self.panel.test))
        if self.journal.counts() != self.panel.expected:
            raise ValueError(f"The final ledger differs from the frozen plan: {self.journal.counts()}")


def execute_locked(run):
    journal = monitor = None
    try:
        frozen = verify_freeze(run)
        panel = Panel(run)
        save(run / "cpu_preflight.json", panel.preflight())
        save(run / "edit_geometry.json", panel.edits)
        gpu = GPU()
        status(run, "waiting_gpu")
        wait_clear(gpu, owner=-1, deadline=time.time() + 7200, allow_ollama_unload=False)
        journal = Journal(run / "requests.sqlite")
        journal.put("freeze_sha256", frozen, immutable=True)
        journal.put("expected_counts", panel.expected, immutable=True)
        journal.put("edit_geometry_sha256", sha(run / "edit_geometry.json"), immutable=True)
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
    parser.add_argument("--run-dir", default=RUN, type=Path)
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
