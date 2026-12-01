"""Train two matched native-merger arms and test fresh images at steady request cost."""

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
from scripts.rres_keep_where.runner import geometry
from scripts.rres_patch_alignment.worker import (
    FIXED_CAP, LOCK, NATURAL_CAP, budget, input_path, ordered, rgb_sha, tensor_sha, watch_request,
)
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .training import Runtime, TRAINED, objective, pair_labels, projection_digest, train_all


RUN = ROOT / "Qwen_vl/outputs/rres_counterfactual_train/run_20261127"
STOCK = "rres20"
BASELINE = "question_uniform118"
HIGH = "uniform118"
ROUNDTRIP = "rres20_roundtrip"
ARMS = (STOCK, *TRAINED, BASELINE)
FIT_ROLES = {"fit_edit", "fit_natural"}
ROLES = FIT_ROLES | {"dev_natural", "test_natural"}
IDENTITY = ("output_token_ids", "text", "first_logits_sha256", "embeddings_sha256",
            "rgb_sha256", "input_ids_sha256", "rendered_prompt", "image_grid_thw", "actual_keep_tokens", "runtime")
INTERFACE = ("rgb_sha256", "input_ids_sha256", "rendered_prompt", "image_grid_thw", "actual_keep_tokens", "runtime")
DEFAULT_TRAIN = {"seed": 20261127, "epochs": 2, "learning_rate": 1e-5, "margin": 1.0,
                 "margin_weight": 0.15, "checkpoint_interval": 32}


class Panel:
    def __init__(self, run):
        self.stage = read(run / "stage.json")
        self.train = DEFAULT_TRAIN | self.stage.get("train", {})
        self.manifest = read(run / "data/manifest.json")
        entries = self.manifest["items"]
        self.items = {item["id"]: item for item in entries}
        self.gates = self.manifest["gates"]
        self.timing = self.manifest["timing"]
        self.timing_repeats = self.stage.get("timing_repeats", 2)
        if (not 0 < self.stage["seconds"] <= 86400 or not entries or len(entries) != len(self.items)
                or not self.gates or not self.timing or self.timing_repeats < 1
                or not all(isinstance(self.train[name], int) and not isinstance(self.train[name], bool)
                           and self.train[name] > 0 for name in ("epochs", "seed", "checkpoint_interval"))
                or not all(math.isfinite(self.train[name]) and self.train[name] > 0
                           for name in ("learning_rate", "margin", "margin_weight"))):
            raise ValueError("Invalid frozen study or training bounds")
        fit, dev, test, exact = {}, {}, {}, {}
        roles_by_parent = defaultdict(set)
        for item in entries:
            uid, role, native = item["id"], item["role"], item["native_kind"]
            if (role not in ROLES or not all(isinstance(item[col], str) and item[col].strip()
                                             for col in ("id", "parent", "dataset", "question", "prompt"))
                    or not ((role == "fit_edit" and native == "literal" and item["variant"] in ("a", "b"))
                            or (role != "fit_edit" and native == "stock" and item["variant"] == "base"))):
                raise ValueError(f"Invalid role, image source or request fields for {uid}")
            roles_by_parent[item["parent"]].add(role)
            groups = fit if role in FIT_ROLES else dev if role == "dev_natural" else test
            groups.setdefault(item["parent"], []).append(item)
            if native == "literal":
                view = item["view"]
                path = str(input_path(item).resolve())
                grid, keep, _ = budget(view)
                if (view["grid"] != grid or view["visual_tokens"] != keep
                        or view["wh"] != item["source_wh"] or view["image_sha256"] != item["image_sha256"]
                        or str(input_path(view).resolve()) != path or path in exact):
                    raise ValueError(f"Bad exact-edited-native contract for {uid}")
                exact[path] = view
        if any(len(roles) != 1 for roles in roles_by_parent.values()) or not all((fit, dev, test, exact)):
            raise ValueError("Experiment roles repeat a parent or lack a required split")
        self.fit_groups = {}
        for p, values in fit.items():
            roles = {item["role"] for item in values}
            options = sorted(values, key=lambda item: item["variant"])
            if roles == {"fit_edit"}:
                if [item["variant"] for item in options] != ["a", "b"] or any(
                    options[0][name] != options[1][name] for name in ("question", "prompt", "dataset", "source_wh")
                ):
                    raise ValueError(f"Edited group is not a matched two-version parent: {p}")
            elif len(options) != 1:
                raise ValueError(f"Natural training anchor repeats a parent: {p}")
            self.fit_groups[p] = [item["id"] for item in options]
        if any(len(items) != 1 for groups in (dev, test) for items in groups.values()):
            raise ValueError("Dev and test must each contain one question per distinct parent")
        self.dev = [items[0] for items in dev.values()]
        self.test = {items[0]["id"] for items in test.values()}
        self.exact = exact
        if any(len(set(ids)) != len(ids) or not set(ids) <= permitted
               for ids, permitted in ((self.gates, self.items.keys()), (self.timing, self.test))):
            raise ValueError("Invalid frozen gate or timing identity list")
        if not any(self.items[uid]["role"] == "fit_edit" for uid in self.gates):
            raise ValueError("An edited GPU loss/interface gate is required")
        self.fit_path = run / "data/fit_targets_private.json"
        self.dev_path = run / "data/dev_targets_private.json"
        self.expected = {"qa": len(self.test) * len(ARMS),
                         "timing": len(self.timing) * len(ARMS) * self.timing_repeats, "warmup": len(ARMS),
                         "gate": sum(len(self.pre_gate_arms(uid)) + len(TRAINED) for uid in self.gates)}
        if self.stage.get("expected_counts", self.expected) != self.expected:
            raise ValueError(f"Expected execution counts differ from its stage contract: {self.expected}")

    def pre_gate_arms(self, uid):
        return ((STOCK, HIGH, BASELINE, ROUNDTRIP) if self.items[uid]["native_kind"] == "stock"
                else (STOCK, ROUNDTRIP))

    def load_supervision(self):
        self.fit_targets = read(self.fit_path)["targets"]
        self.dev_targets = read(self.dev_path)["targets"]
        fit = {uid for group in self.fit_groups.values() for uid in group}
        if self.fit_targets.keys() != fit or self.dev_targets.keys() != {item["id"] for item in self.dev}:
            raise ValueError("Training/dev targets do not match the permitted parent splits")

    def preflight(self):
        observed = {}
        for uid, item in self.items.items():
            path = input_path(item)
            with Image.open(path) as image:
                if (list(image.size) != item["source_wh"] or sha(path) != item["image_sha256"]
                        or (item["native_kind"] == "literal"
                            and (image.mode != "RGB" or image.format != "PNG"
                                 or rgb_sha(image) != item["view"]["rgb_sha256"]))):
                    raise ValueError(f"Frozen input image changed: {uid}")
            if item["image_sha256"] in observed:
                raise ValueError(f"The same encoded input occurs twice: {uid}/{observed[item['image_sha256']]}")
            observed[item["image_sha256"]] = uid
        return {"role_counts": dict(Counter(row["role"] for row in self.items.values())),
                "edited_train_pairs": sum(len(ids) == 2 for ids in self.fit_groups.values()),
                "fit_groups": len(self.fit_groups), "expected_requests": self.expected,
                "epochs": self.train["epochs"], "estimated_updates_per_checkpoint": len(self.fit_groups) * self.train["epochs"]}


class Study:
    def __init__(self, run, panel, engine, gpu, monitor, journal, deadline):
        self.run, self.panel, self.engine = run, panel, engine
        self.gpu, self.monitor, self.journal, self.deadline = gpu, monitor, journal, deadline
        self.runtime = Runtime(engine, panel.exact)
        self.active = STOCK
        self.trained = {}
        self.receipts = {}
        for item in panel.items.values():
            if item["native_kind"] == "stock" and item["geometry"] != geometry(item["source_wh"], engine.smart_resize):
                raise ValueError(f"Frozen R-res or +18% geometry changed for {item['id']}")

    def phase(self, name, **details):
        status(self.run, name, counts=self.journal.counts(), **details)

    def check(self):
        remaining = self.deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("Bounded post-load study budget exhausted")
        before = self.monitor.sample()
        if GPU.external(before, os.getpid()):
            wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + remaining, allow_ollama_unload=False)
            before = self.monitor.sample()
        return before

    def activate(self, arm):
        target = arm if arm in TRAINED else STOCK
        if target != self.active:
            if target == STOCK:
                self.runtime.restore_projection()
            else:
                self.runtime.load_projection(self.trained[target])
            self.active = target

    def record(self, key):
        value = self.journal.db.execute(
            "SELECT payload_json FROM records WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?",
            key,
        ).fetchone()
        return json.loads(value[0]) if value else None

    def request(self, uid, arm, kind, repeat=0):
        item = self.panel.items[uid]
        forced = kind != "qa"
        gate = kind == "gate"
        cap = FIXED_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        cached = self.record(key)
        if cached is not None:
            return cached
        self.activate(arm)
        for _ in range(3 if forced else 1):
            before = self.check()
            attempt = self.journal.begin(key)
            try:
                selection = time.perf_counter()
                action = (HIGH if question_hints(item["question"])["text_readout"] else STOCK) if arm == BASELINE else (
                    HIGH if arm == HIGH else STOCK)
                route_seconds = time.perf_counter() - selection if arm == BASELINE else 0.0
                if item["native_kind"] == "literal":
                    exact = item["view"]
                    grid, keep, pixels = budget(exact)
                    options = {"variant": "full", "min_pixels": pixels, "max_pixels": pixels}
                else:
                    geo = item["geometry"][action]
                    grid, keep, pixels = geo["grid"], geo["tokens"], geo["pixels"]
                    options = ({"variant": "full", "min_pixels": pixels, "max_pixels": pixels}
                               if action == HIGH else {"variant": "rres20"})
                path = input_path(item)
                with watch_request(self.engine, path, gate=gate) as trace:
                    row = self.engine.answer(path, item["prompt"], **options, max_new_tokens=cap,
                                             force_length=forced, gate_mode=gate, return_first_logits=gate,
                                             deadline=self.deadline)
                after = self.monitor.sample()
                if route_seconds:
                    for name in ("elapsed_seconds", "first_logits_seconds", "first_token_seconds"):
                        if row.get(name) is not None:
                            row[name] += route_seconds
                    row["elapsed_ms"] = 1000 * row["elapsed_seconds"]
                image = trace.get("image")
                if gate:
                    torch = self.engine.torch
                    logits = row.pop("first_logits_cpu", None)
                    embeddings = trace.get("embeddings")
                    if logits is not None and embeddings is not None:
                        row.update(first_logits_sha256=tensor_sha(logits, torch),
                                   first_logits_finite=bool(torch.isfinite(logits).all()),
                                   embeddings_sha256=tensor_sha(embeddings, torch))
                row.update(id=uid, parent=item["parent"], dataset=item["dataset"], role=item["role"],
                           arm=arm, kind=kind, repeat=repeat, action=action,
                           vision_calls=trace["vision_calls"], rgb_sha256=rgb_sha(image) if image is not None else None,
                           image_wh=list(image.size) if image is not None else None,
                           selection_ms=route_seconds * 1000,
                           checkpoint_sha256=self.receipts[arm]["checkpoint_sha256"] if arm in TRAINED else None,
                           resource=self.monitor.competition(before["unix"], after["unix"]))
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
                     and row["source_image_size"] == item["source_wh"] and row["rgb_sha256"] is not None
                     and row["image_wh"] == [grid[2] * 14, grid[1] * 14]
                     and (item["native_kind"] == "stock" or row["rgb_sha256"] == item["view"]["rgb_sha256"])
                     and row["min_pixels"] == row["max_pixels"] == pixels
                     and 0 < row["generated_tokens"] <= cap and (not forced or row["generated_tokens"] == cap)
                     and (not gate or row.get("first_logits_finite") is True))
            if not valid:
                self.journal.mark_unqualified(attempt, "native_interface_mismatch")
                raise ValueError(f"Frozen input or native runtime differs: {key}")
            if forced and row["resource"]["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return row
        raise RuntimeError(f"No uncontended fixed-length request passed gates: {key}")

    def offline_gate(self, item, labels, contrast):
        self.check()
        runtime, torch = self.runtime, self.engine.torch
        answer = self.panel.fit_targets[item["id"]]["training_answer"]
        prepared = runtime.prepare(item, answer=answer)
        with torch.no_grad():
            ce = runtime.loss(prepared)
            labels_full = torch.full_like(prepared["inputs"].input_ids, -100)
            labels_full[:, prepared["prompt_length"]:] = prepared["targets"]
            runtime.reset_hawk()
            reference = runtime.model(**prepared["inputs"], labels=labels_full, use_cache=False).loss
        prior = projection_digest(runtime, runtime.projection_state())
        parameters = runtime.start_projection_training()
        try:
            with torch.inference_mode(False), torch.enable_grad():
                loss, train_ce, gap, hinge = objective(runtime, prepared, labels, contrast,
                                                       self.panel.train["margin"], self.panel.train["margin_weight"])
                # A saturated hinge may contribute zero for this example. Its
                # underlying gold-vs-foil gap must still have a gradient.
                gradients = torch.autograd.grad(gap, parameters, retain_graph=True)
                direct_norm = float(sum(x.float().square().sum() for x in gradients).sqrt())
                del gradients
                loss.backward()
                ce_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
                runtime.assert_frozen()
        finally:
            runtime.end_projection_training()
        post = projection_digest(runtime, runtime.projection_state())
        result = {"input": prepared["audit"], "contrast": contrast, "stock_ce": float(reference),
                  "computed_ce": float(ce), "training_ce": float(train_ce.detach()),
                  "hinge": float(hinge.detach()), "gap": float(gap.detach()),
                  "gap_gradient_norm": direct_norm, "trained_loss_gradient_norm": ce_norm,
                  "checks": {"native_ce_matches_stock": bool(torch.allclose(ce, reference, rtol=1e-6, atol=1e-6)),
                             "gold_foil_gap_has_gradient": math.isfinite(direct_norm) and direct_norm > 0.0,
                             "total_loss_has_gradient": math.isfinite(ce_norm) and ce_norm > 0.0,
                             "no_optimizer_update_roundtrip": prior == post}}
        if not all(result["checks"].values()):
            raise RuntimeError(f"Native loss or contrast interface gate failed: {item['id']}/{result}")
        return result

    def gate_before_training(self):
        self.phase("gpu_gates_before_train")
        self.panel.load_supervision()
        labels, contrasts = pair_labels(self.runtime, self.panel.fit_targets, self.panel.fit_groups)
        evidence = {}
        for uid in self.panel.gates:
            item = self.panel.items[uid]
            start = {arm: self.request(uid, arm, "gate") for arm in self.panel.pre_gate_arms(uid) if arm != ROUNDTRIP}
            primary = start[STOCK]
            offline = self.offline_gate(item, labels[uid], contrasts[uid]) if item["role"] == "fit_edit" else None
            roundtrip = self.request(uid, ROUNDTRIP, "gate")
            checks = {"native_roundtrip": all(primary[field] == roundtrip[field] for field in IDENTITY)}
            if offline is not None:
                train = offline["input"]
                checks["train_rgb_and_input_match_deploy"] = (
                    train["delivered_rgb_sha256"] == primary["rgb_sha256"]
                    and train["input_ids_sha256"] == primary["input_ids_sha256"]
                )
            if BASELINE in start:
                route = start[BASELINE]
                explicit = start[route["action"]]
                checks["question_rule_exact"] = all(route[field] == explicit[field] for field in IDENTITY)
            evidence[uid] = {"checks": checks, "offline_training": offline}
            save(self.run / "gpu_gates_before_train.json", evidence)
            if not all(checks.values()):
                raise RuntimeError(f"Native or question-route interface gate failed: {uid}/{checks}")
        return evidence

    def train_models(self):
        self.receipts = train_all(self.runtime, self.run, self.panel, self.check)
        torch = self.engine.torch
        for arm, receipt in self.receipts.items():
            if sha(receipt["checkpoint"]) != receipt["checkpoint_sha256"]:
                raise ValueError(f"Completed checkpoint hash differs: {arm}")
            state = torch.load(receipt["checkpoint"], map_location="cpu", weights_only=True)
            if (not all(value.dtype == torch.bfloat16 for value in state.values())
                    or projection_digest(self.runtime, state) != receipt["final_projection_sha256"]):
                raise ValueError(f"Invalid deployed merger checkpoint: {arm}")
            self.trained[arm] = state
            self.journal.put(f"{arm}_checkpoint_sha256", receipt["checkpoint_sha256"], immutable=True)

    def gate_after_training(self, evidence):
        self.phase("gpu_gates_after_train")
        for uid in self.panel.gates:
            stock = self.request(uid, STOCK, "gate")
            rows = {arm: self.request(uid, arm, "gate") for arm in TRAINED}
            checks = evidence[uid]["checks"]
            for arm, row in rows.items():
                checks[f"{arm}_native_interface"] = all(stock[field] == row[field] for field in INTERFACE)
                checks[f"{arm}_actually_changes_embeddings"] = stock["embeddings_sha256"] != row["embeddings_sha256"]
            save(self.run / "gpu_gates.json", evidence)
            if not all(checks.values()):
                raise RuntimeError(f"Trained merger deployment gate failed: {uid}/{checks}")

    def timing(self):
        self.phase("timing")
        for arm in ARMS:
            self.request(self.panel.timing[0], arm, "warmup")
        for repeat in range(self.panel.timing_repeats):
            for index, uid in enumerate(ordered(self.panel.timing, f"counterfactual/timing/{repeat}"), 1):
                for arm in ordered(ARMS, f"counterfactual/timing/{repeat}/{uid}"):
                    self.request(uid, arm, "timing", repeat)
                if index % 8 == 0 or index == len(self.panel.timing):
                    self.phase("timing", repeat=repeat, images_done=index)

    def execute(self):
        evidence = self.gate_before_training()
        self.train_models()
        self.gate_after_training(evidence)
        self.timing()
        ids = ordered(self.panel.test, "counterfactual/test")
        self.phase("qa", items_done=0, items_total=len(ids))
        for index, uid in enumerate(ids, 1):
            for arm in ordered(ARMS, f"counterfactual/qa/{uid}"):
                self.request(uid, arm, "qa")
            if index % 10 == 0 or index == len(ids):
                self.phase("qa", items_done=index, items_total=len(ids))
        if self.journal.counts() != self.panel.expected:
            raise ValueError(f"Unexpected qualified inference counts: {self.journal.counts()}")


def execute_locked(run):
    journal = monitor = None
    try:
        digest = verify_freeze(run)
        panel = Panel(run)
        save(run / "cpu_preflight.json", panel.preflight())
        gpu = GPU()
        status(run, "waiting_gpu")
        wait_clear(gpu, owner=-1, deadline=time.time() + 7200, allow_ollama_unload=False)
        journal = Journal(run / "requests.sqlite")
        journal.put("freeze_sha256", digest, immutable=True)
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
