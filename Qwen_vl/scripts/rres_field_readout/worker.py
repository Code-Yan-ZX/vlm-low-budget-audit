"""Execute the frozen field-readout comparison and retain every request."""
from argparse import ArgumentParser
from pathlib import Path
import os
import time
import traceback

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .experiment import (
    FIELD_ARMS, FIXED_CAP, NATURAL_CAP, TIMING_REPEATS, UNIFORM_FACTORS,
    ordered, request, validate_native,
)
from .reader import Reader


class Study:
    def __init__(self, run, engine, reader, journal, gpu, monitor, panel, deadline):
        self.run, self.engine, self.reader = run, engine, reader
        self.journal, self.gpu, self.monitor, self.deadline = journal, gpu, monitor, deadline
        self.items = {item["id"]: item for item in panel["items"]}
        self.panel = panel

    def call(self, identity, kind, arms, repeat=0, gate=False, force_probe=False, logit_sink=None):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError("Post-load deadline reached")
        item = self.items[identity]
        forced = kind in ("calibration", "timing", "warmup") or gate
        cap = FIXED_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, "+".join(arms), repeat, cap)
        if self.journal.has(key):
            raise RuntimeError("Unexpected duplicate request in this bounded run")
        for _ in range(3 if forced else 1):
            before = self.monitor.sample()
            if GPU.external(before):
                wait_clear(self.gpu, owner=os.getpid(), allow_ollama_unload=False,
                           deadline=time.time() + max(0, self.deadline - time.perf_counter()))
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                value = request(self.engine, self.reader, item, arms, cap, self.deadline,
                                forced=forced, gate=gate, force_probe=force_probe)
            except Exception as error:
                self.journal.finish(attempt, key, item, {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            after = self.monitor.sample()
            resource = self.monitor.competition(before["unix"], after["unix"])
            native = value["native"]
            logits = native.pop("first_logits_cpu", None)
            value.update(id=identity, dataset=item["dataset"], parent=item["parent"], resource=resource)
            valid = validate_native(native, cap, forced) and (
                value["probe"] is None or value["probe"]["vision_calls"] == 1)
            dirty = resource["resource_competed"]
            accepted = valid and (not forced or not dirty)
            state = "qualified" if accepted else ("external_resource" if valid else "native_invalid")
            self.journal.finish(attempt, key, item, value, state, accepted)
            if not valid:
                raise RuntimeError(f"Native request integrity failed for {key}")
            if accepted:
                if logit_sink is not None:
                    logit_sink.append(logits)
                return value
        raise RuntimeError(f"Could not complete clean paired timing for {key}")

    def gates(self):
        failures = []
        entries = []
        for identity in self.panel["gates"]:
            logits = []
            stock = self.call(identity, "gate", ("rres",), gate=True, logit_sink=logits)
            probe = self.call(identity, "gate", ("rres", "local_hr", "local_lr"),
                              gate=True, force_probe=True, logit_sink=logits)
            a, b = stock["native"], probe["native"]
            keys = ("raw_generated_ids", "image_grid_thw", "input_ids_sha256", "runtime",
                    "original_prompt_tokens", "actual_keep_tokens")
            checks = {key: a[key] == b[key] for key in keys}
            checks["first_logits"] = bool(self.engine.torch.equal(*logits))
            checks["same_query_shape"] = probe["probe"]["query_steps"] == {"prefill": 2, "first_draft_token": 2}
            checks["one_vision_call"] = probe["probe"]["vision_calls"] == 1
            if not all(checks.values()):
                failures.append(identity)
            entries.append({"item": identity, "checks": checks, "field_kind": probe["field_kind"],
                            "locator": probe["localization"]})
        save(self.run / "gpu_gates.json", {"passes": len(entries) - len(failures), "entries": entries,
                                          "failures": failures})
        if failures:
            raise RuntimeError(f"Native observation gate failed on {failures}")

    def run_stages(self):
        self.gates()
        status(self.run, "calibration", count=self.journal.counts())
        ids = self.panel["calibration"]
        arms = ("rres", "local_hr", *UNIFORM_FACTORS)
        for arm in arms:
            self.call(ids[0], "warmup", (arm,))
        sums = dict.fromkeys(arms, 0.0)
        geometry_counts = dict.fromkeys(arms, 0)
        for repeat in range(2):
            for identity in ordered(ids, f"calibration-items-{repeat}"):
                pair = {}
                for arm in ordered(arms, f"calibration-arm-{identity}-{repeat}"):
                    value = self.call(identity, "calibration", (arm,), repeat)
                    sums[arm] += value["elapsed_ms"]
                    pair[arm] = value["native"]["actual_keep_tokens"]
                for arm in arms:
                    geometry_counts[arm] += pair[arm] > pair["rres"]
        means = {arm: value / (2 * len(ids)) for arm, value in sums.items()}
        available = [arm for arm in UNIFORM_FACTORS if geometry_counts[arm] > 0]
        if not available:
            raise RuntimeError("Baseline calibration did not test a genuinely higher uniform resolution")
        chosen = min(available, key=lambda arm: (abs(means[arm] - means["local_hr"]), -UNIFORM_FACTORS[arm]))
        calibration = {"mean_ms": means, "uniform_arm": chosen, "higher_token_request_counts": geometry_counts,
                       "selection_inputs": "independent label-free fixed16 timing and actual token counts"}
        self.journal.put("calibration", calibration, immutable=True)
        save(self.run / "calibration.json", calibration)
        status(self.run, "timing", count=self.journal.counts(), uniform_arm=chosen)
        arms = (*FIELD_ARMS, chosen)
        for repeat in range(TIMING_REPEATS):
            for identity in ordered(self.panel["timing"], f"timing-items-{repeat}"):
                for arm in ordered(arms, f"timing-arm-{identity}-{repeat}"):
                    self.call(identity, "timing", (arm,), repeat)
            status(self.run, "timing", count=self.journal.counts(), uniform_arm=chosen)
        status(self.run, "qa", count=self.journal.counts(), uniform_arm=chosen)
        for index, identity in enumerate(ordered(self.panel["main"], "natural-qa"), start=1):
            choices = {"+".join(FIELD_ARMS): FIELD_ARMS, chosen: (chosen,)}
            for choice in ordered(choices, f"natural-arms-{identity}"):
                self.call(identity, "qa", choices[choice])
            if index % 10 == 0:
                status(self.run, "qa", count=self.journal.counts(), uniform_arm=chosen)
        return self.journal.counts()


def work(run):
    started = None
    journal, monitor = None, None
    try:
        contract = verify_freeze(run)
        panel = read(run / "panel.json")
        journal = Journal(run / "requests.sqlite")
        journal.put("freeze_sha256", contract, immutable=True)
        gpu = GPU()
        monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "loading", freeze_sha256=contract)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        deadline = started + panel["post_load_seconds"]
        save(run / "runtime.json", engine.metadata)
        status(run, "gate", count=journal.counts())
        with Reader() as reader:
            save(run / "reader_runtime.json", {"version": reader.version})
            counts = Study(run, engine, reader, journal, gpu, monitor, panel, deadline).run_stages()
        if counts != panel["expected"]:
            raise RuntimeError(f"Expected exact stage counts, got {counts}")
        monitor.close()
        monitor = None
        journal.close()
        journal = None
        status(run, "analysis", count=counts)
        from .report import analyze
        analyze(run)
        status(run, "complete", count=counts, exit_code=0, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        status(run, "failed", count=journal.counts() if journal else {}, error=repr(error),
               post_load_seconds=time.perf_counter() - started if started else None,
               traceback=traceback.format_exc())
        raise
    finally:
        if monitor:
            monitor.close()
        if journal:
            journal.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    work(parser.parse_args().run.resolve())
