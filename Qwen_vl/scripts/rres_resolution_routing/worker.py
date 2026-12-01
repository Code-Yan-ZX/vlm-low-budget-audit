"""Run disjoint development calibration, native gates, and paired evaluation."""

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
    ACTIONS, FIXED_CAP, NATURAL_CAP, TIMED_ARMS, TIMING_REPEATS, decisions, extract,
    geometry, ordered, request, score_key, threshold, valid,
)


class Study:
    def __init__(self, run, engine, selector, journal, gpu, monitor, panel, deadline):
        self.run, self.engine, self.selector = run, engine, selector
        self.journal, self.gpu, self.monitor, self.deadline = journal, gpu, monitor, deadline
        self.items = {row["id"]: row for row in panel["items"]}
        self.grids = {i: geometry(engine.smart_resize, x["source_wh"]) for i, x in self.items.items()}
        self.panel = panel

    def check_deadline(self):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError("Post-load deadline reached")

    def calibrate_routes(self):
        keys = {"question": "question_score", "global": "global_score",
                "local": "local_score", "sham": "control_score"}
        values = {}
        for identity in self.panel["dev"]:
            self.check_deadline()
            item = self.items[identity]
            values[identity] = extract(self.engine, self.selector, item, self.grids[identity], "all")
        self.thresholds = {
            arm: threshold([score_key(features[key], self.items[identity])
                            for identity, features in values.items()])
            for arm, key in keys.items()
        }
        calibration = {i: {"features": row, "decisions": decisions(self.items[i], row, self.thresholds)}
                       for i, row in values.items()}
        save(self.run / "calibration.json", {"thresholds": self.thresholds, "dev_rows": calibration})
        self.journal.put("thresholds", self.thresholds, immutable=True)

    def call(self, identity, kind, arm, repeat=0, gate=False):
        self.check_deadline()
        item, grid = self.items[identity], self.grids[identity]
        forced = kind != "qa"
        cap = FIXED_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        if self.journal.has(key):
            raise RuntimeError("Duplicate request in bounded run")
        for _ in range(3 if forced else 1):
            before = self.monitor.sample()
            if GPU.external(before):
                wait_clear(self.gpu, owner=os.getpid(), allow_ollama_unload=False,
                           deadline=time.time() + max(0, self.deadline - time.perf_counter()))
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                result = request(self.engine, self.selector, item, grid, arm, cap, self.deadline,
                                 thresholds=self.thresholds, gate=gate, forced=forced)
            except Exception as error:
                self.journal.finish(attempt, key, item, {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            after = self.monitor.sample()
            resource = self.monitor.competition(before["unix"], after["unix"])
            result.update(id=identity, dataset=item["dataset"], parent=item["parent"], resource=resource)
            logits = result["native"].pop("first_logits_cpu", None)
            integrity = valid(result, grid, cap, forced)
            qualified = integrity and (not forced or not resource["resource_competed"])
            state = "qualified" if qualified else ("external_resource" if integrity else "native_invalid")
            self.journal.finish(attempt, key, item, result, state, qualified)
            if not integrity:
                raise RuntimeError(f"Native request integrity failed for {key}")
            if qualified:
                return result, logits
        raise RuntimeError(f"Could not obtain a clean fixed-length request for {key}")

    def gates(self):
        gates = []
        for identity in self.panel["gates"]:
            variants = {arm: self.call(identity, "gate", arm, gate=True)
                        for arm in (*ACTIONS, "local")}
            result, logits = variants["local"]
            stock, stock_logits = variants[result["action"]]
            keys = ("raw_generated_ids", "image_grid_thw", "input_ids_sha256", "runtime",
                    "original_prompt_tokens", "actual_keep_tokens")
            checks = {key: stock["native"][key] == result["native"][key] for key in keys}
            checks["first_logits"] = bool(self.engine.torch.equal(logits, stock_logits))
            gates.append({"id": identity, "action": result["action"], "checks": checks})
        save(self.run / "gpu_gates.json", gates)
        if not all(all(g["checks"].values()) for g in gates):
            raise RuntimeError("Routed one-pass stock identity gate failed")

    def run_stages(self):
        self.calibrate_routes()
        status(self.run, "gpu_gates", count=self.journal.counts())
        self.gates()
        status(self.run, "routing", count=self.journal.counts())
        routes = {}
        for identity in self.panel["main"]:
            self.check_deadline()
            item = self.items[identity]
            result = extract(self.engine, self.selector, item, self.grids[identity], "all")
            routes[identity] = {"features": result, "decisions": decisions(item, result, self.thresholds)}
        save(self.run / "routes.json", routes)
        status(self.run, "qa", count=self.journal.counts())
        for index, identity in enumerate(self.panel["main"], 1):
            for arm in ordered(ACTIONS, f"quality-{identity}"):
                self.call(identity, "qa", arm)
            if index % 10 == 0:
                status(self.run, "qa", count=self.journal.counts())
        status(self.run, "timing", count=self.journal.counts())
        for arm in TIMED_ARMS:
            self.call(self.panel["gates"][0], "warmup", arm)
        for repeat in range(TIMING_REPEATS):
            for index, identity in enumerate(ordered(self.panel["timing"], f"timing-items-{repeat}"), 1):
                for arm in ordered(TIMED_ARMS, f"timing-arms-{identity}-{repeat}"):
                    result, _ = self.call(identity, "timing", arm, repeat)
                    planned = arm if arm in ACTIONS else routes[identity]["decisions"][arm]
                    if result["action"] != planned:
                        raise RuntimeError(f"Fresh timing policy made a different decision for {identity}/{arm}")
                if index % 8 == 0:
                    status(self.run, "timing", count=self.journal.counts())
        if self.journal.counts() != self.panel["expected"]:
            raise RuntimeError(f"Incomplete coverage: {self.journal.counts()}")
        return self.journal.counts()


def work(run):
    started = None
    journal, monitor = None, None
    try:
        frozen = verify_freeze(run)
        panel = read(run / "panel.json")
        journal = Journal(run / "requests.sqlite")
        journal.put("freeze_sha256", frozen, immutable=True)
        gpu = GPU()
        monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "loading", freeze_sha256=frozen)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        from .selector import Selector
        selector = Selector(engine.device)
        deadline = started + panel["post_load_seconds"]
        save(run / "runtime.json", engine.metadata)
        status(run, "calibration", count=journal.counts())
        counts = Study(run, engine, selector, journal, gpu, monitor, panel, deadline).run_stages()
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
