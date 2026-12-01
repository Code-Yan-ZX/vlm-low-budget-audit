"""Execute the frozen diagnostic with raw outputs persisted per request."""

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

from .study import call, roster


def run_worker(run):
    journal, monitor = None, None
    started = None
    try:
        contract = verify_freeze(run)
        panel = read(run / "panel.json")
        items = {row["id"]: row for row in panel["items"]}
        requests = roster(panel["items"])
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
        status(run, "gpu_gates", count=journal.counts())
        gates = {}
        checked = {}
        for index, (kind, identity, view, question, cap) in enumerate(requests):
            if time.perf_counter() >= deadline:
                raise TimeoutError("Post-load budget expired")
            if kind == "qa" and gates:
                raise RuntimeError("QA cannot begin before both matched gates finish")
            before = monitor.sample()
            if GPU.external(before, owner=os.getpid()):
                wait_clear(gpu, owner=os.getpid(), deadline=time.time() + max(0, deadline-time.perf_counter()),
                           allow_ollama_unload=False)
                before = monitor.sample()
            item = items[identity]
            key = Journal.key(kind, item, f"{view}:{question}", 0, cap)
            attempt = journal.begin(key)
            try:
                result, ok = call(engine, item, view, question, cap, deadline, kind == "gate")
            except BaseException as error:
                journal.finish(attempt, key, item, {"error": repr(error), "trace": traceback.format_exc()},
                               "request_exception", False)
                raise
            after = monitor.sample()
            resource = monitor.competition(before["unix"], after["unix"])
            logits = result.pop("first_logits_cpu", None)
            payload = {"question": question, "view": view, "native": result, "resource": resource}
            journal.finish(attempt, key, item, payload, "qualified" if ok else "native_invalid", ok)
            if not ok:
                raise RuntimeError(f"Failed native request: {identity}/{view}/{question}")
            if kind == "gate":
                if view == "low":
                    gates[identity] = (result, logits)
                else:
                    baseline, baseline_logits = gates.pop(identity)
                    keys = ("raw_generated_ids", "input_ids_sha256", "runtime", "image_grid_thw")
                    checks = {field: baseline[field] == result[field] for field in keys}
                    checks["first_logits"] = bool(engine.torch.equal(baseline_logits, logits))
                    checked[identity] = checks
                    if not all(checks.values()):
                        save(run / "gpu_gates.json", checked)
                        raise RuntimeError(f"Frozen stock RGB not identical: {identity}")
                if len(checked) == 2:
                    save(run / "gpu_gates.json", checked)
                    status(run, "qa", count=journal.counts())
            elif index % 10 == 0:
                status(run, "qa", count=journal.counts())
        counts = journal.counts()
        if counts != panel["expected"]:
            raise RuntimeError(f"Incomplete request roster: {counts}")
        monitor.close()
        monitor = None
        journal.close()
        journal = None
        status(run, "analysis", count=counts)
        from .report import analyze
        analyze(run)
        status(run, "complete", count=counts, exit_code=0, post_load_seconds=time.perf_counter()-started)
    except BaseException as error:
        status(run, "failed", count=journal.counts() if journal else {}, error=repr(error),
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
    run_worker(parser.parse_args().run.resolve())
