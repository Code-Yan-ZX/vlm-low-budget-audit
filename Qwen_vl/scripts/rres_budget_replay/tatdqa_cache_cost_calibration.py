"""Measure cold and warm native and high grids on the same TAT-DQA queries."""

from argparse import ArgumentParser
from contextlib import ExitStack, closing, contextmanager, nullcontext
import fcntl
import json
import os
from pathlib import Path
import shutil
import sqlite3
from statistics import mean, median
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

from scripts.rres_budget_replay import pair_worker as stock, shared_cache
from scripts.rres_budget_replay import tatdqa_six_question_run as tat
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, status, verify_freeze


ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "outputs/rres_budget_replay/tatdqa_six_question_vision_20261203"
PRIOR_PIN = "0e727055287ca6eed247ee1e9680814f7c19da2283f76e255c7489bd5f8fcd7b"
RUN = PRIOR.with_name("tatdqa_cache_cost_calibration16_20261203")
COLD, WARM, HIGH, COLD_HIGH = ARMS = ("cold_native", "warm_native", "warm_high", "cold_high")
COLD_ARMS = (COLD, COLD_HIGH)
PARENTS = 8
REPEATS = 4
COUNTS = {"gate": 2 * len(ARMS), "gate_reference": 2, "warmup": len(ARMS), "timing": PARENTS * len(ARMS) * REPEATS}


def grid_for(arm):
    return tat.HIGH if arm in (HIGH, COLD_HIGH) else tat.NATIVE


def prepare(run):
    if run.exists():
        raise FileExistsError(run)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if verify_freeze(PRIOR) != PRIOR_PIN:
        raise ValueError("The previously frozen six-question runtime inputs changed")
    prior = tat.panel(PRIOR)
    prior_cpu = read(PRIOR / "cpu_preflight.json")["inputs"]
    selected = sorted((item for item in prior.items.values() if item["chronology"] == "high_first"),
                      key=lambda item: item["rank_sha256"])[:PARENTS]
    items, receipts = {}, {}
    for item in selected:
        donor, *other = item["events"]
        donor_q, donor_route = tat.receive(prior.source, donor)
        probe = next(event for event in other if tat.receive(prior.source, event)[1] == tat.NATIVE)
        probe_q, _ = tat.receive(prior.source, probe)
        if donor_route != tat.HIGH or donor_q["id"] == probe_q["id"] or not item["distinct_grids"]:
            raise ValueError("Calibration needs distinct author questions and two distinct requested grids")
        items[item["id"]] = {**item, "events": [donor, probe], "question_ids": [donor_q["id"], probe_q["id"]]}
        receipts[item["id"]] = prior_cpu[item["id"]]
    snapshot = run / "snapshot/Qwen_vl"
    shutil.copytree(PRIOR / "snapshot/Qwen_vl", snapshot, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(__file__, snapshot / "scripts/rres_budget_replay" / Path(__file__).name)
    note = run / "snapshot/navigation/RESEARCH_CURRENT.md"
    note.parent.mkdir()
    shutil.copy2(ROOT.parent / "docs/RESEARCH_CURRENT.md", note)
    save(run / "manifest.json", {"items": items, "source_dir": str(prior.source), "gates": list(items)[:2]})
    save(run / "cpu_preflight.json", {"inputs": receipts, "source_cpu_packet_receipt_sha256": sha(PRIOR / "cpu_preflight.json")})
    save(run / "stage.json", {
        "scope": "Eight already-registered TAT-DQA pages, one distinct original probe and donor question per page, and exactly the native and +18% GPU grids. Each calibrated arm first generates all 16 donor tokens. Both cold arms discard the post-merger donor feature before the probe. Both warm arms retain it. Donor prompts are identical across arms, and use the grid of that arm's probe.",
        "endpoint": "Whole request from verbatim probe event release through the returned text and device synchronization. Record donor separately. CPU event and route, stock image preparation, cache hash/lookup, GPU vision, language prefill, and TTFT-to-return measurements are also retained. CPU phases can overlap; raw Engine clocks are recorded separately.",
        "cache_mode": "one_visual_grid", "decode_tokens": 16, "repeats": REPEATS,
        "expected_counts": COUNTS, "seconds": 600, "training": False, "source_freeze_sha256": PRIOR_PIN,
    })
    weights = [row for row in read(PRIOR / "freeze.json")["files"] if
               Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
               or "/site-packages/" in row["path"]]
    files = {PRIOR / "freeze.json", PRIOR / "manifest.json", PRIOR / "cpu_preflight.json", note,
             *run.glob("*.json"), *(f for f in snapshot.rglob("*") if f.is_file()),
             *(Path(item["image_path"]) for item in items.values())}
    save(run / "freeze.json", {"files": weights + [{"path": str(f), "sha256": sha(f), "size": f.stat().st_size}
                                                 for f in sorted(files)]})
    panel(run)
    return verify_freeze(run)


def panel(run):
    data, stage = read(run / "manifest.json"), read(run / "stage.json")
    items = data["items"]
    if (len(items) != PARENTS or len({r["parent"] for r in items.values()}) != PARENTS or data["gates"] != list(items)[:2]
            or stage["expected_counts"] != COUNTS or stage["source_freeze_sha256"] != PRIOR_PIN
            or stage["decode_tokens"] != stock.FIXED_CAP or stage["repeats"] != REPEATS or stage["training"]
            or any(len(i["events"]) != 2 or len(i["question_ids"]) != 2 for i in items.values())):
        raise ValueError("The reserved single-probe calibration census changed")
    return SimpleNamespace(items=items, gates=data["gates"], stage=stage, source=Path(data["source_dir"]))


class LookupClock(dict):
    def __init__(self):
        super().__init__()
        self.elapsed = 0.0

    def get(self, key, default=None):
        start = time.perf_counter()
        value = super().get(key, default)
        self.elapsed += time.perf_counter() - start
        return value


@contextmanager
def phases(engine):
    record = {}
    process, rgb = engine.process_vision_info, shared_cache.rgb_signature
    begin = engine.torch.cuda.Event(enable_timing=True)
    end = engine.torch.cuda.Event(enable_timing=True)

    def image_prep(*args, **kwargs):
        started = time.perf_counter()
        result = process(*args, **kwargs)
        record["image_prepare_ms"] = 1000 * (time.perf_counter() - started)
        return result

    def key_hash(*args, **kwargs):
        started = time.perf_counter()
        result = rgb(*args, **kwargs)
        record["cache_rgb_hash_ms"] = 1000 * (time.perf_counter() - started)
        return result

    def language_pre(_module, _args):
        if "prefill_end" not in record:
            begin.record()

    def language_post(_module, _args, _output):
        if "prefill_end" not in record:
            end.record()
            record["prefill_end"] = True

    language = engine.model.model.language_model
    with ExitStack() as stack:
        stack.enter_context(patch.object(engine, "process_vision_info", image_prep))
        stack.enter_context(patch.object(shared_cache, "rgb_signature", key_hash))
        stack.enter_context(language.register_forward_pre_hook(language_pre))
        stack.enter_context(language.register_forward_hook(language_post))
        yield record
    if not record.pop("prefill_end", False):
        raise ValueError("The calibrated request did not execute stock language prefill")
    record["language_prefill_gpu_ms"] = begin.elapsed_time(end)


def calibration_pair(engine, source, item, arm, kind, deadline):
    engine._sync()
    start = time.perf_counter()
    rows = []
    with shared_cache.PairVisualCache(engine) as cache:
        cache.entries = LookupClock()
        for index, event in enumerate(item["events"]):
            arrived = time.perf_counter()
            question, requested = tat.receive(source, event)
            action = grid_for(arm)
            options = stock.input_options(item, action, kind, deadline)
            retained = sum(tensor.numel() * tensor.element_size() for tensor in cache.entries.values())
            if index and arm in COLD_ARMS:
                cache.entries.clear()
            planned = time.perf_counter()
            previous_lookup = cache.entries.elapsed
            with phases(engine) as times, cache.request(keep_for_next=index == 0) as trace:
                row = engine.answer(item["image_path"], question["prompt"], **options)
                engine._sync()
            answered = time.perf_counter()
            rows.append({"question_id": question["id"], "requested_action": requested, "action": action,
                         "request": row, "cache": trace, "arrived_with_cached_bytes": retained,
                         "arrival_seconds": arrived - start, "answer_ready_seconds": answered - start,
                         "phase_ms": {**times, "arrival_to_answer_ms": 1000 * (answered - arrived),
                             "event_read_route_and_eviction_ms": 1000 * (planned - arrived),
                             "cache_lookup_ms": 1000 * (cache.entries.elapsed - previous_lookup),
                             "vision_gpu_ms": row["stage_milliseconds"].get("vision_encoder", 0),
                             "engine_ttft_ms": 1000 * row["first_token_seconds"],
                             "engine_ttft_to_return_ms": 1000 * (row["elapsed_seconds"] - row["first_token_seconds"])}})
        if cache.entries:
            raise ValueError("The calibration probe must release the donor feature")
        retained_peak = cache.peak_bytes
    engine._sync()
    return {"requests": rows, "one_grid_peak_bytes": retained_peak,
            "total_wall_ms": 1000 * (time.perf_counter() - start)}


class Study(stock.Study):
    def paired(self, item, arm, kind):
        gate = kind == "gate"
        with (stock.inspect_gate(self.engine) if gate else nullcontext([])) as traces:
            pair = calibration_pair(self.engine, self.panel.source, item, arm, kind, self.deadline)
        donor, probe = pair["requests"]
        if (not donor["answer_ready_seconds"] <= probe["arrival_seconds"]
                or probe["arrived_with_cached_bytes"] != pair["one_grid_peak_bytes"]
                or [donor["question_id"], probe["question_id"]] != item["question_ids"]
                or (donor["requested_action"], probe["requested_action"]) != (tat.HIGH, tat.NATIVE)):
            raise ValueError("The probe or donor cache identity changed")
        for index, entry in enumerate((donor, probe)):
            row, cached = entry["request"], entry["cache"]
            extra = stock.gate_payload(row, traces[index], self.engine.torch) if gate else {}
            if gate:
                entry["gate"] = extra
            self.qualify_question(item, entry["action"], row, cached | extra, gate, True)
            hit = index == 1 and arm not in COLD_ARMS
            if (cached["cache_hit"] != hit or cached["vision_encoder_calls"] != 1 - int(hit)
                    or cached["vision_encoder_calls"] != int("vision_encoder" in row["stage_milliseconds"])
                    or gate and extra["vision_body_calls"] != cached["vision_encoder_calls"]):
                raise ValueError("The true cache hit or visual encoder count differs from calibration")
        return pair

    def isolated(self, item):
        q, _ = tat.receive(self.panel.source, item["events"][1])
        references = []
        for action in (tat.NATIVE, tat.HIGH):
            with stock.inspect_gate(self.engine) as traces:
                row = self.engine.answer(item["image_path"], q["prompt"],
                                         **stock.input_options(item, action, "gate_reference", self.deadline))
            proof = stock.gate_payload(row, traces[0], self.engine.torch)
            self.qualify_question(item, action, row, proof, True, True)
            if proof["vision_body_calls"] != 1:
                raise ValueError("The isolated reference missed its real visual tower")
            references.append({"action": action, "request": row, "gate": proof})
        return {"references": references}

    def execute(self):
        self.phase("gpu_gates")
        receipt = {"passed": False, "items": {}}
        for uid in self.panel.gates:
            pairs = {arm: self.request(uid, arm, "gate") for arm in ARMS}
            isolated = self.request(uid, stock.REFERENCE, "gate_reference")["references"]
            refs = {r["action"]: r["request"] | r["gate"] for r in isolated}
            checks = {}
            for arm, pair in pairs.items():
                probe = pair["requests"][1]
                proof = probe["request"] | probe["gate"]
                checks[arm] = all(proof[key] == refs[grid_for(arm)][key] for key in stock.GATE_FIELDS)
            receipt["items"][uid] = checks
            save(self.run / "gpu_gates.json", receipt)
            if not all(checks.values()):
                raise RuntimeError(f"Strict stock BF16, logits, mRoPE or token identity failed: {uid}")
        receipt["passed"] = True
        save(self.run / "gpu_gates.json", receipt)
        for arm in ARMS:
            self.request(self.panel.gates[0], arm, "warmup")
        for repeat in range(REPEATS):
            for index, uid in enumerate(self.panel.items):
                start = (repeat + index) % len(ARMS)
                for arm in ARMS[start:] + ARMS[:start]:
                    self.request(uid, arm, "timing", repeat)
                self.phase("timing", repeat=repeat, done=index + 1, total=PARENTS)
        if self.journal.counts() != COUNTS:
            raise ValueError("The terminal calibration ledger did not reach the frozen census")


def worker(run):
    if Path(__file__).resolve().parents[4] != run or (run / "status.json").exists():
        raise RuntimeError("Use the fresh frozen calibration snapshot")
    digest, bundle = verify_freeze(run), panel(run)
    try:
        with stock.LOCK.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gpu = stock.GPU()
            status(run, "checking_gpu", freeze_sha256=digest)
            stock.wait_clear(gpu, owner=-1, deadline=time.time() + 20, allow_ollama_unload=False)
            journal = stock.Journal(run / "requests.sqlite")
            monitor = stock.Monitor(gpu, run / "resource.jsonl", os.getpid())
            monitor.thread.start()
            try:
                journal.put("freeze_sha256", digest, immutable=True)
                status(run, "model_loading", freeze_sha256=digest)
                engine = stock.Engine(MODEL, upstream_path=UPSTREAM)
                save(run / "runtime.json", engine.metadata)
                start = time.perf_counter()
                Study(run, bundle, read(run / "cpu_preflight.json"), engine, gpu, monitor, journal,
                      start + bundle.stage["seconds"]).execute()
                counts = journal.counts()
                if journal.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                    raise RuntimeError("The complete calibration ledger could not be checkpointed")
            finally:
                monitor.close()
                journal.close()
            status(run, "inference_complete", freeze_sha256=digest, counts=counts,
                   elapsed_post_load_s=time.perf_counter() - start)
    except BaseException as error:
        status(run, "failed", freeze_sha256=digest, error=repr(error), traceback=traceback.format_exc())
        raise


def report(run):
    digest, bundle = verify_freeze(run), panel(run)
    final = read(run / "status.json")
    if (final["stage"] != "inference_complete" or final["freeze_sha256"] != digest or final["counts"] != COUNTS
            or not read(run / "gpu_gates.json")["passed"]):
        raise ValueError("Only complete calibration outputs with exact GPU gates are in scope")
    ledger = run / "requests.sqlite"
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("The calibration journal integrity check failed")
        rows = {(uid, arm, repeat): json.loads(data) for uid, arm, repeat, data in db.execute(
            "SELECT id,arm,repeat,payload_json FROM records WHERE kind='timing'")}
    if len(rows) != COUNTS["timing"]:
        raise ValueError("The timing report does not cover every registered calibration cell")
    samples, differences = {}, {}
    for uid, item in bundle.items.items():
        results = {arm: [rows[uid, arm, rep] for rep in range(REPEATS)] for arm in ARMS}
        for cold, warm in ((COLD, WARM), (COLD_HIGH, HIGH)):
            matched = [row["requests"][1]["request"] for arm in (cold, warm) for row in results[arm]]
            if any(row[key] != matched[0][key] for row in matched for key in ("output_token_ids", "input_ids_sha256", "image_grid_thw")):
                raise ValueError(f"Same-grid warm and cold fixed-length outputs changed at {uid}/{warm}")
        samples[uid] = {"question_id": item["question_ids"][1], "donor_id": item["question_ids"][0], "by_arm": {}}
        for arm, arm_rows in results.items():
            probes = [row["requests"][1] for row in arm_rows]
            samples[uid]["by_arm"][arm] = {"phase_median_ms": {key: median(r["phase_ms"][key] for r in probes) for key in probes[0]["phase_ms"]},
                "donor_median_ms": median(row["requests"][0]["phase_ms"]["arrival_to_answer_ms"] for row in arm_rows),
                "pair_median_ms": median(row["total_wall_ms"] for row in arm_rows),
                "actual_visual_k": probes[0]["request"]["actual_keep_tokens"], "retained_bytes": arm_rows[0]["one_grid_peak_bytes"]}
        by_arm = samples[uid]["by_arm"]
        latency = {arm: r["phase_median_ms"]["arrival_to_answer_ms"] for arm, r in by_arm.items()}
        differences[uid] = {"native_miss_cost_ms": latency[COLD] - latency[WARM],
                            "high_miss_cost_ms": latency[COLD_HIGH] - latency[HIGH],
                            "warm_high_extra_cost_ms": latency[HIGH] - latency[WARM],
                            "warm_high_minus_cold_native_ms": latency[HIGH] - latency[COLD],
                            "cold_high_extra_cost_ms": latency[COLD_HIGH] - latency[COLD]}
    report = run / "analysis/report.json"
    if report.exists():
        raise FileExistsError(report)
    save(report, {"freeze_sha256": digest, "ledger_sha256": sha(ledger), "parents": len(samples), "fixed_tokens": 16,
                  "mean_paired_costs_ms": {key: mean(row[key] for row in differences.values()) for key in next(iter(differences.values()))},
                  "mean_phase_ms_by_arm": {arm: {key: mean(row["by_arm"][arm]["phase_median_ms"][key] for row in samples.values())
                        for key in next(iter(samples.values()))["by_arm"][arm]["phase_median_ms"]} for arm in ARMS},
                  "paired_costs_ms": differences, "samples": samples})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "worker", "report"))
    parser.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    result = {"prepare": prepare, "worker": worker, "report": report}[args.mode](args.run_dir.resolve())
    if result is not None:
        print(result, flush=True)
