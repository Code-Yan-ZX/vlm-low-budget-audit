"""Frozen two-question R-res experiment with sequential prompt delivery."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing, nullcontext
from hashlib import sha256
import json
import fcntl
import os
from pathlib import Path
import shutil
import sqlite3
import time
import traceback
from types import SimpleNamespace

from PIL import Image

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_budget_replay import pair_worker as stock
from scripts.rres_budget_replay.shared_cache import PairVisualCache
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze


SOURCE = Path(__file__).resolve().parents[2]
RUN = SOURCE / "outputs/rres_budget_replay/sequential_arrival_20261203"
PRIOR = ROOT / "Qwen_vl/outputs/rres_budget_replay/shared_pair_20261127_v2"
PRIOR_FREEZE = "08edef5228456c7d5b9fac277009d57061a90785a1799d728f4bfd4542e6dfb6"
BASELINE, REUSE = ARMS = ("per_question_same_grid_cache", "reuse_existing_high")
NATIVE, HIGH = stock.NATIVE, stock.HIGH
SESSION_COUNT = 28
EXPECTED = {"gate": 8, "gate_reference": 4, "warmup": 2, "timing": 4 * SESSION_COUNT,
            "qa": 2 * SESSION_COUNT}
UNSHARED_FIELDS = ("text", "raw_generated_ids", "output_token_ids", "input_ids_sha256", "image_grid_thw",
                   "runtime", "rendered_prompt")


def source_rows():
    if verify_freeze(PRIOR) != PRIOR_FREEZE:
        raise ValueError("The previously prepared stock pair panel changed")
    panel = stock.Panel(PRIOR)
    selected = {label: [uid for uid in panel.timing if panel.items[uid]["stratum"] == label]
                for label in ("mixed", "both_readout", "both_native")}
    if {label: len(uids) for label, uids in selected.items()} != {"mixed": 12, "both_readout": 2, "both_native": 2}:
        raise ValueError("The frozen timing panel no longer supplies twelve mixed original parents")
    qa = [*selected["mixed"], selected["both_readout"][0], selected["both_native"][0]]
    chosen = {uid: panel.items[uid] for uid in (*panel.gates, *qa)}
    return chosen, panel.gates, qa


def prepare(run):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    source, gates, qa = source_rows()
    cpu = stock.Panel.preflight(SimpleNamespace(items=source, gates=gates))
    prior = read(PRIOR / "cpu_preflight.json")
    if not cpu["verified"] or any(prior["inputs"][uid] != proof for uid, proof in cpu["inputs"].items()):
        raise ValueError("The native stock CPU inputs no longer reproduce the frozen prior")
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("Preparing the panel must remain on CPU")
    run.mkdir(exist_ok=False)
    sessions, gate_ids, qa_ids = {}, [], []
    targets = read(PRIOR / "data/targets_private.json")["targets"]
    target_rows = {}
    for parent, item in source.items():
        is_gate = parent in gates
        for order in ((0,) if is_gate else (0, 1)):
            uid = f"{parent}/arrival-{order}"
            folder = run / "events" / sha256(uid.encode()).hexdigest()[:16]
            events = []
            questions = item["questions"] if order == 0 else item["questions"][::-1]
            for index, question in enumerate(questions):
                path = folder / f"{index}.json"
                save(path, question)
                events.append({"path": str(path.relative_to(run)), "sha256": sha(path)})
                if not is_gate:
                    target_rows[question["id"]] = targets[question["id"]]
            sessions[uid] = {**{key: value for key, value in item.items() if key != "questions"},
                             "id": uid, "events": events, "order": order}
            (gate_ids if is_gate else qa_ids).append(uid)
    save(run / "manifest.json", {"items": sessions, "gates": gate_ids, "qa": qa_ids})
    save(run / "cpu_preflight.json", {"inputs": {uid: cpu["inputs"][item["parent"]] for uid, item in sessions.items()},
                                     "exact_prior_packets": True, "parents": len(source), "gpu_requests": 0})
    save(run / "targets_private.json", target_rows)
    save(run / "stage.json", {
        "seconds": 720, "expected_counts": EXPECTED, "training": False,
        "source_freeze_sha256": PRIOR_FREEZE,
        "primary": "Second arrival to answer at fixed 16 tokens when the first question used +18% and the second wants native R-res.",
        "scope": "Previously exposed authentic TextVQA questions. Each arm holds the same first-grid feature until the second prompt is released, with no artificial arrival delay. A second natively low question may reuse an existing distinct high grid in the candidate arm. Language requests remain independent.",
        "costs": "Whole-session wall clocks and model-phase fields include input handling, processing, cache lookup, generation and synchronization. Record first answer, second arrival to answer, actual visual calls, transient model memory and retained cache bytes.",
        "arrival_integrity": "Each event is stored separately. Its checksum is bound by the enclosing frozen manifest and verified only when delivered. The worker does not read second-event bytes while preparing or answering the first event.",
    })
    old_snapshot = PRIOR / "snapshot/Qwen_vl"
    snapshot = run / "snapshot/Qwen_vl"
    shutil.copytree(old_snapshot, snapshot)
    source_file = Path(shutil.copy2(__file__, snapshot / "scripts/rres_budget_replay"))
    navigation = run / "snapshot/navigation/RESEARCH_CURRENT.md"
    navigation.parent.mkdir()
    shutil.copy2(SOURCE.parent / "docs/RESEARCH_CURRENT.md", navigation)
    dependencies = [row for row in read(PRIOR / "freeze.json")["files"] if
                    Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
                    or "/site-packages/" in row["path"]]
    if not any(row.get("verified_weight_stat") for row in dependencies):
        raise ValueError("The immutable model shard receipts are missing from the earlier freeze")
    paths = {source_file, navigation, PRIOR / "freeze.json", *run.glob("*.json"),
             *(Path(item["image_path"]) for item in sessions.values()),
             *(path for path in snapshot.rglob("*") if path.is_file())}
    save(run / "freeze.json", {"files": dependencies + [{"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
                                                     for path in sorted(paths)]})
    return verify_freeze(run)


def panel(run):
    data = read(run / "manifest.json")
    stage = read(run / "stage.json")
    items = data["items"]
    if (stage["expected_counts"] != EXPECTED or stage["training"] or stage["source_freeze_sha256"] != PRIOR_FREEZE
            or len(data["gates"]) != 4 or len(set(data["qa"])) != SESSION_COUNT
            or len(items) != 4 + SESSION_COUNT or set(items) != set(data["gates"] + data["qa"])
            or any(len(item["events"]) != 2 for item in items.values())):
        raise ValueError("The bounded sequential arrival panel changed")
    return SimpleNamespace(**data, stage=stage)


def arrival(run, event):
    path = run / event["path"]
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != event["sha256"]:
        raise ValueError(f"The delivered event differs from the frozen question: {path}")
    q = json.loads(raw)
    route = HIGH if stock.question_hints(q["question"])["text_readout"] else NATIVE
    if route != q["stock_action"]:
        raise ValueError("The stock route for this delivered question changed")
    return q, route


def routed(arm, first, desired, geometry):
    if arm == REUSE and first == HIGH and desired == NATIVE and geometry[HIGH]["grid"] != geometry[NATIVE]["grid"]:
        return HIGH
    return desired


def sequential(engine, run, item, arm, kind, deadline, clock=time.perf_counter, receive=arrival):
    """Release each frozen event inside its own request clock."""
    engine._sync()
    started = clock()
    results, first, held_bytes = [], None, 0
    with PairVisualCache(engine) as visual:
        for event in item["events"]:
            arrived = clock()
            q, desired = receive(run, event)
            action = routed(arm, first, desired, item["geometry"])
            initial = first is None
            if initial:
                with Image.open(item["image_path"]) as image:
                    size = list(image.size)
                if size != item["source_wh"] or stock.stock_geometry(size, engine.smart_resize) != item["geometry"]:
                    raise ValueError("The online stock geometry changed")
            elif item["geometry"][first]["grid"] != item["geometry"][action]["grid"]:
                visual.entries.clear()
            with visual.request(keep_for_next=initial) as trace:
                result = engine.answer(item["image_path"], q["prompt"], **stock.input_options(item, action, kind, deadline))
            engine._sync()
            answered = clock()
            if result["status"] != "complete" or result["deadline_exceeded_on_return"]:
                raise RuntimeError("A sequential question failed before returning its answer")
            if initial:
                first = action
                if len(visual.entries) != 1 or visual.peak_bytes != trace["embedding_bytes"]:
                    raise ValueError("The first-grid cache was not populated before releasing the second event")
                held_bytes = visual.peak_bytes
            results.append({"request": result, "cache": trace, "question_id": q["id"], "requested_action": desired,
                            "action": action, "arrival_seconds": arrived - started, "answer_ready_seconds": answered - started,
                            "arrival_to_answer_seconds": answered - arrived})
    engine._sync()
    return {"requests": results, "pair_elapsed_seconds": clock() - started, "peak_cached_bytes": held_bytes,
            "vision_encoder_calls": sum(entry["cache"]["vision_encoder_calls"] for entry in results),
            "peak_allocated_bytes": max(entry["request"]["peak_allocated_bytes"] for entry in results)}


class Study(stock.Study):
    def paired(self, item, arm, kind):
        gate = kind == "gate"
        context = stock.inspect_gate(self.engine) if gate else nullcontext([])
        with context as traces:
            pair = sequential(self.engine, self.run, item, arm, kind, self.deadline)
        first, second = pair["requests"]
        if first["action"] != first["requested_action"] or not (
                0 <= first["arrival_seconds"] < first["answer_ready_seconds"] <= second["arrival_seconds"]
                < second["answer_ready_seconds"] <= pair["pair_elapsed_seconds"]):
            raise ValueError("Arrival and answer readiness violate the causal boundary")
        same = item["geometry"][first["action"]]["grid"] == item["geometry"][second["action"]]["grid"]
        if pair["vision_encoder_calls"] != 2 - int(same):
            raise ValueError("Unexpected real vision encoder count after the second route")
        for index, entry in enumerate(pair["requests"]):
            cached, raw = entry["cache"], entry["request"]
            extra = stock.gate_payload(raw, traces[index], self.engine.torch) if gate else {}
            if gate:
                entry["gate"] = extra
            self.qualify_question(item, entry["action"], raw, cached | extra, gate, kind != "qa")
            if (cached["cache_hit"] != (index == 1 and same)
                    or cached["vision_encoder_calls"] != int("vision_encoder" in raw["stage_milliseconds"])
                    or gate and extra["vision_body_calls"] != cached["vision_encoder_calls"]):
                raise ValueError("The actual vision path disagrees with the cache witness")
        return pair

    def isolated(self, item):
        # The offline fixed-length identity reference follows both measured gate sessions.
        questions = [arrival(self.run, event)[0] for event in item["events"]]
        return super().isolated(item | {"questions": questions})

    def gates(self):
        receipt = {"passed": False, "items": {}}
        for uid in self.panel.gates:
            before = self.engine.model.model.get_image_features, self.engine.process_vision_info
            sessions = {arm: self.request(uid, arm, "gate") for arm in ARMS}
            refs = self.request(uid, stock.REFERENCE, "gate_reference")["references"]
            reference = {(entry["question_id"], entry["action"]): entry["request"] | entry["gate"] for entry in refs}
            after = self.engine.model.model.get_image_features, self.engine.process_vision_info
            checks = {"methods_restored": before == after,
                      "same_first_cache_bytes": len({row["peak_cached_bytes"] for row in sessions.values()}) == 1}
            for arm, row in sessions.items():
                checks[arm] = all((entry["request"] | entry["gate"])[key] == reference[entry["question_id"], entry["action"]][key]
                                  for entry in row["requests"] for key in stock.GATE_FIELDS)
            receipt["items"][uid] = {"checks": checks, "vision_calls": {arm: row["vision_encoder_calls"] for arm, row in sessions.items()}}
            save(self.run / "gpu_gates.json", receipt)
            if not all(checks.values()):
                raise RuntimeError(f"The frozen stock BF16, logits, language or lifetime gate failed: {uid}")
        receipt["passed"] = True
        save(self.run / "gpu_gates.json", receipt)

    def execute(self):
        self.phase("gpu_gates")
        self.gates()
        for arm in ARMS:
            self.request(self.panel.qa[0], arm, "warmup")
        for kind, repeats in (("timing", 2), ("qa", 1)):
            for repeat in range(repeats):
                for index, uid in enumerate(self.panel.qa):
                    for arm in ARMS if (index + repeat) % 2 == 0 else ARMS[::-1]:
                        self.request(uid, arm, kind, repeat)
                    self.phase(kind, repeat=repeat, done=index + 1, total=SESSION_COUNT)
        if self.journal.counts() != EXPECTED:
            raise ValueError("The completed ledger differs from the frozen census")


def worker(run):
    if run != Path(__file__).resolve().parents[4] or (run / "status.json").exists():
        raise RuntimeError("Run the GPU worker from its fresh frozen snapshot only")
    digest = verify_freeze(run)
    bundle = panel(run)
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
                started = time.perf_counter()
                Study(run, bundle, read(run / "cpu_preflight.json"), engine, gpu, monitor, journal,
                      started + bundle.stage["seconds"]).execute()
                status(run, "inference_complete", freeze_sha256=digest, counts=journal.counts(),
                       elapsed_post_load_s=time.perf_counter() - started)
            finally:
                monitor.close()
                journal.close()
    except BaseException as error:
        status(run, "failed", freeze_sha256=digest, error=repr(error), traceback=traceback.format_exc())
        raise


def report(run):
    from statistics import mean

    digest, bundle = verify_freeze(run), panel(run)
    terminal = read(run / "status.json")
    if (terminal["stage"] != "inference_complete" or terminal["freeze_sha256"] != digest
            or terminal["counts"] != EXPECTED or not read(run / "gpu_gates.json")["passed"]):
        raise ValueError("The complete frozen sequential experiment and gates are required")
    ledger = run / "requests.sqlite"
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True)) as db:
        metadata = db.execute("SELECT value FROM metadata WHERE key='freeze_sha256'").fetchone()
        if metadata is None or json.loads(metadata[0]) != digest or db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("The ledger does not belong to the complete run")
        counts = dict(db.execute("SELECT kind,count(*) FROM records GROUP BY kind"))
        pairs = {(kind, uid, arm, repeat): json.loads(payload) for kind, uid, arm, repeat, payload in db.execute(
            "SELECT kind,id,arm,repeat,payload_json FROM records WHERE kind IN ('timing', 'qa')")}
    if counts != EXPECTED:
        raise ValueError("The qualified ledger count changed")
    output = {"freeze_sha256": digest, "ledger_sha256": sha(ledger), "counts": counts, "groups": {}}
    grouped = {}
    targets, metric = read(run / "targets_private.json"), official_metrics()
    for kind, repeats in (("timing", 2), ("qa", 1)):
        for repeat in range(repeats):
            for uid in bundle.qa:
                a, b = (pairs[kind, uid, arm, repeat] for arm in ARMS)
                cold, next_request = a["requests"]
                first, second = b["requests"]
                if any((x["question_id"], x["requested_action"]) != (y["question_id"], y["requested_action"])
                       for x, y in ((cold, first), (next_request, second))):
                    raise ValueError("The replayed requests or question identities differ across arms")
                if a["peak_cached_bytes"] != b["peak_cached_bytes"]:
                    raise ValueError("The two arms held unequal first-grid cache bytes")
                group = ("high_first" if cold["requested_action"] == HIGH else "low_first") if (
                    cold["requested_action"] != next_request["requested_action"]) else bundle.items[uid]["stratum"]
                comparisons = [(cold, first)] if group == "high_first" else [(cold, first), (next_request, second)]
                if any(left["request"][key] != right["request"][key] for left, right in comparisons for key in UNSHARED_FIELDS):
                    raise ValueError(f"A matched stock answer differed at {uid}/{kind}/{repeat}")
                grouped.setdefault((kind, group), []).append((a, b))
    for (kind, group), samples in sorted(grouped.items()):
        arms = {}
        for arm, selected in zip(ARMS, zip(*samples, strict=True), strict=True):
            requests = [entry for row in selected for entry in row["requests"]]
            values = {"sessions": len(selected), "vision_encoder_calls": sum(row["vision_encoder_calls"] for row in selected),
                      "max_first_retained_bytes": max(row["peak_cached_bytes"] for row in selected),
                      "max_model_allocated_bytes": max(row["peak_allocated_bytes"] for row in selected),
                      "mean_visual_k": mean(entry["request"]["actual_keep_tokens"] for entry in requests)}
            if kind == "timing":
                values.update({"first_answer_ms": 1000 * mean(row["requests"][0]["arrival_to_answer_seconds"] for row in selected),
                               "second_answer_ms": 1000 * mean(row["requests"][1]["arrival_to_answer_seconds"] for row in selected),
                               "two_question_wall_ms": 1000 * mean(row["pair_elapsed_seconds"] for row in selected),
                               "mean_engine_ttft_ms": 1000 * mean(entry["request"]["first_token_seconds"] for entry in requests),
                               "mean_vision_ms": mean(entry["request"]["stage_milliseconds"].get("vision_encoder", 0) for entry in requests)})
            else:
                scores = [metric.score("TextVQA_VAL", entry["request"]["text"], targets[entry["question_id"]])["raw_score"]
                          for entry in requests]
                values.update({"consensus_percent": 100 * mean(scores), "second_consensus_percent": 100 * mean(scores[1::2]),
                               "truncated": sum(entry["request"]["truncated"] for entry in requests)})
            arms[arm] = values
        output["groups"].setdefault(kind, {})[group] = arms
    save(run / "analysis/report.json", output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "worker", "report"))
    parser.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    if args.mode == "prepare":
        print(prepare(args.run_dir.resolve()), flush=True)
    else:
        (worker if args.mode == "worker" else report)(args.run_dir.resolve())
