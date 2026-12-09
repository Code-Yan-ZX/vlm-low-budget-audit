"""Run the frozen six-question TAT-DQA causal visual-cache comparison."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing, contextmanager, nullcontext
from hashlib import sha256
from importlib import import_module
import fcntl
import json
import os
from pathlib import Path
import shutil
import sqlite3
from statistics import mean, median
import sys
import time
import traceback
from types import SimpleNamespace

from scripts.rres_budget_replay import pair_worker as stock
from scripts.rres_budget_replay import sequential_arrival
from scripts.rres_budget_replay.shared_cache import PairVisualCache, rgb_signature
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, status, verify_freeze


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/rres_budget_replay"
INPUT = OUTPUT / "cpu_tatdqa_six_question_sessions_20261203"
INPUT_PIN = "8aaa089513865aea6d93f603c90f4d870f7c6c1093ec4163ff8281d3ba106dbf"
STOCK = OUTPUT / "sequential_arrival_20261203"
STOCK_PIN = "8181565cf8bc626155165353c1cf85aa9abe3736dfde5cbb6c87c2ab342e9d90"
RUN = OUTPUT / "tatdqa_six_question_vision_20261203"
PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")
SCORE = "scripts.rres_budget_replay.tatdqa_six_question_score"
SCORE_PROTOCOL = OUTPUT / "cpu_tatdqa_six_question_score_20261203"
SCORE_PIN = "3b79b4a2106eed7addfffc45cd709cbae78d1865f6416c890af6a5c0750d1d92"
BASELINE, REUSE = ARMS = sequential_arrival.ARMS
NATIVE, HIGH = stock.NATIVE, stock.HIGH
QUESTIONS = 6
TIMING_REPEATS = 2
COUNTS = {"gate": 8, "gate_reference": 4, "warmup": 2, "timing": 48, "qa": 80}


class OneGridVisionCache(PairVisualCache):
    """Keep one visual grid and extend the stock pair cache to six serial requests."""

    def __enter__(self):
        result = super().__enter__()
        self.delivered = 0
        return result

    def clear(self):
        self.entries.clear()

    @property
    def retained_bytes(self):
        return sum(tensor.numel() * tensor.element_size() for tensor in self.entries.values())

    @contextmanager
    def request(self, *, keep_for_next):
        if self.delivered >= QUESTIONS or self.request_open:
            raise RuntimeError("The one-grid cache is limited to six serial requests")
        self.delivered += 1
        self.requests = 0
        with super().request(keep_for_next=keep_for_next) as trace:
            yield trace
        if len(self.entries) > 1:
            raise ValueError("The visual cache retained more than one grid")


def cache_backend(name):
    if name == "vision":
        return OneGridVisionCache, stock.inspect_gate, stock.gate_payload, stock.GATE_FIELDS
    module, separator, attr = name.partition(":")
    if not separator or not module.startswith("scripts.rres_budget_replay.") or not attr:
        raise ValueError("A custom cache backend needs a local module and an explicit factory")
    backend = import_module(module)
    return getattr(backend, attr), backend.inspect_gate, backend.gate_payload, backend.GATE_FIELDS


def receive(root, event):
    q, desired = sequential_arrival.arrival(root, event)
    return {**q, "prompt": import_module(SCORE).prompt_for(q["question"])}, desired


def schedules(items):
    by_group = {key: sorted((row for row in items.values() if row["stratum"] == key),
                            key=lambda row: (row["rank_sha256"], row["chronology"]))
                for key in ("mixed", "all_high", "all_native")}
    mixed = by_group["mixed"]
    gates = [next(row["id"] for row in mixed if row["chronology"] == "native_first"),
             next(row["id"] for row in mixed if row["chronology"] == "high_first" and row["parent"] != mixed[0]["parent"]),
             by_group["all_high"][0]["id"], by_group["all_native"][0]["id"]]
    timing = [row["id"] for row in (*mixed[:8], *by_group["all_high"][:2], *by_group["all_native"][:2])]
    qa = [row["id"] for row in sorted(items.values(), key=lambda r: (r["rank_sha256"], r["chronology"]))]
    return {"gates": gates, "timing": timing, "qa": qa}


def processor_receipt(items, source, prior):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    import torch
    from qwen_vl_utils import process_vision_info, smart_resize
    from transformers import AutoProcessor

    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    image_token = read(MODEL / "config.json")["image_token_id"]
    proofs = {}
    for parent, item in {row["parent"]: row for row in items.values()}.items():
        image = Path(item["image_path"])
        if sha(image) != item["image_sha256"] or stock.stock_geometry(item["source_wh"], smart_resize) != item["geometry"]:
            raise ValueError(f"The author page or stock budget changed: {parent}")
        proof = {}
        for event in item["events"]:
            q, _ = receive(source, event)
            for action, geo in item["geometry"].items():
                pixels = geo["pixels"]
                messages = [[{"role": "user", "content": [
                    {"type": "image", "image": "file://" + str(image), "min_pixels": pixels, "max_pixels": pixels},
                    {"type": "text", "text": q["prompt"]},
                ]}]]
                rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                rasters, videos = process_vision_info(messages)
                if not rasters or len(rasters) != 1 or videos:
                    raise ValueError(f"Expected one stock document raster: {q['id']}/{action}")
                packet = processor(text=rendered, images=rasters, videos=videos, padding=True, return_tensors="pt")
                packed = packet.pixel_values
                rgb = sha256(f"{rasters[0].width}x{rasters[0].height} RGB\0".encode() + rasters[0].tobytes()).hexdigest()
                witness = {"rgb_sha256": rgb_signature(rasters[0]), "packed_sha256": stock.tensor_sha(packed, torch)}
                expected = prior[parent][action]
                if (packet.image_grid_thw.tolist() != [geo["grid"]]
                        or int(packet.input_ids.eq(image_token).sum()) != geo["tokens"] or packed.shape[0] != 4 * geo["tokens"]
                        or rgb != expected["rgb_sha256"] or witness["packed_sha256"] != expected["packed_sha256"]
                        or proof.setdefault(action, witness) != witness):
                    raise ValueError(f"The suffix or processor changed native visual evidence: {q['id']}/{action}")
        proofs[parent] = proof
    if len(proofs) != 24 or torch.cuda.is_initialized():
        raise ValueError("The complete native preparation must run on CPU with 24 distinct pages")
    return {"verified": True, "cpu_packets": QUESTIONS * len(proofs) * 2, "gpu_requests": 0,
            "inputs": {uid: proofs[item["parent"]] for uid, item in items.items()}}


def prepare(run, mode):
    if run.exists():
        raise FileExistsError(run)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if verify_freeze(INPUT) != INPUT_PIN or verify_freeze(STOCK) != STOCK_PIN or verify_freeze(SCORE_PROTOCOL) != SCORE_PIN:
        raise ValueError("The registered author-question, stock runtime or scoring freeze changed")
    cache_backend(mode)
    prompt_code = Path(import_module(SCORE).__file__)
    if sha(prompt_code) != sha(SCORE_PROTOCOL / prompt_code.name):
        raise ValueError("The prompt implementation differs from the frozen scoring protocol")
    source = read(INPUT / "manifest.json")
    items = {uid: {**item, "dataset": "TATDQA_DEV"} for uid, item in source["items"].items()}
    schedule = schedules(items)
    receipts = processor_receipt(items, INPUT, read(INPUT / "cpu_preflight.json")["inputs"])
    snapshot = run / "snapshot/Qwen_vl"
    shutil.copytree(STOCK / "snapshot/Qwen_vl", snapshot, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    package = snapshot / "scripts/rres_budget_replay"
    sources = [Path(__file__), prompt_code]
    if mode != "vision":
        sources.append(Path(import_module(mode.partition(":")[0]).__file__))
    for code in sources:
        shutil.copy2(code, package / code.name)
    note = run / "snapshot/navigation/RESEARCH_CURRENT.md"
    note.parent.mkdir()
    shutil.copy2(ROOT.parent / "docs/RESEARCH_CURRENT.md", note)
    save(run / "manifest.json", {"items": items, "source_dir": str(INPUT), **schedule})
    save(run / "cpu_preflight.json", receipts)
    save(run / "stage.json", {"study_kind": "tatdqa_six_question_native_cache_pilot", "training": False,
                              "seconds": 1500, "expected_counts": COUNTS, "cache_mode": mode,
                              "source_freeze_sha256": INPUT_PIN, "stock_runtime_freeze_sha256": STOCK_PIN,
                              "scoring_protocol_sha256": SCORE_PIN,
                              "release": "Always one image and standalone question. Check incoming event bytes, generate and synchronize before reading the next event.",
                              "selection": "All 40 frozen page-order sessions for natural QA. Fixed-16 timing uses the first four ranked mixed parents in both orders and two ranked parents from each same-grid group.",
                              "terminology": "All QA sessions use distinct authentic author questions and the identical frozen answer/scale suffix. Four prespecified pilot page-order sessions are also used in fixed-length identity gates."})
    pins = [row for row in read(STOCK / "freeze.json")["files"] if
            Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in row["path"]]
    files = {INPUT / "freeze.json", INPUT / "manifest.json", INPUT / "targets_private.json", STOCK / "freeze.json", note,
             SCORE_PROTOCOL / "freeze.json",
             *run.glob("*.json"), *(path for path in snapshot.rglob("*") if path.is_file()),
             *(Path(item["image_path"]) for item in items.values())}
    save(run / "freeze.json", {"files": pins + [{"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
                                              for path in sorted(files)]})
    panel(run)
    return verify_freeze(run)


def panel(run):
    data, stage = read(run / "manifest.json"), read(run / "stage.json")
    items = data["items"]
    source = Path(data.pop("source_dir"))
    counts = Counter(item["stratum"] for item in items.values())
    if (len({row["parent"] for row in items.values()}) != 24 or counts != {"mixed": 32, "all_native": 4, "all_high": 4}
            or len(data["gates"]) != 4 or len(data["timing"]) != 12 or len(data["qa"]) != 40
            or {key: data[key] for key in ("gates", "timing", "qa")} != schedules(items)
            or any(len(row["events"]) != QUESTIONS or row["distinct_question_strings"] != QUESTIONS for row in items.values())
            or stage["training"] or stage["expected_counts"] != COUNTS or stage["source_freeze_sha256"] != INPUT_PIN
            or stage["scoring_protocol_sha256"] != SCORE_PIN):
        raise ValueError("The bounded 24-page and 40-chronology protocol changed")
    return SimpleNamespace(**data, stage=stage, source=source)


def chosen_action(arm, retained, desired):
    return HIGH if arm == REUSE and retained == HIGH else desired


def session(engine, source, item, arm, kind, deadline, factory=OneGridVisionCache, clock=time.perf_counter, reader=receive):
    engine._sync()
    started = clock()
    requests, retained = [], None
    with factory(engine) as cache:
        for index, event in enumerate(item["events"]):
            arrived = clock()
            q, desired = reader(source, event)
            action = chosen_action(arm, retained, desired)
            grid = item["geometry"][action]["grid"]
            incoming_bytes = cache.retained_bytes
            if retained is not None and item["geometry"][retained]["grid"] != grid:
                cache.clear()
            keep = index + 1 < len(item["events"])
            with cache.request(keep_for_next=keep) as trace:
                result = engine.answer(item["image_path"], q["prompt"], **stock.input_options(item, action, kind, deadline))
            engine._sync()
            answered = clock()
            if result["status"] != "complete" or result["deadline_exceeded_on_return"] or bool(cache.retained_bytes) != keep:
                raise ValueError("An answer did not complete on the frozen one-grid runtime")
            requests.append({"position": index + 1, "question_id": q["id"], "requested_action": desired, "action": action,
                             "cache_mode": "vision" if factory is OneGridVisionCache else factory.__name__,
                             "request": result, "cache": trace, "arrived_with_cached_bytes": incoming_bytes,
                             "retained_bytes": cache.retained_bytes, "arrival_seconds": arrived - started,
                             "answer_ready_seconds": answered - started, "arrival_to_answer_seconds": answered - arrived})
            retained = action
        peak = cache.peak_bytes
    engine._sync()
    return {"requests": requests, "chronology": item["chronology"], "pair_elapsed_seconds": clock() - started,
            "peak_cached_bytes": peak, "vision_encoder_calls": sum(entry["cache"]["vision_encoder_calls"] for entry in requests),
            "peak_allocated_bytes": max(entry["request"]["peak_allocated_bytes"] for entry in requests)}


class Study(stock.Study):
    def paired(self, item, arm, kind):
        factory, inspect_gate, gate_payload, _ = cache_backend(self.panel.stage["cache_mode"])
        gate = kind == "gate"
        with (inspect_gate(self.engine) if gate else nullcontext([])) as traces:
            result = session(self.engine, self.panel.source, item, arm, kind, self.deadline, factory)
        previous_ready, prior_action = 0, None
        for index, entry in enumerate(result["requests"]):
            action, raw, cached = entry["action"], entry["request"], entry["cache"]
            if not previous_ready <= entry["arrival_seconds"] < entry["answer_ready_seconds"] <= result["pair_elapsed_seconds"]:
                raise ValueError("A later author question was delivered before its predecessor returned")
            previous_ready = entry["answer_ready_seconds"]
            expected_hit = prior_action is not None and item["geometry"][prior_action]["grid"] == item["geometry"][action]["grid"]
            prior_action = action
            extra = gate_payload(raw, traces[index], self.engine.torch) if gate else {}
            if gate:
                entry["gate"] = extra
            self.qualify_question(item, action, raw, cached | extra, gate, kind != "qa")
            if (cached["cache_hit"] != expected_hit or cached["vision_encoder_calls"] != int(not expected_hit)
                    or cached["vision_encoder_calls"] != int("vision_encoder" in raw["stage_milliseconds"])
                    or gate and extra["vision_body_calls"] != cached["vision_encoder_calls"]):
                raise ValueError("Actual visual work disagrees with the one-grid cache transition")
            if kind == "qa":
                rendered = raw["rendered_prompt"]
                if len(rendered) != 1 or raw["prompt"] not in rendered[0]:
                    raise ValueError("The final answer ledger lost the exact rendered author prompt")
                raw["rendered_prompt_batch"] = rendered
                raw["rendered_prompt"] = rendered[0]
        return result

    def isolated(self, item):
        # All gate sessions return before this offline uncached reference is collected.
        requests = [receive(self.panel.source, event) for event in item["events"]]
        reference = {}
        for arm in ARMS:
            retained = None
            for q, desired in requests:
                action = chosen_action(arm, retained, desired)
                reference[q["id"], action] = q["prompt"]
                retained = action
        records = []
        for (qid, action), prompt in reference.items():
            with stock.inspect_gate(self.engine) as traces:
                raw = self.engine.answer(item["image_path"], prompt,
                                         **stock.input_options(item, action, "gate_reference", self.deadline))
            (trace,) = traces
            proof = stock.gate_payload(raw, trace, self.engine.torch)
            self.qualify_question(item, action, raw, proof, True, True)
            if proof["vision_body_calls"] != 1:
                raise ValueError("Each independent stock reference must encode the whole grid once")
            records.append({"question_id": qid, "action": action, "request": raw, "gate": proof})
        return {"references": records}

    def gates(self):
        _, _, _, fields = cache_backend(self.panel.stage["cache_mode"])
        receipt = {"passed": False, "items": {}, "cache_mode": self.panel.stage["cache_mode"]}
        for uid in self.panel.gates:
            before = self.engine.model.model.get_image_features, self.engine.process_vision_info
            arms = {arm: self.request(uid, arm, "gate") for arm in ARMS}
            isolated = self.request(uid, stock.REFERENCE, "gate_reference")["references"]
            clean = {(entry["question_id"], entry["action"]): entry["request"] | entry["gate"] for entry in isolated}
            after = self.engine.model.model.get_image_features, self.engine.process_vision_info
            checks = {"methods_restored": before == after, "first_action_equal": len({row["requests"][0]["action"] for row in arms.values()}) == 1,
                      "first_retention_equal": len({row["requests"][0]["retained_bytes"] for row in arms.values()}) == 1}
            for arm, row in arms.items():
                checks[arm] = all((entry["request"] | entry["gate"])[key] == clean[entry["question_id"], entry["action"]][key]
                                  for entry in row["requests"] for key in fields)
            receipt["items"][uid] = {"checks": checks, "cold_stock_references": len(isolated),
                                     "vision_calls": {arm: row["vision_encoder_calls"] for arm, row in arms.items()}}
            save(self.run / "gpu_gates.json", receipt)
            if not all(checks.values()):
                raise RuntimeError(f"Real stock BF16 and independent-language identity failed: {uid}")
        receipt["passed"] = True
        save(self.run / "gpu_gates.json", receipt)

    def execute(self):
        self.phase("gpu_gates")
        self.gates()
        for arm in ARMS:
            self.request(self.panel.timing[0], arm, "warmup")
        for kind, rows, repeats in (("timing", self.panel.timing, TIMING_REPEATS), ("qa", self.panel.qa, 1)):
            for repeat in range(repeats):
                for index, uid in enumerate(rows):
                    for arm in ARMS if (index + repeat) % 2 == 0 else ARMS[::-1]:
                        self.request(uid, arm, kind, repeat)
                    self.phase(kind, repeat=repeat, done=index + 1, total=len(rows))
        if self.journal.counts() != COUNTS:
            raise RuntimeError("The actual session counts differ from the complete frozen scope")


def worker(run):
    if Path(__file__).resolve().parents[4] != run or (run / "status.json").exists():
        raise RuntimeError("Start the GPU worker from its new frozen snapshot with no previous attempt")
    digest, bundle = verify_freeze(run), panel(run)
    import_module(SCORE)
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
                    raise RuntimeError("The complete ledger WAL could not be checkpointed")
            finally:
                monitor.close()
                journal.close()
            status(run, "inference_complete", counts=counts, elapsed_post_load_s=time.perf_counter() - start,
                   freeze_sha256=digest)
    except BaseException as error:
        status(run, "failed", error=repr(error), traceback=traceback.format_exc(), freeze_sha256=digest)
        raise


def report(run):
    digest, bundle = verify_freeze(run), panel(run)
    end = read(run / "status.json")
    if (end["stage"] != "inference_complete" or end["counts"] != COUNTS or end["freeze_sha256"] != digest
            or not read(run / "gpu_gates.json")["passed"]):
        raise ValueError("The complete unchanged GPU phase and gates are required before analysis")
    ledger = run / "requests.sqlite"
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("The terminal SQLite ledger failed its integrity check")
        rows = {(kind, uid, repeat, arm): json.loads(raw) for kind, uid, repeat, arm, raw in db.execute(
            "SELECT kind,id,repeat,arm,payload_json FROM records WHERE kind IN ('qa','timing')")}
    output = {"freeze_sha256": digest, "ledger_sha256": sha(ledger), "cache_mode": bundle.stage["cache_mode"], "groups": {}}
    groups = {"mixed_high_first": [], "mixed_native_first": [], "all_high": [], "all_native": []}
    for uid in bundle.qa:
        item = bundle.items[uid]
        group = "mixed_" + item["chronology"] if item["stratum"] == "mixed" else item["stratum"]
        groups[group].append(uid)
    for group, ids in groups.items():
        comparisons = []
        for kind, repeats in (("qa", 1), ("timing", TIMING_REPEATS)):
            for uid in (ids if kind == "qa" else [uid for uid in ids if uid in bundle.timing]):
                for repeat in range(repeats):
                    left, right = (rows[kind, uid, repeat, arm] for arm in ARMS)
                    for index, (a, b) in enumerate(zip(left["requests"], right["requests"], strict=True)):
                        if (a["question_id"] != b["question_id"] or a["requested_action"] != b["requested_action"]
                                or index == 0 and a["retained_bytes"] != b["retained_bytes"]
                                or a["action"] == b["action"] and any(a["request"][key] != b["request"][key]
                                    for key in ("text", "output_token_ids", "input_ids_sha256", "image_grid_thw"))):
                            raise ValueError(f"A matched-stock response or arrival changed: {uid}/{index + 1}")
                    if kind == "timing":
                        comparisons.append((left, right))
        by_arm = {}
        for arm, samples in zip(ARMS, zip(*comparisons, strict=True), strict=True):
            requests = [entry for row in samples for entry in row["requests"]]
            by_arm[arm] = {"fixed_16_sessions": len(samples),
                           "session_median_ms": median(row["pair_elapsed_seconds"] * 1000 for row in samples),
                           "first_answer_median_ms": median(row["requests"][0]["arrival_to_answer_seconds"] * 1000 for row in samples),
                           "later_answer_median_ms": median(entry["arrival_to_answer_seconds"] * 1000 for entry in requests if entry["position"] > 1),
                           "vision_calls": sum(row["vision_encoder_calls"] for row in samples),
                           "vision_mean_ms_per_request": mean(entry["request"]["stage_milliseconds"].get("vision_encoder", 0) for entry in requests),
                           "mean_actual_visual_tokens": mean(entry["request"]["actual_keep_tokens"] for entry in requests),
                           "max_retained_cache_bytes": max(row["peak_cached_bytes"] for row in samples),
                           "max_allocated_model_bytes": max(row["peak_allocated_bytes"] for row in samples)}
        output["groups"][group] = {"by_arm": by_arm, "qa_sessions_per_arm": len(ids),
                                   "timing_pair_median_ratio": median(b["pair_elapsed_seconds"] / a["pair_elapsed_seconds"]
                                                                       for a, b in comparisons)}
    target = run / "analysis/cost_report.json"
    if target.exists():
        raise FileExistsError(target)
    save(target, output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "worker", "report"))
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--cache-backend", default="vision")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.mode == "prepare":
        print(prepare(run, args.cache_backend), flush=True)
    else:
        (worker if args.mode == "worker" else report)(run)
