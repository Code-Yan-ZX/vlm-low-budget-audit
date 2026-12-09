"""Confirm the same-page R-res policy with a shared two-grid byte budget."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing, contextmanager, nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sqlite3
from statistics import mean, median
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

from scripts.rres_budget_replay import pair_worker as stock, tatdqa_six_question_run as pilot
from scripts.rres_budget_replay.byte_limited_vision_cache import ByteLimitedVisionCache
from scripts.rres_budget_replay.shared_cache import rgb_signature
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/rres_budget_replay"
INPUT = OUT / "cpu_tatdqa_six_question_confirmation_20261203"
INPUT_SHA = "477d6a28875da69d6762b50259c8f0f9d8514919b26e2c75d3222ef1ef8fd770"
PRIOR = OUT / "tatdqa_six_question_vision_20261203"
PRIOR_SHA = "0e727055287ca6eed247ee1e9680814f7c19da2283f76e255c7489bd5f8fcd7b"
RUN = OUT / "tatdqa_six_question_confirmation_two_grid_20261203"
ARMS = pilot.ARMS
NATIVE, HIGH = pilot.NATIVE, pilot.HIGH
BUDGET = 4 * 1024**2
NATURAL_CAP = 128
COUNTS = {"gate": 8, "gate_reference": 4, "warmup": 2, "timing": 40, "qa": 76}


def schedule(items):
    ranked = sorted(items, key=lambda uid: (items[uid]["rank_sha256"], items[uid]["chronology"]))
    mixed = [uid for uid in ranked if items[uid]["stratum"] == "mixed"]
    controls = [next(uid for uid in ranked if items[uid]["stratum"] == group)
                for group in ("all_native", "all_high")]
    gates = [mixed[1], mixed[2], *controls]
    return {"gates": gates, "timing": [*mixed[:8], *controls], "qa": ranked}


def cpu_receipts(items):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    import torch
    from qwen_vl_utils import process_vision_info, smart_resize
    from transformers import AutoProcessor

    torch.set_num_threads(2)
    proc = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    config = read(MODEL / "config.json")
    bytes_per_token = 2 * config["vision_config"]["out_hidden_size"]
    prior = read(INPUT / "cpu_preflight.json")["inputs"]
    parents = {}
    for parent, item in {item["parent"]: item for item in items.values()}.items():
        image = Path(item["image_path"])
        if sha(image) != item["image_sha256"] or stock.stock_geometry(item["source_wh"], smart_resize) != item["geometry"]:
            raise ValueError(f"The frozen page or stock resize changed: {parent}")
        question, _ = pilot.receive(INPUT, item["events"][0])
        if read(INPUT / item["events"][0]["path"])["prompt"] != question["prompt"]:
            raise ValueError("The authored question and stable answer suffix must match")
        parents[parent] = {}
        for action, geo in item["geometry"].items():
            pixels = geo["pixels"]
            messages = [[{"role": "user", "content": [
                {"type": "image", "image": "file://" + str(image), "min_pixels": pixels, "max_pixels": pixels},
                {"type": "text", "text": question["prompt"]},
            ]}]]
            rendered = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            images, videos = process_vision_info(messages)
            if not images or len(images) != 1 or videos:
                raise ValueError("The stock path must contain one original page")
            packet = proc(text=rendered, images=images, videos=videos, padding=True, return_tensors="pt")
            (rgb,) = images
            previous_rgb = sha256(f"{rgb.width}x{rgb.height} RGB\0".encode() + rgb.tobytes()).hexdigest()
            packed = stock.tensor_sha(packet.pixel_values, torch)
            if (packet.image_grid_thw.tolist() != [geo["grid"]] or int(packet.input_ids.eq(config["image_token_id"]).sum()) != geo["tokens"]
                    or packed != prior[parent][action]["packed_sha256"] or previous_rgb != prior[parent][action]["rgb_sha256"]):
                raise ValueError(f"The two confirmation grid receipts changed: {parent}/{action}")
            parents[parent][action] = {"rgb_sha256": rgb_signature(rgb), "packed_sha256": packed,
                                       "embedding_bytes": geo["tokens"] * bytes_per_token}
        if sum(proof["embedding_bytes"] for proof in parents[parent].values()) > BUDGET:
            raise ValueError("This two-grid confirmation requires both representations to fit the equal byte budget")
    if torch.cuda.is_initialized() or len(parents) != 22:
        raise ValueError("The complete 22-page processor replay must run on CPU")
    return {"cpu_packets": 44, "bytes_per_visual_token": bytes_per_token, "gpu_requests": 0,
            "inputs": {uid: parents[item["parent"]] for uid, item in items.items()}}


def prepare(run, evaluator):
    if run.exists():
        raise FileExistsError(run)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if verify_freeze(INPUT) != INPUT_SHA or verify_freeze(PRIOR) != PRIOR_SHA:
        raise ValueError("Reserved author workload or stock runtime changed")
    evaluator_sha = verify_freeze(evaluator)
    refs = {Path(row["path"]): row["sha256"] for row in read(evaluator / "freeze.json")["files"]}
    if refs.get(INPUT / "freeze.json") != INPUT_SHA:
        raise ValueError("The evaluator was not frozen on these confirmation questions")
    items = {uid: {**{key: value for key, value in item.items() if key != "chronologies"}, "dataset": "TATDQA_DEV"}
             for uid, item in read(INPUT / "manifest.json")["items"].items()}
    proof = cpu_receipts(items)
    snapshot = run / "snapshot/Qwen_vl"
    shutil.copytree(PRIOR / "snapshot/Qwen_vl", snapshot, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    package = snapshot / "scripts/rres_budget_replay"
    for source in (Path(__file__), Path(sys.modules[ByteLimitedVisionCache.__module__].__file__)):
        shutil.copy2(source, package / source.name)
    note = run / "snapshot/navigation/RESEARCH_CURRENT.md"
    note.parent.mkdir()
    shutil.copy2(ROOT.parent / "docs/RESEARCH_CURRENT.md", note)
    save(run / "manifest.json", {"items": items, "source_dir": str(INPUT), **schedule(items)})
    save(run / "cpu_preflight.json", proof)
    save(run / "stage.json", {"training": False, "cache_mode": "vision", "residency_policy": "two_grid_equal_bytes",
                              "byte_budget": BUDGET, "max_grids": 2, "natural_cap": NATURAL_CAP,
                              "fixed_decode_tokens": 16, "seconds": 1500, "expected_counts": COUNTS,
                              "source_freeze_sha256": INPUT_SHA, "evaluator_freeze_sha256": evaluator_sha,
                              "qualified_primary": "Natural TAT-DQA EM on 22 reserved pages and paired arrival-to-first-token and response wall clocks. Fixed 16-token timing has four mixed pages in both chronologies and one control from each uniform route, two repetitions.",
                              "cache_rules": "Both arms prefer an exact requested grid, retain the same two-grid byte allowance, and admit only when they can keep existing entries. Candidate uses existing same-page high only for a requested native miss. No speculative upgrades or shared language KV. This panel's two grids always fit.",
                              "arrival_scope": "Standalone author questions arrive only after the previous answer returns. The first-token clock observes the stock stopping criterion after it has synchronized the first generated token. No transport, artificial delay, multi-page overlap or external arrival trace."})
    runtime = [row for row in read(PRIOR / "freeze.json")["files"] if Path(row["path"]).is_relative_to(MODEL)
               or Path(row["path"]).is_relative_to(UPSTREAM) or "/site-packages/" in row["path"]]
    files = {INPUT / "freeze.json", INPUT / "manifest.json", INPUT / "targets_private.json", PRIOR / "freeze.json",
             evaluator / "freeze.json", note, *run.glob("*.json"), *(f for f in snapshot.rglob("*") if f.is_file()),
             *(Path(item["image_path"]) for item in items.values())}
    save(run / "freeze.json", {"files": runtime + [{"path": str(f), "sha256": sha(f), "size": f.stat().st_size}
                                                  for f in sorted(files)]})
    panel(run)
    return verify_freeze(run)


def panel(run):
    data, stage = read(run / "manifest.json"), read(run / "stage.json")
    items = data["items"]
    if (Counter(item["stratum"] for item in items.values()) != {"mixed": 32, "all_native": 4, "all_high": 2}
            or len({item["parent"] for item in items.values()}) != 22
            or len(data["timing"]) != 10 or any(len(item["events"]) != 6 for item in items.values())
            or stage["expected_counts"] != COUNTS or stage["source_freeze_sha256"] != INPUT_SHA
            or stage["natural_cap"] != NATURAL_CAP or stage["byte_budget"] != BUDGET or stage["max_grids"] != 2
            or stage["cache_mode"] != "vision" or stage["training"]
            or {key: data[key] for key in ("gates", "timing", "qa")} != schedule(items)):
        raise ValueError("The registered two-grid confirmation census or policy changed")
    return SimpleNamespace(items=items, source=Path(data["source_dir"]), stage=stage,
                           gates=data["gates"], timing=data["timing"], qa=data["qa"])


def chosen_action(arm, desired, native_hit, high_hit):
    return HIGH if arm == ARMS[1] and desired == NATIVE and not native_hit and high_hit else desired


@contextmanager
def first_token_clock(engine, clock):
    """Witness the same synchronization already used by the stock stop criterion."""
    now = {}
    original = engine.StoppingCriteriaList

    def capture(rules):
        (rule,) = rules

        class Timed(type(rule)):
            def __call__(self, *args, **kwargs):
                stop = rule(*args, **kwargs)
                if "first_token" not in now:
                    now["first_token"] = clock()
                return stop

        return original([Timed()])

    with patch.object(engine, "StoppingCriteriaList", capture):
        yield now


def session(engine, source, item, arm, kind, deadline, proof, clock=time.perf_counter, receive=pilot.receive):
    started, entries = clock(), []
    geo = item["geometry"]
    with ByteLimitedVisionCache(engine, byte_budget=BUDGET, max_grids=2) as cache:
        for index, event in enumerate(item["events"]):
            arrival = clock()
            question, desired = receive(source, event)
            native_hit, high_hit = (cache.has_grid(geo[action]["grid"]) for action in (NATIVE, HIGH))
            action = chosen_action(arm, desired, native_hit, high_hit)
            resident = cache.retained_bytes
            hit = native_hit if action == NATIVE else high_hit
            size = proof[action]["embedding_bytes"]
            admit = hit or resident + size <= BUDGET
            keep = index < len(item["events"]) - 1
            with cache.request(keep_for_next=keep, admit=admit) as trace, first_token_clock(engine, clock) as token:
                reply = engine.answer(item["image_path"], question["prompt"], **stock.input_options(item, action, kind, deadline))
                engine._sync()
            end = clock()
            ttft = token.get("first_token")
            if (ttft is None or not arrival <= ttft <= end or trace["cache_hit"] != hit
                    or trace["embedding_bytes"] != size or not 0 <= cache.retained_bytes <= BUDGET
                    or keep and not all(cache.has_grid(geo[key]["grid"]) for key, present in ((NATIVE, native_hit), (HIGH, high_hit)) if present)
                    or not keep and cache.retained_bytes):
                raise ValueError("The observed first token, exact cache admission or residency changed")
            entries.append({"position": index + 1, "question_id": question["id"], "requested_action": desired, "action": action,
                            "cache_mode": "equal_byte_two_grid_vision", "native_hit_before": native_hit, "high_hit_before": high_hit,
                            "admit": admit, "request": reply, "cache": trace, "arrived_with_cached_bytes": resident,
                            "retained_bytes": cache.retained_bytes, "arrival_seconds": arrival - started,
                            "first_token_ready_seconds": ttft - started, "arrival_to_first_token_seconds": ttft - arrival,
                            "answer_ready_seconds": end - started, "arrival_to_answer_seconds": end - arrival})
        peak = cache.peak_bytes
    engine._sync()
    return {"requests": entries, "chronology": item["chronology"], "pair_elapsed_seconds": clock() - started,
            "peak_cached_bytes": peak, "vision_encoder_calls": sum(e["cache"]["vision_encoder_calls"] for e in entries),
            "peak_allocated_bytes": max(e["request"]["peak_allocated_bytes"] for e in entries)}


class Study(pilot.Study):
    def request(self, uid, arm, kind, repeat=0):
        # Match ledger key, generation and runtime validation on the natural cap.
        with (patch.object(stock, "NATURAL_CAP", NATURAL_CAP) if kind == "qa" else nullcontext()):
            return super().request(uid, arm, kind, repeat)

    def paired(self, item, arm, kind):
        gate = kind == "gate"
        with (stock.inspect_gate(self.engine) if gate else nullcontext([])) as traces:
            bundle = session(self.engine, self.panel.source, item, arm, kind, self.deadline,
                             self.processor["inputs"][item["id"]])
        last = 0.0
        for index, entry in enumerate(bundle["requests"]):
            raw, cached = entry["request"], entry["cache"]
            if not last <= entry["arrival_seconds"] <= entry["first_token_ready_seconds"] <= entry["answer_ready_seconds"]:
                raise ValueError("The next question arrived before the previous answer")
            last = entry["answer_ready_seconds"]
            observed = stock.gate_payload(raw, traces[index], self.engine.torch) if gate else {}
            if gate:
                entry["gate"] = observed
            self.qualify_question(item, entry["action"], raw, cached | observed, gate, kind != "qa")
            if (cached["vision_encoder_calls"] != int(not cached["cache_hit"])
                    or cached["vision_encoder_calls"] != int("vision_encoder" in raw["stage_milliseconds"])
                    or gate and observed["vision_body_calls"] != cached["vision_encoder_calls"]):
                raise ValueError("The real vision forwards changed relative to exact cache hits")
            if kind == "qa":
                rendered = raw["rendered_prompt"]
                if len(rendered) != 1 or raw["prompt"] not in rendered[0] or raw["generated_tokens"] > NATURAL_CAP:
                    raise ValueError("Invalid natural generation cap or authored prompt")
                raw["rendered_prompt_batch"], raw["rendered_prompt"] = rendered, rendered[0]
        return bundle

    def isolated(self, item):
        # References are built after both gate sessions return and use no visual cache.
        requests = [pilot.receive(self.panel.source, event) for event in item["events"]]
        cases = {}
        for arm in ARMS:
            seen = set()
            for q, desired in requests:
                action = chosen_action(arm, desired, NATIVE in seen, HIGH in seen)
                cases[q["id"], action] = q["prompt"]
                seen.add(action)
        refs = []
        for (qid, action), prompt in cases.items():
            with stock.inspect_gate(self.engine) as traces:
                raw = self.engine.answer(item["image_path"], prompt,
                                         **stock.input_options(item, action, "gate_reference", self.deadline))
            (trace,) = traces
            receipt = stock.gate_payload(raw, trace, self.engine.torch)
            self.qualify_question(item, action, raw, receipt, True, True)
            if receipt["vision_body_calls"] != 1:
                raise ValueError("An isolated stock reference did not encode its real grid")
            refs.append({"question_id": qid, "action": action, "request": raw, "gate": receipt})
        return {"references": refs}


def worker(run):
    with patch.multiple(pilot, Study=Study, panel=panel, COUNTS=COUNTS):
        pilot.worker(run)


def report(run):
    digest, bundle = verify_freeze(run), panel(run)
    terminal = read(run / "status.json")
    if (terminal["stage"] != "inference_complete" or terminal["counts"] != COUNTS or terminal["freeze_sha256"] != digest
            or not read(run / "gpu_gates.json")["passed"]):
        raise ValueError("Only complete GPU evidence with all exact gates is in scope")
    ledger = run / "requests.sqlite"
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        pairs = {(kind, uid, repeat, arm): json.loads(raw) for kind, uid, repeat, arm, raw in db.execute(
            "SELECT kind,id,repeat,arm,payload_json FROM records WHERE kind IN ('timing','qa')")}
    if len(pairs) != COUNTS["timing"] + COUNTS["qa"]:
        raise ValueError("The terminal timing and evaluation census differs")
    samples = defaultdict(list)
    clocks = ("arrival_to_first_token_seconds", "arrival_to_answer_seconds")
    for kind, uids, repeats in (("timing", bundle.timing, 2), ("qa", bundle.qa, 1)):
        for uid in uids:
            for repeat in range(repeats):
                a, b = (pairs[kind, uid, repeat, arm] for arm in ARMS)
                group = bundle.items[uid]["stratum"] if bundle.items[uid]["chronology"] == "hash" else bundle.items[uid]["chronology"]
                for left, right in zip(a["requests"], b["requests"], strict=True):
                    if (left["question_id"], left["requested_action"]) != (right["question_id"], right["requested_action"]):
                        raise ValueError("Matched question identities changed")
                    if left["action"] == right["action"] and any(left["request"][key] != right["request"][key]
                            for key in ("output_token_ids", "input_ids_sha256", "image_grid_thw")):
                        raise ValueError(f"Matched exact-route outputs changed in {uid}")
                    tag = "same_route" if left["action"] == right["action"] else "native_miss_to_warm_high"
                    samples[kind, group, tag].append((left, right))
                samples[kind, group, "session"].append((a, b))
    output = {}
    for (kind, group, tag), observations in samples.items():
        summary = {"matched": len(observations)}
        keys = ("pair_elapsed_seconds",) if tag == "session" else clocks
        for key in keys:
            summary[key.removesuffix("_seconds") + "_ms"] = {
                arm: 1000 * mean(row[key] for row in values)
                for arm, values in zip(ARMS, zip(*observations, strict=True), strict=True)} | {
                "paired_median_delta": 1000 * median(b[key] - a[key] for a, b in observations)}
        if tag == "session":
            summary["actual_vision_calls"] = {arm: sum(row["vision_encoder_calls"] for row in values)
                for arm, values in zip(ARMS, zip(*observations, strict=True), strict=True)}
            summary["peak_cache_bytes"] = {arm: max(row["peak_cached_bytes"] for row in values)
                for arm, values in zip(ARMS, zip(*observations, strict=True), strict=True)}
        output.setdefault(kind, {}).setdefault(group, {})[tag] = summary
    path = run / "analysis/cost_report.json"
    if path.exists():
        raise FileExistsError(path)
    save(path, {"freeze_sha256": digest, "ledger_sha256": sha(ledger), "results": output})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "worker", "report"))
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--evaluator-dir", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        if args.evaluator_dir is None:
            parser.error("prepare requires a frozen confirmation evaluator directory")
        print(prepare(args.run_dir.resolve(), args.evaluator_dir.resolve()), flush=True)
    else:
        (worker if args.mode == "worker" else report)(args.run_dir.resolve())
