"""Real-weight cold/warm route qualification for the exact-grid image prefix."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
import fcntl
from pathlib import Path
from shutil import copy2, copytree
import time
import traceback

from scripts.rres_budget_replay import pair_worker as stock
from scripts.rres_budget_replay import sequential_arrival as source
from scripts.rres_budget_replay.image_prefix_cache import ImagePrefixCache
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status, verify_freeze


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/rres_budget_replay/image_prefix_gate_20261203"
SOURCE = ROOT / "outputs/rres_budget_replay/sequential_arrival_20261203"
PIN = "8181565cf8bc626155165353c1cf85aa9abe3736dfde5cbb6c87c2ab342e9d90"
TAT = ROOT / "outputs/rres_budget_replay/tatdqa_six_question_vision_20261203"
TAT_PIN = "0e727055287ca6eed247ee1e9680814f7c19da2283f76e255c7489bd5f8fcd7b"
MODES = (stock.NATIVE, stock.HIGH, stock.NATIVE)
MATCH = ("input_ids_sha256", "image_grid_thw", "actual_keep_tokens", "output_token_ids")
EXPECTED = {"isolated": 8, "cold_donor": 12, "warm_question": 12}
NATURAL_CAP = 96


def register(run, natural=False):
    frozen_run, fingerprint = (TAT, TAT_PIN) if natural else (SOURCE, PIN)
    if verify_freeze(frozen_run) != fingerprint:
        raise ValueError("The development images and runtime inputs changed")
    if natural:
        from scripts.rres_budget_replay import tatdqa_six_question_run as tat

        bundle = tat.panel(frozen_run)
        event_folder = bundle.source
    else:
        bundle = source.panel(frozen_run)
        event_folder = frozen_run
    run.mkdir(exist_ok=False)
    spec = run / "protocol.json"
    gate_description = (
        "Every warm natural JSON answer matches the full isolated token sequence through actual EOS, before a 96-token cap."
        if natural else "Every warm forced query matches all 16 standalone output tokens."
    )
    inputs = {"event_source": str(event_folder), "frozen_source": str(frozen_run),
              "frozen_source_sha256": fingerprint, "natural": natural,
              "gates": [bundle.items[uid] for uid in bundle.gates], "counts": EXPECTED, "training": False,
              "sequence": list(MODES), "known_questions": "Each donor is the first author question. Only the image prefix is kept.",
              "pass": "Every warm request uses zero vision forwards and exact suffix positions. " + gate_description +
                      " Logits are compared at each step without requiring BF16 equality across differently shaped kernels."}
    save(spec, inputs)
    snapshot = run / "snapshot/Qwen_vl"
    copytree(frozen_run / "snapshot/Qwen_vl", snapshot)
    for name in ("image_prefix_gate.py", "image_prefix_cache.py"):
        copy2(Path(__file__).with_name(name), snapshot / "scripts/rres_budget_replay" / name)
    files = {str(p): {"path": str(p), "sha256": sha(p)} for p in (spec, frozen_run / "freeze.json",
             frozen_run / "manifest.json", *(p for p in snapshot.rglob("*") if p.is_file()))}
    for item in inputs["gates"]:
        for event in item["events"][:2]:
            path = event_folder / event["path"]
            if sha(path) != event["sha256"]:
                raise ValueError("Originally registered arrival bytes changed")
            files[str(path)] = {"path": str(path), "sha256": event["sha256"]}
    for pin in read(frozen_run / "freeze.json")["files"]:
        path = Path(pin["path"])
        if not path.is_relative_to(frozen_run / "snapshot"):
            files[str(path)] = pin
    save(run / "freeze.json", {"files": [files[key] for key in sorted(files)]})
    print(verify_freeze(run), flush=True)


def digest_resident(cache):
    return tuple(stock.tensor_sha(t, cache.engine.torch) for layer in cache.entry.layers for t in layer)


def invoke(engine, item, question, action, deadline, cache=None, keep=False, natural=False):
    logits, visions = [], []

    def log(_module, _args, output):
        logits.append(output[0, -1].detach().float().cpu())

    context = cache.request(keep_for_next=keep) if cache else nullcontext({})
    options = stock.input_options(item, action, "qa" if natural else "timing", deadline)
    if natural:
        options["max_new_tokens"] = NATURAL_CAP
    with (context as trace, engine.model.lm_head.register_forward_hook(log),
          engine.model.model.visual.register_forward_hook(lambda *_: visions.append(1))):
        result = engine.answer(item["image_path"], question["prompt"], **options)
    accepted_count = 1 <= len(logits) <= NATURAL_CAP if natural else len(logits) == 16
    if not (result["status"] == "complete" and result["generated_tokens"] == len(logits) and accepted_count
            and all(result["runtime_integrity"].values())):
        raise RuntimeError("Cold or warm generation failed the regular stock invariants")
    result["vision_forwards"] = len(visions)
    result["trace"] = trace
    return result, logits


def row(kind, item, action, result):
    return {"kind": kind, "parent": item["parent"], "action": action,
            **{field: result[field] for field in (*MATCH, "trace", "vision_forwards", "runtime", "stopped_on_eos", "truncated")}}


def work(run):
    digest = verify_freeze(run)
    if (run / "status.json").exists() or run != Path(__file__).resolve().parents[4]:
        raise RuntimeError("Expected a fresh independent frozen run")
    protocol = read(run / "protocol.json")
    natural = protocol["natural"]
    base = Path(protocol["event_source"])
    if natural:
        from scripts.rres_budget_replay.tatdqa_six_question_run import receive
    else:
        receive = source.arrival
    counts = Counter()
    try:
        with stock.LOCK.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gpu = stock.GPU()
            status(run, "checking_gpu", freeze_sha256=digest)
            stock.wait_clear(gpu, owner=-1, deadline=time.time() + 30, allow_ollama_unload=False)
            status(run, "model_loading", freeze_sha256=digest)
            engine = stock.Engine(MODEL, upstream_path=UPSTREAM)
            deadline = time.perf_counter() + (240 if natural else 150)
            save(run / "runtime.json", engine.metadata)
            passed = True
            for item in protocol["gates"]:
                q1, q2 = (receive(base, event)[0] for event in item["events"][:2])
                refs = {}
                for action in (stock.NATIVE, stock.HIGH):
                    ref = invoke(engine, item, q2, action, deadline, natural=natural)
                    refs[action] = ref
                    if ref[0]["vision_forwards"] != 1:
                        raise RuntimeError("A standalone reference did not invoke vision exactly once")
                    append(run / "requests.jsonl", row("isolated", item, action, ref[0]))
                    counts["isolated"] += 1
                with ImagePrefixCache(engine) as cache:
                    for action in MODES:
                        donor, _ = invoke(engine, item, q1, action, deadline, cache, keep=True, natural=natural)
                        incoming = digest_resident(cache)
                        if donor["trace"]["prefix_hit"] or donor["vision_forwards"] != 1:
                            raise RuntimeError("Changing the image grid did not evict the earlier prefix")
                        append(run / "requests.jsonl", row("cold_donor", item, action, donor))
                        counts["cold_donor"] += 1
                        warm, logits = invoke(engine, item, q2, action, deadline, cache, keep=True, natural=natural)
                        ref, ref_logits = refs[action]
                        identical = {name: warm[name] == ref[name] for name in MATCH}
                        same_cache = incoming == digest_resident(cache)
                        stopped = not natural or (warm["stopped_on_eos"] and ref["stopped_on_eos"])
                        safe = all(identical.values()) and same_cache and stopped and warm["trace"]["prefix_hit"] and warm["vision_forwards"] == 0
                        passed &= safe
                        append(run / "requests.jsonl", {**row("warm_question", item, action, warm),
                               "standalone_identity": identical, "cached_kv_unchanged": same_cache, "passed": safe,
                               "step_max_abs_logit_diff": [float((a - b).abs().max()) for a, b in zip(logits, ref_logits)]})
                        counts["warm_question"] += 1
                status(run, "running", freeze_sha256=digest, counts=dict(counts))
            if counts != EXPECTED:
                raise RuntimeError(f"Unexpected qualified gate census: {counts}")
            save(run / "gate_report.json", {"passed": passed, "counts": dict(counts), "freeze_sha256": digest,
                 "ledger_sha256": sha(run / "requests.jsonl"), "training": False})
            status(run, "complete", freeze_sha256=digest, counts=dict(counts), qualified=passed)
    except BaseException as error:
        status(run, "failed", freeze_sha256=digest, counts=dict(counts), error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "worker"))
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--natural", action="store_true", help="Register the separate stock TAT-DQA natural EOS gate")
    args = parser.parse_args()
    if args.mode == "register":
        register(args.run_dir.resolve(), args.natural)
    else:
        work(args.run_dir.resolve())
