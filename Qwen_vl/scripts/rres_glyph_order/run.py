"""Freeze and execute the matched BF16 HierText output-order experiment."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from shutil import copy2
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

from scripts.hawk_full import engine as stock
from scripts.rres_glyph_order.score import ARMS, PROMPTS
from scripts.rres_merger_crossover.launch import BASE, execute_bound
from scripts.rres_merger_crossover.worker import pack
from scripts.rres_natural_boundary.worker import digest_text, load_cpu_processor, one_rendered, render
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_natural_readout.worker import load_input
from scripts.rres_patch_alignment.worker import budget, rgb_sha, tensor_sha, watch_request
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status, verify_freeze


SOURCE = Path(__file__).resolve().parents[2]
OUT = SOURCE / "outputs/rres_glyph_order"
PREPARED = OUT / "cpu_hiertext_order_20261203"
RUN = OUT / "qwen25_glyph_order_20261203"
LINEAGE = SOURCE / "outputs/rres_budget_boundary/collision_foil_20261202"
LINEAGE_PIN = "b1ebe4bad9781757be044ae6c4627567ad0ea76a598c83ce335c06b873b619e3"
PROTOCOL = SOURCE.parent / "docs/rres_glyph_output_order_prereg_20261203.md"
GRID, K, AREA = [1, 8, 8], 16, 12544
CAP, POST_LOAD_SECONDS = 48, 720
COUNTS = {"gate": 12, "qa": 96}
GREEDY = {"do_sample": False, "num_beams": 1, "temperature": 1.0, "top_p": 1.0, "top_k": 50,
          "repetition_penalty": 1.0}
SAME_CPU_VISUAL = ("grid", "packed_sha256", "typed_packed_sha256", "visual_slots_sha256", "visual_mrope_sha256")
SAME_LIVE_VISUAL = (*SAME_CPU_VISUAL, "rgb_sha256", "vision_sha256", "consumed_vision_sha256")


def schedule(manifest):
    metadata = read(manifest)
    orders = list(permutations(ARMS))
    scheduled = {}
    for section, phase, expected, role in (("items", "qa", 32, "formal"), ("fixtures", "gate", 4, "gate")):
        group = metadata[section]
        if len(group) != expected:
            raise ValueError(f"Expected {expected} distinct {role} records")
        ranked = sorted(group, key=lambda row: digest_text("glyph-output-order/20261203/" + row["parent"]))
        scheduled[phase] = []
        for position, entry in enumerate(ranked):
            view, _ = load_input(manifest.parent, entry["views"]["low16"], materialized=True)
            if (entry["role"] != role or view["wh"] != [112, 112] or view["grid"] != GRID
                    or budget(view) != (GRID, K, AREA) or view["requested_pixels"] != AREA):
                raise ValueError(f"The frozen source/receiving crop changed at {entry['id']}")
            public = {name: view[name] for name in ("wh", "grid", "sha256", "rgb_sha256")}
            scheduled[phase].append({"id": entry["id"], "parent": entry["parent"],
                                     "view": public | {"path": str(view["path"]), "k": K, "area": AREA},
                                     "order": list(orders[position % len(orders)])})
    total = scheduled["qa"] + scheduled["gate"]
    if len(total) != 36 or any(len({item[key] for item in total}) != len(total) for key in ("id", "parent")):
        raise ValueError("The gate and formal parent identities overlap")
    if len({item["view"]["sha256"] for item in total}) != len(total):
        raise ValueError("Repeated materialized crop in the frozen roster")
    return scheduled


def input_receipt(ids, grid, pixels, position, delta, image_token, torch):
    slots = ids[0].eq(image_token)
    if ids.shape[0] != 1 or int(slots.sum()) != K or position.shape != (3, 1, ids.shape[1]):
        raise ValueError("Expected one image, 16 visual slots, and stock three-axis mRoPE")
    return {"grid": grid.tolist(), "packed_sha256": tensor_sha(pixels, torch),
            "typed_packed_sha256": tensor_sha(pixels.bfloat16(), torch),
            "visual_slots_sha256": tensor_sha(slots.nonzero().flatten(), torch),
            "visual_mrope_sha256": tensor_sha(position[:, 0, slots], torch),
            "full_mrope_sha256": tensor_sha(position, torch), "mrope_delta_sha256": tensor_sha(delta, torch),
            "input_ids_sha256": tensor_sha(ids, torch), "prompt_sequence_length": ids.shape[1]}


def cpu_witnesses(scheduled):
    processor = load_cpu_processor(MODEL, UPSTREAM)
    from qwen_vl_utils import process_vision_info
    import torch
    from transformers import Qwen2_5_VLConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

    torch.set_num_threads(2)
    config = Qwen2_5_VLConfig.from_pretrained(str(MODEL), local_files_only=True)
    core = SimpleNamespace(config=config)
    witnesses = {}
    for item in [*scheduled["gate"], *scheduled["qa"]]:
        row, token_ids = {}, {}
        for arm in ARMS:
            view, prompt = item["view"], PROMPTS[arm]
            packet = pack(processor, process_vision_info, view, prompt)
            ids, grid = packet.input_ids, packet.image_grid_thw
            if not bool(packet.attention_mask.eq(1).all()):
                raise ValueError(f"An ordinary single-example stock prompt was padded at {item['id']}/{arm}")
            position, delta = Qwen2_5_VLModel.get_rope_index(core, ids, grid, attention_mask=packet.attention_mask)
            row[arm] = input_receipt(ids, grid, packet.pixel_values, position, delta, config.image_token_id, torch)
            row[arm]["rendered_prompt_sha256"] = digest_text(render(processor, view["path"], prompt, AREA))
            token_ids[arm] = ids
        if any(len({repr(arm[field]) for arm in row.values()}) != 1 for field in SAME_CPU_VISUAL):
            raise ValueError(f"The output prompts move or modify frozen visual evidence at {item['id']}")
        first, second = (row[arm] for arm in ARMS[1:])
        if any(first[key] != second[key] for key in ("prompt_sequence_length", "full_mrope_sha256", "mrope_delta_sha256")):
            raise ValueError(f"The split prompts have unequal lengths or mRoPE at {item['id']}")
        a, b = (token_ids[arm] for arm in ARMS[1:])
        if int(a.ne(b).sum()) != 4:
            raise ValueError(f"The split prompts must differ only in the four format-order tokens at {item['id']}")
        witnesses[item["id"]] = row
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preflight unexpectedly initialized CUDA")
    return witnesses


def freeze(run, source, source_digest):
    if run.exists():
        raise FileExistsError(run)
    if verify_freeze(source) != source_digest or sha(LINEAGE / "freeze.json") != LINEAGE_PIN:
        raise ValueError("A registered source or model lineage freeze differs")
    manifest = source / "manifest.json"
    source_paths = {Path(row["path"]).resolve() for row in read(source / "freeze.json")["files"]}
    scheduled = schedule(manifest)
    images = {Path(item["view"]["path"]).resolve() for items in scheduled.values() for item in items}
    if manifest not in source_paths or not images <= source_paths:
        raise ValueError("The manifest or an unlabelled crop is outside the input freeze")
    checks = cpu_witnesses(scheduled)
    run.mkdir(parents=True)
    receipts, plan, stage = (run / name for name in ("cpu_preflight.json", "schedule.json", "stage.json"))
    save(receipts, {"gpu_requests": 0, "model_weights_loaded": False, "processor_packets": sum(map(len, checks.values())),
                    "identical_visual_positions_across_arms": True, "identical_split_prompt_length_and_mrope": True,
                    "split_prompt_token_differences": 4, "inputs": checks})
    save(plan, scheduled)
    save(stage, {"source_freeze_sha256": source_digest, "source_manifest_sha256": sha(manifest),
                 "expected_counts": COUNTS, "training": False, "actual_visual_tokens": K,
                 "natural_cap": CAP, "post_load_seconds": POST_LOAD_SECONDS, "generation_kwargs": GREEDY,
                 "hawk_enabled": False, "cpu_processor_sha256": sha(receipts), "formal_parents": 32, "gate_parents": 4})
    snapshot = run / "snapshot/Qwen_vl"
    paths = {receipts, plan, stage, source / "freeze.json", LINEAGE / "freeze.json", *images}
    protocol_path = run / "snapshot/navigation" / PROTOCOL.name
    protocol_path.parent.mkdir(parents=True)
    paths.add(Path(copy2(PROTOCOL, protocol_path)))
    for path in sorted(local_sources([Path(__file__).resolve()]) | {SOURCE / "model/pruner.py"}):
        target = snapshot / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(copy2(path, target)))
    inherited = {row["path"]: row for row in read(LINEAGE / "freeze.json")["files"]
                 if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
                 or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in inherited.values()):
        raise ValueError("The previously hashed Qwen checkpoint weights must be bound")
    inherited.update({str(path): {"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in paths})
    save(run / "freeze.json", {"files": [inherited[key] for key in sorted(inherited)], "model_lineage_sha256": LINEAGE_PIN})
    return verify_freeze(run)


@contextmanager
def inspect_input(engine, path):
    core = engine.model.model
    proof = {}

    def receive(_module, _args, kwargs):
        if kwargs.get("pixel_values") is None:
            return
        if "receiver" in proof:
            raise ValueError("A second image reached one stock request")
        proof["receiver"] = tuple(kwargs[key] for key in ("input_ids", "image_grid_thw", "pixel_values"))

    def prefill(_module, _args, kwargs):
        if "prefill" in proof:
            return
        past = kwargs.get("past_key_values")
        proof["prefill"] = (kwargs["position_ids"], kwargs["inputs_embeds"], kwargs["cache_position"],
                            int(past.get_seq_length()) if past is not None else 0)

    with ExitStack() as stack:
        captured = stack.enter_context(watch_request(engine, path, gate=True))
        stack.enter_context(core.register_forward_pre_hook(receive, with_kwargs=True))
        stack.enter_context(core.language_model.register_forward_pre_hook(prefill, with_kwargs=True))
        yield proof, captured


def call(engine, item, phase, arm, expected, deadline):
    view, prompt, torch = item["view"], PROMPTS[arm], engine.torch
    path = Path(view["path"])
    if sha(path) != view["sha256"]:
        raise ValueError(f"Crop changed before request: {item['id']}")
    with inspect_input(engine, path) as (proof, visual), patch.object(stock, "AUTHOR_GENERATION_KWARGS", GREEDY):
        answer = engine.answer(path, prompt, min_pixels=AREA, max_pixels=AREA, variant="full",
                               max_new_tokens=CAP, hawk_enabled=False, deadline=deadline)
    if (answer["status"] != "complete" or answer["deadline_exceeded_on_return"]
            or not answer["runtime_integrity"] or not all(answer["runtime_integrity"].values())
            or answer["actual_keep_tokens"] != K or answer["image_grid_thw"] != [GRID]
            or answer["source_image_size"] != view["wh"] or answer["prompt"] != prompt
            or answer["force_length"] or answer["effective_generation_config"]["do_sample"] is not False
            or answer["generation_kwargs"] != (GREEDY | {"max_new_tokens": CAP})
            or not 0 < answer["generated_tokens"] <= CAP or visual["vision_calls"] != 1
            or not 0 < answer["first_token_seconds"] <= answer["elapsed_seconds"]):
        raise ValueError(f"Stock generation failed a fixed configuration or timing check at {item['id']}/{arm}")
    ids, grid, pixels = proof["receiver"]
    position, embeddings, cache_position, cache_length = proof["prefill"]
    live = input_receipt(ids, grid, pixels, position, engine.model.model.rope_deltas,
                         engine.model.config.image_token_id, torch)
    live["rendered_prompt_sha256"] = digest_text(one_rendered(answer["rendered_prompt"]))
    if any(live[field] != expected[field] for field in expected) or cache_length or int(cache_position[0]) != 0:
        raise ValueError(f"The received processor tensor or actual mRoPE changed at {item['id']}/{arm}")
    merged, inserted = visual["embeddings"], embeddings[0][ids[0].eq(engine.model.config.image_token_id)]
    live.update(rgb_sha256=rgb_sha(visual["image"]), vision_sha256=tensor_sha(merged, torch),
                consumed_vision_sha256=tensor_sha(inserted, torch), vision_dtype=str(merged.dtype),
                vision_shape=list(merged.shape), vision_calls=visual["vision_calls"])
    if (live["rgb_sha256"] != view["rgb_sha256"] or merged.dtype != torch.bfloat16 or merged.shape[0] != K
            or not bool(torch.isfinite(merged).all()) or live["vision_sha256"] != live["consumed_vision_sha256"]):
        raise ValueError(f"Unexpected post-merger BF16 visual rows at {item['id']}/{arm}")
    raw_fields = ("text", "output_token_ids", "generated_tokens", "truncated", "stopped_on_eos", "cap_reached",
                  "elapsed_seconds", "first_token_seconds", "first_logits_seconds", "stage_milliseconds",
                  "runtime_integrity", "effective_generation_config")
    return {"id": item["id"], "parent": item["parent"], "kind": phase, "arm": arm, "status": "complete",
            "cap": CAP, "image_sha256": view["sha256"], "identity": live,
            **{key: answer[key] for key in raw_fields}}


def infer(run, digest):
    if verify_freeze(run) != digest or SOURCE != run / "snapshot/Qwen_vl":
        raise ValueError("Run only the bound worker from its frozen snapshot")
    if any((run / name).exists() for name in ("status.json", "requests.jsonl", "gpu_gates.json")):
        raise FileExistsError(run)
    plan = read(run / "schedule.json")
    receipts = read(run / "cpu_preflight.json")["inputs"]
    counts, gates = Counter(), {}
    status(run, "loading", counts={}, freeze_sha256=digest)
    try:
        engine = stock.Engine(MODEL, device="cuda:0", upstream_path=UPSTREAM)
        save(run / "runtime.json", {**engine.metadata, "study_generation_kwargs": GREEDY})
        deadline = time.perf_counter() + POST_LOAD_SECONDS
        for phase in ("gate", "qa"):
            status(run, phase, counts=dict(counts), freeze_sha256=digest)
            for item in plan[phase]:
                results = {}
                for arm in item["order"]:
                    try:
                        row = call(engine, item, phase, arm, receipts[item["id"]][arm], deadline)
                    except BaseException as error:
                        append(run / "requests.jsonl", {"id": item["id"], "parent": item["parent"], "kind": phase,
                                                       "arm": arm, "status": "failed", "error": repr(error)})
                        raise
                    append(run / "requests.jsonl", row)
                    results[arm] = row["identity"]
                    counts[phase] += 1
                if set(results) != set(ARMS) or any(len({repr(r[key]) for r in results.values()}) != 1 for key in SAME_LIVE_VISUAL):
                    raise ValueError(f"Actual visual evidence differs across prompts at {item['id']}")
                if phase == "gate":
                    gates[item["id"]] = {key: results[ARMS[0]][key] for key in SAME_LIVE_VISUAL}
            if phase == "gate":
                save(run / "gpu_gates.json", {"passed": len(gates) == 4 and counts["gate"] == COUNTS["gate"], "items": gates})
                if len(gates) != 4 or counts["gate"] != COUNTS["gate"]:
                    raise ValueError("The four dev identity comparisons did not complete")
        if counts != COUNTS or verify_freeze(run) != digest:
            raise ValueError("Terminal request cardinality or freeze changed")
        status(run, "complete", counts=dict(counts), freeze_sha256=digest,
               ledger_sha256=sha(run / "requests.jsonl"), gpu_gates_sha256=sha(run / "gpu_gates.json"))
    except BaseException as error:
        status(run, "failed", counts=dict(counts), freeze_sha256=digest, error=repr(error), traceback=traceback.format_exc())
        raise


def verify_terminal(run, digest):
    detail = read(run / "status.json")
    if detail["stage"] != "complete" or detail["counts"] != COUNTS or detail["freeze_sha256"] != digest or verify_freeze(run) != digest:
        raise ValueError("Current glyph experiment is not the frozen complete run")
    plan = read(run / "schedule.json")
    gates = read(run / "gpu_gates.json")
    if (detail["ledger_sha256"] != sha(run / "requests.jsonl") or detail["gpu_gates_sha256"] != sha(run / "gpu_gates.json")
            or gates["passed"] is not True or set(gates["items"]) != {item["id"] for item in plan["gate"]}):
        raise ValueError("Development identities or completed ledger changed")
    expected = [(phase, item["id"], item["parent"], arm) for phase in ("gate", "qa")
                for item in plan[phase] for arm in item["order"]]
    with (run / "requests.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    actual = [(row["kind"], row["id"], row["parent"], row["arm"]) for row in rows if row["status"] == "complete"]
    if len(rows) != sum(COUNTS.values()) or actual != expected:
        raise ValueError("The durable request ledger does not match the complete frozen schedule")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "start", "worker", "verify-terminal"))
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--source", type=Path, default=PREPARED)
    parser.add_argument("--digest", required=True, help="source freeze SHA for freeze; run freeze SHA otherwise")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.action == "freeze":
        print(freeze(run, args.source.resolve(strict=True), args.digest), flush=True)
    elif args.action == "start":
        if verify_freeze(run) != args.digest:
            raise ValueError("The selected run freeze changed")
        base = [*BASE, "scripts.rres_glyph_order.run"]
        suffix = ["--run-dir", str(run), "--digest", args.digest]
        execute_bound(run, args.digest, [*base, "worker", *suffix], [*base, "verify-terminal", *suffix],
                      "HierText glyph output order", post_load_seconds=POST_LOAD_SECONDS)
    elif args.action == "worker":
        infer(run, args.digest)
    else:
        verify_terminal(run, args.digest)


if __name__ == "__main__":
    main()
