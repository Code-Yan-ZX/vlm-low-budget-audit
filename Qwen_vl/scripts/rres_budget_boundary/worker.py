"""Run stock, fixed-budget HierText requests against the frozen color and task pairs."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import math
from pathlib import Path
import time
import traceback

from scripts.hawk_full.engine import Engine
from scripts.rres_budget_boundary import underlines as markers
from scripts.rres_natural_boundary.worker import IMAGE, digest_text, load_cpu_processor, one_rendered
from scripts.rres_natural_readout.worker import load_input
from scripts.rres_patch_alignment.worker import budget, rgb_sha, tensor_sha, watch_request
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status


MARKED_VIEWS = tuple(markers.LAYOUTS)
COLORS = tuple(markers.COLORS)
TASKS = tuple(markers.TASKS)
ARMS = tuple(query["arm"] for query in markers.queries())
GATE_ARMS = ("native_raw", "native_materialized")
GRIDS = ([1, 26, 38], [1, 38, 26])
VISUAL_K, AREA, CAP, MAX_PARENTS = 247, 193648, 128, 128
VISUAL = ("grid_thw", "visual_k", "vision_calls", "image_slots", "pixel_sha256", "image_wh", "packed_pixels_sha256",
          "pixel_values_shape", "visual_slot_positions_sha256", "vision_position_ids_sha256", "final_merger_sha256",
          "consumed_features_sha256")
TEXT = ("input_ids_sha256", "prompt_sha256", "rendered_prompt_sha256", "prompt_tokens", "text_prompt_tokens")
REPLAY = (*VISUAL, *TEXT, "prefill_position_ids_sha256", "prefill_cache_position_sha256", "rope_deltas_sha256",
          "first_decode_position_ids_sha256", "prefill_cache_length_before", "prefill_cache_length", "final_cache_length",
          "first_logits_sha256", "step_logits_sha256", "answer", "token_ids", "generated_tokens", "truncated")


def prepare(manifest):
    records = read(manifest)["items"]
    if not 2 <= len(records) <= MAX_PARENTS:
        raise ValueError("Expected a bounded HierText cohort with two distinct gate parents")
    items = []
    fingerprints = set()
    for entry in records:
        uid, parent = entry["id"], entry["parent"]
        if (not isinstance(uid, str) or not uid or not isinstance(parent, str) or not parent
                or set(entry["views"]) != {"native", *MARKED_VIEWS}):
            raise ValueError(f"Invalid frozen HierText parent or view names: {uid}")
        raw, _ = load_input(manifest.parent, entry["raw"], materialized=False)
        if raw["rgb_sha256"] in fingerprints:
            raise ValueError(f"Duplicate raw parent pixels: {uid}")
        fingerprints.add(raw["rgb_sha256"])
        views = {}
        for name in ("native", *MARKED_VIEWS):
            view, _ = load_input(manifest.parent, entry["views"][name], materialized=True)
            grid, k, area = budget(view)
            if (grid not in GRIDS or view["grid"] != grid or k != VISUAL_K or area != AREA
                    or view["actual_pixels"] != AREA or type(view["requested_pixels"]) is not int
                    or view["requested_pixels"] < 1):
                raise ValueError(f"HierText view does not preserve the frozen 247-token budget: {uid}/{name}")
            views[name] = view
        if (len({tuple(view["grid"]) for view in views.values()}) != 1
                or len({view["rgb_sha256"] for view in views.values()}) != len(views)):
            raise ValueError(f"Expected one shared grid and three distinct RGB views: {uid}")
        frozen = {query["arm"]: query for query in entry["queries"]}
        expected = {query["arm"]: query for query in markers.queries()}
        if len(entry["queries"]) != len(ARMS) or frozen != expected:
            raise ValueError(f"Expected exactly the eight frozen answer-free prompts: {uid}")
        blue_char = expected["target_blue_blue_char"]
        for arm in GATE_ARMS:
            expected[arm] = {**blue_char, "arm": arm, "view": "native"}
        # The inference contract carries prompt strings and image receipts only.
        items.append({"id": uid, "parent": parent, "raw": raw, "views": views, "queries": expected})
    if len({item["id"] for item in items}) != len(items) or len({item["parent"] for item in items}) != len(items):
        raise ValueError("Expected one record per HierText parent")
    return items, [item["id"] for item in items[:2]]


def query_inputs(item, arm):
    query = item["queries"][arm]
    view = item["views"][query["view"]]
    if arm == "native_raw":
        return query, view, item["raw"], view["requested_pixels"]
    return query, view, view, AREA


def cpu_request(processor, process_vision_info, torch, item, arm, existing=None):
    query, view, source, pixels = query_inputs(item, arm)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": "file://" + str(source["path"]), "min_pixels": pixels, "max_pixels": pixels},
        {"type": "text", "text": query["prompt"]},
    ]}]
    rendered = one_rendered(processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True))
    if existing is None:
        images, videos = process_vision_info([messages])
        if (images is None or len(images) != 1 or videos or images[0].mode != "RGB"
                or list(images[0].size) != view["wh"] or rgb_sha(images[0]) != view["rgb_sha256"]):
            raise ValueError(f"Pinned vision preprocessing changed actual RGB: {item['id']}/{arm}")
        full = processor(text=[rendered], images=images, return_tensors="pt", padding=True)
        grid = full.image_grid_thw.tolist()
        packed = full.pixel_values
        if grid != [view["grid"]] or packed.shape[0] != 4 * VISUAL_K:
            raise ValueError(f"Pinned preprocessing changed the visual grid or patch rows: {item['id']}/{arm}")
        existing = {"grid_thw": grid, "visual_k": VISUAL_K, "image_slots": 1, "pixel_sha256": rgb_sha(images[0]),
                    "image_wh": list(images[0].size), "packed_pixels_sha256": tensor_sha(packed.bfloat16(), torch),
                    "pixel_values_shape": list(packed.shape)}
        processed_ids = full.input_ids
        if not bool((full.attention_mask == 1).all()):
            raise ValueError(f"Unexpected multimodal padding: {item['id']}/{arm}")
    else:
        processed_ids = None
    token = processor.image_token
    if rendered.count(token) != 1:
        raise ValueError(f"Expected a single image sentinel before token expansion: {item['id']}/{arm}")
    expanded = rendered.replace(token, token * VISUAL_K)
    ids = processor.tokenizer([expanded], padding=True, return_tensors="pt")["input_ids"]
    if processed_ids is not None and not torch.equal(ids, processed_ids):
        raise ValueError(f"Text witness differs from stock multimodal tokenization: {item['id']}/{arm}")
    image_id = processor.tokenizer.convert_tokens_to_ids(token)
    slots = torch.nonzero(ids[0] == image_id).flatten()
    if ids.shape[0] != 1 or slots.numel() != VISUAL_K:
        raise ValueError(f"Unexpected image placeholders in tokenizer output: {item['id']}/{arm}")
    return ({**existing, "input_ids_sha256": tensor_sha(ids, torch), "prompt_sha256": digest_text(query["prompt"]),
             "rendered_prompt_sha256": digest_text(rendered), "visual_slot_positions_sha256": tensor_sha(slots, torch),
             "prompt_tokens": ids.shape[1], "text_prompt_tokens": ids.shape[1] - VISUAL_K,
             "prefill_cache_length_before": 0, "prefill_cache_length": ids.shape[1]}, existing)


def same_view_checks(rows, *, measured):
    fixed = VISUAL if measured else tuple(key for key in VISUAL if key not in
                                          {"vision_calls", "vision_position_ids_sha256", "final_merger_sha256", "consumed_features_sha256"})
    checks = {}
    for view in MARKED_VIEWS:
        keys = [f"{view}_{color}_{task}" for color in COLORS for task in TASKS]
        first = rows[keys[0]]
        checks[view] = {key: all(rows[arm][key] == first[key] for arm in keys[1:]) for key in fixed}
        checks[view]["four_distinct_prompts"] = len({rows[arm]["input_ids_sha256"] for arm in keys}) == len(keys)
        checks[view]["color_swaps_preserve_token_count"] = all(rows[f"{view}_blue_{task}"]["prompt_tokens"]
                                                                 == rows[f"{view}_orange_{task}"]["prompt_tokens"] for task in TASKS)
    checks["color_swapped_views"] = {
        f"same_{color}_{task}_text_and_slots": all(rows[f"target_blue_{color}_{task}"][field]
                                                  == rows[f"target_orange_{color}_{task}"][field]
                                                  for field in (*TEXT, "visual_slot_positions_sha256"))
        for color in COLORS for task in TASKS
    }
    checks["color_swapped_views"]["different_rgb_and_bf16_pack"] = all(
        rows["target_blue_blue_char"][field] != rows["target_orange_blue_char"][field]
        for field in ("pixel_sha256", "packed_pixels_sha256"))
    for task in TASKS:
        checks["color_swapped_views"][f"same_{task}_grid_across_views"] = all(
            rows[f"target_blue_blue_{task}"][field] == rows[f"target_orange_blue_{task}"][field]
            for field in ("grid_thw", "visual_k", "image_slots"))
    return checks


def cpu_preflight(model, upstream, items, gate_ids):
    processor = load_cpu_processor(model, upstream)
    from qwen_vl_utils import process_vision_info
    import torch

    inputs = {}
    for item in items:
        uid = item["id"]
        arms = (*GATE_ARMS, *ARMS) if uid in gate_ids else ARMS
        rows, images = {}, {}
        for arm in arms:
            _, _, source, pixels = query_inputs(item, arm)
            key = (str(source["path"]), pixels)
            rows[arm], images[key] = cpu_request(processor, process_vision_info, torch, item, arm, images.get(key))
        checks = same_view_checks(rows, measured=False)
        if not all(all(values.values()) for values in checks.values()):
            raise ValueError(f"CPU prompt-only invariants did not hold: {uid}/{checks}")
        if uid in gate_ids and rows["native_raw"] != rows["native_materialized"]:
            raise ValueError(f"Raw source and exact-budget materialized native pixels differ: {uid}")
        inputs[uid] = rows
    return inputs


class Study:
    def __init__(self, engine, run, inputs, seconds):
        self.engine, self.run, self.inputs = engine, run, inputs
        self.deadline = time.perf_counter() + seconds
        self.counts = Counter()

    def invoke(self, item, arm):
        engine, torch = self.engine, self.engine.torch
        query, view, source, pixels = query_inputs(item, arm)
        core = engine.model.model
        trace, positions, steps = {}, [], []

        def receiver(_module, _args, kwargs):
            if kwargs.get("pixel_values") is not None:
                if "input_ids" in trace:
                    raise ValueError("Expected receiver RGB only during the initial prefill")
                trace.update(input_ids=kwargs["input_ids"], grid=kwargs["image_grid_thw"], attention=kwargs["attention_mask"])

        def ingress(_module, args, kwargs):
            if "packed" in trace or kwargs["grid_thw"].tolist() != [view["grid"]] or args[0].shape[0] != 4 * VISUAL_K:
                raise ValueError("Expected one stock packed input and the declared 247-token grid")
            trace["packed"] = args[0]

        def language(_module, _args, kwargs):
            cache = kwargs["past_key_values"]
            before = int(cache.get_seq_length()) if cache is not None else 0
            ids, cache_position = kwargs["position_ids"], kwargs["cache_position"]
            positions.append((ids.detach().clone(), cache_position.detach().clone(), before))
            if len(positions) == 1:
                mask = trace["input_ids"][0] == engine.model.config.image_token_id
                trace["slots"] = torch.nonzero(mask).flatten()
                trace["consumed"] = kwargs["inputs_embeds"][0][mask]

        if sha(source["path"]) != source["sha256"]:
            raise ValueError(f"Frozen input file changed: {source['path']}")
        with ExitStack() as stack:
            observed = stack.enter_context(watch_request(engine, source["path"], gate=True))
            stack.enter_context(core.register_forward_pre_hook(receiver, with_kwargs=True))
            stack.enter_context(core.visual.register_forward_pre_hook(ingress, with_kwargs=True))
            stack.enter_context(core.language_model.register_forward_pre_hook(language, with_kwargs=True))
            stack.enter_context(engine.model.lm_head.register_forward_hook(lambda _m, _a, logits: steps.append(tensor_sha(logits[0, -1], torch))))
            result = engine.answer(source["path"], query["prompt"], variant="full", min_pixels=pixels, max_pixels=pixels,
                                   max_new_tokens=CAP, return_first_logits=True, deadline=self.deadline)
        if result["status"] != "complete" or result["deadline_exceeded_on_return"]:
            raise RuntimeError(f"Stock request did not finish: {result['status']}")
        image, features = observed["image"], observed["embeddings"]
        packed, consumed = trace["packed"], trace["consumed"]
        prefill, prefill_cache, before = positions[0]
        with torch.inference_mode():
            expected, delta = core.get_rope_index(trace["input_ids"], trace["grid"], attention_mask=trace["attention"])
        prompt_length = trace["input_ids"].shape[1]
        good_decode = all(torch.equal(pos, (delta + cache_len).view(1, 1, 1).expand(3, 1, 1))
                          and cache_len == prompt_length + i and cache_pos.tolist() == [cache_len]
                          for i, (pos, cache_pos, cache_len) in enumerate(positions[1:]))
        rendered = one_rendered(result["rendered_prompt"])
        row = {"answer": result["text"], "token_ids": result["output_token_ids"], "generated_tokens": result["generated_tokens"],
               "truncated": result["truncated"], "source_sha256": source["sha256"], "source_path": str(source["path"]),
               "pixel_sha256": rgb_sha(image), "image_wh": list(image.size), "packed_pixels_sha256": tensor_sha(packed, torch),
               "pixel_values_shape": list(packed.shape), "grid_thw": result["image_grid_thw"], "visual_k": result["actual_keep_tokens"],
               "vision_calls": observed["vision_calls"], "image_slots": rendered.count(IMAGE),
               "prompt_sha256": digest_text(query["prompt"]), "rendered_prompt_sha256": digest_text(rendered),
               "input_ids_sha256": result["input_ids_sha256"], "prompt_tokens": prompt_length, "text_prompt_tokens": prompt_length - VISUAL_K,
               "visual_slot_positions_sha256": tensor_sha(trace["slots"], torch), "prefill_position_ids_sha256": tensor_sha(prefill, torch),
               "vision_position_ids_sha256": tensor_sha(prefill.index_select(-1, trace["slots"]), torch),
               "prefill_cache_position_sha256": tensor_sha(prefill_cache, torch), "rope_deltas_sha256": tensor_sha(delta, torch),
               "first_decode_position_ids_sha256": tensor_sha(positions[1][0], torch) if len(positions) > 1 else None,
               "prefill_cache_length_before": before, "prefill_cache_length": result["runtime"]["prefill_cache_length"],
               "final_cache_length": result["runtime"]["cache_sequence_length"], "first_logits_sha256": tensor_sha(result["first_logits_cpu"], torch),
               "step_logits_sha256": steps, "final_merger_sha256": tensor_sha(features, torch),
               "consumed_features_sha256": tensor_sha(consumed, torch), "elapsed_seconds": result["elapsed_seconds"],
               "runtime_integrity": result["runtime_integrity"]}
        n = row["generated_tokens"]
        row["interface_checks"] = {
            "frozen_cpu_ingress_and_tokenization": all(row[key] == expected for key, expected in self.inputs[item["id"]][arm].items()),
            "one_rgb_and_vision_call": image.mode == "RGB" and row["image_slots"] == row["vision_calls"] == 1,
            "checkpoint_visual_features_reached_native_slots": features.shape[0] == VISUAL_K and torch.equal(features, consumed),
            "stock_mrope": torch.equal(prefill, expected) and torch.equal(core.rope_deltas, delta),
            "stock_cache": before == 0 and prefill_cache.tolist() == list(range(prompt_length)) and good_decode,
            "natural_complete_with_first_step": bool(n) and n == len(steps) == len(positions) == len(row["token_ids"])
                                                and not row["truncated"] and row["first_logits_sha256"] == steps[0]
                                                and bool(torch.isfinite(result["first_logits_cpu"]).all()),
            "engine_integrity": bool(row["runtime_integrity"]) and all(row["runtime_integrity"].values()),
        }
        return row

    def call(self, item, arm, kind):
        query = item["queries"][arm]
        row = {"id": item["id"], "parent": item["parent"], "kind": kind,
               **{key: query[key] for key in ("arm", "view", "color", "task")}}
        try:
            row.update(self.invoke(item, arm))
            if not all(row["interface_checks"].values()):
                failed = [key for key, good in row["interface_checks"].items() if not good]
                raise RuntimeError(f"Native request failed at {item['id']}/{arm}: {failed}")
            row["status"] = "complete"
        except BaseException as error:
            row.update(status="failed", error=repr(error))
            append(self.run / "requests.jsonl", row)
            raise
        append(self.run / "requests.jsonl", row)
        self.counts[kind] += 1
        return row

    def gates(self, items, gate_ids):
        fixtures = {item["id"]: item for item in items}
        report = {"passed": False, "expected_count": len(gate_ids) * len(GATE_ARMS), "comparisons": {}}
        for uid in gate_ids:
            raw, materialized = (self.call(fixtures[uid], arm, "gate") for arm in GATE_ARMS)
            report["comparisons"][uid] = {"native_stock_replay": {key: raw[key] == materialized[key] for key in REPLAY}}
            save(self.run / "gpu_gates.json", report)
        report["passed"] = (self.counts["gate"] == report["expected_count"] and all(
            all(fixture["native_stock_replay"].values()) for fixture in report["comparisons"].values()))
        save(self.run / "gpu_gates.json", report)
        if not report["passed"]:
            raise RuntimeError("Raw and materialized native stock identity failed")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    manifest, run = args.manifest.resolve(strict=True), args.run_dir.resolve()
    items, gate_ids = prepare(manifest)
    planned = {"gate": len(gate_ids) * len(GATE_ARMS), "qa": len(items) * len(ARMS)}
    setup = {"manifest": str(manifest), "manifest_sha256": sha(manifest), "parents": len(items), "gates": gate_ids,
             "arms": list(ARMS), "gate_arms": list(GATE_ARMS), "expected_counts": planned, "actual_visual_k": VISUAL_K,
             "actual_pixels": AREA, "max_new_tokens": CAP, "seconds": args.seconds}
    preflight_file = run / "worker_preflight.json"
    run.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        if preflight_file.exists():
            raise FileExistsError(f"Preserving existing processor witnesses: {preflight_file}")
        inputs = cpu_preflight(args.model, args.upstream, items, gate_ids)
        save(preflight_file, {**setup, "inputs": inputs, "model_weights_loaded": False, "gpu_launched": False})
        print(f"HierText CPU preflight passed on {len(items)} parents and {planned['qa']} marked question pairs", flush=True)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "gpu_gates.json", "status.json", "runtime.json")):
        raise FileExistsError(f"Use a fresh inference run: {run}")
    frozen = read(preflight_file)
    if any(frozen[key] != value for key, value in setup.items()):
        raise ValueError("Live manifest or worker budget differs from the frozen CPU preflight")
    setup["worker_preflight_sha256"] = sha(preflight_file)
    status(run, "loading", **setup, counts={})
    study, completed = None, 0
    try:
        engine = Engine(args.model, device=args.device, upstream_path=args.upstream)
        save(run / "runtime.json", engine.metadata)
        study = Study(engine, run, frozen["inputs"], args.seconds)
        status(run, "gates", **setup, counts={})
        study.gates(items, gate_ids)
        status(run, "running", **setup, counts=dict(study.counts), completed_parents=completed)
        for item in items:
            shift = int(digest_text(item["id"]), 16) % len(ARMS)
            rows = {arm: study.call(item, arm, "qa") for arm in ARMS[shift:] + ARMS[:shift]}
            if not all(all(values.values()) for values in same_view_checks(rows, measured=True).values()):
                raise RuntimeError(f"Marked view changed visual ingress or token layout: {item['id']}")
            completed += 1
            if completed % 4 == 0 or completed == len(items):
                status(run, "running", **setup, counts=dict(study.counts), completed_parents=completed)
                print(f"HierText completed {completed}/{len(items)} parents", flush=True)
        if dict(study.counts) != planned:
            raise RuntimeError(f"Unexpected request counts: {dict(study.counts)}")
        status(run, "complete", **setup, counts=dict(study.counts), completed_parents=completed)
    except BaseException as error:
        status(run, "failed", **setup, counts=dict(study.counts) if study else {}, completed_parents=completed,
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
