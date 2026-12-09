"""Transfer the four constructed crop collisions to stock Qwen3-VL-8B at K=64."""

from argparse import ArgumentParser
from contextlib import ExitStack
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

from PIL import Image

from scripts.rres_budget_boundary import collision_worker as source
from scripts.rres_natural_readout.worker import load_input
from scripts.rres_patch_alignment.worker import rgb_sha, tensor_sha
from scripts.rres_repair.common import append, read, save, sha, status


MODEL = Path("/data/models/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/"
             "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
PYTHON = Path("/home/dell/miniconda3/envs/qwen3vl_clean/bin/python")
WH, GRID = (256, 256), [1, 16, 16]
K, CAP = 64, 2048
ARMS, EXPECTED = source.ARMS, source.EXPECTED
TEXT_LAYOUT = ("input_ids_sha256", "attention_mask_sha256", "prompt_sha256", "rendered_prompt_sha256",
               "same_prompt_tokens", "text_prompt_tokens", "visual_token_positions_sha256", "image_grid_thw",
               "actual_visual_k", "image_slots")
LANGUAGE_LAYOUT = (*TEXT_LAYOUT, "visual_position_mask_sha256", "prefill_position_ids_sha256",
                   "prefill_cache_position_sha256", "rope_deltas_sha256", "next_decode_position_ids_sha256",
                   "prefill_cache_length_before", "prefill_cache_length")
LOW_REPLAY = (*LANGUAGE_LAYOUT, "crop_sha256", "crop_rgb_sha256", "resized_rgb_sha256", "packed_pixels_sha256",
              "vision_calls", "donor_streams_sha256", "consumed_streams_sha256", "deepstack_injections_sha256",
              "first_logits_sha256", "step_logits_sha256", "answer", "token_ids", "final_cache_length",
              "first_decode_position_ids_sha256", "generated_tokens", "truncated")


def equal_fields(a, b, fields):
    return {field: a[field] == b[field] for field in fields}


def load_processor():
    import transformers

    if (transformers.__version__ != "4.57.6" or Path(sys.executable).resolve() != PYTHON.resolve()
            or not Path(transformers.__file__).resolve().is_relative_to(PYTHON.parents[1])):
        raise RuntimeError("Expected the local Qwen3-VL Transformers 4.57.6 environment")
    processor = transformers.AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    vision = processor.image_processor
    if (vision.patch_size, vision.merge_size, vision.temporal_patch_size) != (16, 2, 2):
        raise RuntimeError("Expected the stock Qwen3 16×16 patch and 2×2 merger")
    return processor


def pack(processor, manifest, view, prompt, torch, *, output_wh=WH):
    width, height = output_wh
    if any(side < 32 or side % 32 for side in (width, height)):
        raise ValueError(f"Expected exact 32-pixel Qwen3 merger dimensions: {output_wh}")
    grid = [1, height // 16, width // 16]
    cells = width * height // (32 * 32)
    relative = str(view["path"].relative_to(manifest.parent))
    _, original = load_input(manifest.parent, {**view, "path": relative}, materialized=True)
    raster = original.resize(output_wh, Image.Resampling.BICUBIC)
    messages = [{"role": "user", "content": [{"type": "image", "image": raster}, {"type": "text", "text": prompt}]}]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    packet = processor(text=[rendered], images=[raster], images_kwargs={"do_resize": False}, return_tensors="pt")
    ids, masks = packet.input_ids, packet.attention_mask
    slots = torch.nonzero(ids[0] == processor.image_token_id).flatten()
    if (packet.image_grid_thw.tolist() != [grid] or list(packet.pixel_values.shape) != [4 * cells, 1536]
            or ids.shape[0] != 1 or int(slots.numel()) != cells or not bool((masks == 1).all())
            or rendered.count(processor.image_token) != 1):
        raise ValueError(f"Expected one unmodified {width}×{height} Qwen3 image and no other processor slots")
    witness = {"crop_sha256": view["sha256"], "crop_rgb_sha256": rgb_sha(original), "resized_rgb_sha256": rgb_sha(raster),
               "image_wh": list(raster.size), "image_grid_thw": packet.image_grid_thw.tolist(), "actual_visual_k": cells, "image_slots": 1,
               "pixel_values_shape": list(packet.pixel_values.shape), "packed_pixels_sha256": tensor_sha(packet.pixel_values.bfloat16(), torch),
               "input_ids_sha256": tensor_sha(ids, torch), "attention_mask_sha256": tensor_sha(masks, torch),
               "prompt_sha256": source.crossover.digest_text(prompt), "rendered_prompt_sha256": source.crossover.digest_text(rendered),
               "same_prompt_tokens": int(ids.shape[1]), "text_prompt_tokens": int(ids.shape[1]) - cells,
               "visual_token_positions_sha256": tensor_sha(slots, torch)}
    return packet, witness


def cpu_inputs(processor, manifest, items, torch):
    inputs = {}
    for item in items:
        receipts = {arm: pack(processor, manifest, item["views"][arm], item["prompt"], torch)[1] for arm in ARMS}
        low, other_low, first, second = (receipts[arm] for arm in ARMS)
        if (low != other_low or first["resized_rgb_sha256"] == second["resized_rgb_sha256"]
                or first["packed_pixels_sha256"] == second["packed_pixels_sha256"]
                or any(not all(equal_fields(low, row, TEXT_LAYOUT).values()) for row in receipts.values())):
            raise ValueError(f"Qwen3 preprocessing changed the low collision or distinct source control: {item['id']}")
        inputs[item["id"]] = receipts
    return inputs


def versions(processor):
    return {"python": sys.executable, "torch": importlib.metadata.version("torch"),
            "transformers": importlib.metadata.version("transformers"), "pillow": importlib.metadata.version("Pillow"),
            "processor_class": type(processor).__name__, "processor_source": inspect.getfile(type(processor)),
            "image_processor_source": inspect.getfile(type(processor.image_processor)), "checkpoint": str(MODEL)}


def generate(model, processor, packet, expected, deadline, torch, *, allow_truncated=False):
    from transformers import StoppingCriteria, StoppingCriteriaList

    class Deadline(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.full((input_ids.shape[0],), time.perf_counter() >= deadline,
                              device=input_ids.device, dtype=torch.bool)

    core = model.model
    traces, positions, logits, injected = {}, [], [], []
    device = next(model.parameters()).device
    packet = packet.to(device)
    original_deepstack = core.language_model._deepstack_process
    grid, cells = expected["image_grid_thw"], expected["actual_visual_k"]
    expected_ids = packet.input_ids
    mask = expected_ids == processor.image_token_id
    n = expected_ids.shape[1]
    expected_pos, expected_delta = core.get_rope_index(expected_ids, packet.image_grid_thw, attention_mask=packet.attention_mask)

    def core_input(_module, _args, kwargs):
        if kwargs.get("pixel_values") is not None:
            if "receiver" in traces or (tensor_sha(kwargs["input_ids"], torch) != expected["input_ids_sha256"]
                                        or tensor_sha(kwargs["attention_mask"], torch) != expected["attention_mask_sha256"]
                                        or kwargs["image_grid_thw"].tolist() != grid):
                raise RuntimeError("Stock prefill received different pixels, IDs, or grid")
            traces["receiver"] = True

    def vision(_module, args, kwargs, output):
        if ("donor" in traces or kwargs["grid_thw"].tolist() != grid
                or tensor_sha(args[0], torch) != expected["packed_pixels_sha256"]):
            raise RuntimeError("Expected exactly one physical Qwen3 vision encode with frozen BF16 patch values")
        main, ds = output
        if len(ds) != 3 or any(stream.ndim != 2 or stream.shape[0] != cells or stream.shape != main.shape
                               for stream in (main, *ds)):
            raise RuntimeError(f"Expected a main stream and exactly three stock {cells}-row DeepStack streams")
        traces["donor"] = [tensor_sha(stream, torch) for stream in (main, *ds)]

    def language(_module, _args, kwargs):
        cache = kwargs["past_key_values"]
        before = int(cache.get_seq_length()) if cache is not None else 0
        pos, cache_pos = kwargs["position_ids"], kwargs["cache_position"]
        visual_mask, ds = kwargs["visual_pos_masks"], kwargs["deepstack_visual_embeds"]
        if not positions:
            if (before != 0 or not torch.equal(pos, expected_pos) or not torch.equal(visual_mask, mask)
                    or ds is None or len(ds) != 3 or cache_pos.tolist() != list(range(n))):
                raise RuntimeError("Prefill did not use the stock one-image mask, mRoPE, or empty cache")
            traces["consumed"] = [tensor_sha(stream, torch) for stream in (kwargs["inputs_embeds"][mask], *ds)]
            traces["mask"] = tensor_sha(visual_mask, torch)
        elif (visual_mask is not None or ds is not None or before != n + len(positions) - 1
              or cache_pos.tolist() != [before] or not torch.equal(pos, (expected_delta + before).view(1, 1, 1).expand(3, 1, 1))):
            raise RuntimeError("Stock cached decoding did not preserve native positions and cache sequence")
        positions.append((tensor_sha(pos, torch), tensor_sha(cache_pos, torch), before))

    def deepstack(state, visual_mask, features):
        if not torch.equal(visual_mask, mask):
            raise RuntimeError("A DeepStack injection used different visual token slots")
        injected.append(tensor_sha(features, torch))
        return original_deepstack(state, visual_mask, features)

    if time.perf_counter() >= deadline:
        raise TimeoutError("The bounded Qwen3 work interval expired before this request")
    with ExitStack() as stack:
        stack.enter_context(core.register_forward_pre_hook(core_input, with_kwargs=True))
        stack.enter_context(core.visual.register_forward_hook(vision, with_kwargs=True))
        stack.enter_context(core.language_model.register_forward_pre_hook(language, with_kwargs=True))
        stack.enter_context(patch.object(core.language_model, "_deepstack_process", new=deepstack))
        stack.enter_context(model.lm_head.register_forward_hook(lambda _m, _a, out: logits.append(tensor_sha(out[0, -1], torch))))
        result = model.generate(**packet, do_sample=False, temperature=None, top_p=None, top_k=None,
                                use_cache=True, max_new_tokens=CAP, return_dict_in_generate=True,
                                pad_token_id=processor.tokenizer.pad_token_id, stopping_criteria=StoppingCriteriaList([Deadline()]))
    if time.perf_counter() >= deadline:
        raise TimeoutError("The bounded Qwen3 work interval expired during this request")
    output = result.sequences[0, n:].tolist()
    count = len(output)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    truncated = count >= CAP and output[-1] not in eos_ids
    if (not traces.get("receiver") or traces.get("donor") != traces.get("consumed") or not traces.get("consumed")
            or injected != traces["consumed"][1:] or not 0 < count == len(logits) == len(positions)
            or result.past_key_values.get_seq_length() != n + count - 1 or (truncated and not allow_truncated)
            or not torch.equal(expected_delta, core.rope_deltas)):
        raise RuntimeError("Missing exact four-stream consumption or complete natural generation")
    return {**expected, "vision_calls": 1, "donor_streams_sha256": traces["donor"], "consumed_streams_sha256": traces["consumed"],
            "deepstack_injections_sha256": injected, "visual_position_mask_sha256": traces["mask"],
            "prefill_position_ids_sha256": positions[0][0], "prefill_cache_position_sha256": positions[0][1],
            "rope_deltas_sha256": tensor_sha(expected_delta, torch),
            "next_decode_position_ids_sha256": tensor_sha((expected_delta + n).view(1, 1, 1).expand(3, 1, 1), torch),
            "first_decode_position_ids_sha256": positions[1][0] if count > 1 else None,
            "prefill_cache_length_before": positions[0][2], "prefill_cache_length": n,
            "final_cache_length": int(result.past_key_values.get_seq_length()), "first_logits_sha256": logits[0],
            "step_logits_sha256": logits, "token_ids": output, "generated_tokens": count, "truncated": truncated,
            "answer": processor.tokenizer.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)}


def report(run, items, setup):
    terminal, preflight_path = read(run / "status.json"), run / "worker_preflight.json"
    preflight = read(preflight_path)
    if (terminal["stage"] != "complete" or terminal["manifest_sha256"] != setup["manifest_sha256"]
            or terminal["counts"] != EXPECTED or terminal["completed_parents"] != len(items)
            or preflight["manifest_sha256"] != setup["manifest_sha256"] or preflight["expected_counts"] != EXPECTED
            or terminal["worker_preflight_sha256"] != sha(preflight_path)):
        raise ValueError("Expected the complete frozen Qwen3 collision ledger")
    roster = {item["id"]: item for item in items}
    rows = {}
    with (run / "requests.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            uid, arm = key = (row["id"], row["arm"])
            if (uid not in roster or arm not in ARMS or key in rows or row["parent"] != roster[uid]["parent"]
                    or row["kind"] != "qa" or row["status"] != "complete" or row["vision_calls"] != 1 or row["truncated"]
                    or not all(equal_fields(row, preflight["inputs"][uid][arm], preflight["inputs"][uid][arm]).values())
                    or len(row["donor_streams_sha256"]) != 4 or row["donor_streams_sha256"] != row["consumed_streams_sha256"]
                    or row["deepstack_injections_sha256"] != row["consumed_streams_sha256"][1:]
                    or row["prefill_cache_length_before"] != 0 or row["prefill_cache_length"] != row["same_prompt_tokens"]
                    or not 0 < row["generated_tokens"] == len(row["token_ids"]) == len(row["step_logits_sha256"])
                    or row["final_cache_length"] != row["prefill_cache_length"] + row["generated_tokens"] - 1
                    or row["first_logits_sha256"] != row["step_logits_sha256"][0]):
                raise ValueError(f"Invalid compound vision and output receipt: {key}")
            rows[key] = row
    if rows.keys() != {(uid, arm) for uid in roster for arm in ARMS}:
        raise ValueError("Ledger does not contain all 16 four-way requests")
    results = []
    for item in items:
        panel = {arm: rows[item["id"], arm] for arm in ARMS}
        a, b, c, d = (panel[arm] for arm in ARMS)
        exact = equal_fields(a, b, LOW_REPLAY)
        layout = {arm: equal_fields(a, row, LANGUAGE_LAYOUT) for arm, row in panel.items()}
        low_correct = {"6": a["answer"].strip() == "6", "8": b["answer"].strip() == "8"}
        source_correct = {"6": c["answer"].strip() == "6", "8": d["answer"].strip() == "8"}
        low_ok, layout_ok = all(exact.values()), all(all(fields.values()) for fields in layout.values())
        results.append({"id": item["id"], "parent": item["parent"], "answers": {arm: row["answer"] for arm, row in panel.items()},
                        "token_ids": {arm: row["token_ids"] for arm, row in panel.items()}, "low_exact_replay": low_ok,
                        "low_replay_checks": exact, "layout_identity": layout_ok, "layout_checks": layout,
                        "low_exact_correct": low_correct, "source_exact_correct": source_correct,
                        "both_source_exact": all(source_correct.values()), "low_can_distinguish_siblings": a["token_ids"] != b["token_ids"],
                        "strict_source_acquisition_witness": low_ok and layout_ok and all(source_correct.values()) and not all(low_correct.values())})
    low_count = sum(row["low_exact_replay"] for row in results)
    layout_count = sum(row["layout_identity"] for row in results)
    source_count = sum(row["both_source_exact"] for row in results)
    verified = low_count == layout_count == len(items)
    save(run / "analysis/report.json", {"protocol": "Qwen3-VL-8B fixed-K constructed ROI collision", "manifest_sha256": setup["manifest_sha256"],
                                         "requests_sha256": sha(run / "requests.jsonl"), "parents": len(items), "counts": EXPECTED,
                                         "visual_k": K, "status": "complete" if verified else "hold_input_or_replay_identity",
                                         "low_exact_replay_parents": low_count, "matched_layout_parents": layout_count,
                                         "source_both_correct_parents": source_count,
                                         "strict_source_acquisition_witnesses": sum(row["strict_source_acquisition_witness"] for row in results),
                                         "items": results})
    if not verified:
        raise RuntimeError("Matched input layout or low sibling replay was not exact")
    print(f"Qwen3 low sibling exact replay {low_count}/{len(items)}, both source labels exact {source_count}/{len(items)}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=420)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    manifest, run = args.manifest.resolve(strict=True), args.run_dir.resolve()
    items = source.prepare(manifest)
    setup = {"manifest": str(manifest), "manifest_sha256": sha(manifest), "parents": len(items), "arms": list(ARMS),
             "expected_counts": EXPECTED, "actual_visual_k": K, "max_new_tokens": CAP, "seconds": args.seconds,
             "image_wh": list(WH), "checkpoint": str(MODEL), "resize": "Pillow RGB bicubic 224x224 to 256x256"}
    if args.report_only:
        report(run, items, setup)
        return
    import torch

    run.mkdir(parents=True, exist_ok=True)
    preflight_path = run / "worker_preflight.json"
    processor = load_processor()
    provenance = versions(processor)
    if args.preflight:
        if preflight_path.exists():
            raise FileExistsError(f"Preserving recorded CPU input witnesses: {preflight_path}")
        inputs = cpu_inputs(processor, manifest, items, torch)
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU preflight unexpectedly initialized CUDA")
        save(preflight_path, {**setup, "runtime": provenance, "inputs": inputs, "model_weights_loaded": False, "gpu_launched": False})
        print("Qwen3 CPU preflight verified all 16 256×256 raster packs on the fixed 64-cell lattice", flush=True)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "status.json", "runtime.json")):
        raise FileExistsError(f"Use a fresh isolated inference run: {run}")
    archived = read(preflight_path)
    if any(archived[key] != value for key, value in setup.items()) or archived["runtime"] != provenance:
        raise ValueError("Live run differs from the frozen Qwen3 CPU preflight")
    setup["worker_preflight_sha256"] = sha(preflight_path)
    status(run, "loading", **setup, counts={"qa": 0})
    done, completed = 0, 0
    try:
        from transformers import Qwen3VLForConditionalGeneration

        model, loading = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
            low_cpu_mem_usage=True, output_loading_info=True, device_map={"": "cuda:0"})
        if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Unexpected checkpoint loading result: {loading}")
        model.eval().requires_grad_(False)
        if len(model.model.visual.deepstack_visual_indexes) != 3 or getattr(model.config, "_attn_implementation", None) != "sdpa":
            raise RuntimeError("Expected the pinned checkpoint's full stock DeepStack and SDPA path")
        torch.cuda.synchronize()
        save(run / "runtime.json", {**provenance, "model_source": inspect.getfile(type(model)), "dtype": "bfloat16",
                                    "attn_implementation": "sdpa", "loading_info": loading, "natural_greedy": True})
        deadline = time.perf_counter() + args.seconds
        status(run, "running", **setup, counts={"qa": 0}, completed_parents=0)
        for item in items:
            shift = int(source.crossover.digest_text(item["id"]), 16) % len(ARMS)
            for arm in ARMS[shift:] + ARMS[:shift]:
                row = {"id": item["id"], "parent": item["parent"], "arm": arm, "kind": "qa"}
                try:
                    packet, witness = pack(processor, manifest, item["views"][arm], item["prompt"], torch)
                    if witness != archived["inputs"][item["id"]][arm]:
                        raise RuntimeError("Live processor output differs from archived CPU pack")
                    with torch.inference_mode():
                        row.update(generate(model, processor, packet, witness, deadline, torch))
                    row["status"] = "complete"
                except BaseException as error:
                    row.update(status="failed", error=repr(error))
                    append(run / "requests.jsonl", row)
                    raise
                append(run / "requests.jsonl", row)
                done += 1
            completed += 1
            status(run, "running", **setup, counts={"qa": done}, completed_parents=completed)
        status(run, "complete", **setup, counts={"qa": done}, completed_parents=completed)
    except BaseException as error:
        status(run, "failed", **setup, counts={"qa": done}, completed_parents=completed,
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
