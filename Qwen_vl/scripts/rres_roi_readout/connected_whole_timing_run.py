"""Time raw-input connected and stock whole-page Qwen3 paths on four fixed pages."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from random import Random
from shutil import copy2, copytree
from statistics import median
import json
import math
import subprocess
import time

from PIL import Image
import numpy as np

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import connected_whole_quality_run as quality
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import tatdqa_native_cue_band as band
from scripts.rres_roi_readout import tatdqa_native_cue_geometry as geometry
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


ROOT = quality.BASE / "connected_whole_timing_qwen3_20261203_v2"
SOURCE = quality.BASE / "tatdqa_native_connected_fields_qwen3_20261203"
OPTICAL = quality.BASE / "cpu_tatdqa_native_connected_fields_20261203_v2"
GEOMETRY = geometry.OUT
MODULE = "scripts.rres_roi_readout.connected_whole_timing_run"
STUDY = "qwen3_known_box_connected_vs_raw_whole_fixed_16_timing"
SOURCE_SHA = "1adfdd6b1205c8274aac068bb07fb8e58bc5b030b1181d4fb42a03590c9649c1"
OPTICAL_SHA = "9d17ee2c1e1b0274f4575635843792df8ebd664989311257620be6e05443856f"
GEOMETRY_SHA = "fbebe9d4db94e5873f3c7e2a8d00de4f82cd684992d17e5a18acb0458a93a573"
CONNECTED = "connected98"
NATIVE, QUESTION, LETTERBOX = WHOLE = ("rres_native", "question_uniform118", "whole_letterbox96")
ARMS = (CONNECTED, *WHOLE)
NUM_TOKENS, REPEATS, SEED, SECONDS = 16, 3, 61203, 240
VISUAL = ("packed_pixels_sha256", "image_grid_thw", "actual_visual_k", "rgb_sha256",
          "context_bf16_sha256", "roi_bf16_sha256")
MEASURES = ("cpu_read_decode_ms", "cpu_resize_crop_ms", "cpu_processing_ms", "host_to_device_ms",
            "vision_cuda_ms", "ttft_ms", "generation_ttft_ms", "generation_ms", "request_ms")


def ms_since(start):
    return (time.perf_counter() - start) * 1000


def registered_recipe(optical_page, original_geometry):
    patches = {}
    for field in optical_page["fields"]:
        qualified = next(entry for entry in field["budgets"]["14"]
                         if entry["eligible"] and not entry["other_printed_digits"])
        patches[field["original_id"]] = {key: qualified[key] for key in ("source_box_xyxy", "canvas_wh", "fitted_wh")}
        patches[field["original_id"]].update(numeric_keep_xyxy=qualified["digit_support_xyxy"],
                                              label_support_xyxy=qualified["label_support_xyxy"])
    if len(patches) != 2:
        raise ValueError("A strict context must have both old connected render recipes")
    return {"raw": original_geometry["raw"], "context_wh": original_geometry["context"]["wh"],
            "context_fitted_wh": original_geometry["context_fitted_wh"], "context_origin_xy": original_geometry["context_origin_xy"],
            "patches": patches}


def source_rasters(raw, recipe, order, renderer):
    context, origin = renderer.canvas(raw, tuple(recipe["context_wh"]), tuple(recipe["context_fitted_wh"]))
    if tuple(origin) != tuple(recipe["context_origin_xy"]):
        raise ValueError("The original 70-token whole-page crop registration changed")
    views = [context]
    for key in order:
        patch = recipe["patches"][key]
        source, observed, _, _ = band.band_crop(raw, context, recipe, patch["source_box_xyxy"],
                                                 tuple(patch["canvas_wh"]), tuple(patch["fitted_wh"]), renderer)
        donor = np.asarray(source)
        result = np.array(observed, copy=True)
        for name in ("numeric_keep_xyxy", "label_support_xyxy"):
            x0, y0, x1, y1 = patch[name]
            result[y0:y1, x0:x1] = donor[y0:y1, x0:x1]
        views.append(Image.fromarray(result))
    return views


def load_raw(spec):
    with Image.open(spec["path"]) as image:
        return image.convert("RGB")


def whole_requests(raw, question):
    selected = (quality.FINE_REQUEST if quality.locator.question_hints(question)["text_readout"]
                else quality.NATIVE_REQUEST)
    return {NATIVE: quality.NATIVE_REQUEST, QUESTION: selected}


def source_items(cfg, originals):
    old = read(SOURCE / "manifest.json")
    physical = {p["parent"]: p for p in read(OPTICAL / "report.json")["pages"]}
    raster = {p["parent"]: p for p in read(GEOMETRY / "report.json")["pages"]}
    previous = {r["id"]: r["arms"]["real"] for r in originals["rows"]}
    renderer = frozen_renderer()
    out, proofs = [], {}
    for row in old["items"]:
        if not row["strict_two_numbers_only"] or row["image_order"] != "as_registered":
            continue
        uid, parent = row["original_id"], row["parent"]
        recipe = registered_recipe(physical[parent], raster[parent])
        raw = load_raw(recipe["raw"])
        if list(raw.size) != recipe["raw"]["wh"] or rgb_sha(raw) != recipe["raw"]["rgb_sha256"]:
            raise ValueError("The decoded raw page differs from the pinned source")
        prompt = row["question"] + quality.PROMPT_SUFFIX
        order = row["armed_field_order"]
        new = source_rasters(raw, recipe, order, renderer)
        _, proof = worker.stock_pack_images(new, prompt, *cfg, local_visual_k=(14, 14))
        if any(proof[k] != previous[row["id"]][k] for k in VISUAL) or proof["actual_visual_k"] != 98:
            raise ValueError("Raw render did not exactly reconstruct the registered real connected data")
        whole = whole_requests(raw, row["question"])
        receipts = {CONNECTED: proof}
        for name, request in whole.items():
            _, receipts[name] = quality.stock_whole(raw, prompt, request, cfg)
        _, receipts[LETTERBOX] = worker.stock_pack_images([quality.letterbox_whole(raw, renderer)], prompt, *cfg, local_visual_k=())
        if receipts[LETTERBOX]["actual_visual_k"] != 96:
            raise ValueError("Aspect-preserving whole-image control is not 96 actual tokens")
        best_request = quality.matched_request(raw)
        w, h = quality.native_wh(raw, best_request)
        out.append({"id": uid, "parent": parent, "question": row["question"], "prompt": prompt,
                    "recipe": recipe, "field_order": order, "stock_requested_k": whole,
                    "stock_atmost98_inventory": {"requested": best_request, "actual": w * h // 32**2}})
        proofs[uid] = receipts
    if len(out) != 8 or set(Counter(r["parent"] for r in out).values()) != {2}:
        raise ValueError("Required the four strict previously exposed parent pairs")
    return out, proofs


def schedule(items):
    rng = Random(SEED)
    per_parent = defaultdict(list)
    for item in items:
        per_parent[item["parent"]].append(item["id"])
    planned = []
    for phase, rounds in (("warmup", 1), ("timing", REPEATS)):
        for repeat in range(rounds):
            parents = list(per_parent)
            rng.shuffle(parents)
            for parent in parents:
                ids = list(per_parent[parent])
                rng.shuffle(ids)
                for uid in (ids[:1] if phase == "warmup" else ids):
                    arms = list(ARMS)
                    rng.shuffle(arms)
                    planned.extend({"phase": phase, "repeat": repeat, "id": uid, "parent": parent, "arm": arm} for arm in arms)
    return planned


def panel(run):
    digest = verify_freeze(run)
    manifest, proof, stage = (read(run / key) for key in ("manifest.json", "processor.json", "stage.json"))
    items = manifest["items"]
    ordered = stage["schedule"]
    if (manifest["study_kind"] != STUDY or manifest["source_sha256"] != SOURCE_SHA or manifest["optical_sha256"] != OPTICAL_SHA
            or manifest["geometry_sha256"] != GEOMETRY_SHA or len(items) != 8 or set(Counter(it["parent"] for it in items).values()) != {2}
            or stage["fixed_generate_tokens"] != NUM_TOKENS or stage["post_load_seconds"] != SECONDS
            or ordered != schedule(items) or Counter(r["phase"] for r in ordered) != {"warmup": 16, "timing": 96}
            or set(proof["rows"]) != {it["id"] for it in items} or proof["model_weights_loaded"] or proof["gpu_requests"]):
        raise ValueError("Connected raw-input timing panel or schedule changed")
    return digest, items, proof, ordered


def raw_preprocess(it, arm, processor, renderer):
    decode_start = time.perf_counter()
    raw = load_raw(it["recipe"]["raw"])
    decode_ms = ms_since(decode_start)
    raster_ms = 0.
    stock_resize = arm in (NATIVE, QUESTION)
    if not stock_resize:
        start = time.perf_counter()
        if arm == CONNECTED:
            images = source_rasters(raw, it["recipe"], it["field_order"], renderer)
        else:
            images = [quality.letterbox_whole(raw, renderer)]
        raster_ms = ms_since(start)
        image_options = {"do_resize": False}
    else:
        images = [raw]
    image_processor = processor.image_processor
    resize, calls = image_processor.resize, 0

    def timed_resize(*args, **kwargs):
        nonlocal raster_ms, calls
        stamp = time.perf_counter()
        result = resize(*args, **kwargs)
        raster_ms += ms_since(stamp)
        calls += 1
        return result

    before = time.perf_counter()
    if stock_resize:
        request = it["stock_requested_k"][arm]
        if arm == QUESTION and request != whole_requests(raw, it["question"])[QUESTION]:
            raise ValueError("Question-only timing policy changed the pre-registered route")
        size = 32 * 32 * request
        image_options = {"do_resize": True, "size": {"shortest_edge": size, "longest_edge": size}}
    content = [{"type": "image", "image": image} for image in images]
    rendered = processor.apply_chat_template([{"role": "user", "content": [*content, {"type": "text", "text": it["prompt"]}]}],
                                              tokenize=False, add_generation_prompt=True)
    if stock_resize:
        image_processor.resize = timed_resize
    try:
        packet = processor(text=[rendered], images=images, images_kwargs=image_options, return_tensors="pt")
    finally:
        if stock_resize:
            image_processor.resize = resize
    packing_ms = ms_since(before) - (raster_ms if stock_resize else 0)
    if calls != int(stock_resize):
        raise ValueError("Unexpected measured stock resize calls")
    return packet, {"cpu_read_decode_ms": decode_ms, "cpu_resize_crop_ms": raster_ms, "cpu_processing_ms": packing_ms}


def raw_entrance(items, expected, processor, render, torch):
    for it in items:
        for arm in ARMS:
            packet, timing = raw_preprocess(it, arm, processor, render)
            old = expected[it["id"]][arm]
            if (packet.image_grid_thw.tolist() != old["image_grid_thw"] or list(packet.pixel_values.shape) != old["pixel_values_shape"]
                    or worker.tensor_sha(packet.pixel_values.bfloat16(), torch) != old["packed_pixels_sha256"]
                    or worker.tensor_sha(packet.input_ids, torch) != old["input_ids_sha256"]
                    or worker.tensor_sha(packet.attention_mask, torch) != old["attention_mask_sha256"]
                    or any(value <= 0. for value in timing.values())):
                raise ValueError(f"Timed raw path fails stock equality for {it['id']}/{arm}")


def replay(run):
    _, items, expected, _ = panel(run)
    processor, _, _, torch, _ = worker.initialize(expected)
    torch.set_num_threads(4)
    raw_entrance(items, expected["rows"], processor, frozen_renderer(), torch)
    if torch.cuda.is_initialized():
        raise ValueError("Timing preflight must not initialize CUDA")
    print(f"Raw CPU timed path replays all {len(items) * len(ARMS)} stock packs", flush=True)


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(out):
    for root, digest in ((SOURCE, SOURCE_SHA), (OPTICAL, OPTICAL_SHA), (GEOMETRY, GEOMETRY_SHA)):
        if verify_freeze(root) != digest:
            raise ValueError("Expected the exact original connected roster and source registrations")
    history = read(SOURCE / "processor.json")
    processor, config, cls, torch, versions = worker.initialize(history)
    torch.set_num_threads(4)
    items, proofs = source_items((processor, config, cls, torch), history)
    raw_entrance(items, proofs, processor, frozen_renderer(), torch)
    if torch.cuda.is_initialized():
        raise ValueError("Timing freeze unexpectedly initialized CUDA")
    out.mkdir(exist_ok=False)
    mp, pp, sp = (out / key for key in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"study_kind": STUDY, "source_sha256": SOURCE_SHA, "optical_sha256": OPTICAL_SHA, "geometry_sha256": GEOMETRY_SHA,
              "items": items, "scope": "Four strict exposed TAT-DQA pages and both original questions, serial warm single request.",
              "known_box_limit": "Given source/crop coordinates. CPU decode and connected geometry rerender happen on every call. "
                                 "No localization, page retrieval, source registration or OCR is part of the measured path."})
    save(pp, {"rows": proofs, "runtime": versions, "gpu_requests": 0, "model_weights_loaded": False,
              "qwen3_deepstack_visual_indexes": history["qwen3_deepstack_visual_indexes"]})
    save(sp, {"fixed_generate_tokens": NUM_TOKENS, "schedule": schedule(items), "post_load_seconds": SECONDS,
              "seeding": SEED, "cpu_threads": 4, "timing_scope": "Warm OS cache, fresh PNG read/decode, CPU resize/patch reconstruction, "
              "stock packing, H2D, CUDA vision events, first emitted token and final detokenization. 16 greedy tokens without EOS stopping."})
    snap = out / "snapshot"
    copytree(SOURCE / "snapshot", snap)
    entry = Path(__file__).resolve()
    for dep in sorted(local_sources([entry, RENDERER])):
        target = snap / "Qwen_vl" / dep.relative_to(entry.parents[2])
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(dep, target)
    paths = (mp, pp, sp, RENDERER, SOURCE / "freeze.json", OPTICAL / "freeze.json", GEOMETRY / "freeze.json",
             *(path for path in snap.rglob("*") if path.is_file()))
    pinned = {row["path"]: row for root in (SOURCE, OPTICAL, GEOMETRY) for row in read(root / "freeze.json")["files"]}
    pinned.update({str(path): pin(path) for path in paths})
    save(out / "freeze.json", {"files": [pinned[key] for key in sorted(pinned)]})
    subprocess.run(command(out, "cpu-entrance"), cwd=snap / "Qwen_vl",
                   env=dict(environment(snap / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print("Connected raw/whole functional timing CPU preflight", verify_freeze(out), flush=True)


class TokenClock:
    def __init__(self):
        self.calls = 0
        self.first_token_at = None

    def put(self, tensor):
        # Transformers streams the prompt first, then one selected token at a time.
        if self.calls == 1:
            self.first_token_at = time.perf_counter()
        self.calls += 1

    def end(self):
        pass


def time_request(it, arm, processor, render, model, torch):
    torch.cuda.synchronize()
    frame_begin = time.perf_counter()
    packet, cpu = raw_preprocess(it, arm, processor, render)
    transfer_begin = time.perf_counter()
    packet = packet.to("cuda:0")
    torch.cuda.synchronize()
    h2d = ms_since(transfer_begin)
    start_visual, end_visual = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    vision_starts = 0

    def before_vision(*_):
        nonlocal vision_starts
        vision_starts += 1
        start_visual.record()

    def after_vision(*_):
        end_visual.record()

    clock = TokenClock()
    model_visual = model.model.visual
    with ExitStack() as stack:
        stack.enter_context(model_visual.register_forward_pre_hook(before_vision))
        stack.enter_context(model_visual.register_forward_hook(after_vision))
        gen_start = time.perf_counter()
        tokens = model.generate(**packet, do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True,
                                max_new_tokens=NUM_TOKENS, eos_token_id=None, forced_eos_token_id=None, stop_strings=None,
                                pad_token_id=processor.tokenizer.pad_token_id, streamer=clock)
        torch.cuda.synchronize()
        gen_ms = ms_since(gen_start)
    generated = tokens[0, packet.input_ids.shape[1]:].tolist()
    processor.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    full = ms_since(frame_begin)
    if (len(generated) != NUM_TOKENS or clock.calls != NUM_TOKENS + 1
            or clock.first_token_at is None or vision_starts != 1):
        raise ValueError("Timing job did not emit 16 tokens via one stock vision pass")
    return {**cpu, "host_to_device_ms": h2d, "vision_cuda_ms": start_visual.elapsed_time(end_visual),
            "ttft_ms": (clock.first_token_at - frame_begin) * 1000, "generation_ttft_ms": (clock.first_token_at - gen_start) * 1000,
            "generation_ms": gen_ms, "request_ms": full, "generated_tokens": len(generated), "vision_calls": 1}


def execute(run):
    from transformers import Qwen3VLForConditionalGeneration

    digest, items, expected, planned = panel(run)
    if any((run / key).exists() for key in ("requests.jsonl", "runtime.json", "status.json")):
        raise FileExistsError("Preserving the original timing attempt")
    processor, _, _, torch, versions = worker.initialize(expected)
    torch.set_num_threads(4)
    render = frozen_renderer()
    raw_entrance(items, expected["rows"], processor, render, torch)
    model, load = Qwen3VLForConditionalGeneration.from_pretrained(worker.qwen3.MODEL, dtype=torch.bfloat16,
                  attn_implementation="sdpa", local_files_only=True, low_cpu_mem_usage=True, output_loading_info=True,
                  device_map={"": "cuda:0"})
    model.eval().requires_grad_(False)
    if (any(load.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
            or model.model.visual.deepstack_visual_indexes != expected["qwen3_deepstack_visual_indexes"]
            or model.config._attn_implementation != "sdpa"):
        raise ValueError("Qwen3 stock checkpoint or the native vision implementation changed")
    save(run / "runtime.json", {**versions, "device": str(torch.cuda.get_device_name(0)), "dtype": "bfloat16",
              "attention": "sdpa", "torch_threads": torch.get_num_threads(), "greedy_fixed_tokens": NUM_TOKENS,
              "cuda_version": torch.version.cuda})
    lookup = {item["id"]: item for item in items}
    counts = Counter()
    begin = time.perf_counter()
    try:
        status(run, "running", counts={}, freeze_sha256=digest)
        with torch.inference_mode():
            for plan in planned:
                if time.perf_counter() - begin > SECONDS:
                    raise TimeoutError("The fixed-length timing window expired")
                uid, arm = plan["id"], plan["arm"]
                timings = time_request(lookup[uid], arm, processor, render, model, torch)
                append(run / "requests.jsonl", {**plan, **timings, "actual_visual_k": expected["rows"][uid][arm]["actual_visual_k"]})
                counts[plan["phase"]] += 1
        if counts != Counter(p["phase"] for p in planned):
            raise ValueError("Timing requests do not cover the pre-registered sequence")
        status(run, "complete", counts=dict(counts), freeze_sha256=digest, seconds=time.perf_counter() - begin)
    except BaseException as error:
        status(run, "failed", counts=dict(counts), freeze_sha256=digest, error=repr(error))
        raise


def stats(rows):
    def summary(values):
        samples = sorted(values)
        return {"median": median(samples), "p95_empirical": samples[math.ceil(.95 * len(samples)) - 1]}

    return {key: summary(row[key] for row in rows) for key in MEASURES}


def report(run):
    digest, _, expected, schedule_rows = panel(run)
    terminal = read(run / "status.json")
    ledger = run / "requests.jsonl"
    entries = [json.loads(row) for row in ledger.read_text().splitlines()]
    if (terminal["stage"] != "complete" or terminal["freeze_sha256"] != digest or len(entries) != len(schedule_rows)
            or any({key: row[key] for key in plan} != plan or row["actual_visual_k"] != expected["rows"][row["id"]][row["arm"]]["actual_visual_k"]
                   or row["generated_tokens"] != NUM_TOKENS or row["vision_calls"] != 1
                   or any(not math.isfinite(row[key]) or row[key] <= 0 for key in MEASURES)
                   for row, plan in zip(entries, schedule_rows, strict=True))):
        raise ValueError("Timing ledger, measured counts or input/token identities differ from the freeze")
    measured = [r for r in entries if r["phase"] == "timing"]
    panels = defaultdict(dict)
    for row in measured:
        panels[row["parent"], row["id"], row["repeat"]][row["arm"]] = row
    per_parent = defaultdict(lambda: defaultdict(list))
    for (parent, _, _), block in panels.items():
        for arm in WHOLE:
            per_parent[parent][arm].append({key: block[CONNECTED][key] - block[arm][key] for key in MEASURES})
    summary = {parent: {arm: {key: median(r[key] for r in diffs) for key in MEASURES} for arm, diffs in policies.items()}
               for parent, policies in per_parent.items()}
    output = run / "analysis/report.json"
    if output.exists():
        raise FileExistsError("Preserving existing timing results")
    save(output, {"study_kind": STUDY, "freeze_sha256": digest, "ledger_sha256": sha(ledger), "fixed_new_tokens": NUM_TOKENS,
                  "counts": terminal["counts"], "n_parent": len(summary), "n_paired_question_repetitions": len(panels),
                  "measurement_scope": "Given boxes and warm OS cache. End-to-end starts with reading the raw PNG and ends after "
                  "detokenization. Stock synchronous streaming records first token for both paths. No automatic localization.",
                  "by_arm": {arm: {"actual_k_values": sorted({r["actual_visual_k"] for r in measured if r["arm"] == arm}),
                                   "parts_ms": stats([r for r in measured if r["arm"] == arm])} for arm in ARMS},
                  "per_parent_paired_median_connected_minus_whole_ms": summary,
                  "paired_parent_median_connected_minus_whole_ms": {arm: {k: median(p[arm][k] for p in summary.values())
                                                                           for k in MEASURES} for arm in WHOLE}})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=ROOT)
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.cpu_entrance:
        replay(run)
    elif args.worker:
        execute(run)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "Qwen3 raw-input 16-token timing", post_load_seconds=SECONDS)
