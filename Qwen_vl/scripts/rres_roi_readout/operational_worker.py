"""Run the frozen TextVQA whole-image and matched oracle-crop pilot."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
from pathlib import Path
import os
import time
import traceback

from PIL import Image

from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_crop_probe.inputs import PairPrompt, area_tokens, dimensions
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status


ARMS = ("native", "question_uniform118", "context_lowcrop", "context_sourcecrop")
PAIRS = ARMS[2:]
CAP = 2048
FIXED = 16
PARENTS = 56
GATES = 2
TIMING_PARENTS = 8
REPEATS = 2
GRAY = (128, 128, 128)


def digest(value):
    return sha256(value).hexdigest()


def tensor_digest(tensor, torch):
    return digest(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())


def inside(directory, relative):
    path = (directory / relative).resolve(strict=True)
    if not path.is_relative_to(directory):
        raise ValueError(f"Image leaves the frozen manifest directory: {relative}")
    return path


def load_roster(manifest, panel, *, roster_check=None, uniform_baseline=False):
    payload, plan = read(manifest), read(panel)
    gates, timing = plan["gate_ids"], plan["timing_ids"]
    rows = payload["items"]
    items = {row["id"]: row for row in rows}
    if (len(items) != len(rows) or len({row["parent"] for row in rows}) != len(rows)
            or len(set(gates)) != GATES or len(gates) != GATES
            or len(set(timing)) != len(timing)
            or not set(gates + timing) <= items.keys()
            or plan.get("manifest_sha256", sha(manifest)) != sha(manifest)):
        raise ValueError("Frozen QA, gate or fixed-length timing roster does not match the protocol")
    if roster_check is None:
        if (len(items) != PARENTS or len(timing) != TIMING_PARENTS
                or Counter(items[uid]["height_band"] for uid in timing) != {row["height_band"]: 2 for row in rows}):
            raise ValueError("Frozen pilot counts or timing bands do not match the protocol")
    else:
        roster_check(payload, plan, items)
    for item in rows:
        upscale = uniform_baseline or bool(question_hints(item["question"])["text_readout"])
        if (set(item["arms"]) != set(ARMS) or not item["question"].strip() or not item["prompt"].strip()
                or upscale != item["topic_upsampled"]):
            raise ValueError(f"Unexpected prompt or frozen topic decision: {item['id']}")
        raw = item["raw"]
        raw_path = inside(manifest.parent, raw["path"])
        if sha(raw_path) != raw["sha256"]:
            raise ValueError(f"Original JPEG hash differs for {item['id']}")
        item["raw_path"] = str(raw_path)
        for arm, spec in item["arms"].items():
            views = spec["views"]
            n = 2 if arm in PAIRS else 1
            if (len(views) != n or spec["image_slots"] != n
                    or [view["grid"] for view in views] != spec["grid_thw"]
                    or any(list(dimensions(view["grid"])) != view["wh"] for view in views)
                    or sum(area_tokens(view["wh"]) for view in views) != spec["actual_visual_k"]
                    or 4 * spec["actual_visual_k"] != spec["packed_vision_rows"]):
                raise ValueError(f"Frozen visual grid or image slots differ for {item['id']}/{arm}")
            for view in views:
                if sha(inside(manifest.parent, view["path"])) != view["sha256"]:
                    raise ValueError(f"Frozen audit raster differs for {item['id']}/{arm}")
        low, source = (item["arms"][arm] for arm in PAIRS)
        if (low["views"][0] != source["views"][0] or low["grid_thw"] != source["grid_thw"]
                or low["views"][1]["rgb_sha256"] == source["views"][1]["rgb_sha256"]):
            raise ValueError(f"Crop source is not the sole matched-pair intervention: {item['id']}")
    return items, gates, timing


def make_pair(item, arm):
    geometry = item["crop_status"]
    views = item["arms"][arm]["views"]
    with Image.open(item["raw_path"]) as image:
        raw = image.convert("RGB")
    if list(raw.size) != item["raw"]["wh"]:
        raise RuntimeError(f"Original decoded JPEG changed size: {item['id']}")
    context = Image.new("RGB", tuple(views[0]["wh"]), GRAY)
    context.paste(raw.resize(tuple(geometry["context_fit_wh"]), Image.Resampling.BICUBIC),
                  tuple(geometry["context_origin_xy"]))
    from_source = arm == "context_sourcecrop"
    raster = raw if from_source else context
    box = geometry["source_box" if from_source else "context_box"]
    roi = raster.resize(tuple(geometry["crop_fit_wh"]), Image.Resampling.BICUBIC, box=tuple(box))
    crop = Image.new("RGB", tuple(views[1]["wh"]), GRAY)
    crop.paste(roi, tuple(geometry["crop_origin_xy"]))
    return [context, crop]


class ObserveProcessor:
    def __init__(self, processor, observed):
        self.processor, self.observed = processor, observed

    def __getattr__(self, name):
        return getattr(self.processor, name)

    def __call__(self, **kwargs):
        batch = self.processor(**kwargs)
        self.observed["packed"] = batch.pixel_values.detach()
        self.observed["attention_mask"] = batch.attention_mask.detach()
        return batch


@contextmanager
def request_images(engine, item, arm, capture, *, time_photo_input=False, pair_loader=make_pair):
    stock_process, stock_processor = engine.process_vision_info, engine.processor
    pair = item["arms"][arm]["image_slots"] == 2
    observed = {}

    def process(batch):
        input_started = time.perf_counter() if time_photo_input else None
        if pair:
            content = batch[0][0]["content"]
            if [element["type"] for element in content] != ["image", "image", "text"] or not content[1].get("_crop_probe"):
                raise RuntimeError("Paired request did not render the two registered image slots")
            images, videos = pair_loader(item, arm), None
        else:
            images, videos = stock_process(batch)
        if input_started is not None:
            observed["photo_input_ms"] = 1000 * (time.perf_counter() - input_started)
        if capture:
            observed["images"] = images
        return images, videos

    if pair or capture or time_photo_input:
        engine.process_vision_info = process
    if pair:
        engine.processor = PairPrompt(stock_processor, capture=False)
    if capture:
        engine.processor = ObserveProcessor(engine.processor, observed)
    try:
        yield observed
    finally:
        engine.process_vision_info, engine.processor = stock_process, stock_processor


def arm_order(identity, repetition):
    return sorted(ARMS, key=lambda arm: digest(f"rres-operational-20261202/{identity}/{repetition}/{arm}".encode()))


def run_request(engine, item, arm, kind, repeat, deadline, *, uniform_baseline=False, pair_loader=make_pair):
    capture = kind != "timing"
    forced = kind == "timing"
    cap = FIXED if forced else CAP
    plan_start = time.perf_counter()
    spec = item["arms"][arm]
    if arm == "question_uniform118" and not uniform_baseline:
        trigger = bool(question_hints(item["question"])["text_readout"])
        if trigger != item["topic_upsampled"]:
            raise RuntimeError("Live topic selector differs from frozen question-only decision")
        requested = (spec if trigger else item["arms"]["native"])["views"][0]["requested_pixels"]
    else:
        requested = spec["views"][0]["requested_pixels"]
    planning_ms = 1000 * (time.perf_counter() - plan_start)
    vision = []

    def count_vision(module, args, kwargs):
        del module
        pixels = args[0] if args else kwargs["hidden_states"]
        grid = kwargs["grid_thw"] if "grid_thw" in kwargs else args[1]
        vision.append((int(pixels.shape[0]), int(grid.shape[0])))

    with request_images(engine, item, arm, capture, time_photo_input=uniform_baseline, pair_loader=pair_loader) as observed:
        with engine.model.model.visual.register_forward_pre_hook(count_vision, with_kwargs=True):
            result = engine.answer(item["raw_path"], item["prompt"], variant="full", keep_ratio=1.0,
                                   min_pixels=requested, max_pixels=requested, max_new_tokens=cap,
                                   force_length=forced, deadline=deadline, gate_mode=capture)
    trace = result["runtime"]
    prefill = trace["prefill"] or {}
    grid = result["image_grid_thw"] or []
    integrity = {**result["runtime_integrity"], "one_actual_vision_forward": len(vision) == 1,
                 "actual_vision_inputs_match_frozen": vision == [(spec["packed_vision_rows"], spec["image_slots"])],
                 "actual_grid_matches_frozen": grid == spec["grid_thw"],
                 "visual_k_matches_frozen": result["actual_keep_tokens"] == spec["actual_visual_k"],
                 "zero_cache_before_prefill": prefill.get("cache_length_before") == 0,
                 "deadline_respected": not result["deadline_exceeded_on_return"]}
    row = {"id": item["id"], "parent": item["parent"], "arm": arm, "kind": kind, "repeat": repeat,
           "status": result["status"], "answer": result["text"], "token_ids": result["output_token_ids"],
           "generated_tokens": result["generated_tokens"], "truncated": result["truncated"], "max_new_tokens": cap,
           "force_length": forced, "elapsed_ms": result["elapsed_ms"] + planning_ms, "selector_ms": planning_ms,
           "first_token_seconds": None if result["first_token_seconds"] is None else result["first_token_seconds"] + planning_ms / 1000,
           "first_logits_seconds": None if result["first_logits_seconds"] is None else result["first_logits_seconds"] + planning_ms / 1000,
           "stage_milliseconds": result["stage_milliseconds"], "peak_allocated_bytes": result["peak_allocated_bytes"],
           "image_grid_thw": grid, "visual_k": result["actual_keep_tokens"], "image_slots": len(grid),
           "packed_vision_rows": result["pixel_values_shape"][0] if result["pixel_values_shape"] else None,
           "vision_calls": len(vision), "input_ids_sha256": result["input_ids_sha256"],
           "rendered_prompt_sha256": digest(json.dumps(result["rendered_prompt"], ensure_ascii=False).encode("utf-8"))
           if result["rendered_prompt"] else None,
           "prompt_sha256": digest(item["prompt"].encode()), "requested_pixels": requested,
           "source_sha256": item["raw"]["sha256"], "runtime_integrity": integrity}
    if uniform_baseline:
        row["photo_input_ms"] = observed.get("photo_input_ms")
        integrity["photo_input_timing_observed"] = (row["photo_input_ms"] is not None
                                                    and 0 <= row["photo_input_ms"] <= row["elapsed_ms"])
    if capture and "packed" in observed and "images" in observed:
        pixels = observed["packed"].to(engine.torch.bfloat16)
        count = 4 * area_tokens(spec["views"][0]["wh"])
        rgb = [digest(image.tobytes()) for image in observed["images"]]
        integrity["actual_rgb_matches_frozen"] = rgb == [view["rgb_sha256"] for view in spec["views"]]
        row.update(view_rgb_sha256=rgb, context_rgb_sha256=rgb[0], crop_rgb_sha256=rgb[1] if len(rgb) == 2 else None,
                   context_patch_sha256=tensor_digest(pixels[:count], engine.torch),
                   crop_patch_sha256=tensor_digest(pixels[count:], engine.torch) if spec["image_slots"] == 2 else None,
                   attention_mask_sha256=tensor_digest(observed["attention_mask"], engine.torch),
                   prefill_position_ids_sha256=(prefill.get("position_ids") or {}).get("sha256"),
                   prefill_cache_position_sha256=(prefill.get("cache_position") or {}).get("sha256"),
                   prefill_attention_mask_shape=prefill.get("attention_mask_shape"),
                   rope_deltas_sha256=(trace.get("rope_deltas") or {}).get("sha256"))
        integrity["prefill_positions_observed"] = bool(row["prefill_position_ids_sha256"] and row["prefill_cache_position_sha256"]
                                                       and row["rope_deltas_sha256"])
    elif capture:
        integrity["actual_rgb_matches_frozen"] = False
    return row


PAIR_KEYS = ("source_sha256", "prompt_sha256", "rendered_prompt_sha256", "input_ids_sha256", "image_grid_thw",
             "image_slots", "visual_k", "packed_vision_rows", "requested_pixels")
GATE_KEYS = (*PAIR_KEYS, "context_rgb_sha256", "context_patch_sha256", "attention_mask_sha256",
             "prefill_position_ids_sha256", "prefill_cache_position_sha256", "prefill_attention_mask_shape", "rope_deltas_sha256")


def compare_pair(rows, gate):
    low, source = (rows[arm] for arm in PAIRS)
    checks = {key: low[key] == source[key] for key in (GATE_KEYS if gate else PAIR_KEYS)}
    if gate:
        checks.update(distinct_crop_rgb=low["crop_rgb_sha256"] != source["crop_rgb_sha256"],
                      distinct_crop_bf16=low["crop_patch_sha256"] != source["crop_patch_sha256"],
                      all_four_live_valid=all(all(row["runtime_integrity"].values()) for row in rows.values()))
    return checks


def cpu_preflight(items, gates, timing, manifest, panel, run, *, provenance=None):
    from qwen_vl_utils.vision_process import fetch_image

    for item in items.values():
        for arm, spec in item["arms"].items():
            requested = spec["views"][0]["requested_pixels"]
            if arm in PAIRS:
                images = make_pair(item, arm)
            else:
                images = [fetch_image({"image": "file://" + item["raw_path"],
                                       "min_pixels": requested, "max_pixels": requested})]
            if any(image.mode != "RGB" or list(image.size) != view["wh"] or digest(image.tobytes()) != view["rgb_sha256"]
                   for image, view in zip(images, spec["views"], strict=True)):
                raise ValueError(f"Runtime JPG replay differs from frozen raster: {item['id']}/{arm}")
    save(run / "worker_preflight.json", {"passed": True, "manifest_sha256": sha(manifest), "panel_sha256": sha(panel),
         "parents": len(items), "gate_ids": gates, "timing_ids": timing, "rgb_replays": len(items) * len(ARMS),
         "gpu_requests": 0, **(provenance or {})})


def run_study(engine, monitor, items, gates, timing, run, seconds, progress, *, uniform_baseline=False):
    started = time.perf_counter()
    deadline = started + seconds

    def call(uid, arm, kind, repeat=None):
        if time.perf_counter() >= deadline:
            raise TimeoutError("Registered post-load deadline expired")
        before = monitor.sample() if kind == "timing" else None
        if before is not None and monitor.gpu.external(before):
            raise RuntimeError("External GPU work appeared before a fixed-length timing request")
        row = run_request(engine, items[uid], arm, kind, repeat, deadline, uniform_baseline=uniform_baseline)
        if before is not None:
            after = monitor.sample()
            resource = monitor.competition(before["unix"], after["unix"])
            row.update(resource=resource, resource_competed=resource["resource_competed"])
        append(run / "requests.jsonl", row)
        progress["counts"][kind] += 1
        status(run, kind, **progress, current={"id": uid, "arm": arm, "repeat": repeat})
        if row["status"] != "complete" or not all(row["runtime_integrity"].values()) or row.get("resource_competed"):
            raise RuntimeError(f"Actual generation, visual intake, or timing resource checks failed: {uid}/{arm}/{kind}")
        return row

    comparisons = {}
    for uid in gates:
        rows = {arm: call(uid, arm, "gate") for arm in arm_order(uid, "gate")}
        comparisons[uid] = compare_pair(rows, gate=True)
    passed = all(all(comparison.values()) for comparison in comparisons.values())
    save(run / "gpu_gates.json", {"passed": passed, "comparisons": comparisons, "expected_count": GATES * len(ARMS)})
    if not passed:
        raise RuntimeError("Actual low/source crop pair changed its context, mask or language positions")
    for repeat in range(REPEATS):
        for uid in timing:
            rows = {arm: call(uid, arm, "timing", repeat) for arm in arm_order(uid, repeat)}
            if not all(compare_pair(rows, gate=False).values()):
                raise RuntimeError(f"Timed pair failed matched input checks: {uid}/{repeat}")
    for uid in items:
        rows = {arm: call(uid, arm, "qa") for arm in arm_order(uid, "qa")}
        if not all(compare_pair(rows, gate=True).values()):
            raise RuntimeError(f"Main QA pair failed matched input checks: {uid}")
    if progress["counts"] != progress["expected_counts"]:
        raise RuntimeError("Requests did not cover all frozen arms")
    status(run, "complete", **progress, post_load_seconds=time.perf_counter() - started)


def main(*, roster_check=None, default_seconds=900, description=__doc__, uniform_baseline=False):
    parser = ArgumentParser(description=description)
    for key in ("manifest", "panel", "run-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--seconds", type=float, default=default_seconds)
    args = parser.parse_args()
    manifest, panel = args.manifest.resolve(strict=True), args.panel.resolve(strict=True)
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    items, gates, timing = load_roster(manifest, panel, roster_check=roster_check, uniform_baseline=uniform_baseline)
    expected = {"gate": len(gates) * len(ARMS), "qa": len(items) * len(ARMS),
                "timing": len(timing) * REPEATS * len(ARMS)}
    provenance = {"independent": True} if roster_check is not None else {}
    if uniform_baseline:
        provenance["uniform118_scope"] = "all_parents"
    if args.preflight:
        preflight = {**provenance, "expected_counts": expected} if provenance else None
        cpu_preflight(items, gates, timing, manifest, panel, run, provenance=preflight)
        return
    if (run / "requests.jsonl").exists():
        raise FileExistsError("Preserving the original request ledger")
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    progress = {"manifest_sha256": sha(manifest), "panel_sha256": sha(panel), "parents": len(items), "arms": ARMS,
                "gate_ids": gates, "timing_ids": timing, "counts": {kind: 0 for kind in expected},
                "expected_counts": expected, **provenance}
    monitor = None
    try:
        gpu = GPU()
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("External GPU work appeared before load")
        status(run, "loading", **progress)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        save(run / "runtime.json", {**engine.metadata, "worker_sha256": sha(Path(__file__)),
                                    **provenance,
                                    "selected_strategy_cost_included": True, "oracle_crop_box_given": True})
        monitor = Monitor(gpu, run / "telemetry.jsonl", os.getpid())
        monitor.thread.start()
        run_study(engine, monitor, items, gates, timing, run, args.seconds, progress, uniform_baseline=uniform_baseline)
    except BaseException as error:
        status(run, "failed", **progress, error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    main()
