"""Run fresh ST-VQA with matched source sampling and receiver geometry."""

from argparse import ArgumentParser
from math import ceil, prod
import json
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

from PIL import Image

from scripts.rres_crop_probe.inputs import PairPrompt
from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status
from scripts.rres_roi_readout import operational_worker as operational
from scripts.rres_roi_readout.stvqa_receiver_size_cpu import geometry, region_hashes
from scripts.rres_roi_readout.stvqa_transfer_worker import COUNTS as BASE_COUNTS, SOURCE_KIND, validate_stvqa_roster


STUDY = "stvqa_receiver_confirm_20261202"
ARMS = ("native", "uniform118", "low_56", "low_112", "src_56", "src_112", "half_56", "half_112")
CROP_ARMS = ARMS[2:]
TIMED_ARMS = ("native", "uniform118", "low_112", "src_112")
COUNTS = {"gate": 16, "qa": 512, "timing": 96}
SECONDS = 1800
LAYOUT_FIELDS = ("input_ids_sha256", "attention_mask_sha256", "prefill_position_ids_sha256", "rope_deltas_sha256")
PATCH_FIELDS = ("context_patch_sha256", "crop_patch_sha256")
CAPTURE_FIELDS = ("rendered_prompt_sha256", *LAYOUT_FIELDS, *PATCH_FIELDS)
CANVAS = (112, 112)


def validate_base(data, panel, items):
    if data.get("roster_enrollment") != STUDY or panel.get("counts") != COUNTS:
        raise ValueError("Expected the independently enrolled eight-arm study and request counts")
    validate_stvqa_roster(data, {**panel, "counts": BASE_COUNTS}, items)
    low, high = sorted(items[uid]["glyph_height_native"] for uid in panel["gate_ids"])
    if not low < 12 or not 24 <= high < 64:
        raise ValueError("The two actual identity gates must cover a tiny and a guard parent")


def load_roster(manifest, panel):
    items, gates, timing = operational.load_roster(manifest, panel, roster_check=validate_base, uniform_baseline=True)
    old_names = {"native": "native", "uniform118": "question_uniform118", "low": "context_lowcrop",
                 "src": "context_sourcecrop", "half": "context_sourcecrop"}
    for item in items.values():
        item["original_arms"] = item["arms"]
        item["arms"] = {arm: item["original_arms"][old_names[arm.split("_")[0]]] for arm in ARMS}
    return items, gates, timing


def build_pair(item, arm):
    source, size = arm.split("_")
    old = "context_lowcrop" if source == "low" else "context_sourcecrop"
    if source != "half":
        context, original = operational.make_pair({**item, "arms": item["original_arms"]}, old)
        local, _ = geometry(original, int(size))
        return [context, local]
    plan = item["crop_status"]
    original_size = item["original_arms"][old]["views"][0]["wh"]
    with Image.open(item["raw_path"]) as encoded:
        raw = encoded.convert("RGB")
    if list(raw.size) != item["raw"]["wh"]:
        raise ValueError(f"Unexpected original JPEG size at {item['id']}")
    context = Image.new("RGB", tuple(original_size), operational.GRAY)
    context.paste(raw.resize(tuple(plan["context_fit_wh"]), Image.Resampling.BICUBIC), tuple(plan["context_origin_xy"]))
    box, intermediate = half_sampling(item)
    reduced = raw.resize(tuple(intermediate), Image.Resampling.LANCZOS, box=tuple(box))
    content = reduced.resize(tuple(plan["crop_fit_wh"]), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", CANVAS, operational.GRAY)
    canvas.paste(content, tuple(plan["crop_origin_xy"]))
    local, _ = geometry(canvas, int(size))
    return [context, local]


def half_sampling(item):
    box = item["crop_status"]["source_box"]
    return box, [max(1, round((right - left) * .5)) for left, right in zip(box[:2], box[2:], strict=True)]


def cpu_arm(item, arm, processor, config, torch, model_class, fetch_image):
    spec = item["arms"][arm]
    pixel_limit = spec["views"][0]["requested_pixels"]
    image = {"type": "image", "image": "file://" + item["raw_path"], "min_pixels": pixel_limit, "max_pixels": pixel_limit}
    messages = [{"role": "user", "content": [image, {"type": "text", "text": item["prompt"]}]}]
    crop = arm in CROP_ARMS
    if crop:
        rendered = PairPrompt(processor, capture=False).apply_chat_template(
            [messages], tokenize=False, add_generation_prompt=True)
        images = build_pair(item, arm)
    else:
        rendered = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
        images = [fetch_image(image)]
    if item["prompt"] not in rendered[0]:
        raise ValueError(f"The authentic ST-VQA prompt changed at {item['id']}/{arm}")
    batch = processor(text=rendered, images=images, videos=None, padding=True, return_tensors="pt")
    pos, delta = model_class.get_rope_index(SimpleNamespace(config=config), input_ids=batch.input_ids,
                                            image_grid_thw=batch.image_grid_thw, attention_mask=batch.attention_mask)
    grids = batch.image_grid_thw.tolist()
    k = int((batch.input_ids == config.image_token_id).sum())
    packed = batch.pixel_values.bfloat16()
    boundary = prod(grids[0])
    expected_rois = 2 if crop else 1
    if (grids != spec["grid_thw"] or len(grids) != expected_rois or k != spec["actual_visual_k"]
            or len(packed) != spec["packed_vision_rows"] or len(packed) != 4 * k
            or list(images[0].size) != spec["views"][0]["wh"]):
        raise ValueError(f"Stock processor geometry or token count changed at {item['id']}/{arm}")
    rgbs = [operational.digest(img.tobytes()) for img in images]
    if (rgbs[0] != spec["views"][0]["rgb_sha256"]
            or (arm in TIMED_ARMS and rgbs != [view["rgb_sha256"] for view in spec["views"]])):
        raise ValueError(f"Original audited photo raster did not replay at {item['id']}/{arm}")

    views = [dict(view, rgb_sha256=rgb) for view, rgb in zip(spec["views"], rgbs, strict=True)]
    dose = None
    if crop:
        family = arm.split("_")[0]
        size = int(arm.split("_")[-1])
        regions = region_hashes(images[1])
        if size == 56 and not regions["border_is_uniform_gray"]:
            raise ValueError(f"Exact centered inset border changed at {item['id']}/{arm}")
        views[1] = {"wh": list(CANVAS), "grid": grids[1], "requested_pixels": prod(CANVAS), "rgb_sha256": rgbs[1],
                    "content_canvas_xyxy": [28, 28, 84, 84] if size == 56 else [0, 0, 112, 112], **regions}
        plan = item["crop_status"]
        raw_word_y = item["ocr_bbox_xywh"][3]
        box = plan["context_box"] if family == "low" else plan["source_box"]
        sample_y = raw_word_y * plan["context_fit_wh"][1] / item["raw"]["wh"][1] if family == "low" else raw_word_y
        box_h = box[3] - box[1]
        dose = {"box_xyxy": box, "input_raster": "context" if family == "low" else "original",
                "vertical_word_samples_before_fit": sample_y, "intermediate_wh": None,
                "receiver_word_height_px": sample_y / box_h * plan["crop_fit_wh"][1] * size / 112,
                "fit_resampler": "Bicubic"}
        if family == "half":
            _, intermediate = half_sampling(item)
            dose.update(intermediate_wh=intermediate, scale_before_render=.5, prefilter="Lanczos",
                        vertical_word_samples_before_fit=sample_y * intermediate[1] / box_h)
    return {"views": views, "grid_thw": grids, "actual_visual_k": k,
            "packed_vision_rows": len(packed), "image_slots": len(grids), "source_sample": dose,
            "rendered_prompt_sha256": operational.digest(json.dumps(rendered, ensure_ascii=False).encode()),
            **dict(zip(LAYOUT_FIELDS, (operational.tensor_digest(t, torch) for t in (batch.input_ids, batch.attention_mask, pos, delta)), strict=True)),
            "context_patch_sha256": operational.tensor_digest(packed[:boundary], torch),
            "crop_patch_sha256": operational.tensor_digest(packed[boundary:], torch) if crop else None}


def verify_registered_parent(arms):
    if tuple(arms) != ARMS:
        raise ValueError("The receiver arms are missing or out of registered order")
    native, uniform = arms["native"], arms["uniform118"]
    common = arms["src_112"]
    crops = [arms[arm] for arm in CROP_ARMS]
    if (not 0 <= native["actual_visual_k"] - common["actual_visual_k"] <= 3
            or uniform["views"][0]["requested_pixels"] != 784 * ceil(1.18 * (native["views"][0]["requested_pixels"] // 784))
            or not all(spec["grid_thw"] == common["grid_thw"] and spec["grid_thw"][1] == [1, 8, 8]
                       and spec["actual_visual_k"] == common["actual_visual_k"]
                       and spec["packed_vision_rows"] == common["packed_vision_rows"]
                       and spec["image_slots"] == 2 and spec["views"][0] == common["views"][0]
                       and all(spec[key] == common[key] for key in ("rendered_prompt_sha256", *LAYOUT_FIELDS, "context_patch_sha256"))
                       for spec in crops)):
        raise ValueError("The preflight crop arms do not share full context, grid, positions, or native total budget")
    inset = [arms[arm]["views"][1] for arm in CROP_ARMS if arm.endswith("_56")]
    if (len({spec["crop_patch_sha256"] for spec in crops}) != len(CROP_ARMS)
            or len({spec["views"][1]["rgb_sha256"] for spec in crops}) != len(CROP_ARMS)
            or not all(view["content_canvas_xyxy"] == [28, 28, 84, 84] and view["border_is_uniform_gray"] is True for view in inset)
            or len({view["border_rgb_sha256"] for view in inset}) != 1
            or len({view["center_rgb_sha256"] for view in inset}) != len(inset)):
        raise ValueError("The six physical treatments are indistinct or the exact inset altered its border")


def preflight(items, gates, timing, manifest, panel, run):
    processor = load_cpu_processor(MODEL, UPSTREAM)
    import torch
    from qwen_vl_utils.vision_process import fetch_image
    from transformers import AutoConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

    config = AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
    resolved = {}
    for uid, item in items.items():
        arms = {arm: cpu_arm(item, arm, processor, config, torch, Qwen2_5_VLModel, fetch_image) for arm in ARMS}
        verify_registered_parent(arms)
        resolved[uid] = arms
    save(run / "worker_preflight.json",
         {"passed": True, "study_kind": STUDY, "source_kind": SOURCE_KIND, "independent": True,
          "uniform118_scope": "all_parents", "manifest_sha256": sha(manifest), "panel_sha256": sha(panel),
          "parents": len(items), "expected_counts": COUNTS, "gate_ids": gates, "timing_ids": timing,
          "gpu_requests": 0, "rgb_replays": len(items) * len(ARMS), "packed_replays": len(items) * len(ARMS),
          "resolved_arms": resolved})


def validate_cpu_preflight(run, manifest, panel, items, gates, timing):
    receipt = read(run / "worker_preflight.json")
    if (receipt["passed"] is not True or receipt["independent"] is not True or receipt["study_kind"] != STUDY
            or receipt["source_kind"] != SOURCE_KIND or receipt["manifest_sha256"] != sha(manifest)
            or receipt["panel_sha256"] != sha(panel) or receipt["uniform118_scope"] != "all_parents"
            or receipt["parents"] != len(items) or receipt["expected_counts"] != COUNTS
            or receipt["gate_ids"] != gates or receipt["timing_ids"] != timing
            or receipt["gpu_requests"] != 0 or receipt["rgb_replays"] != COUNTS["qa"]
            or receipt["packed_replays"] != COUNTS["qa"] or receipt["resolved_arms"].keys() != items.keys()):
        raise ValueError("Missing exact CPU receipt for the independently frozen roster and request panel")
    for arms in receipt["resolved_arms"].values():
        verify_registered_parent(arms)
    return receipt["resolved_arms"]


def verify_crop_matches(rows, expected, capture=True):
    crops = [row for arm, row in rows.items() if arm in CROP_ARMS]
    reference = rows["src_112"]
    comparisons = {key: reference[key] is not None and all(row[key] == reference[key] for row in crops)
                   for key in (operational.GATE_KEYS if capture else operational.PAIR_KEYS)}
    comparisons["all_rows_match_geometry"] = all(
        row["image_grid_thw"] == expected[arm]["grid_thw"]
        and row["visual_k"] == expected[arm]["actual_visual_k"]
        and row["image_slots"] == expected[arm]["image_slots"]
        and row["packed_vision_rows"] == expected[arm]["packed_vision_rows"]
        for arm, row in rows.items()
    )
    comparisons["all_actual_requests_valid"] = all(row["status"] == "complete"
        and row["vision_calls"] == 1 and all(value is True for value in row["runtime_integrity"].values())
        and not row.get("resource_competed", False) for row in rows.values())
    if capture:
        comparisons["all_rgb_and_processor_hashes_replayed"] = all(
            row["view_rgb_sha256"] == [view["rgb_sha256"] for view in expected[arm]["views"]]
            and all(row[key] == expected[arm][key] for key in CAPTURE_FIELDS)
            for arm, row in rows.items()
        )
        comparisons["all_six_local_hashes_distinct"] = all(
            len({row[key] for row in crops}) == len(CROP_ARMS) for key in ("crop_rgb_sha256", "crop_patch_sha256"))
    return comparisons


def run_requests(engine, monitor, items, gates, timing, resolved, run, deadline, progress):
    def study_group(kind, uid, arms, repeat=None):
        order = sorted(arms, key=lambda arm: operational.digest(f"{STUDY}/{kind}/{uid}/{repeat}/{arm}".encode()))
        rows = {}
        for arm in order:
            if time.perf_counter() >= deadline:
                raise TimeoutError("The 1,800-second post-load envelope expired")
            before = monitor.sample() if kind == "timing" else None
            if before is not None and monitor.gpu.external(before):
                raise RuntimeError("Another GPU process appeared before fixed-length timing")
            row = operational.run_request(engine, items[uid], arm, kind, repeat, deadline,
                                          uniform_baseline=True, pair_loader=build_pair)
            if before is not None:
                after = monitor.sample()
                resource = monitor.competition(before["unix"], after["unix"])
                row.update(resource=resource, resource_competed=resource["resource_competed"])
            rows[arm] = row
            append(run / "requests.jsonl", row)
            progress["counts"][kind] += 1
            status(run, kind, **progress, current={"id": uid, "arm": arm, "repeat": repeat})
            if row["status"] != "complete" or not all(row["runtime_integrity"].values()) or row.get("resource_competed"):
                raise RuntimeError(f"Actual request failed generation, visual intake or resource checks at {uid}/{arm}")
        return verify_crop_matches(rows, resolved[uid], capture=kind != "timing")

    comparisons = {uid: study_group("gate", uid, ARMS) for uid in gates}
    passed = all(all(checks.values()) for checks in comparisons.values())
    save(run / "gpu_gates.json", {"passed": passed, "comparisons": comparisons, "expected_count": COUNTS["gate"]})
    if not passed:
        raise RuntimeError("The actual eight-arm identity gates did not pass")
    for repeat in range(2):
        for uid in timing:
            if not all(study_group("timing", uid, TIMED_ARMS, repeat).values()):
                raise RuntimeError(f"Fixed-length timing ingress changed at {uid}/{repeat}")
    for uid in items:
        if not all(study_group("qa", uid, ARMS).values()):
            raise RuntimeError(f"The actual six-way crop matching check failed at {uid}")
    if progress["counts"] != COUNTS:
        raise RuntimeError("The eight-arm ledger did not cover the preregistered requests")


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("manifest", "panel", "run-dir"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=SECONDS)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not 0 < args.seconds <= SECONDS:
        parser.error("--seconds must be positive and at most 1800")
    manifest, panel, run = args.manifest.resolve(strict=True), args.panel.resolve(strict=True), args.run_dir.resolve()
    items, gates, timing = load_roster(manifest, panel)
    if args.preflight:
        if (run / "worker_preflight.json").exists():
            raise FileExistsError("Preserving the original CPU preflight")
        preflight(items, gates, timing, manifest, panel, run)
        return
    if (run / "requests.jsonl").exists():
        raise FileExistsError("Preserving the original request ledger")
    resolved = validate_cpu_preflight(run, manifest, panel, items, gates, timing)
    for uid, item in items.items():
        item["arms"] = resolved[uid]

    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    progress = {"manifest_sha256": sha(manifest), "panel_sha256": sha(panel), "study_kind": STUDY,
                "source_kind": SOURCE_KIND, "independent": True, "uniform118_scope": "all_parents",
                "parents": len(items), "gate_ids": gates, "timing_ids": timing, "arms": ARMS,
                "expected_counts": COUNTS, "counts": dict.fromkeys(COUNTS, 0)}
    monitor = None
    try:
        gpu = GPU()
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("An external GPU process appeared before checkpoint loading")
        status(run, "loading", **progress)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        monitor = Monitor(gpu, run / "telemetry.jsonl", os.getpid())
        monitor.thread.start()
        save(run / "runtime.json", {**engine.metadata, "worker_sha256": sha(Path(__file__)),
                                    "worker_preflight_sha256": sha(run / "worker_preflight.json"),
                                    "study_kind": STUDY, "source_kind": SOURCE_KIND,
                                    "independent": True, "uniform118_scope": "all_parents", "training": False,
                                    "oracle_crop_box_given": True})
        run_requests(engine, monitor, items, gates, timing, resolved, run, started + args.seconds, progress)
        status(run, "complete", **progress, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        status(run, "failed", **progress, error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    main()
