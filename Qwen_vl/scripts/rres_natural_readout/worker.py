"""Re-evaluate frozen natural questions on three controlled visual inputs."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import hashlib
import math
import os
import time
import traceback

import numpy as np
from PIL import Image

from scripts.hawk_full.engine import Engine
from scripts.rres_patch_alignment.worker import budget, rgb_sha, tensor_sha, watch_request
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status


ARMS = ("native", "same_pixels", "source")
GATE_ARMS = ("native", "raw_native", "source", "raw_source")
TOP_LOGITS = 10


def resolve_input(root, relative):
    relative = Path(relative)
    full = (root / relative).resolve(strict=True)
    if relative.is_absolute() or not full.is_relative_to(root):
        raise ValueError(f"Expected an input path within the frozen manifest directory: {relative}")
    return full


def load_input(root, entry, materialized):
    path = resolve_input(root, entry["path"])
    with Image.open(path) as image:
        if materialized and (image.mode != "RGB" or image.format != "PNG"):
            raise ValueError(f"Expected an RGB PNG: {path}")
        if image.mode == "RGBA":
            rgb = Image.new("RGB", image.size, (255, 255, 255))
            rgb.paste(image, mask=image.getchannel("A"))
        else:
            rgb = image.convert("RGB")
    if list(rgb.size) != entry["wh"] or rgb_sha(rgb) != entry["rgb_sha256"] or sha(path) != entry["sha256"]:
        raise ValueError(f"Frozen input geometry or identity changed: {path}")
    return {**entry, "path": path}, rgb


def cells_for_bbox(box, grid):
    """Select row-major merger cells with positive area inside the text box."""
    _, h, w = grid
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 14 * w and 0 <= y0 < y1 <= 14 * h):
        raise ValueError(f"Native reference box falls outside raster: {box}")
    return [row * (w // 2) + col for row in range(h // 2) for col in range(w // 2)
            if x0 < (col + 1) * 28 and x1 > col * 28 and y0 < (row + 1) * 28 and y1 > row * 28]


def prepare(manifest):
    root = manifest.parent
    records = read(manifest)["items"]
    items = []
    for entry in records:
        uid = entry["id"]
        if (not isinstance(uid, str) or not uid or Path(uid).name != uid or uid in {".", ".."}
                or not isinstance(entry["parent"], str) or not entry["parent"]
                or not isinstance(entry["prompt"], str) or not entry["prompt"].strip()
                or entry["stratum"] not in ("small", "guard") or set(entry["views"]) != set(ARMS)):
            raise ValueError(f"Invalid natural-readout record: {uid}")
        raw, raw_rgb = load_input(root, entry["raw"], materialized=False)
        views, rasters = {}, {}
        for arm in ARMS:
            view, raster = load_input(root, entry["views"][arm], materialized=True)
            grid, k, area = budget(view)
            if grid != view["grid"] or type(view["requested_pixels"]) is not int or view["requested_pixels"] < 1:
                raise ValueError(f"Invalid recorded Qwen grid or requested area: {uid}/{arm}")
            views[arm] = {**view, "k": k, "area": area}
            rasters[arm] = raster
        a, b, c = (views[arm] for arm in ARMS)
        if b["grid"] != c["grid"] or b["requested_pixels"] != c["requested_pixels"] or c["k"] <= a["k"]:
            raise ValueError(f"Observed low/high grid or high provenance mismatch: {uid}")
        expected_rgb = {
            "native": raw_rgb.resize(rasters["native"].size, Image.Resampling.BICUBIC),
            "same_pixels": rasters["native"].resize(rasters["same_pixels"].size, Image.Resampling.BICUBIC),
            "source": raw_rgb.resize(rasters["source"].size, Image.Resampling.BICUBIC),
        }
        if any(rgb_sha(expected) != views[arm]["rgb_sha256"] for arm, expected in expected_rgb.items()):
            raise ValueError(f"Controlled RGB ancestry mismatch: {uid}")
        # Keep labels out of the model-call object. The optional ROI is used after generation.
        items.append({"id": uid, "parent": entry["parent"], "stratum": entry["stratum"], "prompt": entry["prompt"],
                      "raw": raw, "views": views, "roi_cells": cells_for_bbox(entry["bbox_native"], a["grid"])})
    if (not items or len({item["id"] for item in items}) != len(items)
            or len({item["parent"] for item in items}) != len(items)):
        raise ValueError("Expected distinct official questions and one question per parent")
    return items


def save_roi_features(path, cells, grid, embeddings):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as stream:
        # FP32 serialization preserves every observed BF16 value exactly.
        np.savez_compressed(stream, row_major_indices=np.array(cells, dtype=np.int64),
                            grid_thw=np.array(grid, dtype=np.int64), features=embeddings.float().cpu().numpy())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class Study:
    def __init__(self, engine, out, seconds, cap):
        self.engine = engine
        self.out = out
        self.deadline = time.perf_counter() + seconds
        self.cap = cap
        self.counts = Counter()

    def call(self, item, arm, kind):
        gate = kind == "gate"
        family = arm.removeprefix("raw_")
        raw_call = arm.startswith("raw_")
        view = item["views"][family]
        source = item["raw"] if raw_call else view
        if arm == "raw_native":
            # Invoke the unaltered native R-res budget builder independently of the materialized arm.
            runtime = {"variant": "rres20"}
        else:
            pixels = view["requested_pixels"] if raw_call else view["area"]
            runtime = {"variant": "full", "min_pixels": pixels, "max_pixels": pixels}
        row = {"id": item["id"], "parent": item["parent"], "stratum": item["stratum"], "arm": arm, "kind": kind,
               "source_sha256": source["sha256"], "source_path": str(source["path"])}
        torch = self.engine.torch
        packed = {}

        def verify_stock_input(_module, arguments, keywords):
            tensor = arguments[0]
            if packed or keywords["grid_thw"].tolist() != [view["grid"]] or tensor.shape[0] != 4 * view["k"]:
                raise ValueError("Expected one stock packed image and the frozen patch grid")
            packed["sha256"] = tensor_sha(tensor, torch)

        try:
            if sha(source["path"]) != source["sha256"]:
                raise ValueError(f"Input file identity changed: {source['path']}")
            vision = self.engine.model.model.visual
            packed_hook = (vision.register_forward_pre_hook(verify_stock_input, with_kwargs=True)
                           if gate else nullcontext())
            with packed_hook, watch_request(self.engine, source["path"], gate=True) as trace:
                result = self.engine.answer(source["path"], item["prompt"], max_new_tokens=1 if gate else self.cap,
                                            force_length=gate, gate_mode=gate, return_first_logits=True,
                                            deadline=self.deadline, **runtime)
            image = trace.get("image")
            rgb = rgb_sha(image) if image is not None else None
            logits = result.get("first_logits_cpu")
            embeddings = trace.get("embeddings")
            tokenizer = self.engine.processor.tokenizer
            top_logits = None
            if logits is not None:
                values, indices = logits.float().topk(TOP_LOGITS)
                ids = indices.tolist()
                top_logits = [{"id": token_id, "token": token, "logit": float(value)} for token_id, token, value in
                              zip(ids, tokenizer.convert_ids_to_tokens(ids), values.tolist(), strict=True)]
            image_slots = sum(p.count("<|vision_start|><|image_pad|><|vision_end|>")
                              for p in result["rendered_prompt"] or [])
            prefill = result["runtime"]["prefill"] or {}
            row.update(answer=result["text"], token_ids=result["output_token_ids"],
                       output_pieces=tokenizer.convert_ids_to_tokens(result["output_token_ids"]),
                       generated_tokens=result["generated_tokens"], truncated=result["truncated"],
                       grid_thw=result["image_grid_thw"], visual_k=result["actual_keep_tokens"],
                       vision_calls=trace["vision_calls"], image_slots=image_slots, pixel_sha256=rgb,
                       image_wh=list(image.size) if image is not None else None,
                       pixel_values_shape=result["pixel_values_shape"], packed_pixels_sha256=packed.get("sha256"),
                       elapsed_seconds=result["elapsed_seconds"], first_token_seconds=result["first_token_seconds"],
                       first_logits_topk=top_logits, first_logits_sha256=tensor_sha(logits, torch) if logits is not None else None,
                       final_merger_sha256=tensor_sha(embeddings, torch) if embeddings is not None else None,
                       input_ids_sha256=result["input_ids_sha256"], runtime_integrity=result["runtime_integrity"],
                       prefill_cache_length_before=prefill.get("cache_length_before"),
                       runtime=result["runtime"] if gate else None)
            if (result["status"] != "complete" or result["deadline_exceeded_on_return"]
                    or not row["runtime_integrity"] or not all(row["runtime_integrity"].values())
                    or not row["token_ids"] or row["vision_calls"] != 1 or row["image_slots"] != 1
                    or row["grid_thw"] != [view["grid"]] or row["visual_k"] != view["k"]
                    or result["initial_visual_tokens"] != view["k"] or row["prefill_cache_length_before"] != 0
                    or rgb != view["rgb_sha256"] or image.mode != "RGB" or row["image_wh"] != view["wh"]
                    or row["pixel_values_shape"][0] != 4 * view["k"] or embeddings is None
                    or embeddings.ndim != 2 or embeddings.shape[0] != view["k"]
                    or not top_logits or not all(math.isfinite(token["logit"]) for token in top_logits)
                    or (gate and ("sha256" not in packed or result["generated_tokens"] != 1))
                    or (raw_call and (result["min_pixels"] != view["requested_pixels"]
                                      or result["max_pixels"] != view["requested_pixels"]))):
                raise RuntimeError(f"Natural QA input or runtime integrity failed: {item['id']}/{arm}")
            if arm == "native" and not gate:
                cells = item["roi_cells"]
                path = self.out / "roi_features" / f"{item['id']}.npz"
                save_roi_features(path, cells, view["grid"], embeddings[cells])
                row.update(roi_features=str(path.relative_to(self.out)), roi_features_sha256=sha(path),
                           roi_indices=cells)
            row["status"] = "complete"
        except BaseException as error:
            row.update(status="failed", error=repr(error))
            append(self.out / "requests.jsonl", row)
            raise
        append(self.out / "requests.jsonl", row)
        self.counts[kind] += 1
        return row

    def gates(self, samples):
        identity = ("answer", "token_ids", "grid_thw", "visual_k", "vision_calls", "image_slots", "pixel_sha256",
                    "packed_pixels_sha256", "pixel_values_shape", "first_logits_sha256",
                    "final_merger_sha256", "input_ids_sha256", "runtime", "runtime_integrity")
        report = {"passed": False, "comparisons": {}}
        for item in samples:
            rows = {arm: self.call(item, arm, "gate") for arm in GATE_ARMS}
            report["comparisons"][item["id"]] = {
                arm: {key: rows[arm][key] == rows[f"raw_{arm}"][key] for key in identity}
                for arm in ("native", "source")
            }
            save(self.out / "gpu_gates.json", report)
        report["passed"] = all(all(comparison.values()) for item in report["comparisons"].values()
                               for comparison in item.values())
        save(self.out / "gpu_gates.json", report)
        if not report["passed"]:
            raise RuntimeError("Raw stock and materialized stock requests failed real BF16 identity")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cap", type=int, default=2048)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1 or args.cap < 1:
        parser.error("--seconds and --cap must be positive")
    run = args.run_dir.resolve()
    manifest = args.manifest.resolve(strict=True)
    items = prepare(manifest)
    strata = Counter(item["stratum"] for item in items)
    if strata != {"small": 96, "guard": 32}:
        raise ValueError(f"Expected 96 small-text parents and 32 guard parents: {dict(strata)}")
    samples = [next(item for item in items if item["stratum"] == side) for side in ("small", "guard")]
    expected = {"gate": len(samples) * len(GATE_ARMS), "qa": len(items) * len(ARMS)}
    setup = {"manifest": str(manifest), "manifest_sha256": sha(manifest), "parents": len(items),
             "strata": dict(strata), "gates": [item["id"] for item in samples], "expected_counts": expected,
             "max_new_tokens": args.cap, "seconds": args.seconds}
    if args.preflight:
        save(run / "worker_preflight.json", setup)
        print(setup, flush=True)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "gpu_gates.json", "status.json", "roi_features")):
        raise FileExistsError(f"Use a new isolated result directory: {run}")
    status(run, "loading", **setup, counts={})
    study = None
    try:
        engine = Engine(args.model, device=args.device, upstream_path=args.upstream)
        save(run / "runtime.json", engine.metadata)
        study = Study(engine, run, args.seconds, args.cap)
        status(run, "gates", **setup, counts={})
        study.gates(samples)
        status(run, "running", **setup, counts=dict(study.counts), completed_parents=0)
        for index, item in enumerate(items, start=1):
            shift = int(hashlib.sha256(item["id"].encode()).hexdigest(), 16) % len(ARMS)
            for arm in ARMS[shift:] + ARMS[:shift]:
                study.call(item, arm, "qa")
            if index % 8 == 0 or index == len(items):
                status(run, "running", **setup, counts=dict(study.counts), completed_parents=index)
                print(f"Completed {index}/{len(items)} parents", flush=True)
        if dict(study.counts) != expected:
            raise RuntimeError(f"Unexpected request counts: {dict(study.counts)}")
        status(run, "complete", **setup, counts=dict(study.counts), completed_parents=len(items))
    except BaseException as error:
        status(run, "failed", **setup, counts=dict(study.counts) if study else {},
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
