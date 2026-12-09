"""Evaluate source residuals at the native Qwen patch projection."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import math
from pathlib import Path
import time
import traceback

from scripts.hawk_full.engine import Engine
from scripts.rres_natural_readout.worker import prepare as prepare_roster
from scripts.rres_patch_alignment.worker import rgb_sha, tensor_sha, watch_request
from scripts.rres_repair.common import MODEL, UPSTREAM, append, save, sha, status


ARMS = ("native", "aligned", "shuffle", "sharpen")
GATE_BASE = ("native", "zero_aligned", "aligned")
GATE_CONTROL = {"small": "shuffle", "guard": "sharpen"}
IDENTITY = ("answer", "token_ids", "grid_thw", "visual_k", "vision_calls", "image_slots", "pixel_sha256",
            "pixel_values_shape", "first_logits_sha256", "final_merger_sha256", "input_ids_sha256",
            "prefill_cache_length_before", "runtime_integrity", "runtime")
STRATA = {"small": 96, "guard": 32}
NATURAL_CAP = 2048


def patch_callback(torch, delta, receipt):
    """Observe and optionally perturb the single stock patch projection."""
    def hook(_module, _args, output):
        if receipt["patch_calls"] != 0 or output.ndim != 2:
            raise RuntimeError("Expected one rank-two stock patch projection")
        receipt["patch_calls"] += 1
        receipt.update(patch_shape=list(output.shape), patch_dtype=str(output.dtype),
                       before_sha256=tensor_sha(output, torch))
        if delta is None:
            receipt.update(requested_delta_rms=0.0, actual_delta_rms=0.0, changed_patch_rows=0,
                           after_sha256=receipt["before_sha256"])
            return None
        if delta.shape != output.shape or delta.device != output.device or delta.dtype != torch.float32:
            raise ValueError("Operator residual does not match the device, shape or dtype contract")
        patched = (output.float() + delta).to(output.dtype)
        change = patched.float() - output.float()
        requested = float(delta.square().mean().sqrt().item())
        actual = float(change.square().mean().sqrt().item())
        if not math.isfinite(requested) or not math.isfinite(actual):
            raise ValueError("Non-finite stock patch residual")
        receipt.update(requested_delta_rms=requested, actual_delta_rms=actual,
                       changed_patch_rows=int(change.ne(0).any(dim=-1).sum().item()),
                       after_sha256=tensor_sha(patched, torch))
        return patched

    return hook


class Study:
    def __init__(self, engine, run, seconds):
        self.engine = engine
        self.run = run
        self.deadline = time.perf_counter() + seconds
        self.counts = Counter()

    def call(self, item, arm, kind):
        gate = kind == "gate"
        torch = self.engine.torch
        view = item["views"]["native"]
        patch = {"patch_calls": 0}
        row = {"id": item["id"], "parent": item["parent"], "stratum": item["stratum"],
               "arm": arm, "kind": kind, "prompt": item["prompt"], "source_sha256": view["sha256"],
               "patch_receipt": patch}
        try:
            if sha(view["path"]) != view["sha256"]:
                raise ValueError(f"Frozen native raster changed: {view['path']}")
            delta, operator_receipt = None, None
            if arm != "native":
                from scripts.rres_patch_source.operator import prepare

                mode = "aligned" if arm == "zero_aligned" else arm
                with torch.inference_mode():
                    delta, operator_receipt = prepare(self.engine, item, mode)
                    if arm == "zero_aligned":
                        delta = torch.zeros_like(delta)
            row["operator_receipt"] = operator_receipt
            vision = self.engine.model.model.visual
            with watch_request(self.engine, view["path"], gate=True) as trace, \
                    vision.patch_embed.register_forward_hook(patch_callback(torch, delta, patch)):
                result = self.engine.answer(
                    view["path"], item["prompt"], variant="full", min_pixels=view["area"], max_pixels=view["area"],
                    max_new_tokens=1 if gate else NATURAL_CAP, force_length=gate, gate_mode=gate,
                    return_first_logits=True, deadline=self.deadline,
                )
            image = trace.get("image")
            pixels = rgb_sha(image) if image is not None else None
            embeddings = trace.get("embeddings")
            logits = result.get("first_logits_cpu")
            prefill = result["runtime"]["prefill"] or {}
            image_slots = sum(text.count("<|vision_start|><|image_pad|><|vision_end|>")
                              for text in result["rendered_prompt"] or [])
            row.update(answer=result["text"], token_ids=result["output_token_ids"], truncated=result["truncated"],
                       generated_tokens=result["generated_tokens"], grid_thw=result["image_grid_thw"],
                       visual_k=result["actual_keep_tokens"], vision_calls=trace["vision_calls"], image_slots=image_slots,
                       pixel_sha256=pixels, pixel_values_shape=result["pixel_values_shape"],
                       input_ids_sha256=result["input_ids_sha256"],
                       first_logits_sha256=tensor_sha(logits, torch) if logits is not None else None,
                       final_merger_sha256=tensor_sha(embeddings, torch) if embeddings is not None else None,
                       runtime_integrity=result["runtime_integrity"], prefill_cache_length_before=prefill.get("cache_length_before"),
                       runtime=result["runtime"] if gate else None)
            active = arm in ARMS[1:]
            if (result["status"] != "complete" or result["deadline_exceeded_on_return"]
                    or not row["runtime_integrity"] or not all(row["runtime_integrity"].values())
                    or not 0 < row["generated_tokens"] == len(row["token_ids"]) <= (1 if gate else NATURAL_CAP)
                    or row["vision_calls"] != 1 or row["image_slots"] != 1 or patch["patch_calls"] != 1
                    or row["grid_thw"] != [view["grid"]] or row["visual_k"] != view["k"]
                    or result["initial_visual_tokens"] != view["k"] or row["prefill_cache_length_before"] != 0
                    or pixels != view["rgb_sha256"] or image.mode != "RGB" or list(image.size) != view["wh"]
                    or row["pixel_values_shape"][0] != 4 * view["k"] or patch["patch_shape"][0] != 4 * view["k"]
                    or embeddings is None or embeddings.ndim != 2 or embeddings.shape[0] != view["k"]
                    or logits is None or active != (patch["actual_delta_rms"] > 0)):
                raise RuntimeError(f"Patch source probe failed native integrity: {item['id']}/{arm}")
            row["status"] = "complete"
        except BaseException as error:
            row.update(status="failed", error=repr(error))
            append(self.run / "requests.jsonl", row)
            raise
        append(self.run / "requests.jsonl", row)
        self.counts[kind] += 1
        return row

    def gates(self, samples):
        report = {"passed": False, "comparisons": {}}
        for item in samples:
            control = GATE_CONTROL[item["stratum"]]
            rows = {arm: self.call(item, arm, "gate") for arm in (*GATE_BASE, control)}
            native, zero = (rows[arm] for arm in ("native", "zero_aligned"))
            patch_native, patch_zero = (row["patch_receipt"] for row in (native, zero))
            zero_identity = {key: native[key] == zero[key] for key in IDENTITY}
            zero_identity.update(patch_identity=patch_native["before_sha256"] == patch_zero["before_sha256"]
                                 == patch_zero["after_sha256"])
            active = {arm: rows[arm]["patch_receipt"] for arm in ("aligned", control)}
            passed = all(zero_identity.values()) and all(
                receipt["actual_delta_rms"] > 0 and receipt["changed_patch_rows"] > 0
                and receipt["before_sha256"] == patch_native["before_sha256"]
                and receipt["after_sha256"] != receipt["before_sha256"]
                and rows[arm]["final_merger_sha256"] != native["final_merger_sha256"]
                for arm, receipt in active.items())
            report["comparisons"][item["id"]] = {
                "passed": passed, "zero_identity": zero_identity, "active": active, "control": control,
                "control_to_aligned_actual_rms": (active[control]["actual_delta_rms"]
                                                  / active["aligned"]["actual_delta_rms"]),
            }
            save(self.run / "gpu_gates.json", report)
            if not passed:
                raise RuntimeError(f"Real stock/zero/active patch identity failed: {item['id']}")
        report["passed"] = True
        save(self.run / "gpu_gates.json", report)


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
    run, manifest = args.run_dir.resolve(), args.manifest.resolve(strict=True)
    items = prepare_roster(manifest)
    for item in items:
        item.pop("roi_cells")
    strata = Counter(item["stratum"] for item in items)
    if strata != STRATA:
        raise ValueError(f"Expected the frozen 96/32 studied parent panel, received {strata}")
    samples = [next(item for item in items if item["stratum"] == stratum) for stratum in STRATA]
    expected = {"gate": len(samples) * (len(GATE_BASE) + 1), "qa": len(items) * len(ARMS)}
    setup = {"manifest": str(manifest), "manifest_sha256": sha(manifest), "parents": len(items),
             "strata": dict(strata), "gates": [item["id"] for item in samples], "expected_counts": expected,
             "gate_control": GATE_CONTROL, "max_new_tokens": NATURAL_CAP, "seconds": args.seconds}
    if args.preflight:
        save(run / "worker_preflight.json", setup)
        print(setup, flush=True)
        return
    if any((run / path).exists() for path in ("status.json", "requests.jsonl", "gpu_gates.json")):
        raise FileExistsError(f"Use a fresh isolated result directory: {run}")
    status(run, "loading", **setup, counts={})
    study = None
    try:
        engine = Engine(args.model, device=args.device, upstream_path=args.upstream)
        save(run / "runtime.json", engine.metadata)
        study = Study(engine, run, args.seconds)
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
        if study.counts != expected:
            raise RuntimeError(f"Unexpected patch-source request counts: {study.counts}")
        status(run, "complete", **setup, counts=dict(study.counts), completed_parents=len(items))
    except BaseException as error:
        status(run, "failed", **setup, counts=dict(study.counts) if study else {},
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
