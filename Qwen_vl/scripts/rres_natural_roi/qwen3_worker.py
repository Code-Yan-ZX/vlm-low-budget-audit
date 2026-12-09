"""Run matched natural-word crops on the stock Qwen3-VL-8B lattice."""

from argparse import ArgumentParser
from collections import Counter
import inspect
from pathlib import Path
import time
import traceback

from scripts.rres_budget_boundary import qwen3_collision as qwen3
from scripts.rres_natural_roi import worker as panel
from scripts.rres_repair.common import append, read, save, sha, status


ARMS, MATCHED = panel.ARMS, panel.MATCHED
GATE_ARMS, GATE_VIEWS = panel.GATE_ARMS, panel.GATE_VIEWS
PACKED_LAYOUT = (*qwen3.TEXT_LAYOUT, "image_wh", "pixel_values_shape")
MATCHED_LAYOUT = (*qwen3.LANGUAGE_LAYOUT, "image_wh", "pixel_values_shape")
REPLAY_FIELDS = (*qwen3.LOW_REPLAY, "image_wh", "pixel_values_shape")


def input_pack(processor, manifest, item, arm, torch):
    view = item["views"][arm]
    side = 32 * (view["grid"][1] // 2)
    batch, receipt = qwen3.pack(processor, manifest, view, item["prompt"], torch, output_wh=(side, side))
    if (receipt["image_grid_thw"] != [view["grid"]] or receipt["actual_visual_k"] != view["k"]
            or receipt["image_wh"] != [w * 8 // 7 for w in view["wh"]]):
        raise ValueError(f"Expected exact Qwen3 geometry at the matched normalized budget: {item['id']}/{arm}")
    return batch, receipt


def cpu_inputs(processor, manifest, roster, torch):
    receipts = {}
    for item in roster:
        inputs = {arm: input_pack(processor, manifest, item, arm, torch)[1] for arm in ARMS}
        if not all(all(qwen3.equal_fields(inputs[a], inputs[b], PACKED_LAYOUT).values()) for a, b in MATCHED):
            raise ValueError(f"Qwen3 text, image slots or geometry differs on the same-budget pair: {item['id']}")
        receipts[item["id"]] = inputs
    return receipts


class Study:
    def __init__(self, model, processor, manifest, run, receipts, seconds, torch):
        self.model, self.processor, self.manifest, self.run = model, processor, manifest, run
        self.receipts, self.torch = receipts, torch
        self.deadline = time.perf_counter() + seconds
        self.counts = Counter()

    def call(self, item, view, arm, kind):
        row = {"id": item["id"], "parent": item["parent"], "arm": arm, "view": view, "condition": view, "kind": kind}
        started = time.perf_counter()
        try:
            packet, witness = input_pack(self.processor, self.manifest, item, view, self.torch)
            if witness != self.receipts[item["id"]][view]:
                raise RuntimeError("Live processor output differs from archived stock CPU inputs")
            with self.torch.inference_mode():
                row.update(qwen3.generate(self.model, self.processor, packet, witness, self.deadline, self.torch))
            row.update(status="complete", elapsed_seconds=time.perf_counter() - started)
        except BaseException as error:
            row.update(status="failed", error=repr(error))
            append(self.run / "requests.jsonl", row)
            raise
        append(self.run / "requests.jsonl", row)
        self.counts[kind] += 1
        return row

    def gates(self, fixtures):
        report = {"passed": False, "expected_count": len(GATE_ARMS), "comparisons": {}}
        for item, view in zip(fixtures[:2], GATE_VIEWS, strict=True):
            a, b = (self.call(item, view, f"{view}_{label}", "gate") for label in ("stock", "replay"))
            report["comparisons"][item["id"]] = {f"{view}_stock_replay": qwen3.equal_fields(a, b, REPLAY_FIELDS)}
            save(self.run / "gpu_gates.json", report)
        report["passed"] = (self.counts["gate"] == len(GATE_ARMS) and len(report["comparisons"]) == len(GATE_VIEWS)
                            and all(all(fields.values()) for case in report["comparisons"].values() for fields in case.values()))
        save(self.run / "gpu_gates.json", report)
        if not report["passed"]:
            raise RuntimeError("At least one Qwen3 natural duplicate replay changed input, features, or output")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    manifest, run = args.manifest.resolve(strict=True), args.run_dir.resolve()
    items, fixtures = panel.prepare(manifest, allow_fixture_only=args.preflight)
    roster = [*items, *fixtures]
    gate_ids = [item["id"] for item in fixtures[:2]]
    totals = {"gate": len(GATE_ARMS), "qa": len(items) * len(ARMS)}
    setup = {"manifest": str(manifest), "manifest_sha256": sha(manifest), "parents": len(items),
             "fixtures": [item["id"] for item in fixtures], "gates": gate_ids,
             "gate_views": dict(zip(gate_ids, GATE_VIEWS, strict=True)), "arms": list(ARMS), "gate_arms": list(GATE_ARMS),
             "expected_counts": totals, "max_new_tokens": qwen3.CAP, "seconds": args.seconds, "actual_visual_budgets": [16, 64],
             "model_family": "Qwen3-VL-8B-Instruct", "checkpoint": str(qwen3.MODEL),
             "resize": "Pillow RGB bicubic 112x112 to 128x128 or 224x224 to 256x256; disable processor resize"}
    import torch

    run.mkdir(parents=True, exist_ok=True)
    preflight_path = run / "worker_preflight.json"
    processor = qwen3.load_processor()
    runtime = qwen3.versions(processor)
    if args.preflight:
        if preflight_path.exists():
            raise FileExistsError(f"Preserving existing CPU witnesses: {preflight_path}")
        inputs = cpu_inputs(processor, manifest, roster, torch)
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU preflight unexpectedly initialized CUDA")
        save(preflight_path, {**setup, "runtime": runtime, "inputs": inputs, "model_weights_loaded": False, "gpu_launched": False})
        print(f"Qwen3 natural ROI CPU verified all {len(roster) * 4} stock raster packs", flush=True)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "gpu_gates.json", "status.json", "runtime.json")):
        raise FileExistsError(f"Use a fresh isolated inference run: {run}")
    archived = read(preflight_path)
    if any(archived[key] != value for key, value in setup.items()) or archived["runtime"] != runtime:
        raise ValueError("Qwen3 native runtime or crop inputs differ from the frozen CPU witness")
    setup["worker_preflight_sha256"] = sha(preflight_path)
    status(run, "loading", **setup, counts={})
    study, complete = None, 0
    try:
        from transformers import Qwen3VLForConditionalGeneration

        model, loading = Qwen3VLForConditionalGeneration.from_pretrained(
            qwen3.MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
            low_cpu_mem_usage=True, output_loading_info=True, device_map={"": "cuda:0"})
        if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Unexpected checkpoint loading result: {loading}")
        model.eval().requires_grad_(False)
        if len(model.model.visual.deepstack_visual_indexes) != 3 or model.config._attn_implementation != "sdpa":
            raise RuntimeError("Expected full native DeepStack and SDPA")
        torch.cuda.synchronize()
        save(run / "runtime.json", {**runtime, "model_source": inspect.getfile(type(model)), "dtype": "bfloat16",
                                    "attn_implementation": "sdpa", "loading_info": loading, "natural_greedy": True})
        study = Study(model, processor, manifest, run, archived["inputs"], args.seconds, torch)
        status(run, "gates", **setup, counts={})
        study.gates(fixtures)
        status(run, "running", **setup, counts=dict(study.counts), completed_parents=0)
        for item in items:
            shift = int(panel.crossover.digest_text(item["id"]), 16) % len(ARMS)
            rows = {arm: study.call(item, arm, arm, "qa") for arm in ARMS[shift:] + ARMS[:shift]}
            if not all(all(qwen3.equal_fields(rows[a], rows[b], MATCHED_LAYOUT).values()) for a, b in MATCHED):
                raise RuntimeError(f"Same-budget low/source language layout differs: {item['id']}")
            complete += 1
            if complete % 8 == 0 or complete == len(items):
                status(run, "running", **setup, counts=dict(study.counts), completed_parents=complete)
                print(f"Qwen3 natural ROI {complete}/{len(items)} parents complete", flush=True)
        if dict(study.counts) != totals:
            raise RuntimeError(f"Unexpected request counts: {dict(study.counts)}")
        status(run, "complete", **setup, counts=dict(study.counts), completed_parents=complete)
    except BaseException as error:
        status(run, "failed", **setup, counts=dict(study.counts) if study else {}, completed_parents=complete,
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
