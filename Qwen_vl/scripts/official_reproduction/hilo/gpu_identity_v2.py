"""Queued GPU keep-all identity gate; never launched by the implementation agent.

Two hash-selected public-manifest questions, stock then custom sequentially,
cap8 natural generation. Root must apply an external 600-second timeout and
launch this only after the current GPU owner releases its model.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True

DEFAULT_MODEL = Path("/home/dell/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
FIRST_LOGITS_MAX_ABS = 0.5  # Fixed before any GPU output; never adjusted here.
POST_LOAD_SECONDS = 120.0
WHOLE_SCRIPT_SECONDS = 600.0


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def durable_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verify_freeze(protocol, model_path, manifest_path):
    if digest(manifest_path) != protocol.get("data_sha256"):
        raise ValueError("Public manifest does not match protocol freeze")
    frozen = protocol.get("source_freeze", [])
    required = [Path(__file__), Path(__file__).with_name("engine_v2.py"),
                Path(__file__).with_name("adapter.py"), Path(__file__).with_name("adapter_v2.py")]
    qwen_root = Path(__file__).resolve().parents[3]
    upstream = qwen_root / "outputs/research_reassessment/run_20261117/upstream/Hi-Lo_Prune/hilo_prune"
    required.extend([upstream / "models/qwen3_vl/modeling_hilo_qwen3_vl.py",
                     upstream / "selection.py", upstream / "patches.py",
                     Path(__file__).resolve().parents[1] / "data/helpers.py"])
    covered = {str(Path(row["path"]).resolve()) for row in frozen}
    if any(str(p.resolve()) not in covered for p in required):
        raise ValueError("Identity script and Hi-Lo loaders must be covered by source_freeze")
    for row in frozen:
        if digest(row["path"]) != row["sha256"]:
            raise ValueError("Frozen source changed: " + row["path"])
    matches = [row for row in protocol.get("models", [])
               if Path(row["path"]).resolve() == model_path.resolve()]
    if len(matches) != 1 or not matches[0].get("files"):
        raise ValueError("The 8B model metadata/weight-stat freeze is required")
    metadata = matches[0]
    covered_model_files = {str(Path(row["path"]).resolve()) for row in metadata["files"]}
    weights = list(model_path.glob("*.safetensors"))
    if not weights or any(str(path.resolve()) not in covered_model_files for path in weights):
        raise ValueError("All local 8B safetensors shards must be included in the model-stat freeze")
    for row in metadata["files"]:
        path = Path(row["path"])
        stat = path.stat()
        if stat.st_size != row["size"] or stat.st_mtime_ns != row["mtime_ns"]:
            raise ValueError("Frozen model file stat changed: " + str(path))
        if row.get("sha256") and digest(path) != row["sha256"]:
            raise ValueError("Frozen model metadata changed: " + str(path))
    return metadata


def gpu_compute_rows():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    rows = [line for line in out.stdout.splitlines() if line.strip()]
    others = [line for line in rows if int(line.split(",")[0]) != os.getpid()]
    return {"compute": rows, "other_compute": others}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--attempt-dir", type=Path, required=True)
    p.add_argument("--protocol", type=Path,
                   help="Fresh Hi-Lo protocol JSON including this script, loader and 8B model freeze")
    p.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--processor-path", type=Path,
                   help="Defaults to the same fixed 8B snapshot; other processors are rejected")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()  # --help exits before importing torch or creating a run.
    started = time.perf_counter()
    global_deadline = started + WHOLE_SCRIPT_SECONDS
    args.attempt_dir.mkdir(parents=True, exist_ok=False)
    event_path = args.attempt_dir / "events.jsonl"

    def emit(phase, **values):
        row = dict(phase=phase, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **values)
        with event_path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        durable_json(args.attempt_dir / "status.json", row)

    def global_check():
        if time.perf_counter() >= global_deadline:
            raise TimeoutError("Whole identity script budget exhausted (600 seconds)")
        if (args.run_dir / "STOP_REQUESTED").exists():
            raise InterruptedError("Root owner requested stop")

    protocol_path = args.protocol or args.run_dir / "protocol_hilo_execution_v2.json"
    manifest_path = args.run_dir / "data/manifest.json"
    engine = None
    try:
        protocol = json.loads(protocol_path.read_text())
        frozen_model = verify_freeze(protocol, args.model_path, manifest_path)
        processor_path = args.processor_path or args.model_path
        if processor_path.resolve() != args.model_path.resolve():
            raise ValueError("Identity requires the same frozen processor/model snapshot")
        public = json.loads(manifest_path.read_text())
        items = public["items"] if isinstance(public, dict) else public
        if len(items) != 288:
            raise ValueError("Expected the frozen 288-item public reproduction manifest")
        forbidden = {"answer", "answers", "gold", "target", "targets", "label", "stratum"}
        if any(forbidden.intersection(item) for item in items):
            raise ValueError("Public identity inputs must not contain targets or strata")
        selected = sorted(items, key=lambda item: hashlib.sha256(item["id"].encode()).hexdigest())[:2]
        for item in selected:
            if digest(item["image_path"]) != item["image_sha256"]:
                raise ValueError("Selected public image differs from frozen bytes")
        hardware = gpu_compute_rows()
        if hardware["other_compute"]:
            raise RuntimeError("Other GPU compute is present; root must schedule serially")
        emit("start", selected_ids=[x["id"] for x in selected], protocol_path=str(protocol_path.resolve()),
             protocol_sha256=digest(protocol_path), manifest_sha256=digest(manifest_path),
             thresholds={"input_ids": "exact", "output_token_ids": "exact",
                         "first_logits_max_abs_lte": FIRST_LOGITS_MAX_ABS,
                         "cache_length_trace": "exact"}, max_new_tokens=8,
             min_pixels=256 * 32 * 32, max_pixels=576 * 32 * 32,
             post_load_budget_per_model=POST_LOAD_SECONDS, whole_script_seconds=WHOLE_SCRIPT_SECONDS,
             external_owner_timeout_required=True, hardware=hardware)

        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        from .engine_v2 import Engine
        from ..data.helpers import prompt_text

        if not args.device.startswith("cuda"):
            raise ValueError("This queued gate requires CUDA; use the separate CPU gates for CPU qualification")
        all_raw = {}
        load_records = []
        for branch, stock in [("stock", True), ("custom_keep_all_fusion_off", False)]:
            global_check()
            load_start = time.perf_counter()
            emit("load_start", branch=branch)
            engine = Engine(args.model_path, processor_path, stock=stock, device=args.device,
                            attn_implementation="eager", min_pixels=256 * 32 * 32,
                            max_pixels=576 * 32 * 32, keep_ratio=1.0, fusion=False,
                            loading_info_path=args.attempt_dir / (branch + "_loading_info.json"))
            torch.cuda.synchronize(engine.device)
            loaded = time.perf_counter()
            post_deadline = loaded + POST_LOAD_SECONDS
            meta = engine.metadata()
            load_records.append({"branch": branch, "load_seconds": loaded - load_start, "metadata": meta})
            emit("loaded", **load_records[-1])

            def check():
                global_check()
                if time.perf_counter() >= post_deadline:
                    raise TimeoutError("Per-model 120-second post-load identity budget exhausted")

            class BudgetStop(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    check()
                    return False

            criteria = StoppingCriteriaList([BudgetStop()])
            branch_raw = []
            for number, item in enumerate(selected):
                check()
                if digest(item["image_path"]) != item["image_sha256"]:
                    raise ValueError("Frozen image changed before generation")
                logits = []
                cache_trace = []

                def observe_logits(module, inputs, output):
                    if not logits:
                        logits.append(output[0, -1].detach().cpu().clone())

                def observe_cache(module, inputs, output):
                    cache = output.past_key_values
                    cache_trace.append([int(cache.get_seq_length(i))
                                        for i in range(len(engine.model.model.language_model.layers))])

                logit_hook = engine.model.lm_head.register_forward_hook(observe_logits)
                cache_hook = engine.model.model.language_model.register_forward_hook(observe_cache)
                try:
                    result = engine.answer(item["image_path"],
                        prompt_text(item["dataset"], item["question"], "qzoom_official_lmms"),
                        max_new_tokens=8, min_pixels=256 * 32 * 32,
                        max_pixels=576 * 32 * 32, keep_ratio=1.0, fusion=False,
                        force_length=False, return_input_token_ids=True, stopping_criteria=criteria)
                finally:
                    logit_hook.remove()
                    cache_hook.remove()
                torch.cuda.synchronize(engine.device)
                # Save raw tokens, cache observations and tensor before any
                # identity assertion or post-request budget judgment.
                tensor_path = args.attempt_dir / f"{branch}_{number}_first_logits.pt"
                if logits:
                    with tensor_path.open("wb") as f:
                        torch.save(logits[0], f)
                        f.flush()
                        os.fsync(f.fileno())
                raw = {"id": item["id"], "dataset": item["dataset"], "result": result,
                       "cache_length_trace": cache_trace,
                       "first_logits_path": str(tensor_path.resolve()) if logits else None,
                       "post_load_seconds": time.perf_counter() - loaded}
                emit("raw_generation", branch=branch, **raw)
                branch_raw.append(raw)
                check()
                if not logits or not cache_trace or not result["output_token_ids"]:
                    raise ValueError("Missing logits, cache observations or generated tokens")
                if result["actual_keep_tokens"] != result["visual_tokens"]:
                    raise ValueError("Keep-all request unexpectedly removed visual tokens")
                length = result["input_tokens"]
                if any(value != length for value in cache_trace[0]):
                    raise ValueError("Initial cache lengths are not the complete input length")
                for step, trace in enumerate(cache_trace):
                    if any(value != length + step for value in trace):
                        raise ValueError("Cache decode length progression is inconsistent")
            all_raw[branch] = branch_raw
            emit("branch_complete", branch=branch, post_load_seconds=time.perf_counter() - loaded)
            # No GPU tensor/model from this branch survives into the next load.
            del engine.model
            del engine
            engine = None
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            global_check()

        comparisons = []
        for stock_raw, custom_raw in zip(all_raw["stock"], all_raw["custom_keep_all_fusion_off"]):
            a, b = stock_raw["result"], custom_raw["result"]
            left = torch.load(stock_raw["first_logits_path"], map_location="cpu", weights_only=True)
            right = torch.load(custom_raw["first_logits_path"], map_location="cpu", weights_only=True)
            if left.shape != right.shape or not torch.isfinite(left).all() or not torch.isfinite(right).all():
                raise ValueError("Nonfinite or incompatible first logits")
            maximum = float((left.float() - right.float()).abs().max())
            comparison = {"id": stock_raw["id"], "input_ids_exact": a["input_token_ids"] == b["input_token_ids"],
                          "output_ids_exact": a["output_token_ids"] == b["output_token_ids"],
                          "cache_length_trace_exact": stock_raw["cache_length_trace"] == custom_raw["cache_length_trace"],
                          "first_logits_exact": bool(torch.equal(left, right)),
                          "first_logits_max_abs": maximum,
                          "first_logits_max_abs_allowed": FIRST_LOGITS_MAX_ABS}
            emit("comparison", **comparison)
            comparisons.append(comparison)
            if not all(comparison[k] for k in ("input_ids_exact", "output_ids_exact", "cache_length_trace_exact")) or maximum > FIRST_LOGITS_MAX_ABS:
                raise ValueError("Predeclared keep-all GPU identity threshold failed")
        global_check()
        verify_freeze(protocol, args.model_path, manifest_path)
        credential = {"kind": "hilo_v2_gpu_keep_all_identity", "status": "passed",
                      "adapter_variant": "minimal causal repair v2; eager only",
                      "protocol_path": str(protocol_path.resolve()), "protocol_sha256": digest(protocol_path),
                      "manifest_sha256": digest(manifest_path), "model_path": str(args.model_path.resolve()),
                      "model_metadata": frozen_model, "selected_ids": [x["id"] for x in selected],
                      "natural_generations": 4, "max_new_tokens": 8, "comparisons": comparisons,
                      "load_records": load_records, "whole_script_seconds": time.perf_counter() - started,
                      "scope": "Full-keep/fusion-off identity only; normal pruning still requires root worker's integration gate."}
        durable_json(args.attempt_dir / "PASS.json", credential)
        emit("passed", credential_path=str((args.attempt_dir / "PASS.json").resolve()), natural_generations=4)
        return 0
    except BaseException as exc:
        emit("failed", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc(),
             whole_script_seconds=time.perf_counter() - started)
        raise
    finally:
        if engine is not None:
            del engine
            gc.collect()
            # Avoid importing torch merely for a preflight or parser failure.
            torch_module = sys.modules.get("torch")
            if torch_module is not None and torch_module.cuda.is_initialized():
                torch_module.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
