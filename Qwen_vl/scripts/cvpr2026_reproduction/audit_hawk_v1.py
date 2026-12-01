"""Independent CPU-only audit of durable HAWK events and native score sources."""
from __future__ import annotations

import ast
import collections
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import string
import sys
from typing import Optional

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "Qwen_vl/outputs/cvpr2026_reproduction/run_20261118"
KIT = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/lib/python3.10/site-packages/vlmeval")
ARMS = ("full", "hawk20", "rres20")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def lines(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def ast_functions(path, names, namespace):
    tree = ast.parse(path.read_text())
    functions = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in names]
    assert {x.name for x in functions} == set(names)
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])), str(path), "exec"), namespace)
    return {"path": str(path), "sha256": sha(path), "functions": {
        x.name: [x.lineno, x.end_lineno] for x in functions}}


def scorer():
    ns = {"np": np, "Optional": Optional,
          "listinstr": lambda needles, value: any(x in value for x in needles)}
    sources = [ast_functions(KIT / "smp/misc.py", ("process_punctuation", "istype"), ns)]
    sources += [ast_functions(KIT / "dataset/utils/vqa_eval.py", (
        "_process_digit_article", "process_answer", "process_line", "hit_calculate",
        "relaxed_correctness", "levenshtein_distance", "anls_compute"), ns)]
    mc = {"string": string, "cp": copy, "os": type("DefaultEnvironment", (), {"environ": {}})}
    sources += [ast_functions(KIT / "utils/matching_util.py",
                             ("can_infer_option", "can_infer_text", "can_infer"), mc)]

    def score(row, target):
        dataset = row["dataset"]
        if dataset == "RealWorldQA":
            parsed = mc["can_infer"](row["text"], copy.deepcopy(target["options"])) or "Z"
            return float(parsed == target["answers"][0]), parsed
        method = "vqa_score" if dataset == "TextVQA_VAL" else "relaxed_accuracy"
        result = ns["process_line"]({"answer": target["source_annotation_fields"]["answer"],
                                     "prediction": row["text"]}, method=method)
        return float(ns["hit_calculate"]([result], dataset)[0]), None
    return score, sources


def main():
    out = RUN / "audits/hawk_independent_results_v1.json"
    if out.exists():
        raise FileExistsError("Preserve the previous audit; use a new version")
    attempt = RUN / "hawk_attempt1"
    status = load(attempt / "status.json")
    if status["stage"] not in ("complete", "failed", "gates_complete"):
        print(json.dumps({"status": "not_final", "stage": status["stage"], "count": status["count"]}))
        return
    issues = []

    def check(condition, message):
        if not condition:
            issues.append(message)

    records = {kind: lines(attempt / (kind + ".jsonl")) for kind in ("gate", "warmup", "timing", "qa")}
    events = lines(attempt / "events.jsonl")
    items = load(RUN / "data/manifest.json")["items"]
    public = {x["id"]: x for x in items}
    targets = load(RUN / "data/targets_private.json")["targets"]
    geometry = {x["id"]: x for x in load(RUN / "data/geometry.json")["items"]}
    freeze = load(RUN / "freeze_hawk_v2.json")
    freeze_counts = collections.Counter()
    for row in freeze["files"]:
        path = Path(row["path"])
        if row.get("verified_weight_stat"):
            freeze_counts["previous_byte_hash_plus_current_stat"] += 1
            st = path.stat()
            check(st.st_size == row["size"] and st.st_mtime_ns == row["mtime_ns"], "weight stat changed:" + str(path))
        else:
            freeze_counts["byte_sha256"] += 1
            check(sha(path) == row["sha256"], "frozen bytes changed:" + str(path))
    expected_counts = {"gate": 14, "warmup": 3, "timing": 216, "qa": 288}
    if status["stage"] == "complete":
        check(not events, "completed worker has failure events")
        check(status["count"] == expected_counts, "complete status counts differ")
        check(status["post_load_seconds"] <= 3600, "post-load budget exceeded")
    total = sum(map(len, records.values()))
    check(total <= 521, "registered total generation cap exceeded")
    all_records = [x for rows in records.values() for x in rows]
    counters = collections.Counter()
    for kind, rows in records.items():
        check(len(rows) == status["count"][kind], "durable/status count differs:" + kind)
        check([x["ordinal"] for x in rows] == list(range(len(rows))), "ordinal gap/duplicate:" + kind)
        for row in rows:
            item = public[row["id"]]
            ref = geometry[row["id"]]["rres20" if row["arm"] == "rres20" else "native"]
            key = f"{kind}/{row['ordinal']}/{row['id']}/{row['arm']}"
            if row.get("budget_interrupted") and row.get("initial_visual_tokens") is None:
                # A declared deadline before preparation has no model input or
                # generated cache. Preserve it without inventing tensor data.
                counters["budget_interrupted_before_input"] += 1
                continue
            check(row["dataset"] == item["dataset"] and row["parent"] == item["parent"], "identity mismatch:" + key)
            check(row["image_path"] == item["image_path"] and row["prompt"] == item["prompt"], "public input mismatch:" + key)
            check(row["initial_visual_tokens"] == ref["visual_tokens"] and row["image_grid_thw"] == ref["grid"]
                  and row["input_ids_sha256"] == ref["input_ids_sha256"], "CPU input mismatch:" + key)
            expected_k = math.ceil(row["initial_visual_tokens"] * (.2 if row["arm"] == "hawk20" else 1))
            check(row["actual_keep_tokens"] == expected_k, "actual keep mismatch:" + key)
            raw, answer, kept = row["raw_generated_ids"], row["output_token_ids"], row["kept_prompt_tokens"]
            check(len(raw) == kept + len(answer) and raw[kept:] == answer, "output slicing mismatch:" + key)
            check(len(answer) == row["generated_tokens"], "generated token count mismatch:" + key)
            check(raw[:kept].count(151655) == expected_k, "compacted image token mismatch:" + key)
            if row["arm"] != "hawk20":
                check(hashlib.sha256(np.array(raw[:kept], dtype=np.int64).tobytes()).hexdigest()
                      == ref["input_ids_sha256"], "raw unpruned prefix/input hash mismatch:" + key)
            runtime = row["runtime"]
            check(runtime["prefill_cache_length"] == kept and runtime["cache_sequence_length"] == kept + len(answer) - 1,
                  "cache length mismatch:" + key)
            check(len(runtime["decode"]) == max(0, len(answer) - 1), "decode call count mismatch:" + key)
            check(runtime["prefill"]["cache_position"]["values"] == list(range(kept)), "prefill cache slots:" + key)
            delta = runtime["rope_deltas"]["values"][0][0]
            check(delta == int(np.array(runtime["prefill"]["position_ids"]["values"]).max()) + 1 - kept,
                  "corrected rope delta/preserved native position mismatch:" + key)
            for step, dec in enumerate(runtime["decode"]):
                slot = kept + step
                check(dec["cache_position"]["values"] == [slot] and dec["cache_length_before"] == slot,
                      "decode cache slot mismatch:" + key)
                check(np.all(np.array(dec["position_ids"]["values"]) == slot + delta), "decode mRoPE mismatch:" + key)
            check(not row["budget_interrupted"] and not row["deadline_exceeded_on_return"], "budget interrupted row:" + key)
            cfg = row["effective_generation_config"]
            check(cfg["do_sample"] is True and cfg["top_p"] == .001 and cfg["top_k"] == 1
                  and cfg["temperature"] == .01 and cfg["repetition_penalty"] == 1.0, "generation recipe mismatch:" + key)
            check(cfg["max_new_tokens"] == row["cap"], "generation cap mismatch:" + key)
            if row["force_length"]:
                check(row["cap"] in (1, 16) and len(answer) == row["cap"] and cfg["eos_token_id"] is None,
                      "fixed length mismatch:" + key)
            else:
                check(cfg["eos_token_id"] == [151645, 151643], "native EOS mismatch:" + key)
            if kind == "qa":
                check(row["cap"] == 2048 and not row["force_length"], "natural QA recipe mismatch:" + key)
                counters["natural_truncated"] += row["truncated"]
                counters["natural_empty"] += not bool(row["text"].strip())
                counters["natural_EOS"] += row["stopped_on_eos"]
                check(row["stopped_on_eos"] or row["truncated"], "unexplained natural generation stop:" + key)

    # Audit compacted prefixes/positions against the same actual native input,
    # independent of the runner's saved Boolean gate claims.
    native_full = {x["id"]: x for x in all_records if x["arm"] == "full"}
    prefix_checks = 0
    unavailable_prefix_ids = []
    for row in all_records:
        if row["arm"] != "hawk20":
            continue
        if row["id"] not in native_full:
            unavailable_prefix_ids.append(row["id"])
            continue
        full = native_full[row["id"]]
        original = full["raw_generated_ids"][:full["original_prompt_tokens"]]
        keep = row["keep_indices"]
        check(keep == sorted(set(keep)) and all(0 <= i < len(original) for i in keep), "invalid selected indices")
        check(all(i in keep for i, token in enumerate(original) if token != 151655), "text token was removed")
        check([original[i] for i in keep] == row["raw_generated_ids"][:row["kept_prompt_tokens"]], "compacted prefix not source subset")
        full_pos = np.array(full["runtime"]["prefill"]["position_ids"]["values"])
        check(np.array_equal(full_pos[..., keep], np.array(row["runtime"]["prefill"]["position_ids"]["values"])), "original mRoPE selection mismatch")
        prefix_checks += 1
    gate_checks = lines(attempt / "gate_checks.jsonl")
    if status["stage"] != "failed" or (attempt / "GATES_PASS.json").exists():
        check(len(gate_checks) == 4, "gate check record count differs")
    for row in gate_checks:
        check(all(value is True for key, value in row.items() if key not in ("id", "max_abs_logit_difference")), "failed persisted gate check")

    score, sources = scorer()
    qa_scores = []
    for row in records["qa"]:
        value, parsed = score(row, targets[row["id"]])
        qa_scores.append({"id": row["id"], "dataset": row["dataset"], "parent": row["parent"],
                          "arm": row["arm"], "score": value, "parsed": parsed, "output": row["text"]})
    quality, paired = {}, []
    for dataset in sorted({x["dataset"] for x in items}):
        quality[dataset] = {}
        for arm in ARMS:
            values = [x["score"] for x in qa_scores if x["dataset"] == dataset and x["arm"] == arm]
            quality[dataset][arm] = {"n": len(values), "expected": 32,
                                     "score_percent": statistics.mean(values) * 100 if values else None}
        table = {(x["id"], x["arm"]): x["score"] for x in qa_scores if x["dataset"] == dataset}
        for a, b in (("hawk20", "full"), ("rres20", "full"), ("hawk20", "rres20")):
            ids = [x["id"] for x in items if x["dataset"] == dataset and (x["id"], a) in table and (x["id"], b) in table]
            ds = [table[i, a] - table[i, b] for i in ids]
            paired.append({"dataset": dataset, "comparison": a + "_minus_" + b, "n": len(ids),
                           "delta_pp": statistics.mean(ds) * 100 if ds else None,
                           "gained": sum(x > 0 for x in ds), "damaged": sum(x < 0 for x in ds),
                           "tied": sum(x == 0 for x in ds)})
    check(len({(x["id"], x["arm"]) for x in records["qa"]}) == len(records["qa"]), "duplicate QA keys")
    check(len({(x["id"], x["arm"], x["cap"], x["repeat"]) for x in records["timing"]}) == len(records["timing"]), "duplicate timing keys")
    timing, repeat2 = [], []
    for dataset in quality:
        for arm in ARMS:
            for cap in (1, 16):
                rows = [x for x in records["timing"] if x["dataset"] == dataset and x["arm"] == arm and x["cap"] == cap]
                groups = collections.defaultdict(list)
                for x in rows:
                    groups[x["parent"]].append(x)
                medians = {parent: statistics.median(x["elapsed_seconds"] for x in values) * 1000 for parent, values in groups.items()}
                timing.append({"dataset": dataset, "arm": arm, "cap": cap, "calls": len(rows),
                    "parents": len(groups), "repeats_per_parent": {p: len(v) for p, v in groups.items()},
                    "parent_3rep_medians_ms": medians,
                    "mean_parent_median_ms": statistics.mean(medians.values()) if medians else None,
                    "median_parent_median_ms": statistics.median(medians.values()) if medians else None,
                    "qualification": "Original three-repeat data include external Ollama competition; not clean timing"})
                last = [x for x in rows if x["repeat"] == 2]
                repeat2.append({"dataset": dataset, "arm": arm, "cap": cap, "calls": len(last),
                    "per_parent_ms": {x["parent"]: x["elapsed_seconds"] * 1000 for x in last},
                    "mean_ms": statistics.mean(x["elapsed_seconds"] * 1000 for x in last) if last else None,
                    "median_ms": statistics.median(x["elapsed_seconds"] * 1000 for x in last) if last else None,
                    "qualification": "One registered repetition per parent, descriptive only; resource sampling qualification below"})
    declaration = load(RUN / "resource_analysis_prereg_v1.json")
    anchors = lines(RUN / "gpu_stage_anchors_v1.jsonl")
    telemetry = lines(RUN / "gpu_telemetry_v1.jsonl")
    before = [x for x in anchors if x["status"]["count"]["timing"] < 144]
    after = [x for x in anchors if x["status"]["count"]["timing"] >= 216]
    resource = {"declaration_before_repeat2": declaration["status_at_declaration"]["count"]["timing"] < 144,
                "scope": "Sampled telemetry; never a claim of continuously absent competing compute",
                "repeat2_calls": sum(x["repeat"] == 2 for x in records["timing"])}
    if before and after:
        lower, upper = before[-1]["unix"], after[0]["unix"]
        left = [x for x in telemetry if x["unix"] <= lower]
        right = [x for x in telemetry if x["unix"] >= upper]
        resource.update(conservative_window_unix=[lower, upper], telemetry_brackets=bool(left and right))
        if left and right:
            samples = [x for x in telemetry if left[-1]["unix"] <= x["unix"] <= right[0]["unix"]]
            competitors = []
            for sample in samples:
                foreign = [line for line in sample["compute"].splitlines()
                           if line.strip() and int(line.split(",")[0]) != sample["owner_pid"]]
                if foreign:
                    competitors.append({"unix": sample["unix"], "processes": foreign})
            resource.update(sample_count=len(samples), competitors=competitors,
                observed_no_other_compute=not competitors,
                maximum_sampling_gap_seconds=max((b["unix"] - a["unix"] for a, b in zip(samples, samples[1:])), default=None))
    if status["stage"] == "complete":
        check(resource["repeat2_calls"] == 72 and resource["declaration_before_repeat2"], "repeat2 registration/count mismatch")
    report = {"kind": "Independent CPU HAWK result and source audit", "audit_status": "PASS" if not issues else "ISSUES",
        "worker_status": status, "complete_main_panel": status["stage"] == "complete", "issues": issues,
        "counts": {k: len(v) for k, v in records.items()}, "total_durable_generations": total,
        "failure_events": events, "frozen_dependency_checks": dict(freeze_counts),
        "independent_actual_input_and_geometry_checks": len(all_records), "independent_compacted_prefix_checks": prefix_checks,
        "unavailable_prefix_comparisons_in_partial_run": unavailable_prefix_ids,
        "source_files": {str(p): sha(p) for p in [RUN / "freeze_hawk_v1.json", RUN / "freeze_hawk_v2.json",
            RUN / "data/manifest.json", RUN / "data/targets_private.json", RUN / "data/geometry.json",
            RUN / "resource_analysis_prereg_v1.json", RUN / "gpu_stage_anchors_v1.jsonl", RUN / "gpu_telemetry_v1.jsonl",
            *[attempt / (k + ".jsonl") for k in records]] if p.exists()},
        "metric_AST_sources": sources, "quality": quality, "paired_score_changes": paired,
        "QA_independent_scores": qa_scores, "natural_output_counts": dict(counters),
        "original216_timing_includes_pollution": timing, "repeat2_single_repetition_descriptive": repeat2,
        "resource_independent_checks": resource,
        "limitations": ["32 exposed public questions per domain; not an independent confirmation",
            "Exact current ms-vlmeval process_line and hit_calculate used, including Chart argument order; no rescoring fix",
            "RealWorldQA official can_infer with exact_matching/no external judge; unmatched maps to Z and zero",
            "Fixed16 is a fixed output cost, not natural answer latency; repeat2 has only four timing parents per domain",
            "Five weight shards were previously byte-hashed in v1; this audit rechecks size/mtime, not full shard bytes",
            "Sampling-only resource evidence does not establish continuously uncontended hardware"],
        "GPU_calls": 0, "model_loads": 0, "audit_script": str(Path(__file__).resolve()),
        "audit_script_sha256": sha(Path(__file__)), "torch_imported": "torch" in sys.modules}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": report["audit_status"], "path": str(out), "counts": report["counts"], "quality": quality,
                      "resource": resource, "issues": issues}, ensure_ascii=False))


if __name__ == "__main__":
    main()
