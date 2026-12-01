"""CPU-only, source-pinned analysis of the bounded HAWK reproduction.

Reads only the selected new run. Importing this module neither reads predictions
nor creates reports. Run with the HAWK Python environment (NumPy is required).
No VLMEvalKit package import, model import, CUDA call, or external judge is used.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import string
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUN = ROOT / "Qwen_vl/outputs/cvpr2026_reproduction/run_20261118"
DEFAULT_KIT = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/lib/python3.10/site-packages/vlmeval")
ARMS = ("full", "hawk20", "rres20")
DATASETS = ("TextVQA_VAL", "ChartQA_TEST", "RealWorldQA")
LIMITS = {"gate": 16, "warmup": 3, "qa": 288, "timing": 216}
EXPECTED_COUNTS = {"gate": 14, "warmup": 3, "qa": 288, "timing": 216}
POST_LOAD_BUDGET_SECONDS = 3600
PINNED_SOURCES = {
    "dataset/utils/vqa_eval.py": "4fd073a60605403d71860f60fee72c41f447e906b16c91135db21a9db5bac465",
    "smp/misc.py": "934019395db14064a37c979e272628ed2cbfd08eac5b44ee0b77a40582763bd0",
    "utils/matching_util.py": "16978f97ce18765dd982115253aa5c8f598ac8120b687089b267ecfbe6a7abd7",
    "dataset/utils/multiple_choice.py": "8d687d8d9144b2bef99cb3794d5002ce06505171af153e272454fd9eb7a117e6",
    "dataset/image_mcq.py": "bdf951e14f87ba3aace8dc2d0074beca4a3daa000119b954c0b6ba97f7976d02",
    "dataset/image_vqa.py": "a5d3ab3c9706e7db74ebedb4be6d591ffaf0a1f6c4c250e6a73be6ce16df80be",
}
METADATA_SHA256 = "efd282bf6ebfc49905d45798b07d453e1af0078d7d435404737d964498adb0ea"
LIMITATIONS = [
    "96 questions (32 per task), previously exposed public data; not an unseen confirmation set or a full benchmark reproduction.",
    "Native task metrics remain separate; no cross-task macro average, significance, SOTA, or 1pp non-inferiority claim.",
    "Current official release 3af20714738cb339f687fd9d110a39b257418104 postdates CVPR; its per-head L2 normalization, ceil retention and generation-state fixes are retained, not reconstructed CVPR experiment binaries.",
    "The released 28-head calibration vector is reused; original head-ablation estimation is not rerun and its one-time cost is not an inference cost saving.",
    "Local original TSV image bytes have not been established identical to the author's Hugging Face materialization.",
    "R-res is an additional direct-resolution reference; actual grid-rounded token counts need not equal HAWK K.",
    "Cap1 and fixed16 are separate timing probes, not natural-answer latency. Each item first uses the median of three repeats, then medians across parent images.",
    "Peak allocated includes model tensors. Reserved memory reflects allocator history; it is not an independent method-memory claim or an incremental allocation measure.",
    "A40 / local CUDA-build timing is not directly comparable to timing on the author's hardware.",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_functions(path: Path, names: set[str], namespace: dict[str, Any]) -> list[dict[str, Any]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError(f"Metric function set changed: {path}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return [{"function": node.name, "start_line": node.lineno, "end_line": node.end_lineno}
            for node in nodes]


class OfficialMetrics:
    """Execute only AST-extracted pure functions from ms-vlmeval 0.0.18."""

    def __init__(self, kit: Path) -> None:
        self.sources = {}
        for relative, expected in PINNED_SOURCES.items():
            path = kit / relative
            actual = sha256(path)
            if actual != expected:
                raise ValueError(f"Pinned ms-vlmeval source changed: {path}: {actual}")
            self.sources[relative] = {"path": str(path), "sha256": actual}
        metadata = kit.parent / "ms_vlmeval-0.0.18.dist-info/METADATA"
        if sha256(metadata) != METADATA_SHA256:
            raise ValueError("Expected the pinned ms-vlmeval 0.0.18 distribution metadata")
        self.metadata = {"distribution": "ms-vlmeval", "version": "0.0.18",
                         "metadata_sha256": METADATA_SHA256, "sources": self.sources,
                         "external_judge": False, "matching_verbose": 0}
        self.namespace = {"np": np, "Optional": Optional, "string": string,
                          "cp": copy, "re": re,
                          "os": SimpleNamespace(environ={"VERBOSE": 0})}
        requested = {
            "smp/misc.py": {"process_punctuation", "istype", "listinstr"},
            "dataset/utils/vqa_eval.py": {
                "_process_digit_article", "process_answer", "relaxed_correctness",
                "levenshtein_distance", "anls_compute", "process_line", "hit_calculate",
            },
            "utils/matching_util.py": {"can_infer_option", "can_infer_text", "can_infer"},
        }
        for relative, names in requested.items():
            self.sources[relative]["ast_functions"] = extract_functions(
                kit / relative, names, self.namespace)
        self.metadata["notes"] = [
            "TextVQA: original ten-vote leave-one-annotator-out process_line(vqa_score), then hit_calculate; duplicate votes are not deduplicated.",
            "ChartQA: unmodified process_line(relaxed_accuracy), then hit_calculate. In this pinned release it calls relaxed_correctness(prediction, gold), so the numeric denominator is prediction; no local correction is applied.",
            "RealWorldQA: original can_infer option/text fallback with exact_matching policy; unresolved or Z is incorrect, and no external judge is called. This matches ImageMCQDataset's model=None and extract_answer_from_item fallback.",
        ]

    def score(self, dataset: str, prediction: str, target: dict[str, Any]) -> dict[str, Any]:
        answers = target["answers"]
        if not isinstance(answers, list) or not answers or any(not isinstance(x, str) for x in answers):
            raise ValueError("Expected nonempty original string answers")
        if dataset == "RealWorldQA":
            choices = target["options"]
            if len(answers) != 1 or answers[0] not in choices:
                raise ValueError("Malformed RealWorldQA target")
            extracted = self.namespace["can_infer"](prediction, copy.deepcopy(choices))
            extracted = extracted if extracted in choices else None
            return {"metric": "local exact-matching accuracy", "raw_score": float(extracted == answers[0]),
                    "extracted": extracted, "answer_vote_count": 1}
        if dataset == "TextVQA_VAL" and len(answers) != 10:
            raise ValueError("TextVQA requires all ten original annotator votes")
        method = "vqa_score" if dataset == "TextVQA_VAL" else "relaxed_accuracy"
        # Upstream process_line expects the TSV answer cell, a string list
        # representation for TextVQA. Passing a Python list would make eval fail.
        source_cell = target.get("source_answer_text")
        if not isinstance(source_cell, str):
            source_cell = repr(answers) if len(answers) > 1 else answers[0]
        parsed_cell = ast.literal_eval(source_cell) if self.namespace["istype"](source_cell, list) else [source_cell]
        if parsed_cell != answers:
            raise ValueError("Source answer cell differs from original answer votes")
        processed = self.namespace["process_line"](
            {"answer": source_cell, "prediction": prediction}, method=method)
        score = float(self.namespace["hit_calculate"]([processed], dataset)[0])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Official metric returned a nonfinite/out-of-range score")
        return {"metric": "VQA ten-vote consensus" if dataset == "TextVQA_VAL" else "pinned relaxed accuracy",
                "raw_score": score, "extracted": processed["pred"],
                "matches": [float(x) for x in processed["match"]], "answer_vote_count": len(answers)}


def optional_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_jsonl(path: Path, anomalies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not path.is_file():
        anomalies.append({"type": "missing_file", "path": str(path)})
        return []
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            anomalies.append({"type": "blank_jsonl_line", "path": str(path), "line": line_number})
            continue
        try:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("JSONL row is not an object")
        except (ValueError, TypeError) as exc:
            anomalies.append({"type": "malformed_jsonl", "path": str(path), "line": line_number,
                              "error": str(exc)})
            continue
        records.append({**value, "_source_line": line_number})
    return records


def median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def describe(values: list[float]) -> dict[str, Any]:
    return {"n": len(values), "median": median(values),
            "min": float(min(values)) if values else None,
            "max": float(max(values)) if values else None}


def failed_request(row: dict[str, Any]) -> bool:
    return bool(row.get("error") or row.get("failed") or row.get("status") != "complete"
                or row.get("budget_interrupted") or row.get("deadline_exceeded_on_return"))


def validate_record(row: dict[str, Any], kind: str, items: dict[str, Any]) -> list[str]:
    issues = []
    item = items.get(row.get("id"))
    if item is None:
        return ["unknown_id"]
    if row.get("kind") != kind:
        issues.append("kind_mismatch")
    if row.get("dataset") != item["dataset"] or row.get("parent") != item["parent"]:
        issues.append("dataset_or_parent_mismatch")
    if row.get("arm") not in ARMS:
        issues.append("unknown_arm")
    if failed_request(row):
        issues.append("failed_or_budget_interrupted_request")
    n, k = row.get("initial_visual_tokens"), row.get("actual_keep_tokens")
    if not isinstance(n, int) or not isinstance(k, int) or not 0 < k <= n:
        issues.append("invalid_actual_N_K")
    elif k != math.ceil(n * (.2 if row.get("arm") == "hawk20" else 1.)):
        issues.append("author_ceil_policy_mismatch")
    if row.get("prompt") != item["prompt"]:
        issues.append("prompt_mismatch")
    generated, ids = row.get("generated_tokens"), row.get("output_token_ids")
    if not isinstance(ids, list) or generated != len(ids):
        issues.append("generated_token_count_mismatch")
    if isinstance(generated, int) and isinstance(row.get("cap"), int):
        if generated > row["cap"]:
            issues.append("generation_exceeds_cap")
        expected_truncated = bool(generated >= row["cap"] and not row.get("stopped_on_eos") and not row.get("force_length"))
        if row.get("truncated") is not expected_truncated:
            issues.append("truncation_flag_mismatch")
    if kind in ("timing", "warmup") and (not row.get("force_length") or generated != row.get("cap")):
        issues.append("fixed_length_mismatch")
    if kind == "qa" and (row.get("force_length") or row.get("cap") != 2048):
        issues.append("natural_recipe_cap_mismatch")
    runtime = row.get("runtime") or {}
    kept_prompt = row.get("kept_prompt_tokens")
    if kept_prompt is not None and isinstance(generated, int):
        if runtime.get("prefill_cache_length") != kept_prompt:
            issues.append("prefill_cache_mismatch")
        if runtime.get("cache_sequence_length") != kept_prompt + generated - 1:
            issues.append("final_cache_mismatch")
        decode = runtime.get("decode")
        if not isinstance(decode, list) or runtime.get("decode_forward_count") != len(decode) or len(decode) != max(0, generated - 1):
            issues.append("decode_forward_count_mismatch")
        else:
            try:
                delta = runtime["rope_deltas"]["values"][0][0]
                for step, state in enumerate(decode):
                    slot = kept_prompt + step
                    if state["cache_position"]["values"] != [slot] or state["cache_length_before"] != slot:
                        issues.append("decode_cache_slot_mismatch")
                        break
                    positions = state["position_ids"]["values"]
                    if not all(value == slot + delta for plane in positions for batch in plane for value in batch):
                        issues.append("decode_corrected_rope_position_mismatch")
                        break
            except (KeyError, TypeError, IndexError):
                issues.append("malformed_decode_runtime_trace")
    for field in ("elapsed_ms", "peak_allocated_bytes", "peak_reserved_bytes"):
        value = row.get(field)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            issues.append("invalid_" + field)
    return issues


def unique_index(rows: list[dict[str, Any]], key_function: Any,
                 expected: set[tuple], label: str, anomalies: list[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    grouped = defaultdict(list)
    for row in rows:
        try:
            key = key_function(row)
        except (KeyError, TypeError) as exc:
            anomalies.append({"type": "invalid_key", "kind": label, "line": row["_source_line"], "error": str(exc)})
            continue
        if key not in expected:
            anomalies.append({"type": "unexpected_record", "kind": label, "key": list(key), "line": row["_source_line"]})
            continue
        grouped[key].append(row)
    result = {}
    for key, group in grouped.items():
        if len(group) != 1:
            anomalies.append({"type": "duplicate_key_excluded", "kind": label, "key": list(key),
                              "lines": [r["_source_line"] for r in group]})
        else:
            result[key] = group[0]
    return result


def analyze_quality(items: list[dict[str, Any]], targets: dict[str, Any], rows: list[dict[str, Any]],
                    metrics: OfficialMetrics, anomalies: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    expected = {(item["id"], arm) for item in items for arm in ARMS}
    indexed = unique_index(rows, lambda r: (r["id"], r["arm"]), expected, "qa", anomalies)
    scores = []
    by_key = {}
    for item in items:
        for arm in ARMS:
            row = indexed.get((item["id"], arm))
            if row is None:
                continue
            prediction = row.get("text")
            if not isinstance(prediction, str):
                anomalies.append({"type": "nonstring_prediction", "id": item["id"], "arm": arm})
                prediction = ""
            metric = metrics.score(item["dataset"], prediction, targets[item["id"]])
            failed = failed_request(row)
            result = {"id": item["id"], "dataset": item["dataset"], "parent": item["parent"],
                      "arm": arm, "source_line": row["_source_line"], "text": prediction,
                      **metric, "score": 0.0 if failed else metric["raw_score"],
                      "record_issues": row.get("_analysis_issues", []),
                      "failed_request": failed, "empty_answer": not prediction.strip(),
                      "truncated": bool(row.get("truncated")), "stopped_on_eos": bool(row.get("stopped_on_eos")),
                      "generated_tokens": row.get("generated_tokens"),
                      "initial_visual_tokens": row.get("initial_visual_tokens"),
                      "actual_keep_tokens": row.get("actual_keep_tokens")}
            scores.append(result)
            by_key[item["id"], arm] = result
    quality, paired = {}, []
    for dataset in DATASETS:
        selected = [item for item in items if item["dataset"] == dataset]
        quality[dataset] = {}
        for arm in ARMS:
            observed = [by_key[item["id"], arm] for item in selected if (item["id"], arm) in by_key]
            mean_score = float(np.mean([r["score"] for r in observed])) if observed else None
            valid_for_primary = len(observed) == len(selected) and not any(r["record_issues"] for r in observed)
            quality[dataset][arm] = {
                "metric": observed[0]["metric"] if observed else None, "unit": "percent",
                "n_expected": len(selected), "n_observed": len(observed),
                "complete": len(observed) == len(selected),
                "valid_for_primary": valid_for_primary,
                "invalid_record_count": sum(bool(r["record_issues"]) for r in observed),
                "score_percent": 100 * mean_score if mean_score is not None and valid_for_primary else None,
                "observed_score_percent": 100 * mean_score if mean_score is not None else None,
                "failed_request_count": sum(r["failed_request"] for r in observed),
                "empty_answer_count": sum(r["empty_answer"] for r in observed),
                "truncated_count": sum(r["truncated"] for r in observed),
                "eos_count": sum(r["stopped_on_eos"] for r in observed),
                "unparsed_count": sum(r["extracted"] is None for r in observed),
                "generated_tokens": describe([r["generated_tokens"] for r in observed if isinstance(r["generated_tokens"], int)]),
            }
            if arm == "full":
                continue
            pairs = []
            for item in selected:
                full, other = by_key.get((item["id"], "full")), by_key.get((item["id"], arm))
                if full is None or other is None:
                    continue
                delta = other["score"] - full["score"]
                pair = {"id": item["id"], "dataset": dataset, "parent": item["parent"], "arm": arm,
                        "full_score": full["score"], "arm_score": other["score"], "score_delta": delta,
                        "classification": "repair" if delta > 1e-12 else "harm" if delta < -1e-12 else "tie",
                        "full_text": full["text"], "arm_text": other["text"]}
                pairs.append(pair)
                paired.append(pair)
            quality[dataset][arm]["paired_vs_full"] = {
                "n": len(pairs), "n_expected": len(selected),
                "repairs": sum(p["classification"] == "repair" for p in pairs),
                "harms": sum(p["classification"] == "harm" for p in pairs),
                "ties": sum(p["classification"] == "tie" for p in pairs),
                "mean_score_delta_pp": 100 * float(np.mean([p["score_delta"] for p in pairs])) if pairs else None,
                "definition": "Repair/harm denotes any positive/negative native per-question score change; TextVQA can change fractionally.",
            }
    return {"by_dataset_arm": quality, "paired_rows": paired,
            "missing_keys": [list(k) for k in sorted(expected - set(indexed))],
            "failure_policy": "A present failed/budget-interrupted request counts zero; raw partial-answer metric is retained. Missing/duplicate predictions are not imputed and suppress complete-panel scores."}, scores


def analyze_timing(items: list[dict[str, Any]], rows: list[dict[str, Any]],
                   anomalies: list[dict[str, Any]]) -> dict[str, Any]:
    timing_items = [item for dataset in sorted(DATASETS)
                    for item in [x for x in items if x["dataset"] == dataset][:4]]
    expected = {(item["id"], arm, cap, repeat) for item in timing_items
                for arm in ARMS for cap in (1, 16) for repeat in range(3)}
    indexed = unique_index(rows, lambda r: (r["id"], r["arm"], r["cap"], r["repeat"]), expected, "timing", anomalies)
    item_medians = []
    numeric_fields = ("elapsed_ms", "first_logits_seconds", "peak_allocated_bytes", "peak_reserved_bytes",
                      "initial_visual_tokens", "actual_keep_tokens", "outer_wall_seconds")
    for item in timing_items:
        for arm in ARMS:
            for cap in (1, 16):
                repeats = [indexed.get((item["id"], arm, cap, repeat)) for repeat in range(3)]
                if any(r is None for r in repeats):
                    continue
                if any(r.get("_analysis_issues") for r in repeats):
                    anomalies.append({"type": "invalid_timing_group_excluded", "id": item["id"], "arm": arm, "cap": cap})
                    continue
                result = {"id": item["id"], "parent": item["parent"], "dataset": item["dataset"],
                          "arm": arm, "cap": cap, "repeat_count": 3}
                for field in numeric_fields:
                    values = [r.get(field) for r in repeats]
                    result[field] = median(values) if all(isinstance(v, (int, float)) and math.isfinite(v) for v in values) else None
                for field in ("initial_visual_tokens", "actual_keep_tokens"):
                    if len({r[field] for r in repeats}) != 1:
                        anomalies.append({"type": "repeat_geometry_varies", "id": item["id"], "arm": arm, "cap": cap, "field": field})
                reference = repeats[0].get("resolution_reference") or {}
                result["native_visual_tokens_without_encoding"] = reference.get("native_visual_tokens_without_encoding", result["initial_visual_tokens"])
                result["requested_rres_k"] = reference.get("requested_k")
                item_medians.append(result)
    summaries = {}
    for dataset in DATASETS:
        summaries[dataset] = {}
        for arm in ARMS:
            summaries[dataset][arm] = {}
            for cap in (1, 16):
                selected = [r for r in item_medians if (r["dataset"], r["arm"], r["cap"]) == (dataset, arm, cap)]
                # Multiple questions sharing an image would first be combined
                # within parent, so no parent receives extra statistical weight.
                parents = defaultdict(list)
                for row in selected:
                    parents[row["parent"]].append(row)
                parent_rows = []
                for parent, group in parents.items():
                    parent_rows.append({"parent": parent, **{
                        field: median([r[field] for r in group if isinstance(r.get(field), (int, float))])
                        for field in (*numeric_fields, "native_visual_tokens_without_encoding", "requested_rres_k")}})
                summary = {"n_expected_items": 4, "n_complete_items": len(selected), "n_parent_images": len(parents),
                           "aggregation": "three-repeat item median, within-parent median, then across-parent median",
                           "actual_input_N": describe([r["initial_visual_tokens"] for r in parent_rows]),
                           "actual_kept_K": describe([r["actual_keep_tokens"] for r in parent_rows]),
                           "native_N": describe([r["native_visual_tokens_without_encoding"] for r in parent_rows]),
                           "elapsed_ms": describe([r["elapsed_ms"] for r in parent_rows]),
                           "peak_allocated_MiB": describe([r["peak_allocated_bytes"] / 2**20 for r in parent_rows]),
                           "peak_reserved_MiB_allocator_state_only": describe([r["peak_reserved_bytes"] / 2**20 for r in parent_rows]),
                           "first_logits_ms": describe([r["first_logits_seconds"] * 1000 for r in parent_rows if r["first_logits_seconds"] is not None]),
                           "outer_wall_ms": describe([r["outer_wall_seconds"] * 1000 for r in parent_rows if r["outer_wall_seconds"] is not None]),
                           "parent_medians": parent_rows}
                if arm != "full":
                    full_by_id = {r["id"]: r for r in item_medians if r["dataset"] == dataset and r["arm"] == "full" and r["cap"] == cap}
                    parent_ratios = defaultdict(list)
                    for row in selected:
                        full = full_by_id.get(row["id"])
                        if full and row["elapsed_ms"] > 0:
                            parent_ratios[row["parent"]].append(full["elapsed_ms"] / row["elapsed_ms"])
                    summary["paired_full_over_arm_elapsed_ratio"] = describe([statistics.median(v) for v in parent_ratios.values()])
                summaries[dataset][arm][str(cap)] = summary
    return {"by_dataset_arm_cap": summaries, "item_repeat_medians": item_medians,
            "missing_keys": [list(k) for k in sorted(expected - set(indexed))],
            "expected_timing_ids": [item["id"] for item in timing_items]}


def render_markdown(report: dict[str, Any]) -> str:
    def number(value: Any, digits: int = 2) -> str:
        return "—" if value is None else f"{value:.{digits}f}"
    lines = ["# Bounded HAWK official-release reproduction", "",
             "**Resource context: the original216 timings include reported external compute competition. Their three-repeat statistics remain unchanged, but do not establish clean three-repeat speed evidence. Technical integrity and scientific cost qualification are separate.**", "",
             "For the prospectively selected repeat-2 supplement, see resource_analysis_v1/report.json. Its72 calls provide only one repeat per item/arm/cap; eligibility requires complete bracketing telemetry and remains sampling-only.", "",
             f"Integrity status: **{report['integrity_status']}**. No cross-task aggregate or significance claim.", "",
             "## Counts and budget", "", "| Kind | Observed | Planned | Limit |", "|---|---:|---:|---:|"]
    for kind, row in report["counts"].items():
        lines.append(f"| {kind} | {row['observed']} | {row['planned']} | {row['limit']} |")
    budget = report["budget"]
    lines += ["", f"Saved cumulative post-load: {number(budget['saved_post_load_seconds'])} s / {budget['limit_seconds']} s. "
              f"Saved stage: {budget['saved_stage']}. Model loading is separate.", "",
              "Execution provenance: freeze_hawk_v2.json and execution_hawk_v2.json are included in input hashes; freeze v1 is retained only as the base checkpoint-hash contract.",
              "", "## Quality by native task", "",
              "| Dataset | Arm | Observed/expected | Score % | Observed-only % | Empty | Truncated | Failed | Repair/harm vs full |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset, arms in report["quality"]["by_dataset_arm"].items():
        for arm, row in arms.items():
            paired = row.get("paired_vs_full")
            change = f"{paired['repairs']}/{paired['harms']} ({paired['n']} pairs)" if paired else "—"
            lines.append(f"| {dataset} | {arm} | {row['n_observed']}/{row['n_expected']} | {number(row['score_percent'])} | "
                         f"{number(row['observed_score_percent'])} | {row['empty_answer_count']} | {row['truncated_count']} | {row['failed_request_count']} | {change} |")
    lines += ["", "Repair/harm counts any native per-question score increase/decrease, including fractional TextVQA changes. "
              "Missing/duplicate rows suppress the complete-panel score; partial observed means are explicitly labelled.", "",
              "## Independent fixed-length timings", "",
              "Each table entry first aggregates three repeats per question, then parent images. N is actual post-merger visual tokens before HAWK; K is actually retained tokens entering the language model.", "",
              "| Dataset | Arm | Cap | Complete items/4 | Actual N median | Actual K median | Request ms median | Peak allocated MiB median | Reserved MiB (allocator state) | Paired full/arm ratio |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset, arms in report["timing"]["by_dataset_arm_cap"].items():
        for arm, caps in arms.items():
            for cap, row in caps.items():
                ratio = row.get("paired_full_over_arm_elapsed_ratio", {}).get("median")
                lines.append(f"| {dataset} | {arm} | {cap} | {row['n_complete_items']}/4 | {number(row['actual_input_N']['median'], 0)} | "
                             f"{number(row['actual_kept_K']['median'], 0)} | {number(row['elapsed_ms']['median'])} | "
                             f"{number(row['peak_allocated_MiB']['median'])} | {number(row['peak_reserved_MiB_allocator_state_only']['median'])} | {number(ratio)} |")
    lines += ["", "Full timing scope includes image opening, budget geometry, processor, transfer, vision encoder, selection, prefill, decode, text decoding and synchronization. "
              "Model loading and post-generation auditing/serialization are separate. Fixed16 is not a natural-answer speedup.", "",
              "## Metric provenance", ""]
    lines.extend("- " + note for note in report["metrics"]["notes"])
    lines += ["", "## Integrity and limitations", "",
              f"Anomalies: {len(report['anomalies'])}; missing QA keys: {len(report['quality']['missing_keys'])}; missing timing keys: {len(report['timing']['missing_keys'])}. "
              "See report.json for every anomaly, source hash, missing key, item score and paired answer.", ""]
    lines.extend("- " + note for note in report["limitations"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--attempt", default="hawk_attempt1")
    parser.add_argument("--kit", type=Path, default=DEFAULT_KIT)
    parser.add_argument("--output", type=Path, help="Default: RUN/analysis_hawk_v1; must not already exist")
    args = parser.parse_args()
    run = args.run.resolve()
    attempt = (run / args.attempt).resolve()
    if not attempt.is_relative_to(run):
        raise ValueError("Attempt must belong to the selected new run")
    output = args.output.resolve() if args.output else run / "analysis_hawk_v1"
    if output.exists():
        raise FileExistsError(f"Preserve previous analysis; choose a new output directory: {output}")
    metrics = OfficialMetrics(args.kit.resolve())
    manifest_path, targets_path = run / "data/manifest.json", run / "data/targets_private.json"
    items = json.loads(manifest_path.read_text(encoding="utf-8"))["items"]
    targets = json.loads(targets_path.read_text(encoding="utf-8"))["targets"]
    item_map = {item["id"]: item for item in items}
    if len(items) != 96 or len(item_map) != 96 or set(item_map) != set(targets):
        raise ValueError("Expected exactly the registered 96 question identities and matching targets")
    for dataset in DATASETS:
        group = [item for item in items if item["dataset"] == dataset]
        if len(group) != 32 or len({item["parent"] for item in group}) != 32:
            raise ValueError(f"Expected 32 distinct parent images: {dataset}")
        for item in group:
            if targets[item["id"]]["dataset"] != dataset:
                raise ValueError("Target/manifest dataset mismatch")
    anomalies: list[dict[str, Any]] = []
    records = {kind: read_jsonl(attempt / f"{kind}.jsonl", anomalies) for kind in LIMITS}
    for kind, rows in records.items():
        for row in rows:
            row["_analysis_issues"] = validate_record(row, kind, item_map)
            if row["_analysis_issues"]:
                anomalies.append({"type": "record_validation", "kind": kind,
                                  "line": row["_source_line"], "id": row.get("id"),
                                  "arm": row.get("arm"), "issues": row["_analysis_issues"]})
    counts = {kind: {"observed": len(records[kind]), "planned": EXPECTED_COUNTS[kind],
                     "limit": LIMITS[kind], "within_limit": len(records[kind]) <= LIMITS[kind],
                     "matches_plan": len(records[kind]) == EXPECTED_COUNTS[kind]}
              for kind in LIMITS}
    for kind, row in counts.items():
        if not row["matches_plan"]:
            anomalies.append({"type": "count_mismatch", "kind": kind, **row})
        ordinals = [record.get("ordinal") for record in records[kind]]
        if ordinals != list(range(len(ordinals))):
            anomalies.append({"type": "nonconsecutive_or_duplicate_ordinals", "kind": kind,
                              "ordinals": ordinals})
    warmup_arms = Counter(record.get("arm") for record in records["warmup"])
    if dict(warmup_arms) != {arm: 1 for arm in ARMS}:
        anomalies.append({"type": "warmup_arm_coverage_mismatch", "arm_counts": dict(warmup_arms)})
    status = optional_json(attempt / "status.json") or {}
    environment = optional_json(attempt / "environment.json") or {}
    events = read_jsonl(attempt / "events.jsonl", anomalies) if (attempt / "events.jsonl").exists() else []
    gate_checks = read_jsonl(attempt / "gate_checks.jsonl", anomalies)
    gates_pass = optional_json(attempt / "GATES_PASS.json")
    if gates_pass is None:
        anomalies.append({"type": "missing_GATES_PASS"})
    elif gates_pass.get("calls") != len(records["gate"]):
        anomalies.append({"type": "gate_pass_call_count_disagrees", "saved": gates_pass.get("calls"),
                          "jsonl": len(records["gate"])})
    if len(gate_checks) != 4:
        anomalies.append({"type": "gate_check_count_mismatch", "observed": len(gate_checks), "expected": 4})
    for check in gate_checks:
        required = ({"stock_keep1_logits_exact", "stock_keep1_output_exact", "input_exact"}
                    if "stock_keep1_logits_exact" in check else
                    {"pruning_repeat_logits_exact", "pruning_repeat_output_exact", "pruning_repeat_selection_exact",
                     "pruning_finite", "original_mrope_positions_preserved", "compacted_generated_prefix_exact",
                     "compacted_cache_positions"})
        if check.get("id") not in item_map or any(check.get(key) is not True for key in required):
            anomalies.append({"type": "incomplete_or_failed_gate_evidence", "id": check.get("id"),
                              "required_true_fields": sorted(required)})
        failed = [key for key, value in check.items() if isinstance(value, bool) and not value]
        if failed:
            anomalies.append({"type": "failed_gate_check", "id": check.get("id"), "checks": failed})
    if events:
        anomalies.append({"type": "runner_events_present", "n": len(events)})
    saved_seconds = status.get("post_load_seconds")
    if not isinstance(saved_seconds, (int, float)) or not math.isfinite(saved_seconds) or saved_seconds < 0:
        anomalies.append({"type": "missing_or_invalid_saved_post_load_seconds"})
        saved_seconds = None
    elif saved_seconds > POST_LOAD_BUDGET_SECONDS:
        anomalies.append({"type": "saved_post_load_budget_exceeded", "seconds": saved_seconds})
    if status.get("stage") != "complete":
        anomalies.append({"type": "runner_not_complete", "stage": status.get("stage")})
    if status.get("count") is not None:
        for kind, row in counts.items():
            if status["count"].get(kind) != row["observed"]:
                anomalies.append({"type": "status_count_disagrees", "kind": kind,
                                  "saved": status["count"].get(kind), "jsonl": row["observed"]})
    quality, scores = analyze_quality(items, targets, records["qa"], metrics, anomalies)
    timing = analyze_timing(items, records["timing"], anomalies)
    input_paths = [manifest_path, targets_path] + [attempt / f"{kind}.jsonl" for kind in LIMITS]
    input_paths += [attempt / name for name in ("status.json", "environment.json", "owner.json", "events.jsonl", "gate_checks.jsonl", "GATES_PASS.json")]
    freeze_path = run / "freeze_hawk_v2.json"
    execution_path = run / "execution_hawk_v2.json"
    source_freeze = optional_json(freeze_path)
    execution = optional_json(execution_path)
    for path, document, label in ((freeze_path, source_freeze, "source_freeze_v2"),
                                  (execution_path, execution, "execution_contract_v2")):
        if document is None:
            anomalies.append({"type": "missing_" + label, "path": str(path)})
        else:
            input_paths.append(path)
    if source_freeze is not None:
        if source_freeze.get("schema") != 2:
            anomalies.append({"type": "unexpected_source_freeze_schema", "schema": source_freeze.get("schema")})
        # Include the base hash contract without rescanning checkpoint shards.
        base_freeze = Path(source_freeze.get("base_freeze", str(run / "freeze_hawk_v1.json")))
        if base_freeze.is_file():
            input_paths.append(base_freeze)
        else:
            anomalies.append({"type": "missing_base_source_freeze", "path": str(base_freeze)})
        frozen_by_path = {entry["path"]: entry for entry in source_freeze.get("files", [])}
        for path in (manifest_path, targets_path, execution_path):
            entry = frozen_by_path.get(str(path))
            if entry is None or not path.is_file() or entry.get("sha256") != sha256(path):
                anomalies.append({"type": "analysis_input_disagrees_with_v2_freeze", "path": str(path)})
    if execution is not None:
        if (execution.get("driver") != "run_hawk_v2.py"
                or execution.get("call_caps") != LIMITS
                or execution.get("expected_successful_calls") != EXPECTED_COUNTS
                or execution.get("expected_total_calls") != sum(EXPECTED_COUNTS.values())
                or execution.get("post_load_seconds") != POST_LOAD_BUDGET_SECONDS):
            anomalies.append({"type": "execution_v2_contract_mismatch"})
        owner = optional_json(attempt / "owner.json") or {}
        argv = owner.get("argv") or []
        if not argv or Path(argv[0]).name != execution.get("driver"):
            anomalies.append({"type": "owner_driver_disagrees_with_execution_v2", "argv": argv})
    resource_path = run / "resource_analysis_prereg_v1.json"
    resource_declaration = optional_json(resource_path)
    if resource_declaration is not None:
        input_paths.append(resource_path)
    resource_context = {
        "competition_declaration_present": resource_declaration is not None,
        "declaration": resource_declaration,
        "all216_statistics_preserved": True,
        "all216_clean_three_repeat_speed_evidence": False,
        "scientific_cost_qualification": "external_resource_competition_reported; original216 cannot establish clean three-repeat speed evidence",
        "technical_integrity_is_separate": True,
        "prospective_cost_supplement": str(run / "resource_analysis_v1/report.json"),
        "supplement_scope": "repeat2 all72 preselected calls, one repeat per item/arm/cap; use only if its complete before/after telemetry criterion passes, and only as sampling-qualified descriptive evidence",
        "no_new_inference_or_budget": True,
    }
    report = {
        "schema": 1, "analysis": "analysis_hawk_v1", "run": str(run), "attempt": str(attempt),
        "integrity_status": "complete_no_detected_anomalies" if not anomalies else "incomplete_or_anomalous_review_required",
        "counts": counts, "budget": {"limit_seconds": POST_LOAD_BUDGET_SECONDS,
            "saved_post_load_seconds": saved_seconds, "saved_stage": status.get("stage"),
            "recorded_outer_wall_sum_seconds": sum(row["outer_wall_seconds"] for rows in records.values() for row in rows
                if isinstance(row.get("outer_wall_seconds"), (int, float)) and math.isfinite(row["outer_wall_seconds"])),
            "outer_sum_note": "Recorded call sum is only a lower bound; saved cumulative runner clock governs budget.",
            "model_load_seconds_separate": environment.get("model_load_seconds")},
        "quality": quality, "per_item_scores": scores, "timing": timing,
        "gates": {"pass_record": gates_pass, "checks": gate_checks},
        "warmup": [{key: row.get(key) for key in ("id", "dataset", "arm", "cap", "generated_tokens", "elapsed_ms", "peak_allocated_bytes", "peak_reserved_bytes", "_analysis_issues")}
                   for row in records["warmup"]],
        "runner_status": status, "runner_events": events, "environment": environment,
        "resource_context": resource_context,
        "execution_contract": execution,
        "source_freeze": {"path": str(freeze_path), "schema": source_freeze.get("schema"),
                          "base_freeze": source_freeze.get("base_freeze"),
                          "weight_hash_policy": source_freeze.get("weight_hash_policy")}
                         if source_freeze is not None else None,
        "metrics": metrics.metadata, "inputs": [{"path": str(path), "sha256": sha256(path)} for path in input_paths if path.is_file()],
        "analysis_source_sha256": sha256(Path(__file__)), "anomalies": anomalies, "limitations": LIMITATIONS,
    }
    # All analysis succeeds before creating an output directory; no fabricated
    # placeholder report is written for absent inputs or metric incompatibility.
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "scores.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in scores), encoding="utf-8")
    (output / "report.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"output": str(output), "integrity_status": report["integrity_status"],
                      "qa_scores": len(scores), "anomalies": len(anomalies)}))


if __name__ == "__main__":
    main()
