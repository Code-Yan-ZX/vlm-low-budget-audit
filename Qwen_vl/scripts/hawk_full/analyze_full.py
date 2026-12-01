"""CPU-only official metrics for the full seven-arm HAWK study.

The metric helper executes AST-extracted pure functions from the fixed
ms-vlmeval0.0.18 source. It never imports a model, CUDA, VLMEvalKit's package
initializer, or an external judge. One TSV row remains one scored question;
the ten TextVQA answers stay together inside the original VQA consensus call.
"""
from __future__ import annotations

import ast
import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import statistics
import string
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUN = ROOT / "Qwen_vl/outputs/hawk_full/run_20261118"
DEFAULT_KIT = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/lib/python3.10/site-packages/vlmeval")
DATASET_COUNTS = {"TextVQA_VAL": 5000, "ChartQA_TEST": 2500, "RealWorldQA": 765}
ARMS = ("full", "hawk20", "hawk_entropy20", "hawk_facility20",
        "hawk_entropy_facility20", "eadp20", "rres20")
OFFICIAL_ARMS = ("full", "hawk20")
COMBINATION_ARMS = ("hawk_entropy20", "hawk_facility20", "hawk_entropy_facility20")
EXPECTED_NATURAL_QA = sum(DATASET_COUNTS.values()) * len(ARMS)
SOURCE_TSV = {
    "TextVQA_VAL": {
        "rows": 5000, "md5": "b233b31f551bbf4056f2f955da3a92cd",
        "sha256": "f9bd2e1518185f678a60b9a31fea5655f7533704fa7d7c9b3775bf0ca2a6b8d0",
        "url": "https://opencompass.openxlab.space/utils/VLMEval/TextVQA_VAL.tsv",
        "annotation_policy": "5000 questions, ten original annotator votes per question",
    },
    "ChartQA_TEST": {
        "rows": 2500, "md5": "c902e0aa9be5582a7aad6dcf52734b42",
        "sha256": "943c5155752e39984f8af928f551207703e5a8561f6ac89aaf5557305f9be7be",
        "url": "https://opencompass.openxlab.space/utils/VLMEval/ChartQA_TEST.tsv",
        "split_counts": {"test_human": 1250, "test_augmented": 1250},
    },
    "RealWorldQA": {
        "rows": 765, "md5": "4de008f55dc4fd008ca9e15321dc44b7",
        "sha256": "77ed7d5adff8522a3b6c28d3a3df5830473901c9c2c0768ad5b0b26151813816",
        "url": "https://opencompass.openxlab.space/utils/VLMEval/RealWorldQA.tsv",
        "annotation_policy": "One original option label per question; exact_matching, no external judge",
    },
}
PAPER_TABLE3 = {
    "source": "https://openaccess.thecvf.com/content/CVPR2026/papers/Zhu_HAWK_Head_Importance-Aware_Visual_Token_Pruning_in_Multimodal_Models_CVPR_2026_paper.pdf",
    "scope": "Table3 Qwen2.5-VL-7B native resolution; pruning80%=keep20%; values in percent",
    "full": {"TextVQA_VAL": 85.2, "ChartQA_TEST": 86.2, "RealWorldQA": 67.7},
    "hawk20": {"TextVQA_VAL": 83.0, "ChartQA_TEST": 76.8, "RealWorldQA": 65.0},
    "interpretation": "Reference values for the original full/HAWK arms only; a numerical difference is not itself an implementation failure or a significance result.",
}
PINNED_SOURCES = {
    "dataset/utils/vqa_eval.py": "4fd073a60605403d71860f60fee72c41f447e906b16c91135db21a9db5bac465",
    "smp/misc.py": "934019395db14064a37c979e272628ed2cbfd08eac5b44ee0b77a40582763bd0",
    "utils/matching_util.py": "16978f97ce18765dd982115253aa5c8f598ac8120b687089b267ecfbe6a7abd7",
    "dataset/utils/multiple_choice.py": "8d687d8d9144b2bef99cb3794d5002ce06505171af153e272454fd9eb7a117e6",
    "dataset/image_mcq.py": "bdf951e14f87ba3aace8dc2d0074beca4a3daa000119b954c0b6ba97f7976d02",
    "dataset/image_vqa.py": "a5d3ab3c9706e7db74ebedb4be6d591ffaf0a1f6c4c250e6a73be6ce16df80be",
}
METADATA_SHA256 = "efd282bf6ebfc49905d45798b07d453e1af0078d7d435404737d964498adb0ea"
TIMING_REPEATS = (0, 1, 2)
TIMING_CAPS = (1, 16)
EXPECTED_TIMING = 24 * len(ARMS) * len(TIMING_CAPS) * len(TIMING_REPEATS)
MAX_TIMING_ATTEMPTS = 3
LIMITATIONS = [
    "Only full and hawk20 reproduce the current official HAWK release. Entropy/facility combinations are experimental variants; EADP and direct resizing are additional references.",
    "The current official release postdates CVPR and includes per-head L2 normalization, ceil retention and generation-state fixes. Original CVPR experiment binaries and the full original head-ablation procedure are not reconstructed.",
    "Local TSV bytes match pinned ms-vlmeval0.0.18 MD5, but identical materialization/prompt/metric versions in every historical author run are not established.",
    "Partial observations always retain the full expected8265 questions per arm across tasks; full-run benchmark scores and paper deltas are withheld until completion. No cross-task macro average is computed.",
    "Native quality is averaged over questions, preserving multiple questions on the same image. Cost medians additionally aggregate within parent images to avoid extra image weight.",
    "Natural-answer elapsed time depends on generated length and is separate from cap1/fixed16 timing probes. First logits, first emitted token and prefill are different boundaries; absent measurements remain missing.",
    "Component stage durations may be CUDA-event durations and are not added to wall-clock time. Scorer/selection stage names and their source fields are retained explicitly.",
    "Peak allocated includes model tensors. Reserved is allocator state and is not an independent or incremental method-memory claim.",
    "All failed/contaminated/retried attempts remain in attempts accounting; accepted records alone do not represent total work or experiment cost.",
    "Resource qualification uses the runner's captured observations and telemetry. It cannot rule out activity between samples or graphics contexts.",
    "Full public benchmarks include prior exposure and any explicitly disclosed reserved-identity overlap; they are not an independent confirmation set.",
    "No automatic significance, SOTA, or universal-superiority conclusion follows from component combinations or numerical paper differences.",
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
        raise ValueError(f"Pinned metric function definitions changed: {path}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return [{"function": node.name, "start_line": node.lineno, "end_line": node.end_lineno} for node in nodes]


class OfficialMetrics:
    """Source-checked native per-question scores, without benchmark imports."""

    def __init__(self, kit: str | Path = DEFAULT_KIT) -> None:
        kit = Path(kit).resolve()
        self.sources = {}
        for relative, expected in PINNED_SOURCES.items():
            path = kit / relative
            actual = sha256(path)
            if actual != expected:
                raise ValueError(f"Pinned ms-vlmeval0.0.18 source changed: {path}: {actual}")
            self.sources[relative] = {"path": str(path), "sha256": actual}
        metadata = kit.parent / "ms_vlmeval-0.0.18.dist-info/METADATA"
        if sha256(metadata) != METADATA_SHA256:
            raise ValueError("Expected the fixed ms-vlmeval0.0.18 distribution metadata")
        self.namespace = {"np": np, "Optional": Optional, "string": string, "cp": copy,
                          "re": re, "os": SimpleNamespace(environ={"VERBOSE": 0})}
        requested = {
            "smp/misc.py": {"process_punctuation", "istype", "listinstr"},
            "dataset/utils/vqa_eval.py": {
                "_process_digit_article", "process_answer", "relaxed_correctness",
                "levenshtein_distance", "anls_compute", "process_line", "hit_calculate",
            },
            "utils/matching_util.py": {"can_infer_option", "can_infer_text", "can_infer"},
        }
        for relative, names in requested.items():
            self.sources[relative]["ast_functions"] = extract_functions(kit / relative, names, self.namespace)
        self.metadata = {
            "distribution": "ms-vlmeval", "version": "0.0.18", "metadata_sha256": METADATA_SHA256,
            "sources": self.sources, "external_judge": False, "matching_verbose": 0,
            "notes": [
                "ImageVQADataset.evaluate invokes process_line once per original TSV row and then hit_calculate; ten TextVQA votes remain inside that one question.",
                "TextVQA uses vqa_score leave-one-annotator-out consensus over all ten original votes, including duplicate answers.",
                "ChartQA uses unmodified process_line(relaxed_accuracy) then hit_calculate; in this fixed version relaxed_correctness receives prediction first and gold second. The original argument order is preserved.",
                "ChartQA native reporting contains test_human, test_augmented and Overall; Overall is the ordinary mean over all2500 question rows.",
                "RealWorldQA uses ImageMCQDataset's exact_matching policy: model=None, original can_infer option/text fallback, unresolved/Z scored incorrect, no external judge.",
            ],
        }

    def score(self, dataset: str, prediction: str, target: dict[str, Any]) -> dict[str, Any]:
        if dataset not in DATASET_COUNTS:
            raise ValueError(f"Unregistered dataset: {dataset}")
        if not isinstance(prediction, str):
            raise ValueError("Prediction must be the unmodified decoded string")
        answers = target.get("answers")
        if not isinstance(answers, list) or not answers:
            raise ValueError("Expected original nonempty answer list")
        allowed = (str, int, float) if dataset == "ChartQA_TEST" else (str,)
        if any(not isinstance(value, allowed) or isinstance(value, bool) for value in answers):
            raise ValueError("Answer annotation types differ from the native dataset schema")
        if dataset == "RealWorldQA":
            choices = target.get("options")
            if not isinstance(choices, dict) or len(choices) < 2:
                raise ValueError("RealWorldQA requires original option texts")
            if any(key not in string.ascii_uppercase or not isinstance(value, str) or not value for key, value in choices.items()):
                raise ValueError("Malformed MCQ options; preserve the official missing-value policy")
            if len(answers) != 1 or answers[0] not in choices:
                raise ValueError("Malformed RealWorldQA answer label")
            extracted = self.namespace["can_infer"](prediction, copy.deepcopy(choices))
            extracted = extracted if extracted in choices else None
            return {"metric": "local exact-matching accuracy", "raw_score": float(extracted == answers[0]),
                    "extracted": extracted, "answer_vote_count": 1}
        if dataset == "TextVQA_VAL" and len(answers) != 10:
            raise ValueError("TextVQA requires exactly ten original votes in one question")
        source_cell = target.get("source_answer_text", target.get("answer_raw"))
        if source_cell is None:
            source_cell = (target.get("source_annotation_fields") or {}).get("answer")
        if not isinstance(source_cell, str):
            source_cell = repr(answers) if len(answers) > 1 else str(answers[0])
        parsed = ast.literal_eval(source_cell) if self.namespace["istype"](source_cell, list) else [source_cell]
        if parsed != answers:
            raise ValueError("Source TSV answer cell differs from preserved answer list")
        method = "vqa_score" if dataset == "TextVQA_VAL" else "relaxed_accuracy"
        processed = self.namespace["process_line"]({"answer": source_cell, "prediction": prediction}, method=method)
        score = float(self.namespace["hit_calculate"]([processed], dataset)[0])
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Official native metric returned a nonfinite/out-of-range score")
        split = (target.get("source_annotation_fields") or {}).get("split", target.get("split"))
        return {"metric": "VQA ten-vote consensus" if dataset == "TextVQA_VAL" else "pinned relaxed accuracy",
                "raw_score": score, "extracted": processed["pred"],
                "matches": [float(value) for value in processed["match"]], "answer_vote_count": len(answers),
                "split": split}


@lru_cache(maxsize=1)
def official_metrics(kit: str | Path = DEFAULT_KIT) -> OfficialMetrics:
    return OfficialMetrics(kit)


def score_prediction(dataset: str, prediction: str, target: dict[str, Any],
                     kit: str | Path = DEFAULT_KIT) -> dict[str, Any]:
    """Public CPU helper, usable before any SQLite runner is executed."""
    return official_metrics(kit).score(dataset, prediction, target)


def method_family(arm: str) -> str:
    if arm in OFFICIAL_ARMS:
        return "official_release"
    if arm in COMBINATION_ARMS:
        return "experimental_combination"
    return "EADP_reference" if arm == "eadp20" else "resolution_reference"


def target_split(target: dict[str, Any]) -> str | None:
    return (target.get("source_annotation_fields") or {}).get("split", target.get("split"))


def failed_prediction(record: dict[str, Any]) -> bool:
    return bool(record.get("error") or record.get("failed")
                or record.get("status") in ("error", "failed", "budget_interrupted")
                or record.get("budget_interrupted") or record.get("deadline_exceeded_on_return"))


def aggregate_quality(items: list[dict[str, Any]], targets: dict[str, dict[str, Any]],
                      records: list[dict[str, Any]], *, run_complete: bool,
                      metrics: OfficialMetrics | None = None) -> dict[str, Any]:
    """Aggregate normalized QA rows; missing/duplicate records stay explicit.

    Each normalized record has id/dataset/parent/arm plus the unmodified engine
    payload fields. This function is independent of the SQLite storage schema.
    Complete benchmark scores and paper deltas are withheld while the run is
    partial. Observed-only scores always state their denominator.
    """
    metrics = metrics or official_metrics()
    item_map = {str(item["id"]): item for item in items}
    if len(item_map) != len(items) or set(item_map) != set(targets):
        raise ValueError("Duplicate manifest IDs or manifest/target identity mismatch")
    counts = Counter(item["dataset"] for item in items)
    if dict(counts) != DATASET_COUNTS:
        raise ValueError(f"Expected the full8265-question manifest: {dict(counts)}")
    for dataset, count in DATASET_COUNTS.items():
        if sum(target["dataset"] == dataset for target in targets.values()) != count:
            raise ValueError("Target dataset count mismatch")
    chart_splits = Counter(target_split(targets[item["id"]]) for item in items if item["dataset"] == "ChartQA_TEST")
    if dict(chart_splits) != SOURCE_TSV["ChartQA_TEST"]["split_counts"]:
        raise ValueError(f"ChartQA requires the original1250/1250 split labels: {dict(chart_splits)}")
    expected = {(item["id"], arm) for item in items for arm in ARMS}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    anomalies: list[dict[str, Any]] = []
    for record in records:
        key = (str(record.get("id")), record.get("arm"))
        if key not in expected:
            anomalies.append({"type": "unexpected_qa_identity", "id": record.get("id"), "arm": record.get("arm")})
            continue
        grouped[key].append(record)
    indexed = {}
    for key, group in grouped.items():
        if len(group) != 1:
            anomalies.append({"type": "duplicate_qa_excluded", "id": key[0], "arm": key[1], "count": len(group)})
        else:
            indexed[key] = group[0]
    scored = []
    by_key = {}
    for item in items:
        item_id, dataset = item["id"], item["dataset"]
        for arm in ARMS:
            record = indexed.get((item_id, arm))
            if record is None:
                continue
            issues = list(record.get("analysis_issues") or [])
            if record.get("dataset") != dataset or record.get("parent") != item["parent"]:
                issues.append("dataset_or_parent_mismatch")
            prediction = record.get("text")
            if not isinstance(prediction, str):
                issues.append("nonstring_prediction")
                prediction = ""
            result = metrics.score(dataset, prediction, targets[item_id])
            failed = failed_prediction(record)
            row = {"id": item_id, "dataset": dataset, "parent": item["parent"], "arm": arm,
                   "method_family": method_family(arm), "text": prediction, **result,
                   "score": 0.0 if failed else result["raw_score"], "failed_request": failed,
                   "empty_answer": not prediction.strip(), "truncated": bool(record.get("truncated")),
                   "stopped_on_eos": bool(record.get("stopped_on_eos")),
                   "generated_tokens": record.get("generated_tokens"), "analysis_issues": issues}
            if issues:
                anomalies.append({"type": "qa_record_issue", "id": item_id, "arm": arm, "issues": issues})
            scored.append(row)
            by_key[item_id, arm] = row
    quality = {}
    paired_rows = []
    paper_comparison = {}
    for dataset, expected_count in DATASET_COUNTS.items():
        quality[dataset], paper_comparison[dataset] = {}, {}
        selected_items = [item for item in items if item["dataset"] == dataset]
        for arm in ARMS:
            observed = [by_key[item["id"], arm] for item in selected_items if (item["id"], arm) in by_key]
            complete = len(observed) == expected_count
            valid = complete and not any(row["analysis_issues"] or row["failed_request"] for row in observed)
            mean_score = float(np.mean([row["score"] for row in observed])) if observed else None
            primary = 100 * mean_score if run_complete and valid else None
            summary = {"method_family": method_family(arm), "metric": observed[0]["metric"] if observed else None,
                       "unit": "percent", "n_expected": expected_count, "n_observed": len(observed),
                       "all_expected_questions_present": complete, "valid_complete_dataset_arm": valid,
                       "run_complete": run_complete, "full_benchmark_score_percent": primary,
                       "observed_only_score_percent": 100 * mean_score if mean_score is not None else None,
                       "failed_requests": sum(row["failed_request"] for row in observed),
                       "empty_answers": sum(row["empty_answer"] for row in observed),
                       "truncated_answers": sum(row["truncated"] for row in observed),
                       "eos_answers": sum(row["stopped_on_eos"] for row in observed),
                       "unparsed_answers": sum(row["extracted"] is None for row in observed),
                       "record_issues": sum(bool(row["analysis_issues"]) for row in observed)}
            summary["observed_rates"] = {name: summary[count_name] / len(observed) if observed else None
                for name, count_name in (("failure", "failed_requests"), ("empty", "empty_answers"),
                                          ("truncated", "truncated_answers"), ("unparsed", "unparsed_answers"))}
            if dataset == "ChartQA_TEST":
                summary["splits"] = {}
                for split, split_count in SOURCE_TSV[dataset]["split_counts"].items():
                    group = [row for row in observed if row.get("split") == split]
                    score = 100 * float(np.mean([row["score"] for row in group])) if group else None
                    split_valid = len(group) == split_count and not any(row["analysis_issues"] or row["failed_request"] for row in group)
                    summary["splits"][split] = {"n_expected": split_count, "n_observed": len(group),
                        "full_benchmark_score_percent": score if run_complete and split_valid else None,
                        "observed_only_score_percent": score}
            comparisons = ("full", "hawk20") if arm in COMBINATION_ARMS else ("full",)
            summary["paired_comparisons"] = {}
            for reference_arm in comparisons:
                if arm == reference_arm:
                    continue
                pairs = []
                for item in selected_items:
                    reference = by_key.get((item["id"], reference_arm))
                    candidate = by_key.get((item["id"], arm))
                    if reference is None or candidate is None:
                        continue
                    delta = candidate["score"] - reference["score"]
                    pair = {"id": item["id"], "dataset": dataset, "parent": item["parent"],
                            "arm": arm, "reference_arm": reference_arm, "reference_score": reference["score"],
                            "arm_score": candidate["score"], "score_delta": delta,
                            "classification": "repair" if delta > 1e-12 else "harm" if delta < -1e-12 else "tie"}
                    pairs.append(pair)
                    paired_rows.append(pair)
                summary["paired_comparisons"][reference_arm] = {
                    "n_observed_pairs": len(pairs), "n_expected_pairs": expected_count,
                    "repairs": sum(pair["classification"] == "repair" for pair in pairs),
                    "harms": sum(pair["classification"] == "harm" for pair in pairs),
                    "ties": sum(pair["classification"] == "tie" for pair in pairs),
                    "observed_mean_score_delta_pp": 100 * float(np.mean([pair["score_delta"] for pair in pairs])) if pairs else None,
                    "definition": "Any native per-question score increase/decrease; TextVQA may change fractionally. Descriptive paired comparisons, no significance claim.",
                }
            quality[dataset][arm] = summary
            if arm in OFFICIAL_ARMS:
                paper = PAPER_TABLE3[arm][dataset]
                paper_comparison[dataset][arm] = {"paper_percent": paper, "full_run_percent": primary,
                    "delta_to_paper_pp": primary - paper if primary is not None else None,
                    "numeric_comparison_available": primary is not None,
                    "scope": "Official released implementation only; experimental combinations are not paper replications"}
    return {"run_complete": run_complete, "expected_natural_qa": EXPECTED_NATURAL_QA,
            "observed_unique_qa": len(indexed), "scored_qa": len(scored),
            "missing_keys": [list(key) for key in sorted(expected - set(indexed))],
            "quality_by_dataset_arm": quality, "paper_table3_comparison": paper_comparison,
            "scores": scored, "paired_rows": paired_rows, "anomalies": anomalies,
            "failure_policy": "Present failed/budget-interrupted requests count zero and retain raw metric; failures/record issues suppress full-run paper comparison. Missing/duplicate predictions are not imputed.",
            "no_cross_task_macro_average": True}


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def describe(values: list[float]) -> dict[str, Any]:
    values = [float(value) for value in values if finite_number(value)]
    return {"n": len(values), "median": float(statistics.median(values)) if values else None,
            "mean": float(statistics.mean(values)) if values else None,
            "min": min(values) if values else None, "max": max(values) if values else None,
            "sum": float(sum(values)) if values else None}


def resource_state(row: dict[str, Any]) -> str:
    competition = row.get("resource_competed")
    if competition is True or row.get("external_compute_observations"):
        return "competed"
    errors = row.get("resource_probe_errors")
    if isinstance(errors, int) and errors > 0:
        return "resource_probe_errors"
    if (competition is False and errors == 0 and row.get("timing_eligible") is True
            and isinstance(row.get("resource_start"), dict) and isinstance(row.get("resource_end"), dict)):
        return "sampled_clear_by_runner"
    return "unknown"


def normalize_record(database_row: dict[str, Any], item_map: dict[str, Any], *, attempt: bool = False) -> dict[str, Any]:
    """Drop large tensor traces while preserving measurement/provenance fields."""
    payload = database_row.get("payload_json")
    try:
        payload = json.loads(payload) if isinstance(payload, str) else (payload or {})
        if not isinstance(payload, dict):
            raise ValueError("Payload is not an object")
    except (ValueError, TypeError) as exc:
        payload = {}
        parsing_issues = ["malformed_payload_json: " + str(exc)]
    else:
        parsing_issues = []
    item_id = str(database_row.get("id"))
    item = item_map.get(item_id, {})
    fields = ("status", "text", "generated_tokens", "stopped_on_eos", "truncated", "force_length",
              "elapsed_ms", "first_logits_seconds", "first_token_seconds", "first_token_ms",
              "prefill_seconds", "prefill_ms", "scorer_seconds", "scorer_ms", "selection_seconds", "selection_ms",
              "peak_allocated_bytes", "peak_reserved_bytes", "initial_visual_tokens", "actual_keep_tokens",
              "original_prompt_tokens", "kept_prompt_tokens", "resolution_reference", "budget_interrupted",
              "deadline_exceeded_on_return", "error", "failed", "stage_milliseconds", "keep_ratio",
              "outer_wall_seconds", "resource_sample_count", "sampling_only", "resource_competed",
              "resource_probe_errors", "timing_eligible", "external_compute_observations",
              "call_started_unix", "call_finished_unix", "resource_start", "resource_end")
    row = {field: payload[field] for field in fields if field in payload}
    row.update({key: database_row.get(key, payload.get(key)) for key in ("kind", "id", "arm", "repeat", "cap")})
    row["id"] = item_id
    row["dataset"] = database_row.get("dataset", payload.get("dataset", item.get("dataset")))
    row["parent"] = database_row.get("parent", payload.get("parent", item.get("parent")))
    row["record_id"] = database_row.get("record_id")
    row["attempt_id"] = database_row.get("attempt_id", payload.get("attempt_id"))
    issues = parsing_issues
    for key in ("kind", "id", "dataset", "parent", "arm", "repeat", "cap"):
        if key in payload and payload[key] != row.get(key):
            issues.append("payload_column_mismatch_" + key)
    if attempt:
        row["attempt_status"] = database_row.get("status")
        row["started_unix"] = database_row.get("started_unix")
        row["finished_unix"] = database_row.get("finished_unix")
        if finite_number(row["started_unix"]) and finite_number(row["finished_unix"]):
            row["attempt_wall_ms"] = 1000 * (row["finished_unix"] - row["started_unix"])
    else:
        if not item or row.get("dataset") != item.get("dataset") or row.get("parent") != item.get("parent"):
            issues.append("unknown_or_mismatched_manifest_identity")
        if row.get("status") != "complete" or failed_prediction(row):
            issues.append("accepted_record_not_complete")
        if row.get("kind") == "qa":
            if row.get("cap") != 2048 or row.get("force_length"):
                issues.append("natural_recipe_cap_or_force_mismatch")
        elif row.get("kind") == "timing":
            if row.get("cap") not in TIMING_CAPS or not row.get("force_length") or row.get("generated_tokens") != row.get("cap"):
                issues.append("fixed_timing_length_mismatch")
        generated = row.get("generated_tokens")
        ids = payload.get("output_token_ids")
        if isinstance(ids, list) and len(ids) != generated:
            issues.append("generated_ids_length_mismatch")
        if isinstance(generated, int) and isinstance(row.get("cap"), int):
            if generated > row["cap"]:
                issues.append("generated_length_exceeds_cap")
            truncated = generated >= row["cap"] and not row.get("stopped_on_eos") and not row.get("force_length")
            if row.get("truncated") != truncated:
                issues.append("truncation_flag_mismatch")
        n, k = row.get("initial_visual_tokens"), row.get("actual_keep_tokens")
        if not isinstance(n, int) or not isinstance(k, int) or not 0 < k <= n:
            issues.append("invalid_actual_N_K")
        else:
            # The explicit keep-all integration controls use ratio=1. Main QA
            # and timing remain fixed at the registered .2 policy.
            ratio = .2 if row.get("kind") in ("qa", "timing") else row.get("keep_ratio", .2)
            expected = n if row.get("arm") in ("full", "rres20") else max(1, math.ceil(ratio * n))
            if k != expected:
                issues.append("actual_K_policy_mismatch")
            if row.get("arm") != "rres20" and item.get("native_visual_tokens") is not None and n != item["native_visual_tokens"]:
                issues.append("actual_N_differs_from_native_manifest")
    row["analysis_issues"] = issues
    row["resource_state"] = resource_state(row)
    if finite_number(row.get("call_started_unix")) and finite_number(row.get("call_finished_unix")):
        row["call_wall_ms"] = 1000 * (row["call_finished_unix"] - row["call_started_unix"])
    return row


def read_database(database: Path, item_map: dict[str, Any]) -> dict[str, Any]:
    """Read a consistent SQLite transaction without altering the live database."""
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"records", "attempts"}.issubset(tables):
            raise ValueError("Expected both records and attempts; failed/contaminated work must remain visible")
        records, attempts, logical_hashes = [], [], {}
        for table, order, output in (("records", "record_id", records), ("attempts", "attempt_id", attempts)):
            digest = hashlib.sha256()
            for row in connection.execute(f"SELECT * FROM {table} ORDER BY {order}"):
                raw = dict(row)
                digest.update((json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode())
                output.append(normalize_record(raw, item_map, attempt=table == "attempts"))
            logical_hashes[table] = digest.hexdigest()
        auxiliary = {}
        for table, order in (("metadata", "key"), ("events", "event_id")):
            if table not in tables:
                continue
            rows = [dict(row) for row in connection.execute(f"SELECT * FROM {table} ORDER BY {order}")]
            auxiliary[table] = rows
            digest = hashlib.sha256()
            for raw in rows:
                digest.update((json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode())
            logical_hashes[table] = digest.hexdigest()
        selected_tables = [table for table in ("records", "attempts", "metadata", "events") if table in tables]
        schema = {table: [dict(row) for row in connection.execute(f"PRAGMA table_info({table})")]
                  for table in selected_tables}
        counts = {table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in selected_tables}
        connection.rollback()
    finally:
        connection.close()
    return {"records": records, "attempts": attempts, "schema": schema, "snapshot_counts": counts,
            "logical_table_sha256": logical_hashes, "auxiliary_tables": auxiliary,
            "read_policy": "SQLite mode=ro, query_only, one read transaction; no model or external judge"}


def timing_roster(path: Path, item_map: dict[str, Any]) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    entries = document.get("items", document.get("ids")) if isinstance(document, dict) else document
    if not isinstance(entries, list):
        raise ValueError("Timing manifest must contain its fixed24 items/IDs")
    ids = [entry["id"] if isinstance(entry, dict) else entry for entry in entries]
    if len(ids) != 24 or len(set(ids)) != 24 or any(item_id not in item_map for item_id in ids):
        raise ValueError("Expected exactly24 fixed manifest timing IDs")
    selected = [item_map[item_id] for item_id in ids]
    for dataset in DATASET_COUNTS:
        group = [item for item in selected if item["dataset"] == dataset]
        if len(group) != 8 or len({item["parent"] for item in group}) != 8:
            raise ValueError("Timing must contain eight different parent images per dataset")
    return selected


def measured_fields(row: dict[str, Any]) -> dict[str, float]:
    fields = {}
    for name in ("elapsed_ms", "call_wall_ms", "outer_wall_ms", "first_logits_ms", "first_token_ms", "prefill_ms", "scorer_ms", "selection_ms",
                 "peak_allocated_bytes", "peak_reserved_bytes", "generated_tokens", "initial_visual_tokens", "actual_keep_tokens"):
        if finite_number(row.get(name)):
            fields[name] = float(row[name])
    for name in ("first_logits", "first_token", "prefill", "scorer", "selection"):
        seconds = row.get(name + "_seconds")
        if finite_number(seconds) and name + "_ms" not in fields:
            fields[name + "_ms"] = 1000 * seconds
    if finite_number(row.get("outer_wall_seconds")):
        fields["outer_wall_ms"] = 1000 * row["outer_wall_seconds"]
    stage = row.get("stage_milliseconds")
    # Stage names preserve the runner's exact measurement boundaries. Metadata
    # and diagnostics are not treated as times or silently merged into totals.
    def stage_values(value: Any, path: str = "") -> None:
        if isinstance(value, dict):
            for name, child in value.items():
                stage_values(child, path + ("." if path else "") + str(name))
        elif finite_number(value):
            fields["stage_ms:" + path] = float(value)
    stage_values(stage)
    for name, value in row.items():
        if name.startswith("stage_ms:") and finite_number(value):
            fields[name] = float(value)
    return fields


def summarize_cost_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    measured = [measured_fields(row) for row in rows]
    names = sorted({name for values in measured for name in values})
    parent_groups = defaultdict(list)
    for row, values in zip(rows, measured):
        parent_groups[row["parent"]].append(values)
    parents = [{name: statistics.median([values[name] for values in group if name in values])
                for name in names if any(name in values for values in group)} for group in parent_groups.values()]
    return {"n_records": len(rows), "n_parent_images": len(parent_groups),
            "resource_state_counts": dict(Counter(row["resource_state"] for row in rows)),
            "per_question": {name: describe([values[name] for values in measured if name in values]) for name in names},
            "across_parent_medians": {name: describe([values[name] for values in parents if name in values]) for name in names},
            "elapsed_ms_sum_all_recorded_questions": sum(values.get("elapsed_ms", 0) for values in measured),
            "missing_measurement_counts": {name: len(rows) - sum(name in values for values in measured)
                for name in ("elapsed_ms", "first_logits_ms", "first_token_ms", "prefill_ms", "scorer_ms", "selection_ms", "peak_allocated_bytes", "peak_reserved_bytes")}}


def analyze_costs(items: list[dict[str, Any]], selected_timing_items: list[dict[str, Any]],
                  records: list[dict[str, Any]], attempts: list[dict[str, Any]]) -> dict[str, Any]:
    natural, timing = {}, {}
    anomalies = []
    expected_keys = {(item["id"], arm, repeat, cap) for item in selected_timing_items for arm in ARMS
                     for repeat in TIMING_REPEATS for cap in TIMING_CAPS}
    timing_groups = defaultdict(list)
    for row in records:
        if row["kind"] == "timing":
            key = (row["id"], row["arm"], row["repeat"], row["cap"])
            if key not in expected_keys:
                anomalies.append({"type": "unexpected_timing_key", "key": list(key)})
            else:
                timing_groups[key].append(row)
    timing_index = {}
    for key, group in timing_groups.items():
        if len(group) != 1:
            anomalies.append({"type": "duplicate_accepted_timing_key", "key": list(key), "n": len(group)})
        else:
            timing_index[key] = group[0]
    item_medians = []
    for item in selected_timing_items:
        for arm in ARMS:
            for cap in TIMING_CAPS:
                group = [timing_index.get((item["id"], arm, repeat, cap)) for repeat in TIMING_REPEATS]
                if any(row is None or row["analysis_issues"] or row["resource_state"] != "sampled_clear_by_runner" for row in group):
                    continue
                measurements = [measured_fields(row) for row in group]
                names = sorted({name for values in measurements for name in values})
                median_row = {"id": item["id"], "dataset": item["dataset"], "parent": item["parent"],
                              "arm": arm, "cap": cap, "repeat_count": 3,
                              "resource_state": "sampled_clear_by_runner"}
                for name in names:
                    values = [measurement[name] for measurement in measurements if name in measurement]
                    if len(values) == 3:
                        median_row[name] = float(statistics.median(values))
                item_medians.append(median_row)
    for dataset, expected_count in DATASET_COUNTS.items():
        natural[dataset], timing[dataset] = {}, {}
        for arm in ARMS:
            rows = [row for row in records if row["kind"] == "qa" and row["dataset"] == dataset and row["arm"] == arm]
            natural[dataset][arm] = {"n_expected": expected_count, "all_completed_natural_records": summarize_cost_rows(rows),
                "sampled_resource_clear_only": summarize_cost_rows([row for row in rows if row["resource_state"] == "sampled_clear_by_runner" and not row["analysis_issues"]]),
                "scope": "Natural generation up to2048; output lengths and truncation/empty/failure rates accompany quality. Not the fixed-token timing result."}
            timing[dataset][arm] = {}
            for cap in TIMING_CAPS:
                rows = [row for row in item_medians if (row["dataset"], row["arm"], row["cap"]) == (dataset, arm, cap)]
                # summarize_cost_rows accepts median rows' flat stage fields
                # without summing possibly nested/overlapping components.
                summary = summarize_cost_rows(rows)
                summary.update(n_expected_items=8, n_complete_items=len(rows), repeat_count_per_item=3,
                               aggregation="median of three fixed-repeat requests per question, then within-parent and across-parent medians",
                               resource_qualification="runner-sampled clear before/after requests; not proof of continuous or graphics isolation")
                if arm != "full":
                    full = {row["id"]: row for row in item_medians if row["dataset"] == dataset and row["arm"] == "full" and row["cap"] == cap}
                    ratios = [full[row["id"]]["elapsed_ms"] / row["elapsed_ms"] for row in rows
                              if row["id"] in full and finite_number(row.get("elapsed_ms")) and row["elapsed_ms"] > 0
                              and finite_number(full[row["id"]].get("elapsed_ms"))]
                    summary["paired_full_over_arm_elapsed_ratio"] = describe(ratios)
                timing[dataset][arm][str(cap)] = summary
    attempt_counts = Counter((row["kind"], row.get("attempt_status")) for row in attempts)
    per_timing_key = Counter((row["id"], row["arm"], row["repeat"], row["cap"]) for row in attempts if row["kind"] == "timing")
    for key, count in per_timing_key.items():
        if count > MAX_TIMING_ATTEMPTS:
            anomalies.append({"type": "timing_attempt_limit_exceeded", "key": list(key), "n": count, "limit": MAX_TIMING_ATTEMPTS})
    attempts_by_kind = {}
    for kind in sorted({row["kind"] for row in attempts}):
        selected = [row for row in attempts if row["kind"] == kind]
        attempts_by_kind[kind] = {"attempts": len(selected),
            "status_counts": {str(status): count for (row_kind, status), count in attempt_counts.items() if row_kind == kind},
            "attempt_wall_ms": describe([row["attempt_wall_ms"] for row in selected if finite_number(row.get("attempt_wall_ms"))]),
            "engine_elapsed_ms": describe([row["elapsed_ms"] for row in selected if finite_number(row.get("elapsed_ms"))]),
            "resource_state_counts": dict(Counter(row["resource_state"] for row in selected)),
            "unfinished_attempts": sum(not finite_number(row.get("finished_unix")) for row in selected)}
    return {"natural_answer_costs": natural, "fixed_length_timings": timing,
            "expected_fixed_timing_records": EXPECTED_TIMING, "observed_unique_fixed_timing_records": len(timing_index),
            "missing_fixed_timing_keys": [list(key) for key in sorted(expected_keys - set(timing_index))],
            "qualified_three_repeat_item_medians": item_medians,
            "attempts_accounting": attempts_by_kind, "anomalies": anomalies,
            "no_failed_or_contaminated_attempts_deleted": True,
            "memory_interpretation": "Allocated contains model tensors; reserved is allocator state, not independent/incremental memory.",
            "measurement_interpretation": "Full request wall/first logits/first token/prefill/scorer/selection are separate; absent fields stay missing and CUDA component times are not summed into request wall."}


def render_markdown(report: dict[str, Any]) -> str:
    def number(value: Any, digits: int = 2) -> str:
        return "—" if value is None else f"{value:.{digits}f}"
    lines = ["# Full three-task HAWK study", "",
             f"Run state: **{report['run_state']}**. Accepted QA: {report['quality']['observed_unique_qa']}/{EXPECTED_NATURAL_QA}. "
             f"Fixed timing keys: {report['costs']['observed_unique_fixed_timing_records']}/{EXPECTED_TIMING}.", "",
             "Official full/HAWK reproduction, experimental combinations, EADP and resolution references are labelled separately. "
             "Partial observations retain the original full task denominators and are not reported as full benchmark results. No cross-task macro average is calculated.", "",
             "## Native quality", "",
             "| Dataset | Arm | Family | Observed/expected | Full benchmark % | Observed-only % | Empty | Truncated | Failed |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for dataset, arms in report["quality"]["quality_by_dataset_arm"].items():
        for arm, row in arms.items():
            lines.append(f"| {dataset} | {arm} | {row['method_family']} | {row['n_observed']}/{row['n_expected']} | "
                         f"{number(row['full_benchmark_score_percent'])} | {number(row['observed_only_score_percent'])} | "
                         f"{row['empty_answers']} | {row['truncated_answers']} | {row['failed_requests']} |")
    lines += ["", "ChartQA test_human/test_augmented scores, native fractional TextVQA scores, and paired repair/harm versus full "
              "(plus versus HAWK for combinations) are in report.json and paired_scores.jsonl. Native question weights are preserved.", "",
              "## Paper Table3 reference: original arms only", "",
              "| Dataset | Arm | Paper % | Completed full-run % | Difference pp |",
              "|---|---|---:|---:|---:|"]
    for dataset, arms in report["quality"]["paper_table3_comparison"].items():
        for arm, row in arms.items():
            lines.append(f"| {dataset} | {arm} | {number(row['paper_percent'])} | {number(row['full_run_percent'])} | {number(row['delta_to_paper_pp'])} |")
    lines += ["", f"Reference: [HAWK Table3]({PAPER_TABLE3['source']}). Combinations have no paper replication target. "
              "Numerical agreement does not prove historical binary equivalence; numerical disagreement alone does not diagnose implementation failure.", "",
              "## Natural-answer costs", "",
              "All accepted natural responses are summarized here; sampled-resource-clear subsets are separate in JSON. "
              "Generated length, early EOS and truncation affect natural latency.", "",
              "| Dataset | Arm | Requests | Parent images | Request ms median across parent medians | First logits ms | First token ms | Mean generated tokens per question |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for dataset, arms in report["costs"]["natural_answer_costs"].items():
        for arm, value in arms.items():
            value = value["all_completed_natural_records"]
            parents, questions = value["across_parent_medians"], value["per_question"]
            get = lambda name, unit="median": parents.get(name, {}).get(unit)
            lines.append(f"| {dataset} | {arm} | {value['n_records']} | {value['n_parent_images']} | {number(get('elapsed_ms'))} | "
                         f"{number(get('first_logits_ms'))} | {number(get('first_token_ms'))} | {number(questions.get('generated_tokens', {}).get('mean'))} |")
    lines += ["", "## Independent fixed-length timings", "",
              "Only complete three-repeat groups with runner-sampled resource clearance enter this table. "
              "Per-question repeat medians precede parent-image aggregation. Missing boundaries remain unmeasured.", "",
              "| Dataset | Arm | Cap | Complete items/8 | Request ms | First logits ms | First token ms | Prefill ms | Scorer ms | Selection ms | Peak allocated MiB | Reserved MiB (allocator state) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset, arms in report["costs"]["fixed_length_timings"].items():
        for arm, caps in arms.items():
            for cap, value in caps.items():
                metrics = value["across_parent_medians"]
                get = lambda name: metrics.get(name, {}).get("median")
                allocated, reserved = get("peak_allocated_bytes"), get("peak_reserved_bytes")
                lines.append(f"| {dataset} | {arm} | {cap} | {value['n_complete_items']}/8 | {number(get('elapsed_ms'))} | "
                             f"{number(get('first_logits_ms'))} | {number(get('first_token_ms'))} | {number(get('prefill_ms'))} | "
                             f"{number(get('scorer_ms'))} | {number(get('selection_ms'))} | "
                             f"{number(allocated / 2**20 if allocated is not None else None)} | {number(reserved / 2**20 if reserved is not None else None)} |")
    lines += ["", "Scorer, selection and individual variant CUDA-event stages are retained with their source names in JSON. "
              "They are not summed into wall time. First logits are not substituted for first token. "
              "All attempts, including failed/contaminated retries and unfinished attempts, are accounted separately from accepted records.", "",
              "## Integrity and scope", "",
              f"Detected anomalies: {len(report['anomalies'])}; missing QA keys: {len(report['quality']['missing_keys'])}; "
              f"missing fixed timing keys: {len(report['costs']['missing_fixed_timing_keys'])}.", ""]
    lines.extend("- " + note for note in report["limitations"])
    return "\n".join(lines) + "\n"


def optional_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--timing-manifest", type=Path)
    parser.add_argument("--kit", type=Path, default=DEFAULT_KIT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--final", action="store_true", help="Request a final report; incomplete evidence still remains partial")
    args = parser.parse_args()
    run = args.run.resolve()
    database_path = args.database.resolve() if args.database else run / "results.sqlite3"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output.resolve() if args.output else run / f"analysis_{stamp}_{os.getpid()}"
    if output.exists():
        raise FileExistsError(f"Preserve the previous analysis; choose a new output directory: {output}")
    manifest_path, target_path = run / "data/manifest.json", run / "data/targets_private.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    targets = json.loads(target_path.read_text(encoding="utf-8"))["targets"]
    items = manifest["items"]
    item_map = {item["id"]: item for item in items}
    if len(item_map) != sum(DATASET_COUNTS.values()) or Counter(item["dataset"] for item in items) != Counter(DATASET_COUNTS):
        raise ValueError("Manifest is not the complete registered8265-question roster")
    timing_path = args.timing_manifest.resolve() if args.timing_manifest else run / "data/timing_manifest.json"
    if not timing_path.is_file() and args.timing_manifest is None and (run / "timing_manifest.json").is_file():
        timing_path = run / "timing_manifest.json"
    selected_timing_items = timing_roster(timing_path, item_map)
    status_path = run / "status.json"
    status_before = optional_json(status_path) or {}
    database = read_database(database_path, item_map)
    status_after = optional_json(status_path) or {}
    records, attempts = database["records"], database["attempts"]
    qa = [row for row in records if row["kind"] == "qa"]
    expected_qa = {(item["id"], arm) for item in items for arm in ARMS}
    qa_keys = {(row["id"], row["arm"]) for row in qa}
    run_complete = (status_before.get("stage") == "complete" and status_after.get("stage") == "complete"
                    and len(qa) == EXPECTED_NATURAL_QA and qa_keys == expected_qa)
    metrics = OfficialMetrics(args.kit)
    quality = aggregate_quality(items, targets, qa, run_complete=run_complete, metrics=metrics)
    costs = analyze_costs(items, selected_timing_items, records, attempts)
    scores = quality.pop("scores")
    paired = quality.pop("paired_rows")
    anomalies = quality["anomalies"] + costs["anomalies"]
    timing_complete = (not costs["missing_fixed_timing_keys"]
                       and len(costs["qualified_three_repeat_item_medians"]) == 24 * len(ARMS) * len(TIMING_CAPS))
    study_complete = run_complete and timing_complete
    if not timing_complete:
        anomalies.append({"type": "fixed_timing_phase_partial_or_unqualified",
                          "missing_keys": len(costs["missing_fixed_timing_keys"]),
                          "qualified_item_groups": len(costs["qualified_three_repeat_item_medians"]),
                          "expected_item_groups": 24 * len(ARMS) * len(TIMING_CAPS)})
    if not run_complete:
        anomalies.append({"type": "run_partial_or_not_final", "stage_before": status_before.get("stage"),
                          "stage_after": status_after.get("stage"), "qa_rows": len(qa), "qa_expected": EXPECTED_NATURAL_QA})
    if status_after.get("expected_main") not in (None, EXPECTED_NATURAL_QA):
        anomalies.append({"type": "status_expected_main_mismatch", "saved": status_after.get("expected_main")})
    if status_before != status_after:
        anomalies.append({"type": "status_changed_during_read_snapshot", "note": "SQLite tables are one consistent read transaction; adjacent status snapshots differ"})
    for row in records:
        if row["kind"] != "qa" and row["analysis_issues"]:
            anomalies.append({"type": "accepted_record_validation", "kind": row["kind"], "record_id": row["record_id"], "issues": row["analysis_issues"]})
    provenance_path = run / "data/provenance.json"
    provenance = optional_json(provenance_path) or {}
    for dataset, expected in SOURCE_TSV.items():
        source = provenance.get("sources", {}).get(dataset, {})
        if (source.get("source_tsv_md5") != expected["md5"] or source.get("source_tsv_sha256") != expected["sha256"]
                or source.get("rows") != expected["rows"]):
            anomalies.append({"type": "source_dataset_version_unverified", "dataset": dataset})
    paths = [manifest_path, target_path, timing_path, status_path, provenance_path]
    paths += sorted(run.glob("freeze*.json")) + sorted(run.glob("execution*.json"))
    paths += [path for path in sorted(run.glob("*telemetry*.jsonl")) if path.is_file()]
    report = {"schema": 1, "analysis": "analysis_full_v1", "run": str(run),
              "created_utc": datetime.now(timezone.utc).isoformat(), "final_requested": args.final,
              "run_state": "complete" if study_complete else "partial", "quality_phase_complete": run_complete,
              "fixed_timing_phase_complete_and_qualified": timing_complete, "technical_anomalies_present": bool(anomalies),
              "registered_scope": {"datasets": DATASET_COUNTS, "arms": list(ARMS), "expected_natural_qa": EXPECTED_NATURAL_QA,
                                   "expected_fixed_timings": EXPECTED_TIMING, "maximum_attempts_per_timing_key": MAX_TIMING_ATTEMPTS},
              "quality": quality, "costs": costs, "paper_table3": PAPER_TABLE3,
              "source_tsv_versions": SOURCE_TSV, "data_provenance": provenance,
              "metrics": metrics.metadata, "status_before": status_before, "status_after": status_after,
              "journal_metadata_and_events": database["auxiliary_tables"],
              "accepted_record_counts": dict(Counter(row["kind"] for row in records)),
              "database": {"path": str(database_path), "schema": database["schema"],
                           "snapshot_counts": database["snapshot_counts"], "logical_table_sha256": database["logical_table_sha256"],
                           "read_policy": database["read_policy"],
                           "logical_hash_definition": "SHA256 of compact sorted-key JSON for every raw table row in primary-key order, newline delimited, within the same read transaction; includes original payload_json strings"},
              "input_hashes": [{"path": str(path), "sha256": sha256(path)} for path in paths if path.is_file()],
              "analysis_source_sha256": sha256(Path(__file__)), "anomalies": anomalies, "limitations": LIMITATIONS}
    # All computation precedes output creation. This script never writes to the
    # inference database or alters original results, schemas, queues or sources.
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "report.md").write_text(render_markdown(report), encoding="utf-8")
    for name, rows in (("scores", scores), ("paired_scores", paired), ("attempts_audit", attempts)):
        with (output / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    pointer = {"analysis_directory": str(output), "report_json": str(output / "report.json"),
               "report_markdown": str(output / "report.md"), "run_state": report["run_state"],
               "created_utc": report["created_utc"], "final_requested": args.final,
               "analysis_source_sha256": report["analysis_source_sha256"]}
    pointer_tmp = run / f".analysis_latest_{os.getpid()}.tmp"
    pointer_tmp.write_text(json.dumps(pointer, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pointer_tmp.replace(run / "analysis_latest.json")
    print(json.dumps({"output": str(output), "run_state": report["run_state"], "qa_observed": len(qa),
                      "qa_expected": EXPECTED_NATURAL_QA, "timing_observed": costs["observed_unique_fixed_timing_records"],
                      "timing_expected": EXPECTED_TIMING, "anomalies": len(anomalies)}))


if __name__ == "__main__":
    main()
