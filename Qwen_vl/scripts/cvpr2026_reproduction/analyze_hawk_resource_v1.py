"""Prospectively selected repeat-2 timing supplement; CPU analysis only.

Run only after the existing worker terminates. The selected 72 calls are fixed
by resource_analysis_prereg_v1.json before repeat 2, never by measured speed.
This script adds no inference and does not read QA, answers, or quality reports.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUN = ROOT / "Qwen_vl/outputs/cvpr2026_reproduction/run_20261118"
SELECTED_REPEAT = 2
SELECTED_EXPECTED = 72
REPEAT2_START_COUNT = 144
TIMING_FINAL_COUNT = 216
NOMINAL_POLL_SECONDS = 15
# nvidia-smi execution adds time to the monitor's explicit 15-second sleep.
# This fixed five-second allowance is not chosen from measured timing results.
MAX_TELEMETRY_GAP_SECONDS = 20
LIMITATIONS = [
    "Repeat 2 was selected prospectively after a resource intervention, before that repeat ran; it is an intervention-associated descriptive supplement, not an independent randomized experiment.",
    "The selected view contains one timing per question/arm/cap, fewer than the registered three repeats. It cannot establish three-repeat stability or a general speedup claim.",
    "External compute absence is assessed only at nominal 15-second samples, allowing five seconds for query overhead; processes between samples cannot be excluded.",
    "The monitor queries compute processes, not all graphics contexts. Graphics activity, short-lived processes, residual allocator state, GPU clocks and other unobserved interference remain possible.",
    "A listed external PID counts as competing compute even when nvidia-smi reports 0 MiB. Missing, failed or malformed samples do not establish absence.",
    "The conservative UTC window starts at the last status anchor below timing_count=144 and ends at the first anchor at/above216; actual per-request Unix timestamps were not recorded.",
    "All216 is preserved with the original three-repeat aggregation and explicitly labelled resource-competed, never as clean speed evidence.",
    "Allocated peak includes model tensors. Reserved peak reflects allocator history and is not an independent or incremental memory claim.",
    "No quality or answer files are read. This supplement cannot alter native-task quality conclusions, the main panel, call limits or the cumulative3600-second budget.",
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc(value: float | None) -> str | None:
    return datetime.fromtimestamp(value, timezone.utc).isoformat().replace("+00:00", "Z") if value is not None else None


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def read_lines(path: Path, anomalies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not path.is_file():
        anomalies.append({"type": "missing_file", "path": str(path)})
        return []
    result = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Expected JSON object")
        except (ValueError, TypeError) as exc:
            anomalies.append({"type": "malformed_jsonl", "path": str(path), "line": number, "error": str(exc)})
            continue
        result.append({**row, "_source_line": number})
    return result


def load_main_helpers() -> dict[str, Any]:
    # This module's top level imports only CPU libraries and defines functions.
    # exec avoids creating a bytecode cache and never invokes its main().
    path = Path(__file__).with_name("analyze_hawk.py")
    namespace = {"__file__": str(path.resolve()), "__name__": "hawk_resource_cpu_helpers"}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    return namespace


def count_at(anchor: dict[str, Any]) -> int | None:
    count = anchor.get("status", {}).get("count", {}).get("timing")
    return count if isinstance(count, int) and 0 <= count <= TIMING_FINAL_COUNT else None


def derive_window(anchors: list[dict[str, Any]], declaration: dict[str, Any]) -> dict[str, Any]:
    points = [row for row in anchors if isinstance(row.get("unix"), (int, float)) and count_at(row) is not None]
    # The declaration is also an independently timestamped pre-repeat anchor.
    points.append({"unix": declaration["created_unix"], "status": declaration["status_at_declaration"],
                   "source": "resource_analysis_prereg_v1.json"})
    points.sort(key=lambda row: row["unix"])
    before = [row for row in points if count_at(row) is not None and count_at(row) < REPEAT2_START_COUNT]
    after = [row for row in points if count_at(row) is not None and count_at(row) >= TIMING_FINAL_COUNT]
    start = before[-1] if before else None
    end = after[0] if after else None
    monotonic = all(count_at(a) <= count_at(b) for a, b in zip(points, points[1:]))
    valid = bool(start and end and start["unix"] < end["unix"] and monotonic)
    return {"valid_conservative_bracket": valid, "anchor_counts_monotonic": monotonic,
            "start_unix": start["unix"] if start else None, "end_unix": end["unix"] if end else None,
            "start_utc": utc(start["unix"]) if start else None, "end_utc": utc(end["unix"]) if end else None,
            "start_anchor": start, "end_anchor": end,
            "definition": "last timing_count<144 status anchor through first timing_count>=216 anchor; conservative, not exact request timestamps"}


def parse_compute(row: dict[str, Any], owner_pid: int) -> dict[str, Any]:
    issues = []
    if row.get("owner_pid") != owner_pid:
        issues.append("owner_pid_mismatch")
    if row.get("compute_error") or row.get("gpu_error"):
        issues.append("telemetry_query_error")
    if not isinstance(row.get("compute"), str) or not isinstance(row.get("gpu"), str):
        issues.append("missing_compute_or_gpu_sample")
    processes = []
    compute = row.get("compute")
    for fields in csv.reader(io.StringIO(compute if isinstance(compute, str) else "")):
        if not fields or not any(part.strip() for part in fields):
            continue
        try:
            if len(fields) != 3:
                raise ValueError("Expected PID, process name, used memory")
            pid = int(fields[0].strip())
        except (ValueError, TypeError):
            issues.append("malformed_compute_process")
            continue
        processes.append({"pid": pid, "name": fields[1].strip(), "memory_report": fields[2].strip(),
                          "external": pid != owner_pid})
    return {"valid_sample": not issues, "issues": issues, "processes": processes,
            "external_compute": [process for process in processes if process["external"]]}


def qualify_telemetry(rows: list[dict[str, Any]], window: dict[str, Any], owner_pid: int) -> dict[str, Any]:
    timestamps = [row for row in rows if isinstance(row.get("unix"), (int, float))]
    ordered = sorted(timestamps, key=lambda row: row["unix"])
    result = {"nominal_poll_seconds": NOMINAL_POLL_SECONDS, "maximum_allowed_gap_seconds": MAX_TELEMETRY_GAP_SECONDS,
              "sampling_only": True, "strict_continuous_compute_absence_proven": False,
              "graphics_excluded": False, "brackets_complete_window": False,
              "sampled_compute_clear": False, "window_samples": []}
    if not window["valid_conservative_bracket"]:
        result["reason"] = "No complete conservative repeat-2 UTC bracket"
        return result
    start, end = window["start_unix"], window["end_unix"]
    before = [row for row in ordered if row["unix"] <= start and not row.get("owner_exited")]
    after = [row for row in ordered if row["unix"] >= end and not row.get("owner_exited")]
    if not before or not after:
        result["reason"] = "Telemetry does not bracket both ends"
        return result
    first, last = before[-1], after[0]
    selected = [row for row in ordered if first["unix"] <= row["unix"] <= last["unix"]]
    selected = [{**row, "utc": utc(row["unix"]), **parse_compute(row, owner_pid)} for row in selected]
    gaps = [b["unix"] - a["unix"] for a, b in zip(selected, selected[1:])]
    valid_samples = bool(selected) and all(row["valid_sample"] for row in selected)
    gap_ok = bool(gaps) and max(gaps) <= MAX_TELEMETRY_GAP_SECONDS and all(gap > 0 for gap in gaps)
    external = [row for row in selected if row["external_compute"]]
    result.update(brackets_complete_window=True, window_samples=selected,
                  before_sample_utc=utc(first["unix"]), after_sample_utc=utc(last["unix"]),
                  sample_count=len(selected), all_samples_valid=valid_samples,
                  observed_maximum_gap_seconds=max(gaps) if gaps else None,
                  all_gaps_seconds=gaps, gap_requirement_satisfied=gap_ok,
                  samples_with_external_compute=len(external),
                  sampled_compute_clear=valid_samples and gap_ok and not external,
                  reason="Qualification uses all sampled compute rows covering both boundary anchors; never a claim of continuous isolation")
    return result


def aggregate_view(items: list[dict[str, Any]], rows: list[dict[str, Any]], repeats: tuple[int, ...],
                   helpers: dict[str, Any], anomalies: list[dict[str, Any]]) -> dict[str, Any]:
    expected = {(item["id"], arm, cap, repeat) for item in items for arm in helpers["ARMS"]
                for cap in (1, 16) for repeat in repeats}
    index = helpers["unique_index"](rows, lambda r: (r["id"], r["arm"], r["cap"], r["repeat"]),
                                    expected, "timing_resource_view", anomalies)
    item_medians = []
    fields = ("elapsed_ms", "first_logits_seconds", "peak_allocated_bytes", "peak_reserved_bytes",
              "initial_visual_tokens", "actual_keep_tokens", "outer_wall_seconds")
    for item in items:
        for arm in helpers["ARMS"]:
            for cap in (1, 16):
                group = [index.get((item["id"], arm, cap, repeat)) for repeat in repeats]
                if any(row is None or row.get("_analysis_issues") for row in group):
                    continue
                summary = {"id": item["id"], "parent": item["parent"], "dataset": item["dataset"],
                           "arm": arm, "cap": cap, "repeat_count": len(repeats)}
                for field in fields:
                    values = [row.get(field) for row in group]
                    summary[field] = helpers["median"](values) if all(isinstance(x, (int, float)) and math.isfinite(x) for x in values) else None
                reference = group[0].get("resolution_reference") or {}
                summary["native_N"] = reference.get("native_visual_tokens_without_encoding", summary["initial_visual_tokens"])
                summary["requested_rres_K"] = reference.get("requested_k")
                item_medians.append(summary)
    grouped_summary = {}
    for dataset in helpers["DATASETS"]:
        grouped_summary[dataset] = {}
        for arm in helpers["ARMS"]:
            grouped_summary[dataset][arm] = {}
            for cap in (1, 16):
                selected = [row for row in item_medians if (row["dataset"], row["arm"], row["cap"]) == (dataset, arm, cap)]
                parents = defaultdict(list)
                for row in selected:
                    parents[row["parent"]].append(row)
                parent_rows = [{"parent": parent, **{field: helpers["median"]([row[field] for row in group if isinstance(row[field], (int, float))])
                                                       for field in (*fields, "native_N", "requested_rres_K")}}
                               for parent, group in parents.items()]
                describe = helpers["describe"]
                summary = {"n_complete_items": len(selected), "n_expected_items": 4, "n_parent_images": len(parents),
                           "repeat_count_per_item": len(repeats),
                           "actual_input_N": describe([row["initial_visual_tokens"] for row in parent_rows]),
                           "actual_kept_K": describe([row["actual_keep_tokens"] for row in parent_rows]),
                           "native_N": describe([row["native_N"] for row in parent_rows]),
                           "elapsed_ms": describe([row["elapsed_ms"] for row in parent_rows]),
                           "peak_allocated_MiB": describe([row["peak_allocated_bytes"] / 2**20 for row in parent_rows]),
                           "peak_reserved_MiB_allocator_state_only": describe([row["peak_reserved_bytes"] / 2**20 for row in parent_rows]),
                           "parent_medians": parent_rows}
                if arm != "full":
                    full = {row["id"]: row for row in item_medians if row["dataset"] == dataset and row["arm"] == "full" and row["cap"] == cap}
                    ratios = defaultdict(list)
                    for row in selected:
                        if row["id"] in full and row["elapsed_ms"] > 0:
                            ratios[row["parent"]].append(full[row["id"]]["elapsed_ms"] / row["elapsed_ms"])
                    summary["paired_full_over_arm_elapsed_ratio"] = describe([statistics.median(values) for values in ratios.values()])
                grouped_summary[dataset][arm][str(cap)] = summary
    return {"expected_records": len(expected), "observed_unique_records": len(index),
            "complete_valid_item_groups": len(item_medians), "expected_item_groups": len(items) * 6,
            "missing_keys": [list(key) for key in sorted(expected - set(index))],
            "by_dataset_arm_cap": grouped_summary, "item_repeat_medians": item_medians,
            "aggregation": "median across the fixed repeat set for each question, then within parent, then across parent images",
            "repeats": list(repeats), "fewer_than_three_repetitions": len(repeats) < 3}


def brief_record(row: dict[str, Any]) -> dict[str, Any]:
    fields = ("id", "dataset", "parent", "arm", "repeat", "cap", "ordinal", "elapsed_ms",
              "outer_wall_seconds", "first_logits_seconds", "initial_visual_tokens", "actual_keep_tokens",
              "resolution_reference", "generated_tokens", "force_length", "peak_allocated_bytes",
              "peak_reserved_bytes", "budget_interrupted", "deadline_exceeded_on_return", "_source_line", "_analysis_issues")
    return {field: row.get(field) for field in fields}


def render(report: dict[str, Any]) -> str:
    qualify = report["qualification"]
    window = report["repeat2_utc_window"]
    lines = ["# HAWK resource supplement v1", "",
             f"Prospective selection: repeat=2, fixed72 calls. Sampled-compute qualification: **{qualify['label']}**.", "",
             f"Conservative UTC window: {window['start_utc']} through {window['end_utc']}.",
             "The selected view has one repeat per item/arm/cap, fewer than three. All216 remains resource-competed and supplies no clean three-repeat speed evidence.", "",
             "| View | Dataset | Arm | Cap | Complete items/4 | Repeats | Actual N median | Actual K median | Request ms median | Allocated MiB median | Reserved MiB (allocator only) |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def number(value: Any) -> str:
        return "—" if value is None else f"{value:.2f}"
    for name in ("selected72", "all216"):
        for dataset, arms in report[name]["by_dataset_arm_cap"].items():
            for arm, caps in arms.items():
                for cap, value in caps.items():
                    lines.append(f"| {name} | {dataset} | {arm} | {cap} | {value['n_complete_items']}/4 | {value['repeat_count_per_item']} | "
                                 f"{number(value['actual_input_N']['median'])} | {number(value['actual_kept_K']['median'])} | "
                                 f"{number(value['elapsed_ms']['median'])} | {number(value['peak_allocated_MiB']['median'])} | "
                                 f"{number(value['peak_reserved_MiB_allocator_state_only']['median'])} |")
    lines += ["", "N is actual post-merger visual tokens before HAWK; K is actually retained language-model visual tokens. "
              "Complete request timing uses the unchanged main protocol. No answers or QA scores were read.", "",
              "Telemetry qualification uses every sample from the nearest pre-window sample through the nearest post-window sample. "
              f"Nominal cadence={NOMINAL_POLL_SECONDS}s; fixed maximum allowed gap={MAX_TELEMETRY_GAP_SECONDS}s. "
              "It cannot exclude activity between samples or graphics contexts. See report.json and telemetry_selected_window.jsonl for exact gaps, processes and coverage.", ""]
    lines.extend("- " + text for text in report["limitations"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--attempt", default="hawk_attempt1")
    args = parser.parse_args()
    run = args.run.resolve()
    attempt = (run / args.attempt).resolve()
    if not attempt.is_relative_to(run):
        raise ValueError("Attempt must belong to the selected new run")
    output = run / "resource_analysis_v1"
    if output.exists():
        raise FileExistsError("Preserve the existing resource supplement; do not overwrite")
    status_path = attempt / "status.json"
    status = read_object(status_path)
    if status.get("stage") not in ("complete", "failed", "gates_complete"):
        raise RuntimeError("Wait for the existing worker to terminate; no partial running-speed analysis")
    helpers = load_main_helpers()
    prereg_path = run / "resource_analysis_prereg_v1.json"
    declaration = read_object(prereg_path)
    if (declaration.get("selected_timing_repeat") != SELECTED_REPEAT
            or declaration.get("expected_calls") != SELECTED_EXPECTED
            or declaration.get("no_extra_inference") is not True
            or declaration.get("no_call_or_budget_expansion") is not True
            or not isinstance(declaration.get("created_unix"), (int, float))
            or not isinstance(declaration.get("status_at_declaration"), dict)):
        raise ValueError("Expected the prospective repeat-2-only resource declaration")
    declared_count = declaration["status_at_declaration"].get("count", {}).get("timing")
    if not isinstance(declared_count, int) or not 0 <= declared_count < REPEAT2_START_COUNT:
        raise ValueError("Selection was not recorded before repeat 2")
    manifest_path = run / "data/manifest.json"
    items = read_object(manifest_path)["items"]
    item_map = {item["id"]: item for item in items}
    timing_items = [item for dataset in sorted(helpers["DATASETS"])
                    for item in [row for row in items if row["dataset"] == dataset][:4]]
    if len(timing_items) != 12 or len({item["parent"] for item in timing_items}) != 12:
        raise ValueError("Expected the fixed 12 timing parent images")
    anomalies: list[dict[str, Any]] = []
    timing_path = attempt / "timing.jsonl"
    rows = read_lines(timing_path, anomalies)
    for row in rows:
        row["_analysis_issues"] = helpers["validate_record"](row, "timing", item_map)
        if row["_analysis_issues"]:
            anomalies.append({"type": "invalid_timing", "line": row["_source_line"], "issues": row["_analysis_issues"]})
    selected = [row for row in rows if row.get("repeat") == SELECTED_REPEAT]
    selected_anomalies: list[dict[str, Any]] = []
    selected_view = aggregate_view(timing_items, selected, (SELECTED_REPEAT,), helpers, selected_anomalies)
    all_view = aggregate_view(timing_items, rows, (0, 1, 2), helpers, anomalies)
    selected_view.update(resource_label="prospective one-repeat supplement; qualification is sampled-compute-only")
    all_view.update(resource_label="resource-competed; not clean speed evidence", clean_speed_evidence=False)
    anchor_path = run / "gpu_stage_anchors_v1.jsonl"
    telemetry_path = run / "gpu_telemetry_v1.jsonl"
    anchors = read_lines(anchor_path, anomalies)
    telemetry = read_lines(telemetry_path, anomalies)
    window = derive_window(anchors, declaration)
    owner_path = attempt / "owner.json"
    owner = read_object(owner_path)
    owner_pid = owner["pid"]
    qualification = qualify_telemetry(telemetry, window, owner_pid)
    telemetry_integrity_ok = not any(anomaly.get("type") == "malformed_jsonl"
        and anomaly.get("path") in (str(anchor_path), str(telemetry_path)) for anomaly in anomalies)
    valid_selected = (len(selected) == SELECTED_EXPECTED and not selected_anomalies
                      and selected_view["observed_unique_records"] == SELECTED_EXPECTED
                      and selected_view["complete_valid_item_groups"] == SELECTED_EXPECTED
                      and sorted(row.get("ordinal", -1) for row in selected) == list(range(REPEAT2_START_COUNT, TIMING_FINAL_COUNT))
                      and not any(row["_analysis_issues"] for row in selected))
    qualified = bool(valid_selected and telemetry_integrity_ok and qualification["sampled_compute_clear"])
    qualification.update(selected72_complete_and_valid=valid_selected,
                         telemetry_and_anchor_jsonl_integrity=telemetry_integrity_ok,
                         label="eligible_by_sampled_compute_criterion_only" if qualified else "not_qualified",
                         clean_continuous_isolation_claim=False)
    all_end = window["end_unix"]
    all_window = {"start_unix": owner.get("started_unix"), "start_utc": utc(owner.get("started_unix")),
                  "end_unix": all_end, "end_utc": utc(all_end),
                  "definition": "Conservative owner-created lower bound includes model loading/gates; exact all216 start Unix time was not recorded",
                  "clean_speed_evidence": False}
    inputs = [prereg_path, manifest_path, timing_path, anchor_path, telemetry_path, owner_path, status_path,
              run / "execution_hawk_v2.json", run / "freeze_hawk_v2.json", Path(__file__).with_name("analyze_hawk.py")]
    report = {"schema": 1, "analysis": "resource_analysis_v1", "selection": declaration,
              "selected_repeat": SELECTED_REPEAT, "selected_expected_calls": SELECTED_EXPECTED,
              "selected72": selected_view, "all216": all_view,
              "repeat2_utc_window": window, "all216_conservative_utc_window": all_window,
              "qualification": qualification, "selected_anomalies": selected_anomalies,
              "anomalies": anomalies, "worker_stage": status.get("stage"),
              "no_extra_inference": True, "original_post_load_budget_seconds": 3600,
              "inputs": [{"path": str(path), "sha256": sha(path)} for path in inputs if path.is_file()],
              "analysis_source_sha256": sha(Path(__file__)), "limitations": LIMITATIONS}
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "report.md").write_text(render(report), encoding="utf-8")
    for name, data in (("selected72_records", selected), ("all216_records", rows)):
        (output / f"{name}.jsonl").write_text("".join(json.dumps(brief_record(row), ensure_ascii=False, allow_nan=False) + "\n" for row in data), encoding="utf-8")
    (output / "telemetry_selected_window.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in qualification["window_samples"]), encoding="utf-8")
    print(json.dumps({"output": str(output), "qualification": qualification["label"],
                      "selected_records": len(selected), "all_records": len(rows)}))


if __name__ == "__main__":
    main()
