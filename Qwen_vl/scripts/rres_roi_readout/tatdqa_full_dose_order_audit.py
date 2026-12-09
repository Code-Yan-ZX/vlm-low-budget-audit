"""Audit two ordinal questions against the same fully restored two-crop input."""

from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

from scripts.rres_repair.common import save, verify_freeze
from scripts.rres_roi_readout import tatdqa_target_digit_dose_qwen3_run as dose
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = dose.RUN.with_name("cpu_tatdqa_full_dose_order_audit_20261203")
SOURCE = dose.source
VISUAL = (
    *SOURCE.original.VISUAL,
    *SOURCE.original.STREAMS,
    "visual_position_mask_sha256",
    "cpu_mrope_position_ids_sha256",
    "prefill_position_ids_sha256",
)


def main():
    with patch.object(dose.WORKER.qwen3, "CAP", dose.CAP):
        items, results, _, _, receipt = SOURCE.original.auditor.audit(
            dose.RUN,
            panel_loader=dose.panel,
            require_untruncated=False,
            layout_reference_arm=SOURCE.LOW,
        )
    pairs = defaultdict(dict)
    for row in items:
        if row["dose_eighths"] == 8:
            key = row["actual_visual_k"], row["parent"], row["image_order"]
            pairs[key][row["asked_image_slot"]] = row, results[row["id"]][SOURCE.TRUE]
    if Counter(key[0] for key in pairs) != {86: 22, 80: 2}:
        raise ValueError("Expected two orders for every fully restored parent")
    counts, locations, traces, unmatched = (
        defaultdict(Counter),
        defaultdict(list),
        [],
        [],
    )
    for (budget, parent, order), pair in pairs.items():
        (left, a), (right, b) = pair[2], pair[3]
        if (
            left["ordered_printed_values"] != right["ordered_printed_values"]
            or left["target_original_id"] != right["selected_original_id"]
            or right["target_original_id"] != left["selected_original_id"]
        ):
            raise ValueError(
                "The two swapped prompt roles do not address the same source fields"
            )
        differences = [key for key in VISUAL if a[key] != b[key]]
        if differences:
            unmatched.append({"parent": parent, "order": order, "fields": differences})
            continue
        if a["input_ids_sha256"] == b["input_ids_sha256"]:
            raise ValueError("Ordinal change did not reach the prompt")
        expected = [
            SOURCE.original.score.numeric(text, "")
            for text in left["ordered_printed_values"]
        ]
        acts = (SOURCE.classify(a, *expected), SOURCE.classify(b, *reversed(expected)))
        pattern = {
            ("own", "own"): "both_correct",
            ("other_slot", "other_slot"): "both_swapped",
            ("own", "other_slot"): "both_report_first",
            ("other_slot", "own"): "both_report_second",
        }.get(acts, "other")
        counts[str(budget)][pattern] += 1
        locations[str(budget), parent].append(pattern)
        traces.append(
            {
                "parent": parent,
                "order": order,
                "actual_visual_k": budget,
                "ordered_gold": left["ordered_printed_values"],
                "slot_answers": [a["answer"], b["answer"]],
                "pattern": pattern,
                "exact_visual_hashes": {key: a[key] for key in VISUAL},
                "request_ids": [a["id"], b["id"]],
            }
        )
    by_parent_both_orders = {
        str(k): Counter(
            tuple(sorted(patterns))
            for (budget, _), patterns in locations.items()
            if budget == str(k)
        )
        for k in (80, 86)
    }
    OUT.mkdir(exist_ok=False)
    report = OUT / "report.json"
    save(
        report,
        {
            "scope": "After-result analysis of two ordinal prompts. Exact same full-dose vision required.",
            "input_audit": receipt,
            "group_counts": dict(counts),
            "parent_order_patterns": {
                k: {"/".join(patterns): count for patterns, count in grouped.items()}
                for k, grouped in by_parent_both_orders.items()
            },
            "different_vision_not_scored": unmatched,
            "groups": traces,
        },
    )
    files = [
        report,
        Path(copy2(__file__, OUT / Path(__file__).name)),
        dose.RUN / "freeze.json",
        dose.RUN / "requests.jsonl",
    ]
    save(OUT / "freeze.json", {"files": [pin(path) for path in files]})
    print(
        dict(counts),
        by_parent_both_orders,
        "different vision",
        len(unmatched),
        verify_freeze(OUT),
        flush=True,
    )


if __name__ == "__main__":
    main()
