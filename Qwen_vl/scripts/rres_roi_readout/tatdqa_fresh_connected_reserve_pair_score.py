"""Bind the fresh reserve QA and number probe, retaining literal and numeric scores."""

import json
import re
from collections import Counter
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import pin
from scripts.rres_roi_readout.tatdqa_native_cue_band_qwen3_run import qa_score


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
AQ = ROOT / "tatdqa_fresh_connected_native_reserve_qwen3_20261203"
ORDINAL = ROOT / "tatdqa_fresh_connected_native_reserve_transcribe_qwen3_20261203"
OUT = ROOT / "cpu_tatdqa_fresh_connected_native_reserve_pair_score_20261203"
VISUAL = ("image_grid_thw", "actual_visual_k", "packed_pixels_sha256", "roi_bf16_sha256", "context_bf16_sha256",
          "rgb_sha256", "visual_token_positions_sha256", "donor_streams_sha256", "consumed_streams_sha256",
          "deepstack_injections_sha256")
CELL = ("parent", "image_order")
ARMS = ("low", "real", "sham")


def read_finished(folder):
    freeze = verify_freeze(folder)
    terminal = read(folder / "status.json")
    report = read(folder / "analysis/report.json")
    manifest = read(folder / "manifest.json")
    ledger = folder / "requests.jsonl"
    if (terminal["stage"] != "complete" or report["audit"]["run_freeze_sha256"] != freeze
            or report["audit"]["ledger_sha256"] != sha(ledger) or terminal["counts"] != report["audit"]["counts"]):
        raise ValueError(f"Nonterminal or changed source ledger: {folder}")
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    qa = {(row["id"], row["arm"]): row for row in rows if row["kind"] == "qa"}
    if len(qa) != terminal["counts"]["qa"]:
        raise ValueError(f"Missing frozen requests: {folder}")
    return manifest["items"], report["strata"]["strict_alphabetic"]["rows"], qa


def numeric_currency_sensitivity(text):
    match = re.fullmatch(r"\s*\$\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*", text)
    return match.group(1) if match else text


def main():
    questions, annotated, qa = read_finished(AQ)
    ordinal, probe_annotations, raw_probes = read_finished(ORDINAL)
    by_order = {tuple(it[k] for k in CELL): it for it in ordinal}
    class_map = {row["id"]: row["classes"] for row in annotated}
    ord_map = {row["id"]: row["classes"] for row in probe_annotations}
    if len(by_order) != 2 or len(questions) != 4:
        raise ValueError("Expected a single fresh original page with two prompts and two orders")
    result = []
    for item in questions:
        same = by_order[tuple(item[key] for key in CELL)]
        if same["armed_field_order"] != item["armed_field_order"]:
            raise ValueError("The ordered visual field identity differs")
        entry = {key: item[key] for key in ("parent", "original_id", "image_order", "question", "printed_number", "other_printed")}
        entry["ordinal_classes"] = ord_map[same["id"]]
        entry["arms"] = {}
        for arm in ARMS:
            a, b = qa[item["id"], arm], raw_probes[same["id"], arm]
            if (any(a[key] != b[key] for key in VISUAL) or a["donor_streams_sha256"] != a["consumed_streams_sha256"]
                    or len(a["donor_streams_sha256"]) != 4):
                raise ValueError(f"Actual visual route changed between probes: {item['id']}/{arm}")
            answer = a["answer"]
            alternate = "incomplete" if a["truncated"] or not answer.strip() else qa_score.classify(item, numeric_currency_sensitivity(answer))
            entry["arms"][arm] = {"answer": answer, "literal": class_map[item["id"]][arm], "numeric": alternate}
        result.append(entry)
    counts = {mode: {arm: Counter(case["arms"][arm][mode] for case in result) for arm in ARMS}
              for mode in ("literal", "numeric")}
    rescue = {mode: [{"question": row["original_id"], "order": row["image_order"]} for row in result
                     if [row["arms"][arm][mode] for arm in ARMS] == ["other_field", "correct", "other_field"]]
              for mode in counts}
    OUT.mkdir(exist_ok=False)
    report = OUT / "report.json"
    code = Path(copy2(__file__, OUT / Path(__file__).name))
    save(report, {"scope": "One fresh original TAT-DQA page, two registered questions and two matched crop orders.",
                  "binding": "12 QA inputs equal their 6 prompt-specific numeral probes in RGB, BF16, grid, slots and all four vision streams.",
                  "currency_sensitivity": "Exploratory reclassification of an isolated valid printed number with a leading dollar sign. "
                  "Literal outcomes and original requests are retained.", "counts": counts, "exact_rival_to_gold_against_both": rescue,
                  "cases": result})
    artifacts = [report, code, *(r / name for r in (AQ, ORDINAL) for name in
                                  ("freeze.json", "manifest.json", "status.json", "analysis/report.json", "requests.jsonl"))]
    save(OUT / "freeze.json", {"files": [pin(path) for path in artifacts]})
    print(counts, rescue, verify_freeze(OUT), flush=True)


if __name__ == "__main__":
    main()
