"""Verify both models' frozen runs and join preregistered input-only OCR strata."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
OUTPUT = ROOT / "cpu_infovqa_field_factorial_train_comparison_20261202"
RUNS = {"qwen3": ROOT / "infovqa_field_factorial_train_crossed_qwen3_20261202",
        "qwen25": ROOT / "infovqa_field_factorial_train_qwen25_20261202"}
OCR = {key: ROOT / f"cpu_infovqa_field_ocr_train_crossed_{key}_20261202" for key in RUNS}
REPORTS = {key: ROOT / f"cpu_infovqa_field_factorial_train_{key}_score_20261203" for key in RUNS}
LOW, VALUE, LABEL, BOTH, SOURCE = ARMS = ("context_lowcrop", "numeric_only", "label_only", "numeric_and_label", "context_sourcecrop")


def load_result(model, run, ocr, scoring):
    run_pin, ocr_pin, score_pin = (verify_freeze(path) for path in (run, ocr, scoring))
    terminal, report, ledger = run / "status.json", scoring / "report.json", run / "requests.jsonl"
    state, result = read(terminal), read(report)
    predictions = ocr / "predictions.json"
    strata = read(predictions)
    receipt = result["audit"]
    source_pin = run_pin if model == "qwen3" else state["source_freeze_sha256"]
    if (state["stage"] != "complete" or state["freeze_sha256"] != run_pin or receipt["run_freeze_sha256"] != run_pin
            or state["counts"] != receipt["counts"] or receipt["ledger_sha256"] != sha(ledger)
            or strata["source_freeze_sha256"] != source_pin or strata["qa_outcomes_read"]
            or strata["ocr_used_for_enrollment"] or strata["gpu_requests"]):
        raise ValueError(f"Unbound complete QA or outcome-blind OCR for {model}")
    measured, scores = ({row["id"]: row for row in data["rows"]} for data in (strata, result))
    if measured.keys() != scores.keys() or len(measured) != len(result["rows"]) or len(measured) != len(strata["rows"]):
        raise ValueError("OCR prediction receipt does not cover the scored requests")
    rows = {}
    for uid, row in scores.items():
        ocr_row = measured[uid]
        if any(row[key] != ocr_row[key] for key in ("original_id", "parent", "view_id", "own_local_scope")):
            raise ValueError(f"The OCR and model receipts have different source views at {uid}")
        rows[uid] = {"parent": row["parent"], "original_id": row["original_id"], "own_local_scope": row["own_local_scope"],
                     "value_type": row["value_type"],
                     "case_type": row["case_type"], "predictions": row["predictions"], "classes": row["classes"],
                     "primary_stratum": ocr_row["primary_stratum"], "ungated_stratum": ocr_row["ungated_stratum"],
                     "rival_readable_in_low_context": any(rival["number"]["full_context_low_exact_confident"]
                                                         for rival in ocr_row["rivals"]),
                     "local_rival_number_readable_label_requires_source": any(
                         rival_local_stratum(rival) for rival in ocr_row["rivals"])}
    return rows, {run / "freeze.json", terminal, report, ledger, ocr / "freeze.json", predictions, scoring / "freeze.json"}, {
        "run_freeze_sha256": run_pin, "ocr_freeze_sha256": ocr_pin, "score_freeze_sha256": score_pin,
        "ledger_sha256": receipt["ledger_sha256"]}


def rival_local_stratum(rival):
    number, label = rival["number"], rival["label"]
    if not number["local_low_exact_confident"] or not label["local"] or not number["local"]:
        return False
    high_number = number["local"][SOURCE]
    base_label, high_label = (label["local"][arm] for arm in (LOW, SOURCE))

    def strong(result):
        return result["mean_ctc_confidence"] >= .90 and result["min_ctc_confidence"] >= .70

    return (strong(high_number) and high_number["normalized_text"] == number["printed_text"].casefold()
            and strong(high_label) and high_label["normalized_text"] == label["printed_text"].casefold()
            and base_label["normalized_text"] != label["printed_text"].casefold())


def summarize(rows):
    arms = {arm: Counter(row["classes"][arm] for row in rows) for arm in ARMS}
    changes = {f"{left}_to_{right}": Counter(f"{row['classes'][left]}->{row['classes'][right]}" for row in rows)
               for left, right in ((LOW, LABEL), (LOW, VALUE), (VALUE, BOTH), (LABEL, BOTH), (LOW, SOURCE))}
    return {"parents": len({item["parent"] for item in rows}), "questions_or_scopes": len(rows),
            "arm_classes": arms, "transitions": changes}


def compare(output):
    models, pins, files = {}, {}, set()
    for model in RUNS:
        models[model], assets, pins[model] = load_result(model, RUNS[model], OCR[model], REPORTS[model])
        files.update(assets)
    jointly_selected = {uid for uid in set.intersection(*(set(rows) for rows in models.values()))
                        if all(rows[uid]["own_local_scope"] and rows[uid]["primary_stratum"] for rows in models.values())}
    summaries = {}
    for model, rows in models.items():
        own = [row for row in rows.values() if row["own_local_scope"]]
        summaries[model] = {"own_local": summarize(own),
                            "own_local_decimal_only": summarize([row for row in own if row["value_type"] == "decimal"]),
                            "paired_own_local": summarize([row for row in own if row["case_type"] != "single"]),
                            "crossed_rival_prompt": summarize([row for row in rows.values() if not row["own_local_scope"]]),
                            "crossed_rival_prompt_ocr_stratum_exploratory": summarize([
                                row for row in rows.values() if not row["own_local_scope"]
                                and row["local_rival_number_readable_label_requires_source"]]),
                            "prospective_ocr_stratum": summarize([row for row in own if row["primary_stratum"]]),
                            "prospective_ocr_with_rival_readable": summarize(
                                [row for row in own if row["primary_stratum"] and row["rival_readable_in_low_context"]]),
                            "same_ocr_admitted_in_both_models": summarize([rows[uid] for uid in sorted(jointly_selected)]),
                            "label_resolves_known_rival_ids": [uid for uid, row in rows.items()
                                if row["classes"][LOW] == "other_field" and row["classes"][LABEL] == "correct"]}
    output.mkdir(exist_ok=False)
    target = output / "report.json"
    save(target, {"source_scope": "Natural original questions from audited project-outcome-unexposed charts",
                  "training": False, "new_model_requests": 0, "pins": pins, "summaries": summaries,
                  "joint_ocr_own_view_ids": sorted(jointly_selected), "rows_by_model": models})
    source = output / Path(__file__).name
    copy2(__file__, source)
    save(output / "freeze.json", {"files": [pin(path) for path in sorted(files | {target, source})]})
    print("Frozen cross-model readout comparison", verify_freeze(output), "joint OCR scopes", len(jointly_selected))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    compare(args.out.resolve())
