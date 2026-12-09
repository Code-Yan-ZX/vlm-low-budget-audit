"""Compare terminal Qwen3 and native GLM answers on the same independent InfoVQA pages."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_author_percentage_glm_run as glm
from scripts.rres_roi_readout import infovqa_author_percentage_joint_score as joint
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = glm.ROOT / "cpu_infovqa_author_percentage_cross_arch_low_20261203"
ARCHITECTURES = ("qwen3", "glm")
MEASURES = ("literal_percent", "escaped_percent_sensitivity", "bare_percent_sensitivity")
IDENTITY = ("parent", "original_question_id", "question", "prompt", "expected", "competitor",
            "dose_eighths", "image_order")
MATCH = "both_models_low_digit_ocr_exact"
LOW, REAL, SHAM = joint.ARMS
AUTHOR = joint.original
CLASSIFICATIONS = {"own", "other_slot", "other_numeric", "unparsed", "empty", "cap"}


def input_links():
    qwen_parents, digests = joint.load_inputs()
    glm_digest, _, items, _ = glm.panel(glm.RUN)
    qwen_rows = {}
    for name, module, _, _ in joint.PANELS:
        for item in read(module.RUN / "manifest.json")["items"]:
            if item["dose_eighths"] == 0:
                if item["id"] in qwen_rows:
                    raise ValueError("Repeated Qwen original question and order")
                qwen_rows[item["id"]] = (name, item)
    cells = []
    for item in items:
        qwen_id = item["qwen_author_id"]
        cohort, reference = qwen_rows[qwen_id]
        if (any(item[field] != reference[field] for field in IDENTITY)
                or item["cohort"] != cohort or item["id"] != qwen_id + "/glm"):
            raise ValueError(f"Original question or intervention identity differs at {qwen_id}")
        cells.append({**{field: item[field] for field in IDENTITY}, MATCH: item[MATCH],
                      "cohort": cohort, "qwen3_id": qwen_id, "glm_id": item["id"]})
    parents = {cell["parent"] for cell in cells}
    common = {cell["parent"] for cell in cells if cell[MATCH]}
    census = Counter((cell["parent"], cell["image_order"], cell["dose_eighths"]) for cell in cells)
    if (len(parents) != 12 or len(qwen_parents.keys() - parents) != 1 or len(common) != 4
            or len({cell["qwen3_id"] for cell in cells}) != 24
            or census != Counter(product(parents, joint.ORDERS, (0,)))
            or any(cell[MATCH] != (cell["parent"] in common) for cell in cells)
            or any(qwen_parents[parent]["low_local_ocr_stratum"] != "both_locally_exact_at_low"
                   for parent in common)):
        raise ValueError("The 12 shared parents or preselected four-parent optics stratum changed")
    return {"glm": glm_digest, **digests}, cells


def register(out):
    runs = [glm.RUN, *(module.RUN for _, module, _, _ in joint.PANELS)]
    if any((run / "requests.jsonl").exists() for run in runs):
        raise RuntimeError("Register the cross-architecture rule before any model ledger is written")
    digests, cells = input_links()
    out.mkdir(exist_ok=False)
    rules = out / "protocol.json"
    save(rules, {
        "input_freezes": digests,
        "cells": cells,
        "models": list(ARCHITECTURES),
        "training": False,
        "model_outputs_read_at_registration": 0,
        "scope": "Architecture-native rasterization of the same original source and question, with 86 actual visual tokens, 0% target restoration, and both crop orders. Pixel tensors, model templates, and native decoding differ between models.",
        "primary": "At literal percent, count exact registered-rival answers in the real arm conditional on both controls correctly answering. Compare each model among all matched parents, and count common opportunity and strict event on the same parent and order.",
        "stratum": "Four frozen parents with both low-dose local digits exact by independent OCR on both models' native rasters. OCR does not establish either model's own readability.",
        "net_accuracy": "Real arm minus low and sham separately, parent weighted across both orders, all enrolled model answers including caps. Bootstrap summaries are descriptive.",
        "sensitivity": "Apply escaped-percent normalization and then optional bare numeric coefficients to both models. Keep capped, empty and unparsed answers separate. Report parent repeats and shared parent events across different orders separately from same-order agreement.",
    })
    frozen_source = Path(copy2(__file__, out / Path(__file__).name))
    sources = {rules, frozen_source, *(run / "freeze.json" for run in runs),
               joint.OUT / "freeze.json", glm.OPTICS / "freeze.json",
               Path(joint.__file__).resolve(), Path(AUTHOR.__file__).resolve()}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(sources)]})
    print(f"{verify_freeze(out)}: 24 matched inputs on 12 parents, zero model outputs read", flush=True)


def terminal_inputs(digests):
    runs = {"glm": (glm.RUN, glm.CENSUS), **{
        name: (module.RUN, {"qa": count * len(joint.ORDERS) * len(joint.ARMS) * len(joint.LEVELS), "gate": 4})
        for name, module, count, _ in joint.PANELS
    }}
    for name, (run, expected_counts) in runs.items():
        status, report = run / "status.json", run / "analysis/report.json"
        if not status.is_file() or not report.is_file():
            raise RuntimeError(f"Waiting for the terminal {name} report")
        state = read(status)
        if (state["stage"] != "complete" or state["freeze_sha256"] != digests[name]
                or state["counts"] != expected_counts):
            raise ValueError(f"The {name} run did not reach its frozen completion census")
    return runs


def source_outputs(runs):
    outputs, files = {"qwen3": {}}, []
    for name, module, _, _ in joint.PANELS:
        run, _ = runs[name]
        report = run / "analysis/report.json"
        with patch.object(AUTHOR.WORKER.qwen3, "CAP", AUTHOR.CAP):
            items, qa, _, _, audit = AUTHOR.BASE.auditor.audit(
                run, panel_loader=module.panel, require_untruncated=False, layout_reference_arm=LOW)
        literal, main_rows = AUTHOR.score(items, qa, optional_symbol=False)
        bare, sensitivity_rows = AUTHOR.score(items, qa, optional_symbol=True)
        rows = [{**main, "bare_percentage_classification": other["classification"]}
                for main, other in zip(main_rows, sensitivity_rows, strict=True)]
        recorded = read(report)
        if (recorded["audit"] != audit or recorded["literal_percent"] != literal
                or recorded["bare_percentage_sensitivity"] != bare or recorded["rows"] != rows):
            raise ValueError(f"The independently audited Qwen source disagrees with {name}")
        for row in rows:
            if row["id"] in outputs["qwen3"]:
                raise ValueError("The Qwen terminal reports repeat an original request")
            outputs["qwen3"][row["id"]] = row
        files.extend((report, run / "requests.jsonl", run / "status.json", run / "gpu_gates.json"))
    glm_run, counts = runs["glm"]
    report, ledger = glm_run / "analysis/report.json", glm_run / "requests.jsonl"
    saved = read(report)
    outputs["glm"] = {row["id"]: row for row in saved["rows"]}
    _, stage, items, _ = glm.panel(glm_run)
    records = [json.loads(line) for line in ledger.read_text().splitlines()]
    if (saved["ledger_sha256"] != sha(ledger)
            or len(saved["rows"]) != len(outputs["glm"]) or len(outputs["glm"]) * len(joint.ARMS) != counts["probe"]
            or [(row["kind"], row["id"], row["arm"], row["repeat"]) for row in records]
            != list(glm.native.schedule(stage, items))):
        raise ValueError("The GLM terminal report does not bind the complete frozen request ledger")
    for record in records:
        if record["kind"] == "probe":
            row, arm = outputs["glm"][record["id"]], record["arm"]
            if (row["answers"][arm] != record["answer"]
                    or (row["classification"][arm] == "cap") != record["truncated"]):
                raise ValueError("The scored GLM answer or truncation flag differs from its terminal request")
    files.extend((report, ledger, glm_run / "status.json"))
    return outputs, files


def classifications(source, architecture, cell):
    if (any(source[key] != cell[key] for key in IDENTITY)
            or set(source["answers"]) != set(joint.ARMS)
            or set(source["classification"]) != set(joint.ARMS)
            or set(source["classification"].values()) - CLASSIFICATIONS):
        raise ValueError("A terminal response has a different original question or classification vocabulary")
    target, rival = (AUTHOR.percent(cell[key]) for key in ("expected", "competitor"))
    replies = {arm: {"answer": source["answers"][arm], "truncated": source["classification"][arm] == "cap"}
               for arm in joint.ARMS}
    escaped = {arm: {**reply, "answer": reply["answer"].replace(r"\%", "%")}
               for arm, reply in replies.items()}
    literal, native_format, bare, original_bare = [
        {arm: AUTHOR.classify(reply, target, rival, optional_symbol) for arm, reply in answers.items()}
        for answers, optional_symbol in ((replies, False), (escaped, False), (escaped, True), (replies, True))
    ]
    if literal != source["classification"]:
        raise ValueError("The strict percentage replay disagrees with the audited model report")
    if architecture == "glm":
        if (source["qwen_author_id"] != cell["qwen3_id"] or source[MATCH] != cell[MATCH]
                or native_format != source["escaped_classification"] or bare != source["bare_classification"]):
            raise ValueError("The GLM terminal report changed a registered link or sensitivity")
    elif original_bare != source["bare_percentage_classification"]:
        raise ValueError("The original Qwen bare-percent replay disagrees with its audited report")
    return {"answers": source["answers"], **dict(zip(MEASURES, (literal, native_format, bare), strict=True))}


def shared_events(rows, measure):
    opportunities = {name: set() for name in ARCHITECTURES}
    events = {name: set() for name in ARCHITECTURES}
    for row in rows:
        key = row["parent"], row["image_order"]
        for name in ARCHITECTURES:
            result = row[name][measure]
            if result[LOW] == result[SHAM] == "own":
                opportunities[name].add(key)
                if result[REAL] == "other_slot":
                    events[name].add(key)
    common = set.intersection(*opportunities.values())
    flips = set.intersection(*events.values())
    parent_hits = [{parent for parent, _ in keys} for keys in events.values()]
    complete_opportunities = [parent for parent, n in Counter(p for p, _ in common).items() if n == len(joint.ORDERS)]
    complete_flips = [parent for parent, n in Counter(p for p, _ in flips).items() if n == len(joint.ORDERS)]
    return {
        "shared_opportunity_orders": [list(key) for key in sorted(common)],
        "shared_strict_event_orders": [list(key) for key in sorted(flips)],
        "shared_opportunity_order_count": len(common),
        "shared_strict_event_order_count": len(flips),
        "shared_opportunity_parents_both_orders": sorted(complete_opportunities),
        "shared_strict_event_parents_both_orders": sorted(complete_flips),
        "strict_event_parents_any_order_in_each_model": sorted(set.intersection(*parent_hits)),
        "strict_event_parents_same_order": sorted({parent for parent, _ in flips}),
        "strict_event_orders_on_shared_opportunities_by_model": {
            name: len(common & keys) for name, keys in events.items()
        },
    }


def summaries(rows):
    groups = {"all_common_optics_qualified": rows, MATCH: [row for row in rows if row[MATCH]]}
    return {
        group: {
            measure: {
                "per_architecture": {
                    name: joint.reduce_cells(
                        [{"parent": row["parent"], "image_order": row["image_order"],
                          "classification": row[name][measure]} for row in selected],
                        "classification", np.random.default_rng(joint.SEED))
                    for name in ARCHITECTURES
                },
                "cross_architecture": shared_events(selected, measure),
            }
            for measure in MEASURES
        }
        for group, selected in groups.items()
    }


def score(out):
    digest = verify_freeze(out)
    if sha(out / Path(__file__).name) != sha(Path(__file__)):
        raise ValueError("The comparator differs from its pre-outcome copy")
    digests, cells = input_links()
    protocol = read(out / "protocol.json")
    if protocol["cells"] != cells or protocol["input_freezes"] != digests:
        raise ValueError("The pre-outcome question and run links changed")
    runs = terminal_inputs(digests)
    outputs, files = source_outputs(runs)
    if set(outputs["glm"]) != {cell["glm_id"] for cell in cells}:
        raise ValueError("The GLM terminal report does not cover the frozen paired census")
    rows = [{**cell, **{name: classifications(outputs[name][cell[f"{name}_id"]], name, cell)
                       for name in ARCHITECTURES}} for cell in cells]
    result = out / "scoring"
    result.mkdir(exist_ok=False)
    path = result / "report.json"
    save(path, {"protocol_freeze_sha256": digest, "summary": summaries(rows), "rows": rows})
    save(result / "freeze.json", {"files": [pin(path) for path in (path, out / "freeze.json", *files)]})
    print(verify_freeze(result), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "score"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    (register if args.mode == "register" else score)(args.out.resolve())
