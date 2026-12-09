"""Register and audit the paired InfoVQA author-question budget comparisons."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from shutil import copy2, copytree
from unittest.mock import patch

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_percentage_author_budget_controls as controls
from scripts.rres_roi_readout import infovqa_unasked_percentage_author_dose_qwen3_run as author
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = controls.ROOT / "paired_score"
RUNS = {"author": author.RUN, "whole": controls.ROOT / "whole", "neutral": controls.ROOT / "target_only"}
IDENTITY = ("parent", "original_question_id", "question", "prompt", "expected", "competitor")
WHOLE_POLICIES = ("whole_context70", "stock_whole_atmost86", "rres_native", "question_uniform118")
MARKERS = ("stock_whole_marked_target", "stock_whole_marked_competitor")
EXPECTED = {
    "author": {"qa": 72, "gate": 4},
    "whole": {"qa": 19, "gate": 4},
    "neutral": {"qa": 24, "gate": 4},
}
MATCHED_LAYOUT = (
    "image_grid_thw", "actual_visual_k", "input_ids_sha256", "cpu_mrope_position_ids_sha256",
    "visual_token_positions_sha256", "context_bf16_sha256",
)


def unique(rows, field):
    lookup = {row[field]: row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError(f"Duplicate {field} in a frozen request roster")
    return lookup


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def same_author(left, right):
    require(all(left[key] == right[key] for key in IDENTITY), "Author question or field identity differs")


def panels(runs):
    output = {}
    for key, root in runs.items():
        loader = author.panel if key == "author" else controls.panel
        freeze, stage, rows, proof, _ = loader(root)
        require(stage["expected_counts"] == EXPECTED[key] and stage["max_new_tokens"] == author.CAP,
                f"Wrong request counts or output cap for {key}")
        output[key] = (freeze, unique(rows, "id"), unique(proof["rows"], "id"))
    return output


def joins(sources, geometry):
    _, core, core_cpu = sources["author"]
    _, whole, whole_cpu = sources["whole"]
    _, neutral, neutral_cpu = sources["neutral"]
    canonical = unique([r for r in core.values()
                        if r["dose_eighths"] == 0 and r["image_order"] == "as_registered"], "parent")
    whole_groups = {parent: {} for parent in canonical}
    for item in whole.values():
        parent = item["parent"]
        same_author(item, canonical[parent])
        cpu = whole_cpu[item["id"]]["arms"][controls.ARM]
        source_geo = geometry["parents"][parent]["one_image_policies"]
        for rule in item["policies"]:
            name = rule["policy"]
            registered = source_geo[name]
            require(name not in whole_groups[parent] and item["id"] == registered["unique_qa_id"]
                    and cpu["actual_visual_k"] == item["actual_visual_k"] == registered["actual_visual_k"]
                    and cpu["image_grid_thw"] == registered["image_grid_thw"] and cpu["image_slots"] == 1,
                    f"Whole-view geometry or candidate identity differs at {name}")
            whole_groups[parent][name] = item["id"]
    require(len(whole_groups) == 4 and all(set(policies) == set(WHOLE_POLICIES + MARKERS)
                                          for policies in whole_groups.values()),
            "Whole roster must bind all six policies for every admitted parent")
    whole_budget = sorted(whole[rows["stock_whole_atmost86"]]["actual_visual_k"] for rows in whole_groups.values())
    require(whole_budget == [80, 80, 84, 85], "Wrong near-budget whole geometry")
    for parent, policies in whole_groups.items():
        near = whole_cpu[policies["stock_whole_atmost86"]]["arms"][controls.ARM]
        for name in MARKERS:
            marked = whole_cpu[policies[name]]["arms"][controls.ARM]
            require(all(near[key] == marked[key] for key in MATCHED_LAYOUT
                        if key != "context_bf16_sha256")
                    and near["packed_pixels_sha256"] != marked["packed_pixels_sha256"],
                    "Marked whole-image arm has mismatched padding, grid or prompt")
        anchor = canonical[parent]["arms"][author.LOW]["views"][0]
        require(whole[policies["whole_context70"]]["arms"][controls.ARM]["views"] == [anchor],
                "Single 70-token view differs from the original shared context")

    require(set(unique(neutral.values(), "reference_id")) == set(core), "Neutral roster must match all 24 core cells")
    cells = []
    for item in neutral.values():
        main = core[item["reference_id"]]
        same_author(item, main)
        same_author(main, canonical[main["parent"]])
        dose, order = main["dose_eighths"], main["image_order"]
        rival_slot = 2 if order == "as_registered" else 1
        target_slot = 3 - rival_slot
        require((item["dose_eighths"], item["image_order"], item["rival_slot_zero_based"]) == (dose, order, rival_slot)
                and item["unchanged_context_and_target_bf16"] and item["actual_visual_k"] == 86,
                "Neutral control changed the target dose, order, or realized budget")
        ref = core_cpu[main["id"]]["arms"][author.LOW]
        blank = neutral_cpu[item["id"]]["arms"][controls.ARM]
        view = item["arms"][controls.ARM]["views"]
        require(blank["image_slots"] == 3 and all(ref[key] == blank[key] for key in MATCHED_LAYOUT),
                "Core and neutral-crop layout or context BF16 differs")
        for arm in author.ARMS:
            actual = main["arms"][arm]["views"]
            require(view[0] == actual[0] and view[target_slot] == actual[target_slot]
                    and view[rival_slot]["rgb_sha256"] != actual[rival_slot]["rgb_sha256"]
                    and view[rival_slot]["wh"] == actual[rival_slot]["wh"],
                    "Neutral ablation must retain the exact shared context and target raster")
        cells.append({
            "parent": main["parent"], "original_question_id": main["original_question_id"],
            "question": main["question"], "expected": main["expected"], "competitor": main["competitor"],
            "dose_eighths": dose, "image_order": order,
            "core_qa_id": main["id"], "neutral_qa_id": item["id"],
            "whole_qa_ids": whole_groups[main["parent"]],
        })
    require(Counter((c["parent"], c["dose_eighths"], c["image_order"]) for c in cells)
            == Counter(product(canonical, author.LEVELS, author.ORDERS)),
            "Missing or repeated parent, target dose, and order")
    return cells, whole_groups


def register(out):
    require(not any((root / "requests.jsonl").exists() for root in RUNS.values()),
            "Register before any of the three comparison ledgers contains model output")
    sources = panels(RUNS)
    geometry_freeze = verify_freeze(controls.ROOT)
    geo_path = controls.ROOT / "geometry_receipt.json"
    geometry = read(geo_path)
    require(geometry["child_freeze_sha256"] == {
        "whole": sources["whole"][0], "target_only": sources["neutral"][0],
    } and geometry["source_author_freeze_sha256"] == sources["author"][0], "Geometry receipts refer to different runs")
    cells, whole_groups = joins(sources, geometry)
    out.mkdir(parents=True, exist_ok=False)
    config = out / "protocol.json"
    save(config, {
        "runs": {key: str(path) for key, path in RUNS.items()},
        "input_freezes": {key: source[0] for key, source in sources.items()},
        "expected_requests": EXPECTED,
        "geometry_receipt_sha256": sha(geo_path),
        "geometry_freeze_sha256": geometry_freeze,
        "author_cells": cells,
        "whole_policy_ids": whole_groups,
        "primary_rule": "Literal percent correctness. Bare decimal coefficient remains a separate sensitivity. Truncated, empty and unparsed answers remain in the denominator.",
        "neutral_scope": "At exactly 86 visual tokens, compare the original rival arms with a neutral eight-token rival slot. Keep each target dose and order separate and certify shared context and target input bytes.",
        "whole_scope": "Compare each stock whole policy in the as-registered order and each target dose. The whole view is observed once per parent and its reuse across doses supplies no new independent observations. The nearest unpadded whole has actual 80/80/85/84 tokens.",
        "marker_scope": "Target and rival marks are oracle cues in a separate comparison at the per-parent near-budget whole grid.",
        "aggregation": "Count parents as independent and report original order counts separately by dose. Aliased whole policies reuse the same unique request. No confidence interval is used with four parents.",
        "timing_scope": "Outputs support audited post-load worker wall time, including gates, request execution and writes, and actual generated-token counts. They contain no per-request latency, equal-length timing repetitions or measured end-to-end selector.",
        "model_outcomes_read_at_registration": 0,
    })
    snapshot = out / "snapshot"
    copytree(RUNS["whole"] / "snapshot", snapshot)
    path = snapshot / "Qwen_vl" / "scripts" / "rres_roi_readout" / Path(__file__).name
    copy2(__file__, path)
    inputs = {
        config, geo_path, controls.ROOT / "freeze.json",
        *(root / "freeze.json" for root in RUNS.values()),
        *(file for file in snapshot.rglob("*") if file.is_file()),
    }
    save(out / "freeze.json", {"files": [pin(file) for file in sorted(inputs)]})
    print(f"{verify_freeze(out)}: registered {len(cells)} linked cells and zero model outputs", flush=True)


def audited_results(runs, frozen):
    for key, root in runs.items():
        terminal = read(root / "status.json")
        require(terminal["stage"] == "complete" and terminal["counts"] == EXPECTED[key]
                and terminal["freeze_sha256"] == frozen[key],
                f"Wait for the complete frozen {key} run before reading any model ledger")
    results, audits = {}, {}
    for key, root in runs.items():
        loader = author.panel if key == "author" else controls.panel
        reference = author.LOW if key == "author" else controls.ARM
        with patch.object(author.WORKER.qwen3, "CAP", author.CAP):
            _, result, _, _, evidence = author.BASE.auditor.audit(
                root, panel_loader=loader, require_untruncated=False, layout_reference_arm=reference
            )
        require(evidence["run_freeze_sha256"] == frozen[key]
                and evidence["ledger_sha256"] == sha(root / "requests.jsonl")
                and evidence["counts"] == EXPECTED[key] and evidence["inference_gate_replays"] == 4
                and evidence["matched_cpu_stock_packs"] == sum(EXPECTED[key].values()),
                f"{key} terminal or GPU replays disagree with the frozen roster")
        audits[key] = evidence
        results[key] = result
    return results, audits


def scored(item, reply):
    target, rival = (author.percent(item[name]) for name in ("expected", "competitor"))
    return {
        "answer": reply["answer"], "realized_visual_k": reply["actual_visual_k"],
        "generated_tokens": reply["generated_tokens"],
        "classification": {
            "literal_percent": author.classify(reply, target, rival, False),
            "bare_percentage_sensitivity": author.classify(reply, target, rival, True),
        },
    }


def paired(reference, candidate, measure):
    pairs = [(a["classification"][measure], b["classification"][measure])
             for a, b in zip(reference, candidate, strict=True)]
    return {
        "n": len(pairs),
        "reference_correct": sum(a == "own" for a, _ in pairs),
        "candidate_correct": sum(b == "own" for _, b in pairs),
        "correct_to_incorrect": sum(a == "own" and b != "own" for a, b in pairs),
        "incorrect_to_correct": sum(a != "own" and b == "own" for a, b in pairs),
        "transitions": Counter(f"{a}->{b}" for a, b in pairs),
    }


def summaries(cells, whole):
    output = {}
    for measure in ("literal_percent", "bare_percentage_sensitivity"):
        groups = {}
        for dose, order in product(author.LEVELS, author.ORDERS):
            group = [cell for cell in cells if (cell["dose_eighths"], cell["image_order"]) == (dose, order)]
            arm_results = {name: [cell["core"][name] for cell in group] for name in author.ARMS}
            blank = [cell["neutral"] for cell in group]
            flips = [cell for cell in group if
                     cell["core"][author.LOW]["classification"][measure]
                     == cell["core"][author.SHAM]["classification"][measure] == "own"
                     and cell["core"][author.REAL]["classification"][measure] == "other_slot"]
            groups[f"{dose}/{order}"] = {
                "parents": len({cell["parent"] for cell in group}),
                "core_arm_counts": {key: Counter(r["classification"][measure] for r in values)
                                    for key, values in arm_results.items()},
                "real_rival_to_neutral": paired(arm_results[author.REAL], blank, measure),
                "low_rival_to_neutral": paired(arm_results[author.LOW], blank, measure),
                "strict_flip_neutral_dispositions": {cell["parent"]: cell["neutral"]["classification"][measure]
                                                      for cell in flips},
            }
            if order == "as_registered":
                groups[f"{dose}/{order}"]["whole_to_real_rival"] = {
                    name: paired([whole[cell["parent"]][name] for cell in group],
                                 arm_results[author.REAL], measure)
                    for name in WHOLE_POLICIES
                }
        output[measure] = {
            "by_target_dose_and_order": groups,
            "whole_assessed_once_per_parent": {name: Counter(rows[name]["classification"][measure]
                                                              for rows in whole.values()) for name in WHOLE_POLICIES},
            "oracle_marker_comparisons": {
                name: paired([rows["stock_whole_atmost86"] for rows in whole.values()],
                             [rows[name] for rows in whole.values()], measure) for name in MARKERS
            },
            "oracle_rival_mark_to_oracle_target_mark": paired(
                [rows[MARKERS[1]] for rows in whole.values()], [rows[MARKERS[0]] for rows in whole.values()], measure
            ),
        }
    return output


def score(out):
    target = out / "report.json"
    if target.exists():
        raise FileExistsError(target)
    comparison = verify_freeze(out)
    frozen_script = out / "snapshot" / "Qwen_vl" / "scripts" / "rres_roi_readout" / Path(__file__).name
    require(sha(__file__) == sha(frozen_script), "Score with the pre-outcome comparison code")
    protocol = read(out / "protocol.json")
    runs = {key: Path(path) for key, path in protocol["runs"].items()}
    results, audits = audited_results(runs, protocol["input_freezes"])
    whole, cells = {}, []
    for item in protocol["author_cells"]:
        if item["parent"] not in whole:
            whole[item["parent"]] = {
                name: {"request_id": uid, **scored(item, results["whole"][uid][controls.ARM])}
                for name, uid in item["whole_qa_ids"].items()
            }
        replies = results["author"][item["core_qa_id"]]
        cells.append({
            **item,
            "core": {arm: scored(item, replies[arm]) for arm in author.ARMS},
            "neutral": scored(item, results["neutral"][item["neutral_qa_id"]][controls.ARM]),
        })
    save(target, {
        "comparison_freeze_sha256": comparison, "audits": audits,
        "timing_scope": protocol["timing_scope"],
        "wall_seconds_after_load": {key: evidence["runtime_seconds"] for key, evidence in audits.items()},
        "summaries": summaries(cells, whole), "whole_by_parent": whole, "cells": cells,
    })
    evidence = [target, out / "freeze.json"]
    for root in runs.values():
        evidence.extend(root / name for name in ("requests.jsonl", "status.json", "runtime.json", "gpu_gates.json"))
    save(out / "result_freeze.json", {"files": [pin(path) for path in evidence]})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--register", action="store_true")
    actions.add_argument("--score", action="store_true")
    opts = parser.parse_args()
    (register if opts.register else score)(opts.output_dir.resolve())
