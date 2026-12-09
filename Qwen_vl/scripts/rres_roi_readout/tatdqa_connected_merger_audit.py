"""Freeze page-level analysis before reading the connected merger outcome ledger."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as stock_audit
from scripts.rres_roi_readout import tatdqa_connected_merger_qwen3_run as merger
from scripts.rres_roi_readout import tatdqa_native_connected_fields_qwen3_run as native
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.stroke_filter_prepare import pin


PLAN = merger.ROOT / "cpu_tatdqa_connected_merger_analysis_plan_20261203"
RUN_SHA = "f3aa024779ac8a6aa3091832cbc878d89bccd3770581c6931c14299b8eddacc3"
ORDINAL_SHA = "5fa35dde505155327de1250072c7b2c3cd47d154224207c0628196c793a089c6"
ORDINAL = native.TRANSCRIBE_RUN
ORDERS = ("target_crop_first", "target_crop_second")
CLASSES = ("correct", "other_field", "other", "incomplete")
CONTROLS = (merger.POST_SHAM, merger.POST_NUMERAL, merger.POST_REST)
FINGERPRINTS = ("consumed_streams_sha256", "deepstack_injections_sha256", "first_logits_sha256",
                "token_ids", "truncated")
POLICY = {
    "units": "Four previously seen independent source pages; two originally annotated field directions per page; two positions "
             "per direction. Page counting is the denominator for replication, and original question/order cells are paired.",
    "comparison": "Report all nine arms separately and exact competing printed values, correct original gold, other, and incomplete "
                  "using the original numeric normalizer and authored answers. Do not use outcome patterns for page selection.",
    "route": "A direction recruits only a descriptive witness if native low gives the exact competing field, actual real and true "
             "label-slot graft give exact original gold, and this precise transition appears in both crop orders. Count each page "
             "at most once and retain the full roster. Sham-label, numeral-slot, and remainder each have separate bidirectional "
             "controls. Incomplete controls are unknown; exact competing retention is reported separately from other completed errors.",
    "guards": "Compare frozen input numeral BF16 guard hashes; compare each learned loaded numeral slot group with its registered "
              "receiver/donor. Independent ordinal results apply only to stock physical rasters; graft ordinal readout was not run.",
    "endpoints": "Confirm exact pre/post label and all-local/actual-real fingerprints, including all four consumed streams, native "
                 "positions, logits, decoded IDs and cap status. The separately captured merger inputs can differ for pre versus post.",
    "claim_scope": "The slot intervention localizes where the existing visual encoder carried recoverable information for these pages. "
                   "It cannot estimate a population success rate, independent adequacy of one stream, or the first learning stage.",
}


def registered_inputs():
    digest, stage, items, cpu, _ = merger.panel(merger.RUN)
    ordinal_pin, _, ordinal, ordinal_cpu, _ = native.panel(ORDINAL)
    if digest != RUN_SHA or ordinal_pin != ORDINAL_SHA:
        raise ValueError("Frozen merger or independent ordinal source identity changed")
    paired, sources = defaultdict(list), {(x["parent"], x["image_order"]): x for x in ordinal}
    q_cpu = {row["id"]: row for row in cpu["rows"]}
    trans_cpu = {row["id"]: row["arms"] for row in ordinal_cpu["rows"]}
    for item in items:
        ref = sources[item["parent"], item["image_order"]]
        proof, transcribe = q_cpu[item["id"]], trans_cpu[ref["id"]]
        target = item["armed_field_order"].index(item["original_id"])
        if (item["id"] not in ref["original_qa_ids"] or ref["ordered_printed_values"][target] != item["printed_number"]
                or ref["ordered_printed_values"][1 - target] != item["other_printed"] or ref["arms"] != item["arms"]
                or any(proof["arms"][arm][key] != transcribe[arm][key] for arm in merger.ANCHORS for key in native.EXACT_VISUAL)
                or set(proof["allowed_label_patch_rows"]) & set(proof["protected_numeric_patch_rows"])
                or any(row // 4 not in item["slots"]["numeral"] for row in proof["protected_numeric_patch_rows"])):
            raise ValueError("The numeric guard, binding to actual stock ordinal prompt, or original printed numbers changed")
        paired[item["parent"], item["original_id"]].append({"id": item["id"], "image_order": item["image_order"],
                                                           "target_position": ORDERS[target], "ordinal_id": ref["id"],
                                                           "numeric_guard_bf16_sha256": proof["numeric_patch_bf16_sha256"],
                                                           "numeric_patch_rows": proof["protected_numeric_patch_rows"],
                                                           "label_patch_rows": proof["allowed_label_patch_rows"]})
    pages = defaultdict(list)
    by_id = {x["id"]: x for x in items}
    for (parent, original_id), group in paired.items():
        group.sort(key=lambda row: ORDERS.index(row["target_position"]))
        first, second = [by_id[row["id"]] for row in group]
        if ([row["target_position"] for row in group] != list(ORDERS)
                or first["armed_field_order"] != second["armed_field_order"][::-1]
                or any(first[name] != second[name] for name in ("question", "prompt", "answers", "printed_number", "other_printed"))):
            raise ValueError("Opposite crop orders must ask the same authentic question and select the same numeric roles")
        pages[parent].append({"original_id": original_id, "question": first["question"], "answers": first["answers"],
                              "printed_number": first["printed_number"], "other_printed": first["other_printed"], "views": group})
    if len(pages) != 4 or {len(p) for p in pages.values()} != {2} or len(paired) != 8:
        raise ValueError("Expected exactly four page blocks of two bidirectional questions")
    for pair in pages.values():
        if pair[0]["printed_number"] != pair[1]["other_printed"] or pair[1]["printed_number"] != pair[0]["other_printed"]:
            raise ValueError("Competing values must be the other authentic printed field on the same page")
    return stage, by_id, dict(pages)


def freeze(plan):
    stage, _, pages = registered_inputs()
    plan.mkdir(exist_ok=False)
    analysis = plan / "plan.json"
    save(analysis, {"policy": POLICY, "pages": pages, "registered_arms": stage["arms"], "run_freeze_sha256": RUN_SHA,
                    "ordinal_freeze_sha256": ORDINAL_SHA, "outcome_ledgers_read": False})
    snapshot = Path(copy2(__file__, plan / Path(__file__).name))
    paths = (analysis, snapshot, merger.RUN / "freeze.json", ORDINAL / "freeze.json",
             merger.RUN / "manifest.json", merger.RUN / "stage.json", merger.RUN / "processor.json",
             ORDINAL / "manifest.json", ORDINAL / "processor.json", Path(merger.__file__))
    save(plan / "freeze.json", {"files": [pin(path) for path in paths]})
    print("Page-block analysis pre-frozen", verify_freeze(plan), flush=True)


def ordinal_rows():
    items, qa, _, _, audit = stock_audit.audit(ORDINAL, panel_loader=native.panel,
                                               require_untruncated=False, layout_reference_arm=merger.LOW)
    results = {}
    for item in items:
        if not item["strict_two_numbers_only"]:
            continue
        row = qa[item["id"]]
        results[item["id"]] = {"ordered_printed_values": item["ordered_printed_values"], "image_order": item["image_order"],
                               "anchor_classes": {arm: "incomplete" if record["truncated"] or not record["answer"].strip()
                                                  else native.prior.transcription_class(item, record["answer"])
                                                  for arm, record in row.items()}}
    if len(results) != 8:
        raise ValueError("The independent numerical raster probe has a different strict roster")
    return results, audit


def directions(views):
    classes = [view["classes"] for view in views]
    route = {arm: all(row[merger.LOW] == "other_field" and row[arm] == "correct" for row in classes)
             for arm in merger.ARMS if arm != merger.LOW}
    native_and_label = route[merger.REAL] and route[merger.POST_LABEL]
    return {"exact_rival_to_gold_in_both_orders_by_arm": route, "native_and_label_route_in_both_orders": native_and_label,
            "route_with_completed_non_gold_controls_in_both_orders": native_and_label and all(
                row[arm] in {"other_field", "other"} for row in classes for arm in CONTROLS),
            "route_with_exact_rival_controls_in_both_orders": native_and_label and all(
                row[arm] == "other_field" for row in classes for arm in CONTROLS),
            "both_order_classes_equal_by_arm": {arm: classes[0][arm] == classes[1][arm] and classes[0][arm] != "incomplete"
                                               for arm in merger.ARMS}}


def viewed(item, planned, raw, prior, ordinal):
    uid = item["id"]
    family = {arm: raw["qa", uid, arm, None] for arm in merger.ARMS}
    classes = {}
    numeral_fingerprints = {}
    for arm, row in family.items():
        target = merger.physical_arm(arm) if arm in merger.ANCHORS else (
            merger.REAL if arm in {merger.POST_NUMERAL, merger.POST_FULL} else merger.LOW)
        group = row["graft"]["post_sha256_by_group"]["numeral"]
        if (group != family[target]["graft"]["post_sha256_by_group"]["numeral"] or len(group) != 4
                or len(row["consumed_streams_sha256"]) != 4
                or len(row["token_ids"]) != row["generated_tokens"]
                or row["generated_tokens"] != len(row["step_logits_sha256"])
                or not 0 < row["generated_tokens"] <= merger.stock.qwen3.CAP
                or row["first_logits_sha256"] != row["step_logits_sha256"][0]
                or row["final_cache_length"] != row["prefill_cache_length"] + row["generated_tokens"] - 1
                or row["prefill_cache_length_before"] != 0
                or row["prefill_position_ids_sha256"] != row["cpu_mrope_position_ids_sha256"]
                or row["rope_deltas_sha256"] != row["cpu_mrope_deltas_sha256"]):
            raise ValueError(f"Numeric slot, generation, or native position evidence changed at {uid}/{arm}")
        numeral_fingerprints[arm] = {"same_as_anchor": target, "four_streams": group}
        classes[arm] = ("incomplete" if row["truncated"] or not row["answer"].strip()
                        else merger.scoring.classify(item, row["answer"]))
    if classes != prior["classes"] or prior["exact_endpoints"] != merger.endpoints(family):
        raise ValueError("Supplemental scoring disagrees with the original frozen technical report")
    return {**planned, "classes": classes, "matched_physical_ordinal": ordinal[planned["ordinal_id"]],
            "post_merger_numeral_slots": numeral_fingerprints, "exact_endpoint_checks": prior["exact_endpoints"],
            "fingerprints": {arm: {name: row[name] for name in FINGERPRINTS} for arm, row in family.items()},
            "exact_outputs": {arm: {"text": row["answer"], "capped": row["truncated"]} for arm, row in family.items()},
            "low_rival_to_gold_by_arm": {arm: classes[merger.LOW] == "other_field" and outcome == "correct"
                                        for arm, outcome in classes.items()}}


def analyze(plan, output):
    digest = verify_freeze(plan)
    stage, items, expected = registered_inputs()
    registered = read(plan / "plan.json")
    if registered["pages"] != expected or registered["policy"] != POLICY:
        raise ValueError("Frozen analysis plan or page roster changed")
    status_path = merger.RUN / "status.json"
    terminal = read(status_path) if status_path.exists() else {"stage": "not_started"}
    if terminal["stage"] != "complete":
        print(f"Merger state {terminal['stage']}; no outcomes opened", flush=True)
        return
    outcome = merger.RUN / "analysis/report.json"
    if not outcome.exists():
        print("Merger inference completed; mandatory original technical report is still pending", flush=True)
        return
    ledger = merger.RUN / "requests.jsonl"
    standard = read(outcome)
    if (terminal["counts"] != stage["expected_counts"] or terminal["freeze_sha256"] != RUN_SHA
            or standard["counts"] != stage["expected_counts"] or standard["ledger_sha256"] != sha(ledger)):
        raise ValueError("Do not score a partial or differently frozen run")
    raw, prior = load_rows(ledger), {row["id"]: row for row in standard["rows"]}
    ordinal, ordinal_audit = ordinal_rows()
    if list(raw) != list(merger.schedule(list(items.values()))) or set(prior) != set(items):
        raise ValueError("The ledger is not exactly the registered full schedule")
    flat, pages = [], []
    for parent, pair in expected.items():
        group = []
        for direction in pair:
            views = [viewed(items[row["id"]], row, raw, prior[row["id"]], ordinal) for row in direction["views"]]
            flat.extend(views)
            group.append({**direction, "views": views, **directions(views)})
        pages.append({"parent": parent, "directions": group,
                      "native_and_label_directions_in_both_orders": sum(row["native_and_label_route_in_both_orders"] for row in group),
                      "strict_control_directions_in_both_orders": sum(
                          row["route_with_exact_rival_controls_in_both_orders"] for row in group)})
    if output.exists():
        raise FileExistsError(output)
    save(output, {"analysis_freeze_sha256": digest, "run_freeze_sha256": RUN_SHA, "ledger_sha256": sha(ledger),
                  "original_report_sha256": sha(outcome), "independent_page_denominator": 4,
                  "direction_denominator": 8, "question_order_denominator": 16, "policy": POLICY, "pages": pages,
                  "descriptive_question_order_counts": {arm: {label: sum(row["classes"][arm] == label for row in flat)
                                                              for label in CLASSES} for arm in merger.ARMS},
                  "page_counts_by_number_of_witness_directions": dict(Counter(row["native_and_label_directions_in_both_orders"]
                                                                            for row in pages)),
                  "ordinal_raster_scope": {"ledger_audit": ordinal_audit, "strict_rows": ordinal,
                                           "post_transplant_ordinal_test_has_not_been_run": True}})
    print(f"Complete page/direction/position audit {sha(output)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--output", type=Path)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--freeze-only", action="store_true")
    options.add_argument("--analyze-terminal", action="store_true")
    args = parser.parse_args()
    plan = args.plan.resolve()
    if args.freeze_only:
        freeze(plan)
    else:
        analyze(plan, (args.output or plan / "terminal_analysis.json").resolve())
