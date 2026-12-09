"""Test whether weaker whole-screen sampling separates two unchanged ScreenQA numeric roles."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copy2

from scripts.rres_keep_where.data import visual_identity
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import chartqa_human25_numeric_optics as stock
from scripts.rres_roi_readout import screenqa_stratified_trial as trial
from scripts.rres_roi_readout import screenqa_stratified_trial_optics as geometry
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb, rgb_sha


ROOT = trial.ROOT
DEV_HANDOFF = ROOT / "cpu_screenqa_validation32_digit_handoff_20261203"
DEV_BLIND = ROOT / "cpu_screenqa_validation32_digit_blind_20261203"
DEV_ROSTER = ROOT / "cpu_screenqa_context_budget_development_prereg_20261203"
DEV_OUT = ROOT / "cpu_screenqa_context_budget_development_optics_20261203"
TEST_ROSTER = ROOT / "cpu_screenqa_context_budget_test24_prereg_20261203"
TEST_ACQUIRED = ROOT / "cpu_screenqa_context_budget_test24_acquired_20261203"
TEST_OUT = ROOT / "cpu_screenqa_context_budget_test24_optics_20261203"
OPTICS = ROOT / "cpu_screenqa_validation32_digit_optics_20261203"
BLIND_SHA = "7e8b8d7b271aea1ea12ec9f8c324896dbda59a2ddca154ad38409d8c78236b4c"
HANDOFF_SHA = "221eb0a61df84166ce2e690bd8fbfc3e7bf5242fa4daa063f1f395374c52e1fe"
TEST_SEED = "screenqa-original-test24-distinct-app-context-reduction-20261203-v1"
# Keep both physical 14-token recipients fixed. These dimensions produce four distinct portrait effective rasters.
GRID = {46: (96, 192), 56: (128, 224), 68: (160, 256), 100: (192, 384)}
PRIORITY = (68, 56, 46)
MINIMUM_DEV_PARENTS = 2
QUOTA = {"horizontal": 8, "mixed": 8, "vertical": 8}
ARMS = stock.ARMS


def freeze_output(out, result, dependencies):
    files = {*dependencies, result, Path(copy2(__file__, out / Path(__file__).name))}
    files.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(files)]})
    return verify_freeze(out)


def register_development():
    if (verify_freeze(DEV_HANDOFF), verify_freeze(DEV_BLIND)) != (HANDOFF_SHA, BLIND_SHA):
        raise ValueError("The previously admitted ScreenQA source roster changed")
    review = read(DEV_BLIND / "merged_review.json")
    known = read(DEV_HANDOFF / "shared_exact_inputs.json")
    optics = verify_freeze(OPTICS)
    if review["intake_freeze_sha256"] != optics or known["optical_freeze_sha256"] != optics:
        raise ValueError("Expected the same public Blind roster and frozen original pixel controls")
    accepted = set(review["accepted_pairs"])
    parents = [item for item in known["items"] if item["blind_parent_id"] in accepted]
    if len(parents) != 6:
        raise ValueError("Expected all six independently source-admitted ScreenQA validation parents")
    DEV_ROSTER.mkdir(exist_ok=False)
    path = DEV_ROSTER / "protocol_and_roster.json"
    save(path, {"parents": [item["parent"] for item in parents], "blind_parent_ids": sorted(accepted),
                "development_exposure": "Previously evaluated validation inputs, roster fixed from independent source-only review. No model answers used in this experiment.",
                "operator": "Rerender exact original source to one fixed whole context per budget. Both original 14K local receivers retain physical source ROI, raster size and alignment; their unedited pixels are sampled only from that budget's reduced whole view.",
                "whole_context_dims_wh_by_total_visual_k": GRID, "local_visual_k": [14, 14],
                "budget_reason": "72+14+14 exactly replays stock. 40+14+14 yields a distinct sampled image from 28+14+14; 42 and 28 would both retain a roughly 126x224 effective source image on this cohort. 18+14+14 probes a visibly coarser context.",
                "three_arms_per_selected_digit": "Unedited, exact original-source numeric guard, and source residual shuffled within each native 16px patch. Keep other receiver and context unchanged in all three arms.",
                "control": "Both true digits exact trusted, both signed-dose shams wrong/empty, at least 75% energy relocated; preserve all RGB outside guards, full guard real-source patch matches 100K exactly.",
                "asymmetric_opportunity": "One selected true digit exact, its sham wrong with exact signed dose, while the other unedited digit is wrong/empty both in the low context and its low receiver. Keep the two original questions and both receiver orders.",
                "strict_pair": "Both directions meet the physical controls and both original numbers are wrong/empty in their own whole and local unedited probes. Source reading and official referents remain independently verified. OCR computes pixels-only transcriptions; a missing OCR value is not a claim about VLM accessibility.",
                "development_to_test": "Choose the highest tested lower total K with at least two strict parents on the full six-parent development panel. Priority 68, 56, 46; report all budgets. If none, report no selected test K, preserve no-outcome test roster without claiming optical admission.",
                "minimum_strict_parents_for_test_budget": MINIMUM_DEV_PARENTS, "test_budget_priority": PRIORITY,
                "ocr_references": "Pinned original printed targets and fixed prior PP-OCR recognition thresholds. No model questions or results generated or read.",
                "test_confirmatory_parent_target": 4, "vlm_requests": 0})
    result = freeze_output(DEV_ROSTER, path, {DEV_HANDOFF / "freeze.json", DEV_BLIND / "freeze.json", OPTICS / "freeze.json"})
    print("ScreenQA fixed development resolution prereg", result, flush=True)


def register_test():
    verify_freeze(DEV_ROSTER)
    verify_freeze(trial.stock.SUPPLY)
    verify_freeze(trial.stock.OUT)
    verify_freeze(trial.REG)
    entries = read(trial.stock.SUPPLY / "report.json")["candidate_pairs"]
    dead = {row["app_package"] for row in entries if row["previous_optical_screen"]}
    dead.update(row["app_package"] for row in read(trial.stock.OUT / "report.json")["pages"])
    dead.update(item["app_package"] for item in read(trial.REG / "protocol_and_roster.json")["selected"])
    index, aliases, authors, _, _ = trial.metadata("test")
    candidates = []
    for item in entries:
        if item["split"] != "test" or item["app_package"] in dead:
            continue
        sid, pair = item["screen_id"], item["pair"]
        dims = authors[sid, pair[0]["question"]]
        kind, dx, dy = trial.stratum(pair, (dims["image_width"], dims["image_height"]))
        seed_rank = sha256("/".join((TEST_SEED, kind, item["app_package"], str(sid), *(q["question"] for q in pair))).encode()).hexdigest()
        candidates.append({**item, "target_spatial_stratum": kind, "center_dx_fraction": dx, "center_dy_fraction": dy, "seed_rank": seed_rank})
    chosen, apps = [], set()
    for kind, limit in QUOTA.items():
        take = []
        for item in sorted((row for row in candidates if row["target_spatial_stratum"] == kind), key=lambda row: row["seed_rank"]):
            if item["app_package"] in apps:
                continue
            take.append(item)
            apps.add(item["app_package"])
            if len(take) == limit:
                break
        if len(take) != limit:
            raise ValueError(f"Unexposed ScreenQA TEST source has insufficient {kind} app packages")
        chosen.extend(take)
    TEST_ROSTER.mkdir(exist_ok=False)
    path = TEST_ROSTER / "protocol_and_roster.json"
    save(path, {"source_split": "test", "randomization_seed": TEST_SEED, "selected": chosen, "quota": QUOTA,
                "metadata_app_candidates_after_prior_exclusions": len({row["app_package"] for row in candidates}),
                "metadata_screens_after_prior_exclusions": len({row["screen_id"] for row in candidates}),
                "Scope": "All 24 original distinct test apps are fixed before development optical outcomes. Exclude app packages selected for any preceding source screen in either split. No replacement for missing assets, duplicate image identities, annotation mismatch or optics.",
                "source_confirmation": "Match both exact source question prompts, author numerator annotations, and both encoded original-resolution images from pinned RICO mirror. Platform cache JPEG is the recorded acquisition, not presumed identical to historical RICO TAR bytes.",
                "future_review": "Public unedited original screenshots and marked original number fields only, independent complete screenshot repeat check and both uniquely defined printed roles. At selected common budget, blind reviewer also inspects semantic role context independently of optical OCR and QA.",
                "budget_not_selected_using_test": True, "minimum_confirmatory_accepted_parent_count": 4, "vlm_requests": 0})
    result = freeze_output(TEST_ROSTER, path, {index, aliases, DEV_ROSTER / "freeze.json", trial.stock.SUPPLY / "freeze.json",
                                               trial.stock.OUT / "freeze.json", trial.REG / "freeze.json"})
    print("ScreenQA distinct app TEST prereg", QUOTA, result, flush=True)


def low_and_matched(context_k, image, layout, targets, renderer, reader):
    dims = GRID[context_k]
    fit = renderer.fitted_size(*image.size, dims)
    ctx, shift = renderer.canvas(image, dims, fit)
    edits = [stock.measure_receiver(image, ctx, fit, shift, roi, target, reader, renderer)
             for roi, target in zip(layout, targets, strict=True)]
    values = [details for _, details in edits]
    for index, value in enumerate(values):
        r = values[1 - index]
        value["disappeared_from_whole_and_local"] = not value["whole_exact"] and not value["low_exact"]
        value["exact_controls"] = value["true_exact_confident"] and not value["sham_exact"] and value["moved_energy_fraction"] >= .75
        value["opposite_unedited_digit_disappeared"] = not r["whole_exact"] and not r["low_exact"]
        value["asymmetric_opportunity"] = value["exact_controls"] and value["opposite_unedited_digit_disappeared"]
    return ctx, fit, shift, edits


def save_views(directory, context, edits, budget):
    directory.mkdir()
    base = stock.DIGIT.native.view_spec(context, "whole_context", directory / "context.png", 16)
    locals_ = [{arm: stock.DIGIT.native.view_spec(view, f"digit_{index}", directory / f"{index}_{arm}.png", 16)
                for arm, view in rasters.items()} for index, (rasters, _) in enumerate(edits)]
    cases = []
    for selected in range(2):
        for order_name, order in stock.DIGIT.ORDERS.items():
            start = 4 * (budget - 28 + 14 * order.index(selected))
            cases.append({"selected_original_question_index": selected, "order": order_name, "original_question_indices": [0, 1],
                          "allowed_visual_input_patch_rows": [start + i for i in edits[selected][1]["allowed_local_patch_rows"]],
                          "arms": {arm: [base, *(locals_[j][arm if j == selected else ARMS[0]] for j in order)] for arm in ARMS}})
    return cases


def summarize_budget(counts, edits):
    details = [x[1] for x in edits]
    counts["parents"] += 1
    counts["full_context_exact_numbers"] += sum(x["whole_exact"] for x in details)
    counts["low_local_exact_numbers"] += sum(x["low_exact"] for x in details)
    counts["both_whole_and_local_missing_numbers"] += sum(x["disappeared_from_whole_and_local"] for x in details)
    counts["true_exact_confident_repair_numbers"] += sum(x["true_exact_confident"] for x in details)
    counts["sham_still_exact_numbers"] += sum(x["sham_exact"] for x in details)
    counts["exact_control_directions"] += sum(x["exact_controls"] for x in details)
    counts["asymmetric_opportunity_directions"] += sum(x["asymmetric_opportunity"] for x in details)
    counts["parents_with_both_true_sham_gates"] += int(all(x["exact_controls"] for x in details))
    strict = all(x["exact_controls"] and x["disappeared_from_whole_and_local"] for x in details)
    counts["strict_both_directions_parents"] += int(strict)
    return strict


def run_development():
    reg = verify_freeze(DEV_ROSTER)
    protocol = read(DEV_ROSTER / "protocol_and_roster.json")
    catalog = {item["parent"]: item for item in read(DEV_HANDOFF / "shared_exact_inputs.json")["items"]}
    physical = {item["parent"]: item for item in read(OPTICS / "report.json")["candidate_attempts"]}
    model, dependencies = stock.OCR.model_files()
    reader = stock.OCR.recognizer(model)
    renderer = stock.DIGIT.native.frozen_renderer()
    DEV_OUT.mkdir(exist_ok=False)
    counts = {budget: Counter() for budget in GRID}
    results = []
    for parent in protocol["parents"]:
        info, original = physical[parent], catalog[parent]
        raw = read_rgb(original["raw"])
        targets = info["original_number_source_probes"]
        layout = info["receiver_layout"]
        leaf = parent.rsplit(":", 1)[-1]
        page = DEV_OUT / leaf
        page.mkdir()
        old_views = next(item["arms"] for item in original["shared_question_input_assignments"]
                         if item["selected_original_question_index"] == 0 and item["order"] == "as_registered")
        past_context_sha = old_views[ARMS[0]][0]["rgb_sha256"]
        restored = [[next(q["arms"][ARMS[1]][index + 1] for q in original["shared_question_input_assignments"]
                          if q["order"] == "as_registered" and q["selected_original_question_index"] == index)] for index in range(2)]
        budget_reports = {}
        for budget in GRID:
            context, fit, shift, edits = low_and_matched(budget, raw, layout, targets, renderer, reader)
            if budget == 100 and rgb_sha(context) != past_context_sha:
                raise ValueError("The registered 100-token whole context changed")
            for index, (rasters, detail) in enumerate(edits):
                exact_source = read_rgb(restored[index][0]).crop(tuple(detail["guard_xyxy"]))
                if rasters[ARMS[1]].crop(tuple(detail["guard_xyxy"])).tobytes() != exact_source.tobytes():
                    raise ValueError("The true receiver number guard no longer matches the original native source pixels")
                if budget == 100:
                    old = next(q["arms"] for q in original["shared_question_input_assignments"]
                               if q["order"] == "as_registered" and q["selected_original_question_index"] == index)
                    if any(rgb_sha(rasters[arm]) != old[arm][index + 1]["rgb_sha256"] for arm in ARMS):
                        raise ValueError("The exact three-arm original 100K raster replay failed")
            strict = summarize_budget(counts[budget], edits)
            budget_reports[budget] = {"context_fitted_wh": fit, "context_origin_xy": shift, "numeric_controls": [row[1] for row in edits],
                                      "strict_both_directions": strict, "shared_exact_inputs": save_views(page / str(budget), context, edits, budget)}
        if len({tuple(case["context_fitted_wh"]) for case in budget_reports.values()}) != len(GRID):
            raise ValueError("At least two named budgets unintentionally share the same effective native sampling resolution")
        results.append({"parent": parent, "registered_original_questions": original["original_questions"], "total_budget_readings": budget_reports})
    choice = next((b for b in PRIORITY if counts[b]["strict_both_directions_parents"] >= MINIMUM_DEV_PARENTS), None)
    report = DEV_OUT / "report.json"
    save(report, {"preregistered_sha256": reg, "counts_by_total_budget": counts, "development_parent_attempts": results,
                  "selected_test_total_budget": choice, "existing_100K_raster_arms_replayed": True,
                  "all_true_guards_match_100K_source_rgb": True, "held_question_and_receiver_geometry": True,
                  "project_model_outcome_reads": 0, "vlm_requests": 0})
    digest = freeze_output(DEV_OUT, report, {DEV_ROSTER / "freeze.json", DEV_HANDOFF / "freeze.json", OPTICS / "freeze.json",
                                            Path(stock.__file__), Path(geometry.__file__), *dependencies, stock.DIGIT.native.RENDERER})
    print("ScreenQA fixed development resolution optics", counts, "test budget", choice, digest, flush=True)


def acquire_test():
    trial.acquire(TEST_ROSTER, TEST_ACQUIRED, split="test", additional_identity_reports=((trial.ACQUIRED, "identity"),))


def run_test_optics():
    reg = verify_freeze(TEST_ROSTER)
    development = verify_freeze(DEV_OUT)
    acquisition = verify_freeze(TEST_ACQUIRED)
    source = read(TEST_ACQUIRED / "report.json")
    prereg = read(TEST_ROSTER / "protocol_and_roster.json")
    dev = read(DEV_OUT / "report.json")
    budget = dev["selected_test_total_budget"]
    if budget not in PRIORITY or source["preregistered_roster_sha256"] != reg or len(source["pages"]) != 24:
        raise ValueError("Expected the frozen 24 TEST apps and one budget selected on development only")
    if [row["screen_id"] for row in source["pages"]] != [row["screen_id"] for row in prereg["selected"]]:
        raise ValueError("The TEST acquisition substituted a prospectively registered screen")
    model, model_paths = stock.OCR.model_files()
    reader = stock.OCR.recognizer(model)
    renderer = stock.DIGIT.native.frozen_renderer()
    TEST_OUT.mkdir(exist_ok=False)
    for item in ("raw", "images", "review"):
        (TEST_OUT / item).mkdir()
    counts, measured, evidence = Counter(registered_original_test_apps=24), Counter(), []
    source_ready, true_qualified, strict_rows, low_images, inputs = [], [], [], {}, []
    for row in source["pages"]:
        parent = row["parent"]
        case = {"parent": parent, "screen_id": row["screen_id"], "app_package": row["app_package"],
                "target_spatial_stratum": row["target_spatial_stratum"]}
        evidence.append(case)
        status, image, targets, repeats, observations = geometry.source_set(row, reader)
        case.update(admission=status, raw_numeric_ocr=targets, raw_detected_duplicates=repeats)
        counts["source_confirmed"] += int(image is not None)
        if targets and all(target["source_exact_confident"] for target in targets):
            counts["both_numeric_source_ocr_exact_confident"] += 1
        if status != "source_gates_met":
            counts[status] += 1
            continue
        counts["no_detected_other_source_occurrence"] += 1
        layout = geometry.paired_geometry(image, targets, observations, renderer)
        official = row["registered_pair"]
        fields = []
        for i, (source_field, target) in enumerate(zip(official, targets, strict=True)):
            box = target["source_digit_xyxy"]
            fields.append({"id": f"{parent}/original/{i}", "question": source_field["question"], "answers": source_field["official_aliases"],
                           "value": {"text": target["printed"], "bbox": geometry.optical.previous.xywh(box)},
                           "layout": layout[i] if layout else {"source_box": box}})
        raster = BytesIO()
        image.save(raster, format="PNG")
        encoded = raster.getvalue()
        source_package = (parent, f"RICO/{row['screen_id']}", row["source_file"]["path"], visual_identity(encoded), encoded,
                          row["full_recognized_words"], fields, {"fixed_visual_k": [budget - 28, 14, 14]}, row["source_receipt"])
        source_ready.append(source_package)
        if not layout:
            case["admission"] = "no_two_clean_disjoint_14_token_digit_receivers"
            counts[case["admission"]] += 1
            continue
        context, fit, shift, edits = low_and_matched(budget, image, layout, targets, renderer, reader)
        strict = summarize_budget(measured, edits)
        case.update(total_visual_k=budget, context_fitted_wh=fit, context_origin_xy=shift,
                    controls=[edit[1] for edit in edits], receiver_layout=layout)
        case["admission"] = "strict_two_digits_missing_and_both_true_sham_gates" if strict else (
            "existing_readability_sensitivity_both_true_sham_gates" if all(e[1]["exact_controls"] for e in edits) else "failed_true_or_sham_optics")
        counts[case["admission"]] += 1
        if not all(x[1]["exact_controls"] for x in edits):
            continue
        true_qualified.append(source_package)
        if strict:
            strict_rows.append(source_package)
            outcomes = save_views(TEST_OUT / "images" / str(row["screen_id"]), context, edits, budget)
            low_images[parent] = outcomes[0]["arms"][ARMS[0]][0]
            inputs.append({"parent": parent, "fixed_visual_k": [budget - 28, 14, 14], "original_questions": fields,
                           "shared_exact_inputs": outcomes, "source": row["source_file"]})
    chosen = strict_rows or true_qualified or source_ready
    path = TEST_OUT / "review"
    material, pairs, packets = stock.PRESENT.materialize(TEST_OUT, chosen)
    save(path / "pair_index.json", {"pairs": pairs})
    save(path / "method.json", {"instructions": stock.PRESENT.BLIND_METHOD +
         " Check every visible portion of the original screenshot for a second printed occurrence of either numeric value. "
         "Determine whether both independently named semantic roles follow directly from the full unedited screenshot. "
         "Exclude arithmetic, world-knowledge-only or ambiguous prompts. Separately use the fixed low-context image if supplied to decide "
         "whether the field labels or referent cues remain recognizable without relying on the digits or any model output.", "source_split": "ScreenQA author TEST"})
    if low_images:
        check = path / "low_context"
        check.mkdir()
        preview = {}
        for entry in material:
            parent, blind = entry["parent"], entry["blind_parent_id"]
            if parent not in low_images or blind in preview:
                continue
            frozen = low_images[parent]
            source_img = Path(frozen["path"])
            preview[blind] = {"path": str(copy2(source_img, check / f"{blind}.png")), "sha256": frozen["sha256"],
                              "rgb_sha256": frozen["rgb_sha256"], "wh": frozen["wh"]}
        save(check / "views.json", {"images_by_blind_parent_id": preview, "context_visual_k": budget - 28,
                                    "instructions": "View only to mark whether both question-specific semantic references or role labels remain visible. "
                                                    "A resized inspection of the original low-context pixels is allowed. Do not score numbers here."})
    save(TEST_OUT / "registered_strict_shared_inputs.json", {"rows": inputs, "test_total_visual_k": budget, "model_requests": 0,
         "allocation_basis": "Development only, with one fixed budget on all TEST sources.", "independent_review_pending": True})
    report = TEST_OUT / "report.json"
    save(report, {"counts": counts, "registered_budget_counts": measured, "rows": evidence, "test_total_budget": budget,
                  "test_roster_freeze_sha256": reg, "test_acquisition_freeze_sha256": acquisition, "development_optics_freeze_sha256": development,
                  "blind_review_packet_scope": "strict both-digit optical candidates" if strict_rows else "optical sensitivity" if true_qualified else "source only",
                  "blind_packets": packets, "minimum_confirmatory_accepted_parent_count": prereg["minimum_confirmatory_accepted_parent_count"],
                  "test_model_output_accessed": False, "vlm_requests": 0})
    digest = freeze_output(TEST_OUT, report, {TEST_ROSTER / "freeze.json", TEST_ACQUIRED / "freeze.json", DEV_OUT / "freeze.json",
                                        Path(stock.__file__), Path(geometry.__file__), *model_paths, stock.DIGIT.native.RENDERER})
    print("ScreenQA TEST exact fixed optical screen", budget, counts, measured, digest, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--register", action="store_true")
    modes.add_argument("--development", action="store_true")
    modes.add_argument("--acquire-test", action="store_true")
    modes.add_argument("--screen-test", action="store_true")
    args = cli.parse_args()
    if args.register:
        register_development()
        register_test()
    elif args.development:
        run_development()
    elif args.acquire_test:
        acquire_test()
    else:
        run_test_optics()
