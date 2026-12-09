"""Freeze and measure independent optical ScreenQA validation trial arms."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from itertools import product
from math import ceil, floor
from pathlib import Path
import re
from shutil import copy2

from scripts.rres_keep_where.data import visual_identity
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import screenqa_native_connected_reserve_optics as optical
from scripts.rres_roi_readout import screenqa_stratified_trial as trial
from scripts.rres_roi_readout import selective_digit_context_run as digit
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb


REG = trial.ROOT / "cpu_screenqa_validation32_numeric_secondary_prereg_20261203"
ROLES = trial.ROOT / "cpu_screenqa_validation32_role_registration_20261203"
LABEL_OUT = trial.ROOT / "cpu_screenqa_validation32_label_optics_20261203"
DIGIT_OUT = trial.ROOT / "cpu_screenqa_validation32_digit_optics_20261203"
ROLE_STOP = set("what which how where does are was were have has there many value count total number shown mentioned "
                "currently given screen this that the for and app with text of on in is at by to an as".split())
ROLE_GEOMETRY = {"same_row_center_dy_height_multiple_max": 1.25, "same_row_gap_frame_width_max": .40,
                 "adjacent_col_center_dx_frame_width_max": .19, "adjacent_col_gap_frame_height_max": .09}
MARGINS = (.12, .18, .25, .33, .40), (.15, .25, .35, .50, .65)


def preregister(out):
    draw = verify_freeze(trial.REG)
    notes = {
        "scope": "Secondary numeric-only source feasibility on exactly the same registered 32 validation screens, using two original questions. Test remains untouched.",
        "input_assignment": "For each physical selected number and each of two opposite local orders, both original questions receive the same three exact visual inputs. "
                            "Only the original question changes. True or sham alters only the same selected number; whole context and the other crop remain constant. "
                            "No labels, question rewrites or answers are supplied to OCR. No VLM outputs or VLM transcription are used to choose original questions, screens or geometries.",
        "target": "Measure pooled optical admission, plus strict admission where the original receiver is wrong/empty for the selected numeral on both low local and whole context. "
                  "Low readable labels are allowed in this secondary audit. A low-readable selected number is retained in a separate optical sensitivity stratum.",
        "fixed_visual_k": [72, 14, 14], "local_canvas_options": optical.CONNECTED.connected.CANVASES[14],
        "local_padding_ratios": MARGINS, "rank": "First candidate by least summed source crop area, then stable coordinates, with full containment, disjoint from all detected other words, and both guarded & tight geometry valid. Never choose with OCR of manipulated arms.",
        "digit_guard_px": 4, "minimum_projected_side": digit.native.MIN_SIDE,
        "optical": "Author values exact in native OCR, distinct and no detected second location. In both receivers real exact at existing CTC thresholds, sham incorrect, "
                   "signed per-16px patch residual vectors exact, >=75% moved energy, unchanged pixels outside selected support.",
        "pending_quarantine": "Screen pairs passing optical gates require independent original-question role and full-screen repeat review before inclusion. Eligibility does not certify VLM access.",
        "draw_freeze_sha256": draw, "model_requests": 0, "outcomes_consulted": False,
    }
    out.mkdir(exist_ok=False)
    spec = out / "protocol.json"
    save(spec, notes)
    deps = [spec, trial.REG / "freeze.json", trial.REG / "protocol_and_roster.json"]
    save(out / "freeze.json", {"files": [pin(path) for path in deps]})
    print("Registered same-input numeric-only ScreenQA feasibility", verify_freeze(out), flush=True)


def terms(text):
    return set(re.findall(r"[^\W\d_]{3,}", text.casefold())) - ROLE_STOP


def center(box, axis):
    return (box[axis] + box[axis + 2]) / 2


def confidence(reading):
    return (reading["mean_ctc_confidence"] is not None and reading["mean_ctc_confidence"] >= optical.OCR.MEAN
            and reading["min_ctc_confidence"] >= optical.OCR.MIN)


def role_candidates(image, number, all_numbers, words, distinctive):
    chosen = []
    for word in words:
        box, reading = word["source_box_xyxy"], word["ocr"]
        text = reading["text"]
        hits = terms(text) & distinctive
        if (not hits or any(c.isdigit() for c in text) or not confidence(reading)
                or any(intersection_area(box, foil) for foil in all_numbers)):
            continue
        dx, dy = (abs(center(box, i) - center(number, i)) for i in (0, 1))
        gx, gy = (max(0, max(box[i], number[i]) - min(box[i + 2], number[i + 2])) for i in (0, 1))
        same_row = dy <= 1.25 * max(box[3] - box[1], number[3] - number[1]) and gx <= .40 * image.width
        adjacent_column = dx <= .19 * image.width and gy <= .09 * image.height
        if same_row or adjacent_column:
            distance = dx / image.width + dy / image.height
            chosen.append((distance, -len(hits), tuple(box), text, sorted(hits)))
    return min(chosen) if chosen else None


def source_candidates():
    source_pin = verify_freeze(trial.ACQUIRED)
    source = read(trial.ACQUIRED / "report.json")
    if source["preregistered_roster_sha256"] != verify_freeze(trial.REG) or len(source["pages"]) != 32:
        raise ValueError("Source acquisition changed the frozen validation draw")
    model, model_pins = optical.OCR.model_files()
    return source_pin, source["pages"], optical.OCR.recognizer(model), model_pins


def source_set(row, reader):
    if "source_file" not in row:
        return "no_admitted_source", None, [], [], []
    image = read_rgb(row["source_file"])
    targets, repeats = optical.positions(row, image, reader)
    words = [*row["full_detection"], *row["tiled_native_detection"]]
    if not all(target["source_exact_confident"] for target in targets):
        return "one_or_more_raw_numerals_not_exact_confident", image, targets, repeats, words
    return "detected_second_location_of_target_numeral" if repeats else "source_gates_met", image, targets, repeats, words


def roles(out):
    source_pin, rows, reader, model_pins = source_candidates()
    known_exclusions, registrations = {}, []
    for row in rows:
        sid = row["screen_id"]
        status, image, targets, _, words = source_set(row, reader)
        if status != "source_gates_met":
            known_exclusions[str(sid)] = status
            continue
        questions = [terms(f["question"]) for f in row["registered_pair"]]
        boxes = [x["source_digit_xyxy"] for x in targets]
        labels = [role_candidates(image, box, boxes, words, questions[i] - questions[1 - i]) for i, box in enumerate(boxes)]
        if any(label is None for label in labels) or labels[0][3].casefold() == labels[1][3].casefold() or intersection_area(labels[0][2], labels[1][2]):
            known_exclusions[str(sid)] = "two_distinct_close_original_role_lines_not_found"
            continue
        registrations.append({"screen_id": sid, "labels": [[{"text": label[3], "source_xyxy": label[2],
                                                               "own_exclusive_question_terms": label[4], "source_rank_distance": label[0]}]
                                                            for label in labels]})
    out.mkdir(exist_ok=False)
    result = out / "role_registration.json"
    save(result, {"source_freeze_sha256": source_pin, "role_geometry": registrations, "visible_additional_occurrences": {},
                  "known_exclusions": known_exclusions, "role_geometry_limits": ROLE_GEOMETRY, "role_stop_terms": sorted(ROLE_STOP),
                  "method": "Rule-based source-only exact lexical overlap with own vs other original question, confident detected original "
                            "nonnumeric lines near the first tight numeral, ranked by normalized proximity, then exact term count. "
                            "Original full-screen human confirmation of referents and numeric uniqueness is pending.", "vlm_requests": 0})
    files = [result, trial.ACQUIRED / "freeze.json", trial.REG / "freeze.json", *model_pins,
             Path(copy2(__file__, out / Path(__file__).name))]
    save(out / "freeze.json", {"files": [pin(path) for path in files]})
    print("ScreenQA source-only role registration", len(registrations), "/", len(rows), verify_freeze(out), flush=True)


def numeric_layouts(image, target, other_target, words, renderer):
    native = digit.native
    a, b, c, d = target["source_digit_xyxy"]
    width, height = c - a, d - b
    wanted = optical.numeric_tokens(target["printed"])
    rivals = [other_target["source_digit_xyxy"]]
    for observation in words:
        printed, box = observation["ocr"]["text"], observation["source_box_xyxy"]
        if not printed or (optical.numeric_tokens(printed) == wanted and intersection_area(box, target["source_digit_xyxy"])):
            continue
        rivals.append(box)
    found = []
    for padx, pady in product(*MARGINS):
        roi = (max(0, floor(a - width * padx)), max(0, floor(b - height * pady)),
               min(image.width, ceil(c + width * padx)), min(image.height, ceil(d + height * pady)))
        if any(intersection_area(roi, guard) for guard in rivals):
            continue
        size, fitted = optical.CONNECTED.connected.band.fit_canvas(renderer, roi, optical.CONNECTED.connected.CANVASES[14])
        origin = tuple((full - real) // 2 for full, real in zip(size, fitted, strict=True))
        content = (*origin, origin[0] + fitted[0], origin[1] + fitted[1])
        projected = native.project_box(target["source_digit_xyxy"], roi, fitted, origin)
        guard = native.integer_box(projected, margin=4)
        side = min(projected[2] - projected[0], projected[3] - projected[1])
        if side < native.MIN_SIDE or tuple(native.clip_box(guard, content)) != tuple(guard):
            continue
        found.append({"source_box": roi, "canvas_wh": size, "fitted_wh": fitted, "origin_xy": origin,
                      "content_xyxy": content, "projected_box": projected, "guard_xyxy": guard})
    return found


def paired_geometry(image, targets, words, renderer):
    # Resolve the physical receiver with source geometry only, before measuring any arm.
    areas = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    choices = product(*(numeric_layouts(image, targets[i], targets[1 - i], words, renderer) for i in range(2)))
    clean = [(first, second) for first, second in choices if not intersection_area(first["source_box"], second["source_box"])]
    return min(clean, key=lambda pair: (sum(areas(p["source_box"]) for p in pair), tuple(p["source_box"] for p in pair))) if clean else None


def measure_digits(out):
    from qwen_vl_utils import smart_resize

    numeric_pin = verify_freeze(REG)
    source_pin, rows, reader, model_pins = source_candidates()
    renderer = digit.native.frozen_renderer()
    present = optical.PRESENT
    out.mkdir(exist_ok=False)
    for leaf in ("raw", "images", "review"):
        (out / leaf).mkdir()
    counts = {kind: Counter() for kind in trial.STRATA}
    cases, chosen, assets = [], [], []
    for row in rows:
        tally = counts[row["target_spatial_stratum"]]
        tally["registered"] += 1
        status, image, targets, repeats, words = source_set(row, reader)
        case = {"parent": row["parent"], "screen_id": row["screen_id"], "app_package": row["app_package"],
                "target_spatial_stratum": row["target_spatial_stratum"], "admission": status,
                "original_number_source_probes": targets, "detected_source_repeats": repeats}
        cases.append(case)
        if image is not None:
            tally["source_rasters_screened"] += 1
        if targets and all(t["source_exact_confident"] for t in targets):
            tally["both_source_numerals_exact"] += 1
        if status != "source_gates_met":
            tally[status] += 1
            continue
        tally["no_detected_source_repeat"] += 1
        geometry = present.train.dataset.geometry(image.size, optical.previous.xywh(targets[0]["source_digit_xyxy"]), smart_resize, renderer)
        h, w = geometry["context_grid_hw"] if geometry else (0, 0)
        if h * w != 72:
            case["admission"] = "fixed_72_context_budget_unavailable"
            tally[case["admission"]] += 1
            continue
        layout = paired_geometry(image, targets, words, renderer)
        if layout is None:
            case["admission"] = "no_disjoint_clean_fixed_14_token_numeric_receiver_pair"
            tally[case["admission"]] += 1
            continue
        context_wh = w * 32, h * 32
        fit = renderer.fitted_size(*image.size, context_wh)
        context, offset = renderer.canvas(image, context_wh, fit)
        edited = [digit.canvas(image, context, fit, offset, loc, reader, target["printed"], renderer)
                  for loc, target in zip(layout, targets, strict=True)]
        receipt = []
        for (rasters, details, _), target in zip(edited, targets, strict=True):
            printed = target["printed"]
            projected = [coordinate * fit[i % 2] / image.size[i % 2] + offset[i % 2]
                         for i, coordinate in enumerate(target["source_digit_xyxy"])]
            context_box = optical.OCR.tight_box(projected, (*offset, offset[0] + fit[0], offset[1] + fit[1]))
            context_ocr = optical.OCR.witness.transcribe(*reader, context.crop(context_box))
            receipt.append({**details, "context_tight_ocr_xyxy": context_box, "context_ocr": context_ocr,
                            "context_exact": optical.OCR.exact(printed, context_ocr),
                            "low_exact": optical.OCR.exact(printed, details["ocr"][digit.ARMS[0]])})
        tally["both_numeric_receivers_measured"] += 1
        case.update(receiver_layout=layout, input_optical_receipts=receipt)
        usable = all(p["moved_energy_fraction"] >= .75 and p["true_exact_confident"] and not p["sham_exact"] for p in receipt)
        if not usable:
            case["admission"] = "real_or_sham_optics_failed"
            tally[case["admission"]] += 1
            continue
        tally["optical_pending_independent_review"] += 1
        stricter = all(not p["context_exact"] and not p["low_exact"] for p in receipt)
        case["admission"] = "strict_new_readability_pending_independent_review" if stricter else "existing_readability_sensitivity_pending_independent_review"
        tally[case["admission"]] += 1
        parent, sid = row["parent"], row["screen_id"]
        ctx = digit.native.view_spec(context, "whole_context", out / "images" / f"{sid}_context.png", 16)
        local = [{arm: digit.native.view_spec(variant, f"local_{i}", out / "images" / f"{sid}_{i}_{arm}.png", 16)
                  for arm, variant in variants.items()} for i, (variants, _, _) in enumerate(edited)]
        assignment = [{"selected_original_question_index": selected, "order": key, "original_question_indices": [0, 1],
                       "arms": {arm: [ctx, *(local[j][arm if j == selected else digit.ARMS[0]] for j in order)] for arm in digit.ARMS}}
                      for selected in range(2) for key, order in digit.ORDERS.items()]
        assets.append({"parent": parent, "original_questions": [field["question"] for field in row["registered_pair"]],
                       "fixed_visual_k": [72, 14, 14], "shared_question_input_assignments": assignment})
        fields = [{"id": f"{parent}/original/{i}", "question": field["question"], "answers": field["official_aliases"],
                   "value": {"text": target["printed"], "bbox": optical.previous.xywh(target["source_digit_xyxy"])}, "layout": loc}
                  for i, (field, target, loc) in enumerate(zip(row["registered_pair"], targets, layout, strict=True))]
        encoded = BytesIO()
        image.save(encoded, format="PNG")
        payload = encoded.getvalue()
        chosen.append((parent, f"RICO/{sid}", row["source_file"]["path"], visual_identity(payload), payload,
                       row["full_recognized_words"], fields, geometry, row["source_receipt"]))
    _, pairs, packets = present.materialize(out, chosen)
    save(out / "review/pair_index.json", {"pairs": pairs})
    save(out / "review/method.json", {"instructions": present.BLIND_METHOD +
         " Examine the original full-resolution screen for a second visually printed location of either target value. Report role names from the printed image."})
    save(out / "shared_exact_inputs.json", {"items": assets, "review_packets": packets, "vlm_requests": 0})
    total = sum(counts.values(), Counter())
    save(out / "report.json", {"counts": total, "counts_by_layout": counts, "candidate_attempts": cases,
          "numeric_definition_freeze_sha256": numeric_pin, "source_freeze_sha256": source_pin, "fixed_visual_k": [72, 14, 14],
          "visual_source_unique_review_pending": bool(pairs), "vlm_requests": 0, "outcomes_consulted": False})
    deps = {Path(copy2(__file__, out / Path(__file__).name)), trial.ACQUIRED / "freeze.json", REG / "freeze.json",
            optical.CONNECTED.connected.RENDERER, Path(digit.__file__), Path(optical.__file__), *model_pins}
    deps.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(deps)]})
    print("ScreenQA paired digit optical audit", dict(total), verify_freeze(out), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preregister", action="store_true")
    modes.add_argument("--register-roles", action="store_true")
    modes.add_argument("--measure-labels", action="store_true")
    modes.add_argument("--measure-digits", action="store_true")
    args = parser.parse_args()
    if args.preregister:
        preregister(REG)
    elif args.register_roles:
        roles(ROLES)
    elif args.measure_labels:
        verify_freeze(ROLES)
        optical.run(ROLES / "role_registration.json", LABEL_OUT, source_dir=trial.ACQUIRED)
    else:
        measure_digits(DIGIT_OUT)


if __name__ == "__main__":
    main()
