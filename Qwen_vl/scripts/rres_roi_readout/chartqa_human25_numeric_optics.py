"""Measure the preregistered ChartQA original direct-lookup numeric controls on CPU."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
from io import BytesIO
from pathlib import Path
from shutil import copy2

import numpy as np
from PIL import Image

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import chartqa_human25_numeric_trial as work
from scripts.rres_roi_readout import screenqa_native_connected_reserve_source as screen_source
from scripts.rres_roi_readout import screenqa_stratified_trial_optics as assay
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, rgb_sha


OCR, DIGIT, PRESENT = assay.optical.OCR, assay.digit, assay.optical.PRESENT
ARMS = DIGIT.ARMS
METHOD = (PRESENT.BLIND_METHOD + " Inspect the full source chart for any other visible occurrence of either boxed number, including a "
          "category label, year, axis tick, or alternate series. Accept only a directly printed, uniquely associated numeric value per "
          "original question. Do not read scale/tick labels as data values, estimate a value from a plotted position, or infer quantities "
          "using trends or arithmetic. Record visible chart topic. The reviewer receives no private author aliases or optical variants.")


def raw_number(field, words, image, reader):
    wanted = field["authored_answer"].strip()
    tokens = assay.optical.numeric_tokens(wanted)
    if len(tokens) != 1:
        raise ValueError("Expected a single printed number in the frozen original pair")
    candidate = sorted((word for word in words if OCR.trusted(wanted, word["ocr"])),
                       key=lambda w: (-w["ocr"]["mean_ctc_confidence"], tuple(w["source_box_xyxy"])))
    trace = {"registered_author_answer": field["authored_answer"], "confident_detector_candidates": candidate, "print_probes": []}
    for word in candidate:
        box = word["source_box_xyxy"]
        tight = OCR.witness.transcribe(*reader, image.crop(box))
        trace["print_probes"].append({"xyxy": box, "ocr": tight})
        if not OCR.trusted(wanted, tight):
            continue
        repeats = []
        for other in words:
            outer = other["source_box_xyxy"]
            if intersection_area(box, outer) or tokens[0] not in assay.optical.numeric_tokens(other["ocr"]["text"]):
                continue
            if not any(intersection_area(outer, duplicate["source_box_xyxy"]) for duplicate in repeats):
                repeats.append(other)
        return {**trace, "source_digit_xyxy": box, "printed": wanted, "source_reading": tight,
                "detected_different_source_locations": repeats, "status": "detected_repeat" if repeats else "exact_and_unique_in_probes"}
    trace["status"] = "native_detector_or_tight_OCR_not_exact_confident"
    trace["other_detected_spans_containing_number"] = [word for word in words
                                                   if tokens[0] in assay.optical.numeric_tokens(word["ocr"]["text"])]
    return trace


def measure_receiver(image, context, fit, offset, layout, target, reader, renderer):
    rasters, receipt, allowed = DIGIT.canvas(image, context, fit, offset, layout, reader, target["printed"], renderer)
    source = target["source_digit_xyxy"]
    projected = [coord * fit[k % 2] / image.size[k % 2] + offset[k % 2] for k, coord in enumerate(source)]
    context_box = OCR.tight_box(projected, (*offset, offset[0] + fit[0], offset[1] + fit[1]))
    context_read = OCR.witness.transcribe(*reader, context.crop(context_box))
    base, real, sham = (np.asarray(rasters[key], dtype=np.int16) for key in ARMS)
    x0, y0, x1, y1 = receipt["guard_xyxy"]
    support = np.zeros(base.shape[:2], dtype=bool)
    support[y0:y1, x0:x1] = True
    if (not allowed or np.any(real[~support] != base[~support]) or np.any(sham[~support] != base[~support])
            or len({x.shape for x in (base, real, sham)}) != 1):
        raise ValueError("Known digit support or native patch correspondence changed")
    return rasters, {**receipt, "allowed_local_patch_rows": allowed, "outside_guard_rgb_equal": True,
                     "whole_tight_box": context_box, "whole_ocr": context_read,
                     "whole_exact": OCR.exact(target["printed"], context_read),
                     "low_exact": OCR.exact(target["printed"], receipt["ocr"][ARMS[0]])}


def package_assets(out, registered, context, measured, audit):
    parent, stem = registered["parent"], Path(registered["image_name"]).stem
    base = DIGIT.native.view_spec(context, "whole_context", out / "images" / f"{stem}_whole.png", 16)
    views = [{arm: DIGIT.native.view_spec(raster, f"numeric_{i}", out / "images" / f"{stem}_{i}_{arm}.png", 16)
              for arm, raster in rasters.items()} for i, (rasters, _) in enumerate(measured)]
    assignments = []
    for i in range(2):
        for name, order in DIGIT.ORDERS.items():
            position = 72 * 4 + (14 * 4) * order.index(i)
            assignments.append({"selected_original_question_index": i, "original_question_indices": [0, 1], "order": name,
                                "allowed_visual_input_patch_rows": [position + row for row in measured[i][1]["allowed_local_patch_rows"]],
                                "guard_xyxy": measured[i][1]["guard_xyxy"],
                                "arms": {arm: [base, *(views[j][arm if i == j else ARMS[0]] for j in order)] for arm in ARMS}})
    return {"parent": parent, "fixed_visual_k": [72, 14, 14], "original_questions": registered["fields"],
            "shared_question_input_assignments": assignments, "original_source_file": audit["source_file"],
            "optical_stratum": audit["admission"]}


def run(out):
    prereg = verify_freeze(work.ROSTER)
    protocol = read(work.ROSTER / "protocol_and_roster.json")
    if (verify_freeze(work.author.OUTPUT) != work.OLD_SHA or len(protocol["selected"]) != 25
            or protocol["shard"] != str(work.author.SOURCE) or protocol["vlm_requests"] != 0):
        raise ValueError("Expected only the preregistered 25 author QA pairs")
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = work.author.compat_file_digest
    source = work.author.SOURCE
    pairset = {case["image_name"]: {field["source_row"]: field for field in case["fields"]} for case in protocol["selected"]}
    bound = work.author.load_payloads(source, pairset)
    identity_keys, historical, history_files, history = work.author.supply.intake.old_identities()
    _, chart_manifests = work.author.chart_exposures(historical)
    prior = work.author.OUTPUT / "report.json"
    for previous in read(prior)["physical_identity_checks"]:
        historical.add(previous["parent"], previous["identity"], str(prior))
    close = NearIndex()
    detector = work.author.locator.Locator()
    rec_model, rec_sources = OCR.model_files()
    reader = OCR.recognizer(rec_model)
    renderer = DIGIT.native.frozen_renderer()
    context_sizes = [(cols * 32, rows * 32) for cols, rows in work.CONTEXT_GRIDS]
    out.mkdir(exist_ok=False)
    for child in ("raw", "raw_author_png", "images", "review"):
        (out / child).mkdir()
    counts, audit, physical, readables, packages = Counter(registered_parents=25), [], [], [], []
    for registered in protocol["selected"]:
        name, parent = registered["image_name"], registered["parent"]
        record = {"parent": parent, "image_name": name, "filename_stratum": registered["filename_stratum"], "original_fields": registered["fields"]}
        audit.append(record)
        payload = bound[name]
        identity = visual_identity(payload)
        prior_matches = work.author.supply.intake.historical_match(
            {"parent": parent, "source_image_id": name, "source_url": ""}, identity, identity_keys, historical)
        internal = close.match(identity["dhash64"], identity["image_size"])
        record.update(decoded_fingerprints=identity, known_prior_matches=prior_matches, within_cohort_match=internal)
        if prior_matches or internal:
            record["admission"] = "known_or_in_draw_identity_excluded"
            counts[record["admission"]] += 1
            continue
        close.add(identity["dhash64"], identity["image_size"], parent)
        counts["identity_clear_native_images"] += 1
        with Image.open(BytesIO(payload)) as raw:
            image = raw.convert("RGB")
        filename = out / "raw_author_png" / name
        filename.write_bytes(payload)
        record["source_file"] = {"path": str(filename), "sha256": identity["image_sha256"], "rgb_sha256": rgb_sha(image), "wh": list(image.size)}
        cpu_words, all_words, native_tiles = screen_source.tiled_evidence(image, detector, reader)
        words = [*all_words, *native_tiles]
        targets = [raw_number(field, words, image, reader) for field in registered["fields"]]
        record.update(source_numeric_probes=targets, raw_full_ocr=all_words, raw_native_strips_ocr=native_tiles)
        if any("source_digit_xyxy" not in target for target in targets):
            record["admission"] = "both_original_printed_numbers_not_exact_confident_in_source"
            counts[record["admission"]] += 1
            continue
        counts["both_raw_printed_numbers_exact_confident"] += 1
        if (any(target["detected_different_source_locations"] for target in targets)
                or intersection_area(targets[0]["source_digit_xyxy"], targets[1]["source_digit_xyxy"])):
            record["admission"] = "number_repeated_or_original_regions_overlap"
            counts[record["admission"]] += 1
            continue
        counts["both_source_numbers_disjoint_and_no_detected_repeat"] += 1
        size, fit = assay.optical.CONNECTED.connected.band.fit_canvas(renderer, (0, 0, *image.size), context_sizes)
        context, offset = renderer.canvas(image, size, fit)
        layout = assay.paired_geometry(image, targets, words, renderer)
        fields = []
        for i, (field, target) in enumerate(zip(registered["fields"], targets, strict=True)):
            digit_box = target["source_digit_xyxy"]
            ids = f"{parent}/original/{i}"
            fields.append({"id": ids, "question": field["question"], "answers": [field["authored_answer"]],
                           "value": {"id": ids + "/number", "text": target["printed"], "bbox": assay.optical.previous.xywh(digit_box)},
                           "layout": layout[i] if layout else {"source_box": digit_box}})
        geometry = {"context_grid_hw": [size[1] // 32, size[0] // 32], "whole_fitted_wh": fit, "whole_origin_xy": offset}
        registration = (parent, name, str(source), identity, payload, cpu_words, fields, geometry,
                        {"source_rows": [field["source_row"] for field in registered["fields"]], "author_revision": protocol["author_release_revision"]})
        readables.append(registration)
        if not layout:
            record["admission"] = "no_two_clean_disjoint_14_token_digit_receivers"
            counts[record["admission"]] += 1
            continue
        measured = [measure_receiver(image, context, fit, offset, one, target, reader, renderer)
                    for one, target in zip(layout, targets, strict=True)]
        proofs = [entry[1] for entry in measured]
        record.update(receiver_geometry=layout, whole_context_geometry=geometry, receiver_optics=proofs)
        counts["registered_two_clean_native_digit_receivers"] += 1
        if not all(proof["true_exact_confident"] and not proof["sham_exact"] and proof["moved_energy_fraction"] >= .75 for proof in proofs):
            record["admission"] = "at_least_one_true_or_exact_dose_shuffle_OCR_gate_failed"
            counts[record["admission"]] += 1
            continue
        strict = all(not proof["whole_exact"] and not proof["low_exact"] for proof in proofs)
        record["admission"] = "strict_new_both_number_readability" if strict else "at_least_one_digit_already_readable"
        counts[record["admission"]] += 1
        counts["both_same_dose_numeric_controls_optically_passed"] += 1
        physical.append(registration)
        packages.append(package_assets(out, registered, context, measured, record))
    public = physical or readables
    _, pairs, packets = PRESENT.materialize(out, public)
    save(out / "review/pair_index.json", {"pairs": pairs})
    save(out / "review/method.json", {"instructions": METHOD, "source_split": "ChartQA human TRAIN"})
    save(out / "shared_exact_inputs.json", {"items": packages, "vlm_requests": 0})
    result = out / "report.json"
    save(result, {"counts": counts, "by_filename_stratum_and_status": {kind: dict(Counter(r["admission"] for r in audit if r["filename_stratum"] == kind))
                                                                        for kind in ("other", "two_col", "multi_col")},
                  "preregistered_roster_sha256": prereg, "candidate_attempts": audit, "history_scope": history,
                  "review_packet_scope": "optically eligible pairs" if physical else "source-only exact distinct numeric referrals, not eligible for QA" if public else "empty",
                  "blind_review_packets": packets, "fixed_visual_k": [72, 14, 14], "no_vlm_output_used": True, "vlm_requests": 0})
    author_copy = Path(copy2(__file__, out / Path(__file__).name))
    dependencies = {author_copy, work.ROSTER / "freeze.json", work.ROSTER / "protocol_and_roster.json", source, prior,
                    work.author.OUTPUT / "freeze.json", assay.optical.CONNECTED.connected.RENDERER, Path(detector.metadata["model_path"]),
                    Path(assay.__file__), Path(screen_source.__file__), Path(DIGIT.__file__), *rec_sources, *history_files, *chart_manifests}
    dependencies.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(dependencies)]})
    print("ChartQA fixed original numeric sources", dict(counts), "review pairs", len(pairs), verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=work.OUT)
    opts = cli.parse_args()
    run(opts.out.resolve())
