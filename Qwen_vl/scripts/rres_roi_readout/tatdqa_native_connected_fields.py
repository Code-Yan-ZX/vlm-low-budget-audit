"""Stage native label/value closeups and identify their optical failure boundaries."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path
from shutil import copy2

from PIL import Image
import numpy as np

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import infovqa_field_two_roi_label_swap as shuffle
from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as native
from scripts.rres_roi_readout import tatdqa_native_cue_band as band
from scripts.rres_roi_readout import tatdqa_native_cue_geometry as geometry
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure


OUT = geometry.ROOT / "cpu_tatdqa_native_connected_fields_20261203_v2"
BAND_SHA = "5e0afb35e071847a7e96c44ae148c815fd7779312fde80deb3fc4d88d5810d90"
K_CANDIDATES = (8, 12, 14, 16)
CANVASES = {**band.CANVASES, 14: [(448, 32), (224, 64), (64, 224), (32, 448)]}
PADDING = ((9, 5, 9, 5), (5, 3, 5, 3), (2, 1, 2, 1))
ARMS = ("low", "real", "sham")


def measure_candidate(page, field, numbers, raw, context, source_box, budget, renderer, reader):
    size, fit = band.fit_canvas(renderer, source_box, CANVASES[budget])
    pixels, low, origin, context_box = band.band_crop(raw, context, page, source_box, size, fit, renderer)
    extent = (source_box[2] - source_box[0], source_box[3] - source_box[1])
    content = [*origin, origin[0] + fit[0], origin[1] + fit[1]]

    def project(source, margin=0):
        shifted = [point - source_box[i % 2] for i, point in enumerate(source)]
        box = geometry.project(shifted, extent, fit, origin, size, margin)
        return band.protected_rect(box, content, (0, 0, 0, 0))

    labels = field["lexical_lines"]
    label_support = project(geometry.union([line["source_xyxy"] for line in labels]), margin=1)
    number = numbers[field["value_annotation_id"]]
    number_box = project(number["source_xyxy"])
    digit_support = project(number["source_xyxy"], margin=2)
    by_key = {key: project(value["source_xyxy"], margin=1) for key, value in numbers.items()
              if intersection_area(value["source_xyxy"], source_box)}
    possible_alternatives = [key for key in by_key if key != number["word_id"]]
    label_closure = lattice_closure(label_support, 16)
    overlap = [key for key, bbox in by_key.items() if intersection_area(label_closure, bbox)]
    receipt = {"source_box_xyxy": source_box, "canvas_wh": size, "fitted_wh": fit, "canvas_origin_xy": origin,
               "visual_k": budget, "projected_observed_source_box": context_box, "digit_xyxy": number_box,
               "digit_support_xyxy": digit_support, "label_support_xyxy": label_support,
               "label_16px_closure_xyxy": label_closure, "label_patch_overlapping_printed_digits": overlap,
               "other_printed_digits": [{"text": numbers[key]["text"], "source_xyxy": numbers[key]["source_xyxy"],
                                         "id": key, "bbox_xyxy": by_key[key]} for key in possible_alternatives]}
    if overlap or intersection_area(label_closure, digit_support):
        return {**receipt, "eligible": False, "reason": "label_native_patch_reaches_a_protected_digit"}, None

    def crop_index(box):
        x0, y0, x1, y1 = box
        return np.s_[y0:y1, x0:x1]

    true_source = np.asarray(pixels)
    base = np.array(low, copy=True)
    numberslice, labelslice = crop_index(digit_support), crop_index(label_support)
    base[numberslice] = true_source[numberslice]
    real = base.copy()
    real[labelslice] = true_source[labelslice]
    sham, dose = shuffle.matched_shuffle(Image.fromarray(base), Image.fromarray(real), label_support, patch=16)
    output = dict(zip(ARMS, (Image.fromarray(base), Image.fromarray(real), sham), strict=True))
    mutable = np.zeros(base.shape[:2], dtype=bool)
    mutable[labelslice] = True
    if any(np.any(np.asarray(image)[~mutable] != base[~mutable]) for image in output.values()):
        raise ValueError("A label variant altered other printed pixels")

    number_readings = {arm: ocr.witness.transcribe(*reader, image.crop(number_box)) for arm, image in output.items()}
    exact_number = all(ocr.trusted(number["text"], reading) for reading in number_readings.values())
    trace = []
    for line in labels:
        position = project(line["source_xyxy"])
        readings = {arm: ocr.witness.transcribe(*reader, image.crop(position)) for arm, image in output.items()}
        trace.append({"text": line["text"], "box_xyxy": position, "ocr": readings,
                      "real_exact_confident": ocr.trusted(line["text"], readings["real"]),
                      "control_exact": [arm for arm in ("low", "sham") if ocr.exact(line["text"], readings[arm])]})
    exact_real = all(line["real_exact_confident"] for line in trace)
    label_controls_ineligible = all(not line["control_exact"] for line in trace)
    same_dose = dose["moved_energy_fraction"] >= .75
    eligible = exact_number and exact_real and label_controls_ineligible and same_dose
    for record in receipt["other_printed_digits"]:
        if record["bbox_xyxy"][2] > record["bbox_xyxy"][0] and record["bbox_xyxy"][3] > record["bbox_xyxy"][1]:
            other = ocr.witness.transcribe(*reader, output["low"].crop(record["bbox_xyxy"]))
            record.update({"ocr": other, "exact_confident_readable_in_any_arm": ocr.trusted(record["text"], other)})
    digest = hashlib.sha256(base[numberslice].tobytes()).hexdigest()
    return {**receipt, "eligible": eligible, "all_arms_numeric_exact_confident": exact_number,
            "all_real_labels_exact_confident": exact_real, "all_low_and_sham_labels_not_exact": label_controls_ineligible,
            "local_digit_rgb_sha256_identical_all_arms": digest, "number_ocr": number_readings,
            "lexical_lines": trace, "same_support_sham": dose}, output


def field_candidates(page, field, numbers, aliases, raw, context, renderer, reader):
    connected_box = geometry.union([numbers[field["value_annotation_id"]]["source_xyxy"],
                                    *[line["source_xyxy"] for line in field["lexical_lines"]]])
    attempts, passed = {}, {}
    for budget in K_CANDIDATES:
        attempts[budget] = []
        for margins in PADDING:
            source_box = band.protected_rect(connected_box, (0, 0, *raw.size), margins)
            proof, rasters = measure_candidate(page, field, numbers, raw, context, source_box, budget, renderer, reader)
            attempts[budget].append({**proof, "padding_ltrb": margins})
            if proof["eligible"]:
                passed.setdefault(budget, (proof, rasters))
            if proof["eligible"] and not proof["other_printed_digits"]:
                passed[budget] = (proof, rasters)
                break
    return {"original_id": field["id"], "question": field["question"], "label_review_scope": field["alignment"],
            "printed_number": numbers[field["value_annotation_id"]]["text"], "old_answer_aliases": aliases,
            "budgets": attempts}, passed


def build(geometric, band_dir, out, requested_k):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = geometry.compat_file_digest
    if out.exists() or verify_freeze(geometric) != band.GEOMETRY_SHA or verify_freeze(band_dir) != BAND_SHA:
        raise ValueError("Expected the frozen five-page band cohort and a new output directory")
    foundation = read(geometric / "report.json")
    band_pages = read(band_dir / "report.json")
    selected = {p["parent"] for p in band_pages["pages"] if p["semantics"] == "role_distinct" and "staged_views" in p}
    if len(selected) != 5 or verify_freeze(geometry.INTAKE) != geometry.INTAKE_SHA:
        raise ValueError("The prior outcome-independent five-page roster changed")
    references = {item["id"]: item["answers"] for item in read(geometry.INTAKE / "manifest.json")["items"]}
    renderer = frozen_renderer()
    model, model_sources = ocr.model_files()
    reader = ocr.recognizer(model)
    report_pages, staged = [], {}
    for page in foundation["pages"]:
        if page["parent"] not in selected:
            continue
        raw, context = read_rgb(page["raw"]), read_rgb(page["context"])
        numbers = {x["word_id"]: x for x in page["all_annotated_digit_guards"]}
        audited = [field_candidates(page, f, numbers, references[f["id"]], raw, context, renderer, reader)
                   for f in page["fields"]]
        fields = [record for record, _ in audited]
        by_budget = {k: [pairs[k] for _, pairs in audited] for k in K_CANDIDATES if all(k in x for _, x in audited)}
        staged[page["parent"]] = by_budget
        complete = {k: {"any_extra_numeric_overlap": any(proof["other_printed_digits"] for proof, _ in pair),
                        "any_extra_numeric_readable": any(num.get("exact_confident_readable_in_any_arm")
                                                          for proof, _ in pair for num in proof["other_printed_digits"])}
                    for k, pair in by_budget.items()}
        report_pages.append({"parent": page["parent"], "blind_parent": page["blind_parent"], "source_document": page["source_document"],
                             "original_context": page["context"], "fields": fields, "both_fields_qualify": complete})
    available = {k: {"optical": [row["blind_parent"] for row in report_pages if k in row["both_fields_qualify"]],
                     "strict_no_more_printed_numbers": [row["blind_parent"] for row in report_pages
                                                        if k in row["both_fields_qualify"] and
                                                        not row["both_fields_qualify"][k]["any_extra_numeric_overlap"]]}
                 for k in K_CANDIDATES}
    budget = requested_k or max(K_CANDIDATES, key=lambda k: (len(available[k]["strict_no_more_printed_numbers"]), -k))
    out.mkdir(exist_ok=False)
    pngs = out / "images"
    pngs.mkdir()
    assets, runner_rows = [], []
    for row in report_pages:
        if row["blind_parent"] not in available[budget]["optical"]:
            continue
        candidates = staged[row["parent"]][budget]
        views = []
        for index, (proof, rasters) in enumerate(candidates):
            uid = row["blind_parent"]
            specs = {name: native.view_spec(image, f"native_label_value_{index}", pngs / f"{uid}_{index}_{name}.png", 16)
                     for name, image in rasters.items()}
            views.append({"original_id": row["fields"][index]["original_id"], "arms": specs,
                          "label_support_xyxy": proof["label_support_xyxy"], "numeric_keep_xyxy": proof["digit_support_xyxy"]})
            assets.extend(Path(spec["path"]) for spec in specs.values())
        runner_rows.append({"parent": row["parent"], "context": row["original_context"], "fields": views,
                            "no_extra_printed_numbers": row["blind_parent"] in available[budget]["strict_no_more_printed_numbers"]})
    optical, manifest = out / "report.json", out / "views.json"
    save(optical, {"scope": "All five exposed pages in the prior native label-band study, without model outcomes.",
                   "native_band_freeze_sha256": BAND_SHA, "source_geometry_freeze_sha256": band.GEOMETRY_SHA,
                   "design": "Original contiguous page rectangle joins the source label and target. Observed-page crop is the base. "
                             "The exact same original numeric source pixels and other printed pixels are present in each arm.",
                   "qualification": "Both original digits exact confidence gate in all arms. Both original label phrases meet the optical gate in real only. "
                                    "Exact per-patch signed RGB residual sham with ≥75% moved energy. Label supports avoid all protected numeral patches. "
                                    "Primary packages additionally have no other annotated numeral in either contiguous source crop.",
                   "selected_local_k_per_roi": budget, "eligible_per_k": available, "pages": report_pages,
                   "budget_choice": "Match original 98 total visual tokens" if requested_k == 14 else "Requested or smallest common eligible budget"})
    save(manifest, {"local_visual_k": [budget, budget], "prior_context_visual_k": 70, "expected_total_visual_k": 70 + 2 * budget,
                    "source_blind_parents": len(report_pages), "qualified_parents": len(runner_rows),
                    "strict_parents": sum(row["no_extra_printed_numbers"] for row in runner_rows),
                    "items": runner_rows, "vlm_requests": 0})
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    paths = (snapshot, optical, manifest, band_dir / "freeze.json", band_dir / "report.json", geometric / "report.json",
             geometric / "freeze.json", geometry.INTAKE / "manifest.json", geometry.INTAKE / "freeze.json",
             RENDERER, *model_sources, *assets)
    save(out / "freeze.json", {"files": [pin(file) for file in paths]})
    print("Native connected label/value CPU", available, budget, verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--geometry", type=Path, default=geometry.OUT)
    cli.add_argument("--band", type=Path, default=band.OUT)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--local-k", choices=K_CANDIDATES, type=int, default=14)
    args = cli.parse_args()
    build(args.geometry.resolve(strict=True), args.band.resolve(strict=True), args.out.resolve(), args.local_k)
