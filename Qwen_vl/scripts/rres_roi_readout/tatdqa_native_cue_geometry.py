"""Audit same-page native table-label supports without reading VLM outcomes."""

from argparse import ArgumentParser
from collections import defaultdict
import hashlib
from pathlib import Path
from shutil import copy2

from PIL import Image

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout.chartqa_field_ocr_reserve import compat_file_digest
from scripts.rres_roi_readout.field_context_intervention_run import project
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure


ROOT = ocr.ROOT
INTAKE = ROOT / "cpu_tatdqa_numeric_confirmation_intake_20261203"
RUN = ROOT / "tatdqa_selective_digit_confirmation_qwen3_20261203"
OUT = ROOT / "cpu_tatdqa_native_cue_geometry_20261203"
INTAKE_SHA = "a91c893349fc42becc94e895b2efcba3254f235012553b330a21f51d74e5a288"
RUN_SHA = "733b543255855705bca89ef000a4a2eb89039137bccc8faf92dc0fd452381b25"

# Each selector records the visible original label on the marked answer row or column.
ROW_LABELS = {
    "TN-2D94D4953ECC": (("Oleg Khaykin", "Gary Staley"), "role_distinct"),
    "TN-07D565CD7B62": (("Service cost", "Service cost"), "numeric_date_distinct_only"),
    "TN-507400BA0DD9": (("Receivables, net", "Contract Assets- Current"), "role_distinct"),
    "TN-1E77082843D2": (("Finance lease obligations", "Total"), "role_distinct"),
    "TN-CB77A15C1A41": (("Grocery", "Grocery"), "numeric_date_distinct_only"),
    "TN-17E5F5B5D4D7": (("Conventional Tankers", "Conventional Tankers"), "numeric_date_distinct_only"),
    "TN-9EFDC31F04A8": (("Deposits software and hardware", "Total revenue"), "still_requires_distinct_dates"),
    "TN-0DB4582D71EC": (("Adjusted EBITDA", "Adjusted EBITDA"), "numeric_date_distinct_only"),
    "TN-8E13990C6771": (("Malta", "U.S."), "role_distinct"),
    "TN-CAF37483D5B3": (("Balance at December", "Balance at December"), "numeric_date_distinct_only"),
    "TN-91C0A360E461": (("Total revenue", "Operating profit"), "still_requires_distinct_dates"),
}
HEADER_PARENT = "TN-8593EB2D6F34"
HEADER_LINES = (("Operating", "Leases"), ("Other", "Contractual", "Commitments"))
GUARD_MARGIN = 2
SCALES = (2.5, 2.25, 2.0, 1.75, 1.5, 1.25, 1.0)


def xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def selected_words(words, item, field_index):
    uid = item["blind_parent_id"]
    _, vy, _, vh = item["value"]["bbox"]
    if uid == HEADER_PARENT:
        lines = []
        low, high = ((680, 805), (830, 978))[field_index]
        for text in HEADER_LINES[field_index]:
            (word,) = [w for w in words if w["text"] == text and low < w["bbox"][0] < high
                       and 1260 < w["bbox"][1] < 1325]
            lines.append([word])
        return lines, "role_distinct", "column_header_multiline"
    labels, scope = ROW_LABELS[uid]
    tokens = labels[field_index].split()
    row = sorted((w for w in words if abs(w["bbox"][1] + w["bbox"][3] / 2 - vy - vh / 2) <= 9),
                 key=lambda w: w["bbox"][0])
    (match,) = [row[i:i + len(tokens)] for i in range(len(row))
                if [w["text"] for w in row[i:i + len(tokens)]] == tokens]
    return [match], scope, "same_answer_row"


def box_options(box, bounds, digits, other_words, alignment):
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    options = []
    previous = set()
    for scale in SCALES:
        new_w, new_h = round(width * scale), round(height * scale)
        left = x0 if alignment == "same_answer_row" else round((x0 + x1 - new_w) / 2)
        top = round((y0 + y1 - new_h) / 2)
        for dy in (0, -1, 1):
            donor = (left, top + dy, left + new_w, top + dy + new_h)
            support = union((box, donor))
            if donor in previous or intersection_area(support, bounds) != (support[2]-support[0])*(support[3]-support[1]):
                continue
            previous.add(donor)
            closure = lattice_closure(support, 16)
            if any(intersection_area(closure, digit) for digit in digits):
                continue
            if any(intersection_area(support, other) for other in other_words):
                continue
            options.append((scale, donor, support))
    return options


def inspect_line(line, boxes, numeric_projection, all_words, raw, low, reader, content, alignment, project_rect):
    label_ids = {word["id"] for word in line}
    expectation = " ".join(w["text"] for w in line)
    source = union([xyxy(w["bbox"]) for w in line])
    low_box = project_rect(source)
    crop = raw.crop(source)
    original = ocr.witness.transcribe(*reader, crop)
    at_low = ocr.witness.transcribe(*reader, low.crop(low_box))
    other_words = [boxes[w["id"]] for w in all_words if w["id"] not in label_ids]
    options = box_options(low_box, content, numeric_projection, other_words, alignment)
    tested = []
    for scale, donor, support in options:
        donor_image = crop.resize((donor[2] - donor[0], donor[3] - donor[1]), Image.Resampling.LANCZOS)
        reading = ocr.witness.transcribe(*reader, donor_image)
        tested.append({"scale_from_context_bbox": scale, "donor_context_xyxy": list(donor),
                       "same_support_xyxy": support, "support_16px_closure_xyxy": lattice_closure(support, 16),
                       "isolated_resized_native_donor_ocr": reading,
                       "isolated_resized_native_donor_exact_confident": ocr.trusted(expectation, reading)})
    return {"text": expectation, "official_word_ids": [w["id"] for w in line], "source_xyxy": source,
            "context_original_xyxy": low_box, "source_ocr": original, "context_original_ocr": at_low,
            "source_exact_confident": ocr.trusted(expectation, original),
            "context_original_exact_confident": ocr.trusted(expectation, at_low),
            "original_context_16px_digit_overlap": any(intersection_area(lattice_closure(low_box, 16), b)
                                                        for b in numeric_projection),
            "candidate_count": len(tested), "candidate_options": tested}


def joint_options(groups):
    picked = []
    for line in groups:
        candidates = [opt for opt in line["candidate_options"] if opt["isolated_resized_native_donor_exact_confident"]]
        chosen = next((opt for opt in candidates if all(not intersection_area(opt["same_support_xyxy"],
                                                                              earlier["same_support_xyxy"])
                                                         for earlier in picked)), None)
        if chosen is None:
            return []
        picked.append(chosen)
    return picked


def run(intake, source, out):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = compat_file_digest
    if verify_freeze(intake) != INTAKE_SHA or verify_freeze(source) != RUN_SHA or out.exists():
        raise ValueError("Expected immutable original geometry inputs and a new output directory")
    renderer = frozen_renderer()
    model, model_sources = ocr.model_files()
    reader = ocr.recognizer(model)
    contexts = {}
    for row in read(source / "manifest.json")["items"]:
        context = row["arms"]["anchor_low"]["views"][0]
        if contexts.setdefault(row["parent"], context) != context:
            raise ValueError("Different registered whole-page inputs within one parent")
    cohorts = defaultdict(list)
    for item in read(intake / "manifest.json")["items"]:
        if item["parent"] in contexts:
            cohorts[item["parent"]].append(item)
    if len(cohorts) != 12 or any(len(rows) != 2 for rows in cohorts.values()):
        raise ValueError("Expected exactly the twelve source-registered pairs")
    pages = []
    for parent, pair in cohorts.items():
        first, second = pair
        if first["official_ocr_words"] != second["official_ocr_words"] or first["raw"] != second["raw"]:
            raise ValueError("Pair source rasters or word registries differ")
        raw, low = read_rgb(first["raw"]), read_rgb(contexts[parent])
        fit = renderer.fitted_size(*raw.size, low.size)
        replay, offset = renderer.canvas(raw, low.size, fit)
        if replay.tobytes() != low.tobytes():
            raise ValueError("Exact registered context replay differs")
        bounds = [*offset, offset[0] + fit[0], offset[1] + fit[1]]

        def project_rect(rect, margin=0):
            return project(rect, raw.size, fit, offset, low.size, margin)

        words = first["official_ocr_words"]
        boxes = {w["id"]: project_rect(xyxy(w["bbox"])) for w in words}
        digit_words = [w for w in words if any(c.isdigit() for c in w["text"])]
        digit_ids = {w["id"] for w in digit_words}
        if any(item["value"]["id"] not in digit_ids for item in pair):
            raise ValueError("A registered answer digit was not in the digit guard inventory")
        numerals = [{"word_id": w["id"], "text": w["text"], "source_xyxy": xyxy(w["bbox"]),
                     "context_guard_xyxy": project_rect(xyxy(w["bbox"]), GUARD_MARGIN)} for w in digit_words]
        digit_boxes = [r["context_guard_xyxy"] for r in numerals]
        fields = []
        for index, item in enumerate(pair):
            lines, relation, alignment = selected_words(words, item, index)
            fields.append({"id": item["id"], "blind_id": item["blind_id"], "question": item["question"],
                           "value_annotation_id": item["value"]["id"], "semantics": relation,
                           "alignment": alignment, "lexical_lines": [inspect_line(line, boxes, digit_boxes, words,
                                                                                  raw, low, reader, bounds,
                                                                                  alignment, project_rect)
                                                                       for line in lines]})
        unique_lines = {tuple(line["source_xyxy"]): line for field in fields for line in field["lexical_lines"]}
        flat_lines = list(unique_lines.values())
        joint = joint_options(flat_lines)
        pages.append({"parent": parent, "blind_parent": first["blind_parent_id"], "source_document": first["source_document"],
                      "raw": first["raw"], "context": contexts[parent], "context_fitted_wh": fit,
                      "context_origin_xy": offset, "context_content_xyxy": bounds, "context_replay_exact": True,
                      "protected_xyxy": [r["source_xyxy"] for r in numerals], "all_annotated_digit_guards": numerals,
                      "fields": fields, "joint_nonoverlapping_donor_supports": joint})
    out.mkdir(exist_ok=False)
    report = out / "report.json"
    save(report, {"scope": "Exposed TAT-DQA TRAIN pages for physical development only. No VLM outcomes consulted.",
                  "intake_freeze_sha256": INTAKE_SHA, "input_run_freeze_sha256": RUN_SHA,
                  "digit_guard_definition": "All author OCR boxes containing any digit, projected with 2 pixels of margin. "
                                            "A candidate edit support's 16-pixel patch closure must avoid each guard.",
                  "candidate_scope": "Geometry and OCR on isolated native crops resized to candidate footprints. "
                                     "Table-rule and band preservation and OCR after rendering into context still need verification. "
                                     "Each semantic crop and its randomized residue control must use exactly the same support.",
                  "matching_scope": "The other registered OCR word boxes are held outside candidate pixel support. "
                                    "A margin may be needed for unannotated marks or printed lines. No end-to-end input claim.",
                  "counts": {"pages": len(pages),
                             "role_distinct": sum(p["fields"][0]["semantics"] == "role_distinct" for p in pages),
                             "requires_distinct_dates": sum(p["fields"][0]["semantics"] == "still_requires_distinct_dates" for p in pages),
                             "numeric_date_distinct_only": sum(p["fields"][0]["semantics"] == "numeric_date_distinct_only" for p in pages),
                             "joint_optical_geometry": sum(bool(p["joint_nonoverlapping_donor_supports"]) for p in pages),
                             "role_distinct_joint_optical_geometry": sum(bool(p["joint_nonoverlapping_donor_supports"])
                                                                         and p["fields"][0]["semantics"] == "role_distinct" for p in pages)},
                  "pages": pages})
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    paths = {report, snapshot, RENDERER, intake / "manifest.json", intake / "freeze.json",
             source / "manifest.json", source / "freeze.json", *model_sources}
    paths.update(Path(page[key]["path"]) for page in pages for key in ("raw", "context"))
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths)]})
    print(read(report)["counts"], verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--intake", type=Path, default=INTAKE)
    cli.add_argument("--source", type=Path, default=RUN)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    run(args.intake.resolve(strict=True), args.source.resolve(strict=True), args.out.resolve())
