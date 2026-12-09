"""Stage a fixed-token native label-band view for TAT-DQA development."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path
from shutil import copy2

from PIL import Image
import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import infovqa_field_two_roi_label_swap as shuffle
from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as native
from scripts.rres_roi_readout import tatdqa_native_cue_geometry as geometry
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb


OUT = geometry.ROOT / "cpu_tatdqa_native_cue_band_20261203"
GEOMETRY_SHA = "fbebe9d4db94e5873f3c7e2a8d00de4f82cd684992d17e5a18acb0458a93a573"
# The same one-view token budgets are tried in order, with one shape chosen by aspect only.
CANVASES = {
    8: [(256, 32), (128, 64), (64, 128)],
    12: [(384, 32), (192, 64), (128, 96), (96, 128)],
    16: [(512, 32), (256, 64), (128, 128)],
}


def protected_rect(region, bounds, padding):
    return [max(bounds[0], region[0] - padding[0]), max(bounds[1], region[1] - padding[1]),
            min(bounds[2], region[2] + padding[2]), min(bounds[3], region[3] + padding[3])]


def source_band(page):
    lexical_boxes = [line["source_xyxy"] for field in page["fields"] for line in field["lexical_lines"]]
    bbox = geometry.union(lexical_boxes)
    full = (0, 0, *page["raw"]["wh"])
    position = page["fields"][0]["alignment"]
    margins = ((22, 10, 58, 14), (16, 7, 29, 7), (6, 4, 11, 5)) if position == "same_answer_row" else (
        (24, 6, 25, 17), (15, 4, 17, 10), (6, 3, 9, 7))
    for padding in margins:
        region = protected_rect(bbox, full, padding)
        if not any(intersection_area(region, num) for num in page["protected_xyxy"]):
            return region, padding
    return None, None


def fit_canvas(renderer, region, candidates):
    width, height = region[2] - region[0], region[3] - region[1]
    options = [(canvas, renderer.fitted_size(width, height, canvas)) for canvas in candidates]
    return max(options, key=lambda option: option[1][0] * option[1][1])


def band_crop(raw, low, page, box, canvas, fit, renderer):
    low_fit = page["context_fitted_wh"]
    low_offset = page["context_origin_xy"]
    projection = [coord * low_fit[k % 2] / raw.size[k % 2] + low_offset[k % 2] for k, coord in enumerate(box)]
    source, source_origin = renderer.canvas(raw, canvas, fit, box=box)
    existing, existing_origin = renderer.canvas(low, canvas, fit, box=projection)
    if source_origin != existing_origin:
        raise ValueError("The source and observed crops use different placements")
    return source, existing, source_origin, projection


def check_band(page, source_box, budget, raw, low, selected, renderer, reader):
    size, fit = fit_canvas(renderer, source_box, CANVASES[budget])
    donor, base, origin, actual_low_source = band_crop(raw, low, page, source_box, size, fit, renderer)
    width, height = source_box[2] - source_box[0], source_box[3] - source_box[1]
    bounds = [*origin, origin[0] + fit[0], origin[1] + fit[1]]

    def project(raw_box, margin=0):
        local = [coord - source_box[k % 2] for k, coord in enumerate(raw_box)]
        return geometry.project(local, (width, height), fit, origin, size, margin)

    low_pixels, donor_pixels = np.asarray(base), np.asarray(donor)
    real, sham = low_pixels.copy(), low_pixels.copy()
    mask = np.zeros(low_pixels.shape[:2], dtype=bool)
    cue_rects, lines = [], []
    for field in page["fields"]:
        field_lines = field["lexical_lines"]
        box = geometry.union([line["source_xyxy"] for line in field_lines])
        expanded = project(box, margin=1)
        support = protected_rect(expanded, bounds, (0, 0, 0, 0))
        x0, y0, x1, y1 = support
        select = np.s_[y0:y1, x0:x1]
        if mask[select].any():
            return {"eligible": False, "reason": "cue_supports_overlap", "visual_k": budget, "canvas_wh": size}, None
        mask[select] = True
        real[select] = donor_pixels[select]
        isolated = low_pixels.copy()
        isolated[select] = donor_pixels[select]
        control, dose = shuffle.matched_shuffle(base, Image.fromarray(isolated), support, patch=16)
        sham[select] = np.asarray(control)[select]
        value = selected[field["value_annotation_id"]]["source_xyxy"]
        cue_rects.append({"original_id": field["id"], "native_field_support": box, "band_support_xyxy": support,
                          "same_row_or_column_anchor": field["alignment"],
                          "corresponding_numeric_source_box": value, "sham_dose": dose})
        for line in field_lines:
            lines.append((field["id"], line["text"], project(line["source_xyxy"])))
    if any(np.any(arm[~mask] != low_pixels[~mask]) for arm in (real, sham)):
        raise ValueError("A cue arm altered unchanged band structure")
    variants = {"low": base, "real": Image.fromarray(real), "sham": Image.fromarray(sham)}
    measurements = []
    for uid, expected, rect in lines:
        readings = {arm: ocr.witness.transcribe(*reader, image.crop(rect)) for arm, image in variants.items()}
        measurements.append({"original_id": uid, "text": expected, "bbox_xyxy": rect, "ocr": readings,
                             "real_exact_confident": ocr.trusted(expected, readings["real"]),
                             "low_exact": ocr.exact(expected, readings["low"]),
                             "sham_exact": ocr.exact(expected, readings["sham"])})
    clean = all(x["real_exact_confident"] and not x["low_exact"] and not x["sham_exact"] for x in measurements)
    moved = all(x["sham_dose"]["moved_energy_fraction"] >= .75 for x in cue_rects)
    return {"eligible": clean and moved, "visual_k": budget, "canvas_wh": size, "fitted_wh": fit,
            "origin_xy": origin, "real_content_bbox_xyxy": bounds, "observed_context_source_box": actual_low_source,
            "unchanged_band_pixels": int(mask.size - mask.sum()), "cue_regions": cue_rects, "cue_lines": measurements}, variants


def closeup_alternative(page, selected, renderer):
    options = []
    for field in page["fields"]:
        value = selected[field["value_annotation_id"]]
        region = geometry.union([value["source_xyxy"], *[line["source_xyxy"] for line in field["lexical_lines"]]])
        rival_numbers = [number["word_id"] for number in page["all_annotated_digit_guards"]
                         if number["word_id"] != value["word_id"] and intersection_area(number["source_xyxy"], region)]
        candidates = []
        for k, group in CANVASES.items():
            size, fit = fit_canvas(renderer, region, group)
            scale = fit[1] / (region[3] - region[1])
            heights = [round(scale * (box[3] - box[1]), 2) for box in
                       [value["source_xyxy"], *[line["source_xyxy"] for line in field["lexical_lines"]]]]
            candidates.append({"visual_k_per_crop": k, "canvas_wh": size, "fitted_wh": fit,
                               "projected_value_and_label_bbox_heights": heights})
        options.append({"original_id": field["id"], "source_box_xyxy": region,
                        "extra_visible_numeric_annotation_ids": rival_numbers, "joint_crop_options": candidates})
    return options


def run(geometric, source, out):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = geometry.compat_file_digest
    if (verify_freeze(geometric) != GEOMETRY_SHA or verify_freeze(source) != geometry.RUN_SHA
            or out.exists()):
        raise ValueError("Expected frozen geometry, stock inputs, and a new output directory")
    renderer = frozen_renderer()
    model, model_sources = ocr.model_files()
    reader = ocr.recognizer(model)
    pages = []
    available = {}
    for page in read(geometric / "report.json")["pages"]:
        numbers = {x["word_id"]: x for x in page["all_annotated_digit_guards"]}
        semantics = page["fields"][0]["semantics"]
        row = {"parent": page["parent"], "blind_parent": page["blind_parent"], "semantics": semantics,
               "source_document": page["source_document"], "raw": page["raw"], "original_context": page["context"],
               "combined_source_value_label_alternative": closeup_alternative(page, numbers, renderer), "bands": []}
        pages.append(row)
        if semantics == "numeric_date_distinct_only":
            row["exclusion"] = "role cues are protected original numeric dates"
            continue
        source_box, padding = source_band(page)
        row.update({"source_band_xyxy": source_box, "source_band_ltrb_padding": padding})
        if source_box is None:
            row["exclusion"] = "no registered original label band with no annotated numeric intersection"
            continue
        raw, low = read_rgb(page["raw"]), read_rgb(page["context"])
        for budget in CANVASES:
            record, variants = check_band(page, source_box, budget, raw, low, numbers, renderer, reader)
            row["bands"].append(record)
            if record["eligible"]:
                available.setdefault(budget, {})[page["blind_parent"]] = variants
    full_pages = {r["blind_parent"] for r in pages if r["semantics"] == "role_distinct"}
    chosen_budget = max(CANVASES, key=lambda k: (len(full_pages.intersection(available.get(k, {}))), -k))
    out.mkdir(exist_ok=False)
    images = out / "images"
    images.mkdir()
    physical = []
    for row in pages:
        choices = available.get(chosen_budget, {}).get(row["blind_parent"])
        if choices is None:
            continue
        spec = {key: native.view_spec(raster, "native_label_band", images / f"{row['blind_parent']}_{key}.png", 16)
                for key, raster in choices.items()}
        row["staged_views"] = spec
        physical.extend(Path(x["path"]) for x in spec.values())
    original = read(source / "manifest.json")
    qualified = {r["parent"]: r for r in pages if "staged_views" in r and r["semantics"] == "role_distinct"}
    requests = []
    for old in original["items"]:
        if old["parent"] in qualified:
            row = qualified[old["parent"]]
            requests.append({"id": old["id"], "parent": old["parent"], "original_id": old["original_id"],
                             "question": old["question"], "original_arms": old["arms"],
                             "appended_band_arms": row["staged_views"]})
    report, entries = out / "report.json", out / "append_views.json"
    save(entries, {"source_input_run_sha256": geometry.RUN_SHA, "append_position_zero_indexed": 3,
                   "old_input_contract": "Keep the original whole context and both numeric ROI views at their previous positions.",
                   "added_visual_k_across_all_new_arms": chosen_budget, "items": requests, "vlm_requests": 0})
    save(report, {"scope": "Already exposed TAT-DQA pages for CPU physical development. No inference outputs used.",
                  "source_geometry_sha256": GEOMETRY_SHA, "source_run_sha256": geometry.RUN_SHA,
                  "design": "One extra original table label-band view. Real and sham change the same tight supports, "
                            "preserving all remaining actual low native layout of the band. Original context and numeric "
                            "ROI images are referenced by their existing bound paths. Added tokens are equal across new arms.",
                  "admission": "Native number-free band, per-label trusted OCR in real and wrong/empty OCR in low and sham, "
                               "at least 0.75 moved squared RGB energy per label support. The smallest common budget with "
                               "the most admitted fully role-distinct exposed pages is staged.",
                  "limitations": "The rail makes correspondence available via original row/column order and unchanged visual structure. "
                                 "It is an additional view. It may lack sufficient visible rules or mutual spatial correspondence to "
                                 "connect to both existing digit crops. A separate stock processor and human layout verification remain.",
                  "availability_by_k": {str(k): {"all_roles": sorted(available.get(k, {})),
                                                  "fully_distinct": sorted(full_pages.intersection(available.get(k, {})))}
                                        for k in CANVASES}, "selected_k": chosen_budget, "pages": pages})
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    paths = (snapshot, report, entries, geometric / "report.json", geometric / "freeze.json", RENDERER,
             source / "freeze.json", source / "manifest.json", *physical, *model_sources)
    save(out / "freeze.json", {"files": [pin(path) for path in paths]})
    print("band", chosen_budget, len(qualified), "base items", len(requests), "freeze", verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--geometry", type=Path, default=geometry.OUT)
    cli.add_argument("--source", type=Path, default=geometry.RUN)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    run(args.geometry.resolve(strict=True), args.source.resolve(strict=True), args.out.resolve())
