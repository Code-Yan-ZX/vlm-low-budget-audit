"""Freeze annotated decoy-field geometry feasibility without using model outcomes."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import stvqa_transfer_prepare as source
from scripts.rres_roi_readout.operational_confirm_prepare import entry
from scripts.rres_roi_readout.stvqa_transfer_candidates import WORD, norm, valid_field


OUTPUT = source.BUCKET / "cpu_stvqa_field_pair_feasibility_20261202"
ARCHIVE = source.METADATA / "cocotext.v2.zip"
QUEUE = source.METADATA / "review_queue.json"
MIN_RATIO = 2 / 3
TIGHT_RATIO = .8
MIN_VERTICAL_OVERLAP = .60
MAX_RELATIVE_Y_DELTA = .45
LINE_GAP = 5
TIGHT_LINE_GAP = 2
PADDING = .125
FILTERS = ("any_disjoint_matched", "near_object_proxy", "same_line_5height", "same_line_2height",
           "tight_geometry_and_line", "same_line_decoy_absent_question", "translated_identical_crop",
           "same_line_translated_crop", "same_line_translated_crop_decoy_absent_question")


def corners(box):
    x, y, width, height = box
    return x, y, x + width, y + height


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def symmetric_ratio(a, b):
    return min(a / b, b / a)


def translated_crop(box, dimensions, frame):
    a, b, c, d = box
    width, height = dimensions
    frame_width, frame_height = frame
    x = min(frame_width - width, max(0, (a + c - width) / 2))
    y = min(frame_height - height, max(0, (b + d - height) / 2))
    return x, y, x + width, y + height


def matches(row, ocr):
    frame_width, frame_height = row["source_wh"]
    question = norm(row["question"])
    aliases = {norm(value) for value in (*row["answers"], row["gold"])}
    x0, y0, x1, y1 = target = corners(row["ocr_bbox_xywh"])
    width, height = row["ocr_bbox_xywh"][2:]
    crop = tuple(value * extent for value, extent in zip(row["crop_normalized_xyxy"],
                                                        (frame_width, frame_height) * 2, strict=True))
    crop_width, crop_height = crop[2] - crop[0], crop[3] - crop[1]
    candidates = []
    for decoy_id in ocr["imgToAnns"][str(row["coco_id"])]:
        decoy = ocr["anns"][str(decoy_id)]
        decoy_text = norm(decoy.get("utf8_string", ""))
        if (decoy["id"] == row["ocr_annotation_id"] or decoy.get("legibility") != "legible"
                or decoy.get("language") != "english" or decoy_text in aliases or not WORD.fullmatch(decoy_text)
                or not valid_field(decoy, (frame_width, frame_height))):
            continue
        a, b, c, d = other = corners(decoy["bbox"])
        decoy_width, decoy_height = decoy["bbox"][2:]
        height_ratio = symmetric_ratio(decoy_height, height)
        aspect_ratio = symmetric_ratio(decoy_width / decoy_height, width / height)
        if min(height_ratio, aspect_ratio) < MIN_RATIO:
            continue
        other_padded = (max(0, a - PADDING * decoy_width), max(0, b - PADDING * decoy_height),
                        min(frame_width, c + PADDING * decoy_width), min(frame_height, d + PADDING * decoy_height))
        if intersection(crop, other) > 0 or intersection(other_padded, target) > 0:
            continue
        scale = max(decoy_height, height)
        gap = max(0, max(a, x0) - min(c, x1)) / scale
        vertical_overlap = max(0, min(y1, d) - max(y0, b)) / min(decoy_height, height)
        relative_y_delta = abs((y0 + y1 - b - d) / 2) / scale
        line = vertical_overlap >= MIN_VERTICAL_OVERLAP and relative_y_delta <= MAX_RELATIVE_Y_DELTA and 0 < gap <= LINE_GAP
        tight_line = line and gap <= TIGHT_LINE_GAP
        named = bool(re.search(r"(?<!\w)" + re.escape(decoy_text) + r"(?!\w)", question))
        shifted = translated_crop(other, (crop_width, crop_height), (frame_width, frame_height))
        fits = (decoy_width <= crop_width and decoy_height <= crop_height and intersection(shifted, target) == 0
                and abs(intersection(shifted, other) / (decoy_width * decoy_height) - 1) < 1e-8)
        tests = {"any_disjoint_matched": True, "near_object_proxy": gap <= LINE_GAP and relative_y_delta <= LINE_GAP,
                 "same_line_5height": line, "same_line_2height": tight_line,
                 "tight_geometry_and_line": tight_line and min(height_ratio, aspect_ratio) >= TIGHT_RATIO,
                 "same_line_decoy_absent_question": line and not named, "translated_identical_crop": fits,
                 "same_line_translated_crop": line and fits,
                 "same_line_translated_crop_decoy_absent_question": line and fits and not named}
        candidates.append({"decoy_annotation_id": decoy_id, "decoy_bbox_xywh": decoy["bbox"],
                           "decoy_native_height_px": decoy_height * row["native"]["grid_thw"][1] * 14 / frame_height,
                           "decoy_crop_source_xyxy": shifted if fits else None, "height_ratio": height_ratio,
                           "aspect_ratio": aspect_ratio, "horizontal_gap_relative": gap,
                           "vertical_overlap_relative": vertical_overlap, "vertical_center_delta_relative": relative_y_delta,
                           "passes": [criterion for criterion in FILTERS if tests[criterion]]})
    return {"id": row["id"], "parent": row["parent"], "band": row["height_band"], "coco_id": row["coco_id"],
            "target_annotation_id": row["ocr_annotation_id"], "target_crop_source_xyxy": crop,
            "target_native_height_px": row["glyph_height_native"], "candidates": candidates}


def totals(rows):
    result = {}
    for label in ("all", *source.BANDS):
        matching = [row for row in rows if label == "all" or row["band"] == label]
        parent_ids = {name: [row["id"] for row in matching if any(name in pair["passes"] for pair in row["candidates"])]
                      for name in FILTERS}
        result[label] = {"parents": len(matching), "counts": {key: len(ids) for key, ids in parent_ids.items()},
                         "candidate_ids_by_filter": parent_ids}
    return result


def main(out):
    if out.exists():
        raise FileExistsError(f"Preserving existing feasibility evidence: {out}")
    source_manifest = source.OUTPUT / "manifest.json"
    pool_manifest = source.METADATA / "manifest.json"
    final_pin, pool_pin = verify_freeze(source.OUTPUT), verify_freeze(source.METADATA)
    queue = read(QUEUE)
    if queue["candidate_freeze_sha256"] != pool_pin or queue["candidate_manifest_sha256"] != sha(pool_manifest):
        raise ValueError("The strict metadata queue no longer identifies the registered pool")
    with ZipFile(ARCHIVE) as archive:
        ocr = json.loads(archive.read("cocotext.v2.json"))
    primary = read(source_manifest)["items"]
    review_paths = sorted(path for directory in (source.OUTPUT / "review", source.OUTPUT / "strict/review")
                          for path in directory.glob("*/private_index.json"))
    excluded = {row["parent"] for path in review_paths for row in read(path)["items"]}
    strict = {key for ids in queue["all_ordered_eligible_ids_by_band"].values() for key in ids}
    pool = [row for row in read(pool_manifest)["items"] if row["id"] in strict and row["parent"] not in excluded]
    if len(primary) != 64 or len(excluded) != 186 or len(pool) != 2110:
        raise ValueError("The original selected parents, stage exposure, or prospective reserve changed")
    panels = {"current_64_metadata": [matches(row, ocr) for row in primary],
              "fresh_reserve_metadata": [matches(row, ocr) for row in pool]}
    dependencies = [source_manifest, pool_manifest, ARCHIVE, QUEUE, *review_paths]
    proofs = [entry(path) for path in dependencies]
    result = {"scope": "outcome-blind metadata ceiling for a source-pixel by target-position factorial",
              "qa_model_outcomes_accessed": False, "gpu_requests": 0, "original_or_decoy_photos_opened": False,
              "current_panel_freeze_sha256": final_pin, "metadata_candidates_freeze_sha256": pool_pin,
              "input_fingerprints": proofs, "known_materialized_or_reviewed_parents_excluded": sorted(excluded),
              "filters": {"legible_english_single_word": True, "aliases_excluded": True,
                           "padded_box_intersection_with_other_human_word_px2_max": 0, "crop_padding_fraction": PADDING,
                           "min_symmetric_height_and_aspect_ratio": MIN_RATIO, "tight_min_symmetric_ratio": TIGHT_RATIO,
                           "same_line_min_vertical_overlap_of_smaller_height": MIN_VERTICAL_OVERLAP,
                           "same_line_max_relative_center_y_delta": MAX_RELATIVE_Y_DELTA,
                           "horizontal_same_line_gap_relative_bounds": ["strictly greater than 0", LINE_GAP],
                           "tight_max_relative_gap": TIGHT_LINE_GAP,
                           "identical_crop_definition": "exact target crop width and height, source-pixel translation toward decoy center clipped at frame boundaries, 100% decoy coverage and zero overlap with the answer word",
                           "known_limits": "Axis-aligned same-line geometry does not prove a shared surface or semantic plausibility. Fresh here is disjoint from frozen stage parent IDs and still requires raster duplicate and visually blinded checks."},
              "summaries": {name: totals(rows) for name, rows in panels.items()},
              "metadata_band_counts_after_known_exposure": dict(Counter(row["height_band"] for row in pool)),
              "panels": panels}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".field-pair-") as scratch:
        stage = Path(scratch) / "audit"
        stage.mkdir()
        save(stage / "report.json", result)
        source_paths = (Path(__file__).resolve(), Path(valid_field.__code__.co_filename))
        frozen = [entry(stage / "report.json", out / "report.json"), *proofs, *(entry(path) for path in source_paths)]
        save(stage / "freeze.json", {"files": frozen})
        stage.rename(out)
    freeze = verify_freeze(out)
    print(out / "report.json", freeze, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(parser.parse_args().output.resolve())
