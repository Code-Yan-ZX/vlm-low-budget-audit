"""Count TextVQA paired-question union candidates without reading image columns."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from math import isfinite, prod
from pathlib import Path
import re
from runpy import run_path

from scripts.rres_auto_roi import data as literal
from scripts.rres_repair.common import read, save, sha
from scripts.rres_roi_readout import operational_confirm_candidates as operational
from scripts.rres_roi_readout.stvqa_field_pair_feasibility import corners, intersection


OUTPUT = operational.OUTPUTS / "rres_roi_readout/cpu_textvqa_dual_union_census_20261202"
PHYSICAL = operational.OUTPUTS / "rres_roi_readout/cpu_operational_confirm_20261202"
METADATA_COLUMNS = ("image_id", "question_id", "question", "answers", "image_width", "image_height", "set_name")
MIN_VOTES = 6
MIN_PROJECTED_HEIGHT = 8
EPSILON = 1e-8


def valid_polygon(points, dims):
    return (len(points) >= 6 and len(points) % 2 == 0
            and all(isfinite(value) and -EPSILON <= value <= dims[i % 2] + EPSILON
                    for i, value in enumerate(points)))


def union_with_margin(a, b, dims):
    boxes = []
    for x, y, w, h in (a, b):
        boxes.append((max(0, x - w / 8), max(0, y - h / 8),
                      min(dims[0], x + 9*w / 8), min(dims[1], y + 9*h / 8)))
    left, right = boxes
    return min(left[0], right[0]), min(left[1], right[1]), max(left[2], right[2]), max(left[3], right[3])


def same_line(a, b):
    left, right = sorted((a, b))
    smaller = min(left[3], right[3])
    larger = max(left[3], right[3])
    gap = right[0] - (left[0] + left[2])
    overlap = max(0, min(left[1] + left[3], right[1] + right[3]) - max(left[1], right[1]))
    center_delta = abs(left[1] + left[3] / 2 - right[1] - right[3] / 2)
    return 0 < gap <= 5 * larger and overlap >= .6 * smaller and center_delta <= .45 * larger


def not_in_question(answer, question):
    return not re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", literal.norm(question))


def filter_pair(left, right, dims, annotations, native_k, fitted_size):
    a, b = left[1]["ocr_bbox_xywh"], right[1]["ocr_bbox_xywh"]
    if (literal.norm(left[0]["question"]) == literal.norm(right[0]["question"])
            or left[1]["matched_answer"] == right[1]["matched_answer"]
            or left[1]["ocr_annotation_id"] == right[1]["ocr_annotation_id"]
            or intersection(corners(a), corners(b)) > 0):
        return []
    marks = ["distinct_questions_distinct_disjoint_fields"]
    if not same_line(a, b):
        return marks
    marks.append("same_line_geometry")
    union = union_with_margin(a, b, dims)
    width, height = union[2] - union[0], union[3] - union[1]
    fit_height = fitted_size(width, height, (112, 112))[1]
    if min(a[3], b[3]) * fit_height / height < MIN_PROJECTED_HEIGHT:
        return marks
    marks.append("same_line_union_8px")
    if 220 <= native_k <= 300:
        marks.append("same_line_union_8px_native_k_220_300")
    if min(left[1]["matched_votes"], right[1]["matched_votes"]) >= 8:
        marks.append("same_line_union_8px_at_least_8_votes")
    target_ids = {left[1]["ocr_annotation_id"], right[1]["ocr_annotation_id"]}
    third = any(annotation["id"] not in target_ids and literal.norm(annotation["utf8_string"]) not in ("", ".")
                and intersection(union, corners(annotation["bbox"])) > 0 for annotation in annotations)
    if not third:
        marks.append("same_line_union_8px_no_third_word")
    if not_in_question(left[1]["matched_answer"], right[0]["question"]) and not_in_question(
            right[1]["matched_answer"], left[0]["question"]):
        marks.append("same_line_union_8px_no_cross_question_answer_text")
        if not third:
            marks.append("same_line_union_8px_no_third_or_cross_question_answer_text")
    left_voters, right_voters = (Counter(map(literal.norm, question["answers"])) for question, _ in (left, right))
    if not left_voters.keys() & right_voters.keys():
        marks.append("same_line_union_8px_all_votes_disjoint")
    return marks


def historical_registry(groups):
    registry, history = operational.exclusion_registry(groups)
    extra = {}
    for folder in (PHYSICAL, PHYSICAL / "review", PHYSICAL / "review_grayscale"):
        path = folder / ("manifest.json" if folder == PHYSICAL else "private_index.json")
        if path.is_file():
            items = list(operational.pilot.identity_rows(read(path)))
            for row in items:
                operational.index_row(registry, row, {}, str(path))
            extra[str(path)] = {"sha256": sha(path), "identity_rows": len(items)}
    return registry, history | {"extra_materialized_operational_review": extra,
                                 "expanded_registry_counts": registry.snapshot_counts()}


def census():
    resize, groups, pins, ocr = operational.load_metadata()
    if any(Path(path).resolve().name != expected for path, expected in pins.items()):
        raise ValueError("Local TextVQA Parquet blob locators differ from the pinned TRAIN metadata receipt")
    if sha(operational.REFERENCE_GEOMETRY) != operational.REFERENCE_GEOMETRY_SHA:
        raise ValueError("Reference stock context/crop geometry changed")
    geometry_source = run_path(str(operational.REFERENCE_GEOMETRY))
    registry, history = historical_registry(groups)
    flow, rejected, pair_counts, parent_counts = (defaultdict(Counter) for _ in range(4))
    previous_votes = literal.MIN_VOTES
    literal.MIN_VOTES = MIN_VOTES
    try:
        for parent, questions in groups.items():
            exposure = "prior_parent_id" if registry.reason(parent) else "outside_registered_parent_ids"
            counts, rejects = flow[exposure], rejected[exposure]
            counts["textvqa_parents"] += 1
            counts["textvqa_questions"] += len(questions)
            annotation_ids = ocr["imgToAnns"].get(parent)
            if annotation_ids:
                counts["parents_joined_to_annotated_textocr"] += 1
            if len({literal.norm(row["question"]) for row in questions}) < 2:
                continue
            counts["parents_with_two_distinct_question_strings"] += 1
            if not annotation_ids:
                rejects["no_textocr_annotation"] += 1
                continue
            counts["two_question_parents_joined_to_annotated_textocr"] += 1
            dims = [ocr["imgs"][parent][axis] for axis in ("width", "height")]
            if min(dims) < 56 or max(dims) / min(dims) > 200:
                rejects["invalid_frame"] += 1
                continue
            geometry = operational.pilot.geometry_fields(resize, dims)
            native, uniform = (geometry[f"{arm}_grid"] for arm in ("A", "C"))
            if prod(uniform) <= prod(native) or geometry_source["context_grid"](native) is None:
                rejects["no_matched_context_lattice_or_uniform_gain"] += 1
                continue
            annotations = [ocr["anns"][uid] for uid in annotation_ids]
            matched = []
            for question in questions:
                if [question["image_width"], question["image_height"]] != dims:
                    rejects["frame_metadata_disagrees"] += 1
                elif field := literal.question_candidate(question, annotations, dims, rejects):
                    if valid_polygon(field["ocr_polygon_xy"], dims):
                        matched.append((question, field))
                    else:
                        rejects["invalid_human_polygon"] += 1
            if len(matched) < 2:
                rejects["fewer_than_two_individually_grounded_questions"] += 1
                continue
            counts["parents_with_two_individually_grounded_questions"] += 1
            parent_marks = set()
            for left, right in combinations(matched, 2):
                marks = filter_pair(left, right, dims, annotations, prod(native) // 4, geometry_source["fitted_size"])
                pair_counts[exposure].update(marks)
                parent_marks.update(marks)
            parent_counts[exposure].update(parent_marks)
    finally:
        literal.MIN_VOTES = previous_votes
    return {
        "schema": 1, "scope": "Metadata-only TextVQA TRAIN x TextOCR upper bound for unchanged question pairs",
        "source_image_column_reads": 0, "source_images_opened": 0, "gpu_requests": 0, "qa_model_outcomes_accessed": False,
        "train_shards_blob_sha256_from_existing_receipt": pins, "parquet_columns": METADATA_COLUMNS,
        "textocr_images": len(ocr["imgs"]), "textocr_word_annotations": len(ocr["anns"]),
        "textocr_sha256": sha(operational.pilot.OCR), "train_receipt_sha256": sha(operational.pilot.TRAIN_PIN),
        "minimum_original_votes_each": MIN_VOTES, "minimum_projected_height_each_px": MIN_PROJECTED_HEIGHT,
        "lookups": {"native_baseline": "inherited R-res; unconditional whole +18% actual improvement required",
                    "receiver": "shared low context + one 112x112 crop (16 visual tokens), native-total slack 0–3",
                    "line_proxy": "positive horizontal gap up to 5 larger heights, >=60% vertical overlap of smaller, <=0.45 larger heights center delta",
                    "crop": "union of both word boxes with one-eighth word-size margins, clipped to the metadata frame",
                    "eligibility_limit": "physical same carrier/referring question and exact/near raster duplicates require later blinded image checks",
                    "textvqa_reference_limit": "ten official votes per question; agreement strength, exact match and scoring should follow TextVQA"},
        "flow_by_parent_exposure": flow, "rejections_by_parent_exposure": rejected,
        "qualifying_question_pairs_by_parent_exposure": pair_counts, "qualifying_unique_parents_by_exposure": parent_counts,
        "history": history, "candidate_ids_saved": False,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Preserving the existing metadata census: {out}")
    result = census()
    out.mkdir(parents=True, exist_ok=False)
    report = out / "report.json"
    save(report, result)
    paths = (Path(__file__).resolve(), report, operational.pilot.OCR, operational.pilot.TRAIN_PIN,
             operational.REFERENCE_GEOMETRY)
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in paths]})
    print(result["qualifying_unique_parents_by_exposure"], flush=True)


if __name__ == "__main__":
    main()
