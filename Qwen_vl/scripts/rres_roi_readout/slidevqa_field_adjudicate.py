"""Bind reviewed original SlideVQA questions to literal numbered fields and native crops."""

from argparse import ArgumentParser
from itertools import combinations
from math import ceil, floor
from pathlib import Path
from shutil import copy2
import hashlib
import re

from PIL import Image

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as native
from scripts.rres_roi_readout import slidevqa_field_intake as intake
from scripts.rres_roi_readout.chartqa_field_ocr_reserve import compat_file_digest
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin


OUT = intake.OUT.with_name("cpu_slidevqa_two_numeric_fields_20261203")
INTAKE_SHA = "f7b0c9d65b98d5bc92a1c0c4b5fe15c351e35373516c5a7d8980cb255c7b2f1f"
DECISIONS = {
    1: ("Distinct cells in a two-row and two-response stacked chart; both the respondent label and color legend identify each cell.",
        [(1175, "35", (266, 431, 282, 445), ("Elites", (87, 429, 121, 445)),
          [("Alive and Well", (438, 160, 522, 175))]),
         (1612, "75", (635, 268, 651, 280), ("Gen Pop", (67, 265, 119, 280)),
          [("Suffering", (545, 161, 599, 175))])]),
    2: ("Both questions are paraphrases of the population never responding to cold outreach.", []),
    3: ("Both questions ask for the same share of startups failing to return investor capital.", []),
    4: ("The Client column separately prints the books revenue share and the daily shipped count.",
        [(233, "50%", (83, 341, 116, 358), ("books", (81, 364, 135, 385)), []),
         (234, "30,000", (290, 557, 352, 577), ("shipped", (132, 554, 203, 575)), [])]),
    5: ("The total iPhones sold is printed in the caption. A separate bar prints the quarter-specific sales figure.",
        [(1220, "42.48", (546, 650, 626, 683), ("iPhones sold.", (736, 650, 953, 684)), []),
         (1221, "5.208", (734, 329, 791, 349), ("Q3", (749, 531, 777, 547)),
          [("2009", (694, 573, 749, 595))])]),
    6: ("Both questions request the same field-survey response count.", []),
    7: ("Franchising jobs and the franchise-units growth percentage are printed in different named tiles.",
        [(163, "21", (605, 404, 634, 429), ("Jobs", (607, 496, 647, 520)), []),
         (1403, "41%", (202, 370, 247, 394), ("Franchise Units", (200, 494, 333, 520)),
          [("2001-2005", (201, 549, 299, 571))])]),
    8: ("Both questions request the same total installation steps.", []),
}
NUMBER = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?$")


def word(role, span, reader, img):
    value, box = span
    reading = ocr.witness.transcribe(*reader, img.crop(box))
    if not ocr.exact(value, reading):
        raise ValueError(f"Independent OCR disagrees with the literal {role} label at {box}: {reading['text']!r}")
    left, top, right, bottom = box
    return {"id": role, "text": value, "box_xyxy": list(box), "bbox": [left, top, right-left, bottom-top],
            "ocr": reading, "preexisting_ocr_confidence_passed": ocr.trusted(value, reading)}


def bound_fields(row, decisions, reader, image):
    questions = {question["id"]: question["question"] for question in row["questions"]}
    fields = []
    for uid, value, box, label, qualifiers in decisions:
        fields.append({"id": f"SlideVQA_dev:{uid}", "question_id": uid, "question": questions[uid],
                       "value": word(f"{uid}/value", (value, box), reader, image),
                       "label": word(f"{uid}/label", label, reader, image),
                       "qualifiers": [word(f"{uid}/qualifier_{i}", qual, reader, image)
                                      for i, qual in enumerate(qualifiers)]})
    if fields and (any(not field["value"]["preexisting_ocr_confidence_passed"] for field in fields)
                   or len({field["value"]["text"] for field in fields}) != len(fields)):
        raise ValueError("A reviewed pair lost confident and distinct digit identity")
    return fields


def scope_words(fields, discovered):
    reviewed = [word for field in fields for word in (field["value"], field["label"], *field["qualifiers"])]
    covered = [tuple(word["box_xyxy"]) for word in reviewed]
    for word in discovered:
        x, y, w, h = word["bbox"]
        box = (x, y, x+w, y+h)
        if all(intersection_area(box, ref) < min(w*h, (ref[2]-ref[0])*(ref[3]-ref[1])) / 2 for ref in covered):
            reviewed.append({**word, "id": f"detected/{word['id']}", "box_xyxy": list(box)})
    return reviewed


def digit_layout(value, img, words, renderer):
    left, top, right, bottom = value["box_xyxy"]
    width, height = img.size
    for margin in (20, 14, 9, 5):
        source = (max(0, left-margin), max(0, top-margin), min(width, right+margin), min(height, bottom+margin))
        if any(word["id"] != value["id"] and NUMBER.fullmatch(word["text"].strip())
               and intersection_area(source, word["box_xyxy"]) for word in words):
            continue
        canvas = (128, 64) if source[2]-source[0] >= source[3]-source[1] else (64, 128)
        fit = renderer.fitted_size(source[2]-source[0], source[3]-source[1], canvas)
        image, origin = renderer.canvas(img, canvas, fit, box=source)
        projected = native.project_box(value["box_xyxy"], source, fit, origin)
        tight = [floor(projected[0]), floor(projected[1]), ceil(projected[2]), ceil(projected[3])]
        return image, {"source_box": list(source), "projected_digit_box": tight, "canvas_wh": list(canvas),
                       "grid_thw": [1, canvas[1]//16, canvas[0]//16], "native_visual_tokens": 8}
    raise ValueError(f"No isolated crop for assigned number box {value['box_xyxy']}")


def label_geometry(img, rendered, fields, words):
    for field in fields:
        vd, lb = field["value"]["box_xyxy"], field["label"]["box_xyxy"]
        field["layout"] = {"source_box": (
            max(0, min(vd[0], lb[0])-12), max(0, min(vd[1], lb[1])-12),
            min(img.width, max(vd[2], lb[2])+12), min(img.height, max(vd[3], lb[3])+12))}
    options = [native.options(field, words, img.size, ("qwen3",), rendered) for field in fields]
    pair = native.choose_pair(*options)
    if pair is None:
        return None
    return [choice.layouts["qwen3"] for choice in pair]


def run(source, out):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = compat_file_digest
    if verify_freeze(source) != INTAKE_SHA or out.exists():
        raise ValueError("Use the immutable eight-page archive and an independent new output")
    reader_path, dependencies = ocr.model_files()
    reader, renderer = ocr.recognizer(reader_path), frozen_renderer()
    out.mkdir(exist_ok=False)
    (out / "crops").mkdir()
    parents, exclusions, assets = [], [], []
    for row in read(source / "intake.json")["rows"]:
        rank = row["rank"]
        reason, decisions = DECISIONS[rank]
        if not decisions or any(row["history"].values()):
            exclusions.append({"rank": rank, "doc_id": row["doc_id"], "reason": reason, "history": row["history"]})
            continue
        with Image.open(row["acquisition"]["path"]) as handle:
            image = handle.convert("RGB")
        fields = bound_fields(row, decisions, reader, image)
        words = scope_words(fields, row["cpu_ocr"])
        label_pair = label_geometry(image, renderer, fields, words)
        specs = []
        for field in fields:
            rendered, spec = digit_layout(field["value"], image, words, renderer)
            crop = rendered.crop(spec["projected_digit_box"])
            reading = ocr.witness.transcribe(*reader, crop)
            path = out / "crops" / f"page{rank:02d}_{field['question_id']}.png"
            rendered.save(path)
            assets.append(path)
            specs.append(spec)
            field["native_digit_crop"] = {**spec, "path": str(path), "ocr": reading,
                                          "source_digit_exact_confident": ocr.trusted(field["value"]["text"], reading)}
        if any(intersection_area(a["source_box"], b["source_box"]) for a,b in combinations(specs, 2)):
            raise ValueError("Native digit-only crops overlap")
        parents.append({key: row[key] for key in ("rank", "doc_id", "page", "image_url", "deck_url", "identity", "history",
                                                   "acquisition")} | {"fields": fields, "adjudication": reason,
                                                                     "named_label_and_digit_8plus8": label_pair})
    report, code = (out / name for name in ("manifest.json", Path(__file__).name))
    save(report, {"source_intake_freeze_sha256": INTAKE_SHA, "fixed_rank_pages": 8, "accepted": parents,
                  "excluded": exclusions, "author_gold_read": False, "gpu_requests": 0, "model_outcomes_read": False,
                  "scope": "Literal source-image fields after answer-blind manual interpretation, independent tight OCR and Qwen3 "
                           "native digit-only sizing. Full label geometry is optional and retains any documented qualifiers."})
    copy2(__file__, code)
    paths = {report, code, source / "intake.json", source / "freeze.json", RENDERER, Path(native.__file__),
             *dependencies, *assets}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths)]})
    print("Accepted ranks", [row["rank"] for row in parents], "with simultaneous primary labels",
          [row["rank"] for row in parents if row["named_label_and_digit_8plus8"]],
          "freeze", verify_freeze(out))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=intake.OUT)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    run(args.source.resolve(strict=True), args.out.resolve())


if __name__ == "__main__":
    main()
