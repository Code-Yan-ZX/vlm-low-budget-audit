"""Expose the reviewed SlideVQA digit fields to the fixed whole-page runner."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copy2

from PIL import Image

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import slidevqa_field_adjudicate as fields
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


INTAKE = fields.OUT.with_name("cpu_slidevqa_numeric_only_intake_20261203")
BLIND = fields.OUT.with_name("cpu_slidevqa_numeric_only_blind_20261203")
FIELD_SHA = "c1d9d8ff133a536274a231130bb36fe21e16133024865b0156a7434068b0e2b5"
PRINTED_UNITS = {1220: "million", 1221: "million", 163: "million"}


def opaque(prefix, value):
    return prefix + sha256(value.encode()).hexdigest()[:12].upper()


def adapted_layout(fields_crop, renderer):
    source, canvas = (fields_crop[key] for key in ("source_box", "canvas_wh"))
    fit = renderer.fitted_size(source[2]-source[0], source[3]-source[1], canvas)
    origin = [(side - data) // 2 for side, data in zip(canvas, fit, strict=True)]
    content = [*origin, origin[0] + fit[0], origin[1] + fit[1]]
    left, top, right, bottom = target = fields_crop["projected_digit_box"]
    guard = [max(content[0], left-4), max(content[1], top-4),
             min(content[2], right+4), min(content[3], bottom+4)]
    return {"source_box": source, "canvas_wh": canvas, "fitted_wh": list(fit), "origin_xy": origin,
            "content_xyxy": content, "projected_box": target, "guard_xyxy": guard}


def run(source, intake, blind):
    if verify_freeze(source) != FIELD_SHA or any(out.exists() for out in (intake, blind)):
        raise ValueError("Use the frozen field intake and independent new output locations")
    renderer = frozen_renderer()
    items, pairs, decisions, assets = [], [], [], set()
    for chart in read(source / "manifest.json")["accepted"]:
        parent = f"SlideVQA_dev:{chart['doc_id']}/page{chart['page']}"
        parent_id = opaque("SVD-", parent)
        local = Path(chart["acquisition"]["path"])
        asset = {"path": str(local), "sha256": sha(local), "wh": chart["identity"]["image_size"]}
        with Image.open(local) as image:
            asset["rgb_sha256"] = rgb_sha(image.convert("RGB"))
        assets.add(local)
        field_ids = []
        for field in chart["fields"]:
            crop = field["native_digit_crop"]
            if not crop["source_digit_exact_confident"]:
                raise ValueError("Native digit crop did not pass independent literal OCR")
            blind_id = opaque("SVQ-", field["id"])
            field_ids.append(blind_id)
            value = field["value"]["text"]
            answers = [value]
            if field["question_id"] in PRINTED_UNITS:
                answers.append(f"{value} {PRINTED_UNITS[field['question_id']]}")
            items.append({"id": field["id"], "parent": parent, "raw": asset, "question": field["question"],
                          "question_id": field["question_id"], "answers": answers,
                          "reference_scope": "Printed number and printed magnitude ascertained from the slide by "
                                             "human image inspection and verified numeric OCR. No author gold aliases read.",
                          "value": {"text": value, "bbox": field["value"]["bbox"]},
                          "layout": adapted_layout(crop, renderer), "blind_id": blind_id,
                          "page_source_url": chart["image_url"], "author_deck_url": chart["deck_url"]})
            decisions.append({"blind_id": blind_id, "status": "accept", "reason": chart["adjudication"]})
        pairs.append({"blind_pair_id": opaque("SVP-", parent), "blind_parent_id": parent_id, "blind_ids": field_ids,
                      "status": "accept", "reason": chart["adjudication"]})
    common = {source / "manifest.json", source / "freeze.json", Path(__file__), RENDERER, *assets}
    intake.mkdir(exist_ok=False)
    input_manifest = intake / "manifest.json"
    save(input_manifest, {"items": items, "vlm_requests": 0, "source_field_freeze_sha256": FIELD_SHA,
                          "scope": "Four independently archived SlideVQA DEV charts in the fixed-rank 8-page pilot."})
    save(intake / "freeze.json", {"files": [pin(path) for path in sorted(common | {input_manifest})]})
    source_pin = verify_freeze(intake)
    blind.mkdir(exist_ok=False)
    review = blind / "merged_review.json"
    save(review, {"intake_freeze_sha256": source_pin, "decisions": decisions, "pairs": pairs, "vlm_requests": 0,
                  "review_method": "Use original questions and original unmodified slide rasters. Match distinct directly "
                                   "printed numbers to the two same-page referents, preserving column, year or legend qualifiers. "
                                   "Confirm the selected printed number with independent tight-box OCR. "
                                   "The reviewer did not inspect dataset answer fields or model outputs."})
    snap = Path(copy2(__file__, blind / Path(__file__).name))
    save(blind / "freeze.json", {"files": [pin(path) for path in sorted(
        common | {review, snap, intake / "freeze.json", input_manifest})]})
    print(f"{len(pairs)} parents, {len(items)} literal question references. Intake {source_pin}. Review {verify_freeze(blind)}.")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=fields.OUT)
    cli.add_argument("--intake", type=Path, default=INTAKE)
    cli.add_argument("--blind", type=Path, default=BLIND)
    args = cli.parse_args()
    run(args.source.resolve(strict=True), args.intake.resolve(), args.blind.resolve())


if __name__ == "__main__":
    main()
