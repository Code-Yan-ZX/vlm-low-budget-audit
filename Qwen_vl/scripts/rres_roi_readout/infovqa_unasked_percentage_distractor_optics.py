"""Measure fixed 86-token optics for at most 12 frozen InfoVQA author questions."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copy2

from PIL import Image, ImageDraw, ImageOps

from scripts.rres_keep_where.data import visual_identity
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import chartqa_human25_numeric_optics as chart
from scripts.rres_roi_readout import (
    infovqa_unasked_percentage_distractor_intake as intake,
)
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


OUT = intake.OUT.with_name(
    "cpu_infovqa_unasked_percentage_distractor_optics86_20261203"
)
OCR = chart.OCR


def question_panel(row, raw, image, review):
    uid = row["rank"][:12]
    guides = [
        ("target", "#ec8b11", row["target"]["value"]),
        ("competitor", "#2276db", row["competitor"]["value"]),
    ]
    thumb = ImageOps.contain(image, (1800, 2000), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(thumb)
    for name, color, value in guides:
        width, height = image.size
        x, y, w, h = value["bbox"]
        box = (
            x * thumb.width / width,
            y * thumb.height / height,
            (x + w) * thumb.width / width,
            (y + h) * thumb.height / height,
        )
        pad = max(2, thumb.width / 720)
        draw.rectangle(
            (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad),
            outline=color,
            width=3,
        )
        # A bounded source crop shows the surrounding labels and units in full detail.
        delta_x, delta_y = max(w * 7, width * 0.17), max(h * 6, height * 0.07)
        bounds = (
            max(0, int(x - delta_x)),
            max(0, int(y - delta_y)),
            min(width, int(x + w + delta_x)),
            min(height, int(y + h + delta_y)),
        )
        part = image.crop(bounds)
        marked = ImageDraw.Draw(part)
        marked.rectangle(
            (
                x - bounds[0] - 3,
                y - bounds[1] - 3,
                x + w - bounds[0] + 3,
                y + h - bounds[1] + 3,
            ),
            outline=color,
            width=3,
        )
        ImageOps.contain(part, (1350, 900), Image.Resampling.LANCZOS).save(
            review / f"{uid}_{name}.jpg", quality=94
        )
    thumb.save(review / f"{uid}_whole.jpg", quality=94)
    return {
        "uid": uid,
        "question": row["question"],
        "raw_archive_path": str(raw),
        "whole": f"{uid}_whole.jpg",
        "target_detail": f"{uid}_target.jpg",
        "rival_detail": f"{uid}_competitor.jpg",
    }


def measure(row, source, renderer, recognizer):
    orig = source["image"]["bytes"]
    evidence = row["identity"]
    expected = (
        row["question_id"],
        row["question"],
        row["answers"],
        row["source_image_id"],
        row["source_url"],
    )
    got = (
        source["questionId"],
        source["question"],
        source["answers"],
        source["image"]["path"],
        source["image_url"],
    )
    if (
        got != expected
        or source["data_split"] != "train"
        or sha256(orig).hexdigest() != evidence["image_sha256"]
        or visual_identity(orig) != evidence
    ):
        raise ValueError(
            "The selected source row does not reproduce the frozen author question and raster identity"
        )
    review = OUT / "review"
    case = OUT / "cases" / row["rank"][:12]
    case.mkdir(parents=True, exist_ok=False)
    original = case / ("original" + evidence["suffix"])
    original.write_bytes(orig)
    with Image.open(BytesIO(orig)) as decoded:
        image = decoded.convert("RGB")
        if (
            decoded.getexif().get(274, 1) != 1
            or list(image.size) != evidence["image_size"]
        ):
            raise ValueError(
                "The original image geometry cannot bind its author OCR without reorientation"
            )
    prompt = question_panel(row, original, image, review)
    context = row["context70"]
    fit = context["fitted_wh"]
    low, offset = renderer.canvas(image, context["canvas_wh"], fit)
    if list(offset) != context["origin_xy"]:
        raise ValueError("Frame geometry changed from the preoutcome candidate")
    whole = case / "whole70.png"
    low.save(whole)
    packs = {}
    for key in ("target", "competitor"):
        field = row[key]
        word = field["value"]
        x, y, w, h = word["bbox"]
        target = {
            "source_digit_xyxy": [x, y, x + w, y + h],
            "printed": word["text"].strip(),
        }
        raw_read = OCR.witness.transcribe(
            *recognizer, image.crop(target["source_digit_xyxy"])
        )
        rasters, receipt = chart.measure_receiver(
            image, low, fit, offset, field["layout"], target, recognizer, renderer
        )
        outcome = (
            OCR.trusted(target["printed"], raw_read)
            and receipt["true_exact_confident"]
            and not receipt["sham_exact"]
            and receipt["moved_energy_fraction"] >= 0.75
        )
        views = {}
        for arm, raster in rasters.items():
            file = case / f"{key}_{arm}.png"
            raster.save(file)
            views[arm] = {
                "path": str(file),
                "sha256": sha(file),
                "rgb_sha256": rgb_sha(raster),
                "wh": list(raster.size),
            }
        packs[key] = {
            "printed": target["printed"],
            "author_ocr": word,
            "original_tight_ocr": raw_read,
            "optics": receipt,
            "matched_optical_gate_passed": bool(outcome),
            "variants": views,
        }
    return {
        "parent": row["parent"],
        "uid": prompt["uid"],
        "original_question_id": row["question_id"],
        "source_identity": evidence,
        "original_question": row["question"],
        "original_answer_aliases": row["answers"],
        "source_archive": str(original),
        "original_context70": str(whole),
        "fields": packs,
        "both_gates_passed": all(
            pack["matched_optical_gate_passed"] for pack in packs.values()
        ),
    }, prompt


def main():
    pin_id = verify_freeze(intake.OUT)
    roster = read(intake.OUT / "roster.json")["items"]
    if len(roster) > 12 or len({row["parent"] for row in roster}) != len(roster):
        raise ValueError("Use only a fixed roster up to twelve parents")
    OUT.mkdir(exist_ok=False)
    (OUT / "review").mkdir()
    grouped = defaultdict(list)
    for row in roster:
        grouped[row["source_parquet"]].append(row["source_row"])
    sources = {
        path: intake.supply.intake.parquet_rows(Path(path), indices)
        for path, indices in grouped.items()
    }
    model, deps = OCR.model_files()
    recognizer = OCR.recognizer(model)
    renderer = intake.layout.frozen_renderer()
    cases, prompts = [], []
    for row in roster:
        case, prompt = measure(
            row, sources[row["source_parquet"]][row["source_row"]], renderer, recognizer
        )
        cases.append(case)
        prompts.append(prompt)
    review = OUT / "review/stimuli.json"
    save(
        review,
        {
            "method": "Read the author question, locate its independently and directly referred answer at orange, "
            "and confirm the blue number belongs to the same measure of a different category. "
            "Reject duplicates, computed answers, titles or axis ticks. Leave uncertain associations unapproved.",
            "items": prompts,
        },
    )
    path = OUT / "report.json"
    save(
        path,
        {
            "preregistration_freeze_sha256": pin_id,
            "source_scope": "Frozen one-way source candidates only.",
            "registered_parents": len(roster),
            "counts": dict(Counter(case["both_gates_passed"] for case in cases)),
            "optics_pass_parents": [
                case["parent"] for case in cases if case["both_gates_passed"]
            ],
            "blind_review_required": True,
            "raster_network_fetches": 0,
            "gpu_requests": 0,
            "cases": cases,
        },
    )
    code = Path(copy2(__file__, OUT / Path(__file__).name))
    files = (
        path,
        code,
        intake.OUT / "freeze.json",
        *deps,
        *(p for p in (OUT / "cases").rglob("*") if p.is_file()),
        *(p for p in (OUT / "review").rglob("*") if p.is_file()),
    )
    save(OUT / "freeze.json", {"files": [pin(file) for file in sorted(set(files))]})
    print(
        verify_freeze(OUT),
        len(roster),
        sum(case["both_gates_passed"] for case in cases),
        flush=True,
    )


if __name__ == "__main__":
    main()
