"""Freeze original TAT-DQA questions for a whole-page-label, numeric-only crop experiment."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
from math import ceil, floor
from pathlib import Path
from shutil import copy2
from subprocess import PIPE, STDOUT, check_output, run
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import hashlib
import json
import re
import sys

from PIL import Image

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import chartqa_field_ocr_reserve as compatibility
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import tatdqa_selective_digit_intake as source_intake
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


native, train, review = source_intake.native, source_intake.train, source_intake.review
OUTPUT = native.ROOT / "cpu_tatdqa_numeric_only_intake_20261203"
LIMIT = 8
CANVAS = (128, 64)
PATCH = 16
SALT = "tat-dqa-dev-number-only-v1"
PDF_PT = re.compile(r"^Page\s+\d+\s+size:\s+([\d.]+)\s+x\s+([\d.]+)\s+pts", re.MULTILINE)
BLIND_METHOD = (
    "Read the original question and whole document page. The orange box marks one printed number. "
    "Accept when this number and a visible row, column, cell or paragraph label directly give a unique answer. "
    "Reject implied calculations, composite answers, inferred rank and unrelated or ambiguous values. "
    "Mark insufficiently legible relations uncertain. Accept the pair only for two distinct directly grounded fields. "
    "Do not read the private answer manifest, experimental variants or model outputs."
)


def stable(identity):
    return sha256(f"{SALT}/{identity}".encode()).hexdigest()


def number_style(field):
    text = field["value"]["text"].strip()
    if text and text[0] in "$€£":
        currency, text = text[0], text[1:].strip()
    else:
        currency = ""
    plain = text.removesuffix("%").strip()
    polarity, digits = (plain[0], plain[1:]) if plain and plain[0] in "+-−" else ("", plain)
    return (currency, polarity, "," in digits, len(digits.partition(".")[2]), sum(char.isdigit() for char in digits))


def format_rank(a, b):
    first, second = map(number_style, (a, b))
    return sum(x != y for x, y in zip(first[:-1], second[:-1], strict=True)), abs(first[-1] - second[-1])


def numeric_layouts(field, words, frame, renderer):
    box = native.box_from_xywh(field["value"]["bbox"])
    a, b, c, d = box
    width, height = c - a, d - b
    nearby = [native.box_from_xywh(word["bbox"]) for word in words if word["id"] != field["value"]["id"]
              and native.intersection_area(native.box_from_xywh(word["bbox"]),
                                           (a - width * .4 - 1, b - height * .65 - 1,
                                            c + width * .4 + 1, d + height * .65 + 1))]
    slots = list(native.block_rows(CANVAS[1] // PATCH, CANVAS[0] // PATCH, PATCH, 2))
    layouts = []
    for pad_x, pad_y in product((.12, .18, .25, .33, .40), (.15, .25, .35, .50, .65)):
        crop = (max(0, floor(a - width * pad_x)), max(0, floor(b - height * pad_y)),
                min(frame[0], ceil(c + width * pad_x)), min(frame[1], ceil(d + height * pad_y)))
        if any(native.intersection_area(crop, neighbor) for neighbor in nearby):
            continue
        fit = renderer.fitted_size(crop[2] - crop[0], crop[3] - crop[1], CANVAS)
        origin = tuple((canvas - active) // 2 for canvas, active in zip(CANVAS, fit, strict=True))
        content = (*origin, origin[0] + fit[0], origin[1] + fit[1])
        target = native.project_box(box, crop, fit, origin)
        short = min(target[2] - target[0], target[3] - target[1])
        guard = native.integer_box(target, margin=4)
        if short < native.MIN_SIDE or tuple(native.clip_box(guard, content)) != tuple(guard):
            continue
        closure = native.lattice_closure(guard, PATCH * 2)
        # Keep the entire source crop free of any other official word, including other numbers and labels.
        if len(slots) != 32 or native.intersection_area(crop, box) != width * height:
            raise ValueError("Incorrect native receiver allocation or source word clipping")
        layouts.append({"source_box": crop, "canvas_wh": CANVAS, "fitted_wh": fit, "origin_xy": origin,
                        "content_xyxy": content, "projected_boxes": {"value": target}, "guard_xyxy": {"value": guard},
                        "closures_xyxy": {"value": closure},
                        "patch_rows": {"value": [index for index, (_, _, patch) in enumerate(slots) if native.intersects(patch, closure)]},
                        "min_glyph_side_px": short, "other_ocr_in_source": []})
    return sorted(layouts, key=lambda row: (-row["min_glyph_side_px"], row["source_box"]))


def page_pair(candidates, words, frame, renderer, stats):
    valid = [pair for pair in combinations(candidates, 2) if pair[0]["key"] != pair[1]["key"]
             and pair[0]["percent"] == pair[1]["percent"] and pair[0]["scale"] == pair[1]["scale"]
             and pair[0]["question"] != pair[1]["question"]]
    stats["compatible_numeric_question_pairs"] += len(valid)
    layouts = {item["id"]: numeric_layouts(item, words, frame, renderer) for item in candidates}
    for a, b in sorted(valid, key=lambda pair: (*format_rank(*pair), stable("/".join(item["id"] for item in pair)))):
        for first, second in product(layouts[a["id"]], layouts[b["id"]]):
            if native.intersection_area(first["source_box"], second["source_box"]) == 0:
                return [{**a, "layout": first}, {**b, "layout": second}]
    return None


def pdf_raster(archive, member, page, frame, root):
    pdf = root / Path(member).name
    pdf.write_bytes(archive.read(member))
    first = str(page)
    info = check_output(["pdfinfo", "-f", first, "-l", first, str(pdf)], stderr=PIPE, text=True, timeout=12)
    size = PDF_PT.search(info)
    if size is None:
        return None, {"reason": "pdf_page_size_not_reported"}
    width, height = map(float, size.groups())
    if abs((width / height) / (frame[0] / frame[1]) - 1) > .015:
        return None, {"reason": "pdf_and_ocr_frame_aspects_differ", "pdf_wh_pt": [width, height]}
    command = ["pdftoppm", "-scale-to-x", str(frame[0]), "-scale-to-y", str(frame[1]),
               "-f", first, "-l", first, "-png", "-singlefile", str(pdf)]
    rendered = run(command, check=True, stdout=PIPE, stderr=PIPE, timeout=22).stdout
    return rendered, {"pdf_sha256": sha(pdf), "pdf_wh_pt": [width, height], "pdf_page": page,
                      "registered_ocr_frame_wh": list(frame)}


def tight_readings(payload, pair, reader):
    with Image.open(BytesIO(payload)) as encoded:
        image = encoded.convert("RGB")
    readings = []
    for field in pair:
        number = field["value"]
        box = ocr.tight_box(native.box_from_xywh(number["bbox"]), (0, 0, *image.size))
        reading = ocr.witness.transcribe(*reader, image.crop(box))
        readings.append({"original_id": field["id"], "source_bbox_ocr": reading,
                         "exact_confident": ocr.trusted(number["text"], reading)})
    return readings


def stimuli(image, batch, item, overview):
    box = item["value"]["bbox"]
    x0, y0, x1, y1 = item["layout"]["source_box"]
    extent = max((y1 - y0) * 4, image.height * .12)
    context = (0, max(0, floor(y0 - extent)), image.width, min(image.height, ceil(y1 + extent)))
    whole = (0, 0, *image.size)
    mark = [(box, review.VALUE)]
    paths = {"chart": overview}
    for role, bounds, marks, size in (("annotated_chart", whole, mark, (1600, 1800)), ("context", context, [], (1450, 900)),
                                      ("marked_context", context, mark, (1450, 900)),
                                      ("field", (x0, y0, x1, y1), mark, (720, 440))):
        path = Path("images") / f"{item['blind_id']}_{role}.jpg"
        review.chart_view(image, bounds, marks, size).save(batch / path, quality=92, subsampling=0)
        paths[role] = str(path)
    return {"blind_id": item["blind_id"], "blind_parent_id": item["blind_parent_id"],
            "question": item["question"], **paths, "value_mark": "orange"}


def materialize(out, chosen):
    items, pairs, packets = [], [], []
    for offset in range(0, len(chosen), 4):
        batch = out / "review" / f"batch_{offset // 4 + 1:02d}"
        (batch / "images").mkdir(parents=True)
        public = []
        for parent, doc, member, identity, payload, words, pair, geometry, pdf_proof in chosen[offset:offset + 4]:
            chart = "TN-" + stable(parent)[:12].upper()
            path = out / "raw" / f"{chart}.png"
            path.write_bytes(payload)
            with Image.open(BytesIO(payload)) as source:
                image = source.convert("RGB")
            raw = {"path": str(path), "sha256": sha(path), "wh": list(image.size), "rgb_sha256": rgb_sha(image),
                   "dhash64": identity["dhash64"], "exif_orientation": 1}
            overview = Path("images") / f"{chart}_page.jpg"
            review.chart_view(image, (0, 0, *image.size), (), (1700, 2100)).save(batch / overview, quality=92, subsampling=0)
            blind_ids = []
            for field in pair:
                blind = "TQ-" + stable(field["id"])[:12].upper()
                row = {**field, "parent": parent, "raw": raw, "source_wh": list(image.size), "geometry": geometry,
                       "source_document": doc, "source_pdf_archive_member": member, "source_pdf_proof": pdf_proof,
                       "source_identity": identity,
                       "official_ocr_words": words, "blind_id": blind, "blind_parent_id": chart, "review_batch": batch.name}
                items.append(row)
                blind_ids.append(blind)
                public.append(stimuli(image, batch, row, str(overview)))
            pairs.append({"blind_pair_id": "TP-" + stable("/".join(blind_ids))[:12].upper(),
                          "blind_parent_id": chart, "blind_ids": blind_ids})
        save(batch / "stimuli.json", {"items": public, "vlm_requests": 0, "model_outcomes_read": False})
        save(batch / "freeze.json", {"files": [pin(path) for path in sorted(batch.rglob("*")) if path.is_file()]})
        packets.append({"batch": batch.name, "questions": len(public), "freeze_sha256": verify_freeze(batch)})
    return items, pairs, packets


def stage(source, out, limit):
    release = source / "release_receipt.json"
    meta = read(release)
    files = [source / path for path in source_intake.FILES]
    if (meta["url"].rsplit("/", 1)[-1] != source_intake.REVISION or meta["files"] != source_intake.FILES
            or any(sha(path) != source_intake.FILES[path.name] for path in files)):
        raise ValueError("The official TAT-DQA development release differs")
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = compatibility.compat_file_digest
    info, broad, pins, history = train.intake.old_identities()
    for part in ("08_15", "16_23"):
        directory = native.ROOT / f"cpu_infovqa_field_train_{part}_identity_pool_20261203"
        verify_freeze(directory)
        path = directory / "report.json"
        pins.update((path, directory / "freeze.json"))
        for row in read(path)["rows"]:
            broad.add(row["parent"], row["identity"], str(path))
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    renderer, stats, possible = native.frozen_renderer(), Counter(), []
    reader_path, ocr_deps = ocr.model_files()
    reader = ocr.recognizer(reader_path)
    with ZipFile(files[1]) as archive:
        for doc in read(files[0]):
            uid = doc["doc"]["uid"]
            document = doc["doc"]["source"].strip().casefold() or uid.casefold()
            for i, page in enumerate(json.loads(archive.read(f"dev/{uid}.json"))["pages"], 1):
                stats["author_pages"] += 1
                words = source_intake.page_words(page)
                candidates = source_intake.answer_mapping(doc["questions"], page, words, stats)
                if len(candidates) < 2:
                    continue
                stats["pages_with_two_unique_located_numbers"] += 1
                frame = page["bbox"][2:]
                pair = page_pair(candidates, words, frame, renderer, stats)
                if not pair:
                    continue
                stats["two_disjoint_numeric_only_crops"] += 1
                geometry = train.dataset.geometry(frame, pair[0]["value"]["bbox"], smart_resize, renderer)
                if geometry is None:
                    stats["whole_context_budget_excluded"] += 1
                    continue
                parent = f"TATDQA_DEV:{uid}/{i}"
                rank = (*format_rank(*pair), stable(parent))
                possible.append((rank, parent, document, f"dev/{uid}.pdf", i, frame, words, pair, geometry))
        with TemporaryDirectory(prefix="tatdqa-numeric-pdf-") as temp:
            chosen, attempts = shortlist(archive, possible, info, broad, limit, Path(temp), reader)
    out.mkdir(exist_ok=False)
    (out / "raw").mkdir()
    snap = Path(copy2(__file__, out / Path(__file__).name))
    items, pairs, packets = materialize(out, chosen)
    pair_index = out / "review" / "pair_index.json"
    pair_index.parent.mkdir(exist_ok=True)
    save(pair_index, {"pairs": pairs})
    save(out / "review" / "method.json", {"instructions": BLIND_METHOD, "value_mark": "orange"})
    common = {"study_kind": "natural_numeric_only_crops_labels_fixed_in_whole_page", "source_split": "author development split",
              "source_repository": "next-tat/TAT-DQA", "source_release": source_intake.REVISION,
              "independent_label_clear_factor": False, "training": False, "vlm_requests": 0, "model_outcomes_used": False}
    save(out / "manifest.json", {**common, "items": items, "pairs": pairs, "review_packets": packets,
                                 "review_pair_index": str(pair_index)})
    save(out / "report.json", {**common, "counts": dict(stats), "physical_candidates": attempts, "selected_parents": len(pairs),
                               "frozen_rank": "printed format agreement, digit count difference, then fixed SHA of parent",
                               "crop_exclusion": "Any neighboring official printed word in the crop; only selected digit restored",
                               "context_k_source": "Inherited whole-page native R-res budget after reserving 8+8 tokens",
                               "source_rasterization": "Official archive PDF page registered to native author OCR pixel frame; not the 224px bundled thumbnails",
                               "poppler": check_output(["pdftoppm", "-v"], stderr=STDOUT, text=True).splitlines()[0],
                               "prior_catalog": history, "blind_admission": "pending review"})
    pins.update({release, *files, snap, Path(source_intake.__file__), Path(review.__file__), Path(native.__file__), native.RENDERER, *ocr_deps})
    pins.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(pins)]})
    print(dict(stats), "staged", len(pairs), "pairs", verify_freeze(out), flush=True)


def shortlist(archive, possible, info, broad, limit, temp, reader):
    chosen, attempts, documents, exact = [], [], set(), set()
    near = NearIndex()
    for rank, parent, doc, member, page, frame, words, pair, geometry in sorted(possible):
        payload, proof = pdf_raster(archive, member, page, frame, temp)
        attempt = {"parent": parent, "source_document": doc, "member": member, "rank": rank, "pdf_proof": proof}
        attempts.append(attempt)
        if not payload:
            continue
        identity = visual_identity(payload)
        if identity["image_size"] != frame:
            proof["reason"] = "rendered_page_size_differs_from_ocr_frame"
            proof["rendered_wh"] = identity["image_size"]
            continue
        witness = train.intake.historical_match({"parent": parent, "source_url": doc, "source_image_id": f"{Path(member).stem}_{page}.png"},
                                                identity, info, broad)
        hashes = {identity[key] for key in ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")}
        close = near.match(identity["dhash64"], identity["image_size"])
        within = bool(hashes & exact or close or doc in documents)
        attempt.update({"identity": identity, "known_project_match": witness, "cohort_match": within})
        if witness or within:
            continue
        readings = tight_readings(payload, pair, reader)
        attempt.update({"registered_source_numeric_readings": readings, "selected": all(row["exact_confident"] for row in readings)})
        if not attempt["selected"]:
            continue
        near.add(identity["dhash64"], identity["image_size"], parent)
        exact.update(hashes)
        documents.add(doc)
        chosen.append((parent, doc, member, identity, payload, words, pair, geometry, proof))
        if len(chosen) == limit:
            break
    return chosen, attempts


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=source_intake.SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int, default=LIMIT)
    args = parser.parse_args()
    stage(args.source.resolve(strict=True), args.out.resolve(), args.limit)
