"""Uniformly audit half-open author bounds and one-pixel PDF raster rounding."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from math import ceil, floor
from pathlib import Path
from shutil import copy2
from subprocess import PIPE, run
from xml.etree.ElementTree import fromstring
import json
import sys

from PIL import Image

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_appended_label_band_intake as base
from scripts.rres_roi_readout.stroke_filter_prepare import pin


pilot, native, confirmation = base.pilot, base.native, base.confirmation
SOURCE = confirmation.ROOT / "cpu_tatdqa_appended_label_band12_intake_20261203"
OUT = confirmation.ROOT / "cpu_tatdqa_appended_label_band12_affine_intake_20261203"
GUARD = 2


def command(argv):
    return run(argv, check=True, stdout=PIPE, stderr=PIPE, timeout=25).stdout


def scale_box(box, scale):
    return tuple(value * scale[i % 2] for i, value in enumerate(box))


def scaled_word(word, scale):
    return {**word, "bbox": scale_box(word["bbox"], scale)}


def contextual_layout(reference, scale, target, renderer, canvas, margin=4):
    a, b, c, d = scale_box(reference, scale)
    source = (floor(a), floor(b), ceil(c), ceil(d))
    fit = renderer.fitted_size(source[2] - source[0], source[3] - source[1], canvas)
    origin = tuple((outer - inner) // 2 for outer, inner in zip(canvas, fit, strict=True))
    bounds = (*origin, origin[0] + fit[0], origin[1] + fit[1])
    boxes = [native.project_box(rect, source, fit, origin) for rect in target]
    result = {"source_box": source, "canvas_wh": canvas, "fitted_wh": fit, "origin_xy": origin, "content_xyxy": bounds}
    if len(boxes) != 1:
        result["label_tight_projected_boxes"] = boxes
    else:
        box, = boxes
        guard = native.integer_box(box, margin=margin)
        if tuple(native.clip_box(guard, bounds)) != tuple(guard):
            return None
        closure = native.lattice_closure(guard, 32)
        patch_rows = [i for i, (_, _, patch) in enumerate(native.block_rows(canvas[1] // 16, canvas[0] // 16, 16, 2))
                      if native.intersects(patch, closure)]
        result.update(projected_boxes={"value": box}, guard_xyxy={"value": guard}, closures_xyxy={"value": closure},
                      patch_rows={"value": patch_rows})
    return result


def pdf_raster(pdf, page, frame):
    p = str(page)
    png = command(["pdftoppm", "-scale-to-x", str(frame[0]), "-scale-to-y", str(frame[1]),
                   "-f", p, "-l", p, "-png", "-singlefile", str(pdf)])
    with Image.open(BytesIO(png)) as source:
        image = source.convert("RGB")
    delta = [actual - origin for actual, origin in zip(image.size, frame, strict=True)]
    trace = {"annotator_wh": frame, "rendered_wh": list(image.size), "dimension_delta": delta}
    if any(abs(value) > 1 for value in delta):
        return None, None, trace | {"reason": "pdf_size_delta_exceeds_one_per_axis"}
    xml = fromstring(command(["pdftotext", "-f", p, "-l", p, "-bbox-layout", "-enc", "UTF-8", str(pdf), "-"]))
    page_box, = (node for node in xml.iter() if node.tag.endswith("}page"))
    wh = [float(page_box.get(key)) for key in ("width", "height")]
    scale = [actual / origin for actual, origin in zip(image.size, frame, strict=True)]
    pt_scale = [axis / pts for axis, pts in zip(image.size, wh, strict=True)]
    if abs((wh[0] / wh[1]) / (frame[0] / frame[1]) - 1) > .015:
        return None, None, trace | {"reason": "author_and_pdf_page_aspect_differ"}
    text = [{"normalized": pilot.train.dataset.normalize("".join(node.itertext())),
             "rendered_xyxy": scale_box([float(node.get(key)) for key in ("xMin", "yMin", "xMax", "yMax")], pt_scale)}
            for node in page_box.iter() if node.tag.endswith("}word")]
    return png, text, trace | {"annotator_to_rendered_scale_xy": scale, "pdf_points_to_rendered_scale_xy": pt_scale,
                              "pdf_points_page_wh": wh, "pdf_sha256": sha(pdf), "pdf_page": page}


def pdf_intersection(word, embedded):
    left, top, right, bottom = native.box_from_xywh(word["bbox"])
    matches = []
    for record in embedded:
        if record["normalized"] != word["normalized"]:
            continue
        x, y, xx, yy = record["rendered_xyxy"]
        center = ((x + xx) / 2, (y + yy) / 2)
        if left - 1 <= center[0] <= right + 1 and top - 1 <= center[1] <= bottom + 1:
            matches.append(record | {"center_xy": center})
    return matches


def clean_guard(tight, bounds, other):
    guarded = native.integer_box(tight, margin=GUARD)
    if tuple(native.clip_box(guarded, bounds)) != tuple(guarded):
        return None
    return guarded if all(native.intersection_area(guarded, box) == 0 for box in other) else None


def guarded_label_check(raw, fields, band, words, renderer, reader):
    hi, origin = renderer.canvas(raw, band["canvas_wh"], band["fitted_wh"], box=band["source_box"])
    if tuple(origin) != tuple(band["origin_xy"]):
        raise ValueError("Projected label-band position changed at the renderer")
    receipts = []
    for item, target in zip(fields, band["label_tight_projected_boxes"], strict=True):
        cue = item["exact_semantic_qualifier"]
        other = [native.box_from_xywh(word["bbox"]) for word in words if word["id"] not in cue["author_word_ids"]]
        raw_roi = clean_guard(cue["source_xyxy"], (0, 0, *raw.size), other)
        projected = [native.project_box(box, band["source_box"], band["fitted_wh"], origin) for box in other]
        band_roi = clean_guard(target, band["content_xyxy"], projected)
        if raw_roi is None or band_roi is None:
            receipts.append({"id": item["id"], "source_guard": raw_roi, "band_guard": band_roi, "passes": False,
                             "reason": "uniform_two_pixel_guard_touches_neighbour_or_content_edge"})
            continue
        reads = {key: pilot.ocr.witness.transcribe(*reader, image.crop(roi)) for key, image, roi in
                 (("source", raw, raw_roi), ("appended", hi, band_roi))}
        receipts.append({"id": item["id"], "source_guard": raw_roi, "band_guard": band_roi, "readings": reads,
                         "passes": all(pilot.ocr.trusted(cue["text"], result) for result in reads.values())})
    return receipts


def evaluate(payload, reference, embedded, trace, renderer, reader, resize):
    pair, original_words = reference
    scale = trace["annotator_to_rendered_scale_xy"]
    words = [scaled_word(word, scale) for word in original_words]
    with Image.open(BytesIO(payload)) as png:
        image = png.convert("RGB")
    bands, fields = [], []
    for item in pair:
        value = scaled_word(item["value"], scale)
        box = native.box_from_xywh(value["bbox"])
        layout = contextual_layout(item["layout"]["source_box"], scale, [box], renderer, tuple(item["layout"]["canvas_wh"]))
        if layout is None or any(word["id"] != value["id"] and
                                native.intersection_area(layout["source_box"], native.box_from_xywh(word["bbox"])) for word in words):
            return None, {"reason": "mapped_digit_crop_has_other_author_word_or_lost_support"}
        lexical = item["exact_semantic_qualifier"]
        cue = {**lexical, "source_xyxy": scale_box(lexical["source_xyxy"], scale)}
        bands.append(cue["source_xyxy"])
        fields.append({**item, "value": value, "layout": layout, "exact_semantic_qualifier": cue})
    if native.intersection_area(fields[0]["layout"]["source_box"], fields[1]["layout"]["source_box"]):
        return None, {"reason": "mapped_digit_crops_overlap"}
    old_band = pair[0]["label_band"]
    band = old_band | contextual_layout(old_band["source_box"], scale, bands, renderer, tuple(old_band["canvas_wh"]))
    if any(native.intersection_area(band["source_box"], native.box_from_xywh(item["value"]["bbox"])) for item in fields):
        return None, {"reason": "mapped_band_touches_candidate_digit"}
    shortest = min(min(box[2] - box[0], box[3] - box[1]) for box in band["label_tight_projected_boxes"])
    if shortest < native.MIN_SIDE:
        return None, {"reason": "mapped_band_glyph_side_outside_fixed_gate"}
    pdf_centers = [pdf_intersection(item["value"], embedded) for item in fields]
    numeric_ocr = pilot.tight_readings(payload, fields, reader)
    proof = {"independent_pdf_numeric_word_centers": pdf_centers, "independent_digit_ocr": numeric_ocr}
    if any(len(match) != 1 for match in pdf_centers) or not all(q["exact_confident"] for q in numeric_ocr):
        return None, proof | {"reason": "independent_pdf_registration_or_digit_ocr_failed"}
    guard = guarded_label_check(image, fields, band, words, renderer, reader)
    if not all(row["passes"] for row in guard):
        return None, proof | {"label_guard_evidence": guard, "reason": "uniform_label_ocr_or_guard_failed"}
    geometry = pilot.train.dataset.geometry(image.size, fields[0]["value"]["bbox"], resize, renderer)
    if geometry is None or 28 + geometry["context_grid_hw"][0] * geometry["context_grid_hw"][1] != 98:
        return None, proof | {"label_guard_evidence": guard, "reason": "exact_post_affine_token_budget_failed"}
    for field, label in zip(fields, guard, strict=True):
        field.update(label_band=band, appended_label_ocr=label)
    return (fields, words, geometry), proof | {"label_guard_evidence": guard, "passed": True}


def run_stage(cached, out):
    prior = verify_freeze(SOURCE)
    dossier = read(SOURCE / "report.json")
    pdf_folder = cached / "pdfs_12"
    pdf_index = read(pdf_folder / "pdf_receipts.json")
    author_index = SOURCE / "source/ocr_range_receipts.json"
    author_members = read(author_index)["member_receipts"]
    if pdf_index["band12_geometry_freeze"] != prior:
        raise ValueError("PDF subset does not bind the selected fixed 98-token geometry")
    qa = {doc["doc"]["uid"]: doc for doc in read(confirmation.OUT / "source/tatdqa_dataset_train.json")}
    _, info, broad, history_pins, history = base.prior.cohort()
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    renderer = native.frozen_renderer()
    reader_path, reader_pins = pilot.ocr.model_files()
    reader = pilot.ocr.recognizer(reader_path)
    stats, results, chosen = Counter(), [], []
    near, names = NearIndex(), set()
    for candidate in dossier["geometric_band_candidates"]:
        parent = candidate["parent"]
        uid, page = parent.split(":", 1)[1].split("/", 1)
        page = int(page)
        pdf, author_ocr = pdf_folder / f"{uid}.pdf", cached / f"{uid}.json"
        member = f"train/{uid}.pdf"
        if (sha(pdf) != pdf_index["members"][member]["member_sha256"]
                or sha(author_ocr) != author_members[f"train/{uid}.json"]["member_sha256"]):
            raise ValueError("A ranged source PDF or author OCR record changed")
        source = read(author_ocr)["pages"][page - 1]
        original_words, frame = pilot.source_intake.page_words(source), source["bbox"][2:]
        qa_options = pilot.source_intake.answer_mapping(qa[uid]["questions"], source, original_words, Counter())
        _, pair, _ = base.select_options(qa_options, original_words, frame, renderer, smart_resize, Counter(), 12, 98)
        if json.loads(json.dumps(pair[0]["label_band"])) != candidate["band"]:
            raise ValueError("The selected Band-12 preflight geometry does not reproduce")
        payload, embedded, trace = pdf_raster(pdf, page, frame)
        row = {"parent": parent, "raster_affine": trace}
        results.append(row)
        if payload is None:
            stats[trace["reason"]] += 1
            continue
        identity = visual_identity(payload)
        document = confirmation.name(qa[uid])
        prior_hit = pilot.train.intake.historical_match({"parent": parent, "source_url": document, "source_image_id": f"{uid}_{page}.png"},
                                                         identity, info, broad)
        sibling = near.match(identity["dhash64"], identity["image_size"])
        row.update(identity=identity, prior_match=prior_hit, within_match=sibling, same_report=document in names)
        if prior_hit or sibling or document in names:
            stats["duplicate_or_same_report_excluded"] += 1
            continue
        fields, audit = evaluate(payload, (pair, original_words), embedded, trace, renderer, reader, smart_resize)
        row.update(audit)
        stats[audit.get("reason", "passed")] += 1
        if fields is not None:
            members, words, geometry = fields
            near.add(identity["dhash64"], identity["image_size"], parent)
            names.add(document)
            chosen.append((parent, document, member, identity, payload, words, members, geometry, trace))
    out.mkdir(exist_ok=False)
    (out / "raw").mkdir()
    (out / "source").mkdir()
    for _, _, member, *_ in chosen:
        copy2(pdf_folder / Path(member).name, out / "source")
        copy2(cached / Path(member).with_suffix(".json").name, out / "source")
    items, pairs, packets = pilot.materialize(out, chosen)
    public = out / "review"
    public.mkdir(exist_ok=True)
    save(public / "pair_index.json", {"pairs": pairs})
    save(public / "method.json", {"instructions": pilot.BLIND_METHOD, "value_mark": "orange", "source_split": confirmation.SPLIT})
    common = {"study_kind": "appended_label_band12_registered_affine_guard_sensitivity", "model_outcomes_read": False,
              "visual_budget": 98, "label_band_k": 12, "source_split": confirmation.SPLIT, "bf16_packing_verified": False,
              "one_px_dimension_rounding_per_axis": True, "uniform_label_guard_pixels": GUARD, "vlm_requests": 0}
    save(out / "manifest.json", {**common, "items": items, "pairs": pairs, "review_packets": packets})
    save(out / "report.json", {**common, "source_band12_freeze_sha256": prior, "candidate_count": len(results),
                               "counts": stats, "historical_catalog": history, "results": results})
    snap = Path(copy2(__file__, out / Path(__file__).name))
    pdf_receipt = Path(copy2(pdf_folder / "pdf_receipts.json", out / "source"))
    pins = {snap, pdf_receipt, author_index, SOURCE / "freeze.json", SOURCE / "report.json", Path(base.__file__), Path(pilot.__file__),
            native.RENDERER, *history_pins, *reader_pins}
    pins.update(p for p in out.rglob("*") if p.is_file())
    save(out / "freeze.json", {"files": [pin(p) for p in sorted(pins)]})
    print(dict(stats), "public pairs", len(pairs), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cached", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    options = parser.parse_args()
    run_stage(options.cached.resolve(strict=True), options.out.resolve())
