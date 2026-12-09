"""Inspect a bounded complement of exact publisher DUDE originals for clean connected crops."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from csv import DictReader
import hashlib
from pathlib import Path
from shutil import copy2
from subprocess import SubprocessError

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import dude_native_connected_fields as prior
from scripts.rres_roi_readout import dude_numeric_only_intake as guide
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT, K = prior.ROOT, prior.K
OUT = ROOT / "cpu_dude_native_connected_reserve_20261203_v2"
PREFIXES = ("1576", "2eef", "415c", "5a88", "61d4", "9374", "e485", "f7be", "fa5e")
LABELS = {
    "9374": {189: ((184, 185), (186,)), 192: ((179,),)},
    "e485": {26: ((17,), (18, 19)), 23: ((22,),)},
    "fa5e": {117: ((115, 116),), 174: ((170, 171, 172, 173),)},
}


def registered_number(row, ref, words):
    numeric = guide.same_number(row["answers"][0])
    matched = [w for w in words if guide.same_number(w["text"]) == numeric]
    if len(matched) != 1:
        return None
    word, = matched
    box = guide.baseline.native.box_from_xywh(word["bbox"])
    if guide.baseline.native.intersection_area(box, ref) < .5 * word["bbox"][2] * word["bbox"][3]:
        return None
    return word


def freeze(out):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = guide.detected.compat_file_digest
    if verify_freeze(guide.SOURCE) != guide.official.SOURCE_SHA or verify_freeze(guide.OUTPUT) != prior.admission.INTAKE_SHA:
        raise ValueError("The author registration or initial native pilot changed")
    source = guide.SOURCE / "DUDE_gt_release-candidate_trainval.json"
    official = {row["questionId"]: row for row in read(source)}
    pool_path = guide.SOURCE / "report.json"
    lineage_path = guide.OUTPUT / "licenses_metadata_datalineage.csv"
    with lineage_path.open() as handle:
        lineage = {row["url_md5 (filename)"]: row for row in DictReader(handle)}
    groups = {}
    for row in read(pool_path)["pairs"]:
        document = row["docId"]
        if row["split"] == "train" and document[:4] in PREFIXES and lineage[document]["stage"] == "documentcloud":
            groups.setdefault(document, []).append(row)
    past = read(guide.OUTPUT / "report.json")["attempts"]
    if len(groups) != len(PREFIXES) or {row["document_id"] for row in past}.intersection(groups):
        raise ValueError("Reserve source is not an independent nine-document complement")
    with ThreadPoolExecutor(5) as workers:
        fetched = list(workers.map(guide.native_pdf, ((doc, lineage[doc]) for doc in groups)))
    from qwen_vl_utils import smart_resize

    info, broad, historical_pins, history = guide.official.SUPPLY.intake.old_identities()
    for attempt in past:
        for page in attempt.get("pages", ()):
            broad.add(page["parent"], page["identity"], str(guide.OUTPUT / "report.json"))
    model, model_pins = prior.connected.ocr.model_files()
    reader = prior.connected.ocr.recognizer(model)
    renderer = prior.connected.frozen_renderer()
    out.mkdir(exist_ok=False)
    for name in ("documents", "native_pages", "raw", "images"):
        (out / name).mkdir()
    counts, audit, chosen, packages = Counter(), [], [], []
    near = NearIndex()
    guide.fitz.TOOLS.set_small_glyph_heights(True)
    for payload, proof in fetched:
        document = proof["document_id"]
        counts[proof["status"]] += 1
        record = {**proof, "pages": []}
        audit.append(record)
        if payload is None:
            continue
        pdf = out / "documents" / f"{document}.pdf"
        pdf.write_bytes(payload)
        with guide.fitz.open(stream=payload, filetype="pdf") as handle:
            for page_index in sorted({row["page"] for row in groups[document]}):
                parent = f"DUDE_TRAIN:{document}/{page_index}"
                native_page = handle[page_index]
                page = {"parent": parent, "pairs": []}
                record["pages"].append(page)
                if not native_page.get_text("words"):
                    page["word_count"] = 0
                    counts["no_registered_complete_pdf_word_inventory"] += 1
                    continue
                try:
                    raw, image = guide.official.rendered(pdf, page_index)
                except SubprocessError as error:
                    page["rasterization_error"] = str(error)
                    counts["native_rasterization_failed"] += 1
                    continue
                identity = visual_identity(raw)
                words = guide.pdf_words(native_page, image.size)
                page.update(word_count=len(words), identity=identity)
                word_map = {word["id"]: word for word in words}
                numbers = {uid: {"word_id": uid, "text": word["text"], "source_xyxy": prior.integral(word["bbox"])}
                           for uid, word in word_map.items() if any(c.isdigit() for c in word["text"])}
                rendered = out / "native_pages" / f"{document}_{page_index}.png"
                rendered.write_bytes(raw)
                page["source_rendered_path"] = str(rendered)
                previous = guide.official.SUPPLY.intake.historical_match(
                    {"parent": parent, "source_url": proof["source_lineage_url"], "source_image_id": document},
                    identity, info, broad)
                within = near.match(identity["dhash64"], identity["image_size"])
                if within:
                    previous["within_reserve"] = within
                if previous:
                    page["excluded_reason"] = previous
                    counts["prior_or_duplicate"] += 1
                    continue
                near.add(identity["dhash64"], identity["image_size"], parent)
                for original in (row for row in groups[document] if row["page"] == page_index):
                    qids = original["question_ids"]
                    pair = {"original_question_ids": qids}
                    page["pairs"].append(pair)
                    values = [registered_number(official[qid], ref, words)
                              for qid, ref in zip(qids, original["answer_boxes_xyxy"], strict=True)]
                    if not all(values):
                        counts["pair_registration_excluded"] += 1
                        pair["reason"] = "No two distinct unique numeric words both anchored on the author answer boxes."
                        continue
                    counts["both_vecword_registered_pairs"] += 1
                    registered = LABELS.get(document[:4], {})
                    indices = [int(word["id"].removeprefix("pdf-")) for word in values]
                    if not all(i in registered for i in indices):
                        pair["reason"] = "No prospectively identified source role phrase for the original question pair."
                        continue
                    geometry = guide.baseline.train.dataset.geometry(image.size, values[0]["bbox"], smart_resize, renderer)
                    rows, cols = geometry["context_grid_hw"] if geometry else (0, 0)
                    pair["whole_page_k"] = rows * cols
                    if rows * cols != 70:
                        counts["same_70_token_whole_page_budget_excluded"] += 1
                        pair["reason"] = "Native whole-page geometry does not allocate the established 70 context tokens."
                        continue
                    context_size = cols * 32, rows * 32
                    fit = renderer.fitted_size(*image.size, context_size)
                    context, offset = renderer.canvas(image, context_size, fit)
                    base = {"context_fitted_wh": fit, "context_origin_xy": offset}
                    fields, proofs = [], []
                    for qid, word, index in zip(qids, values, indices, strict=True):
                        row = official[qid]
                        item = {"id": f"DUDE_TRAIN:{qid}", "question_id": qid, "question": row["question"],
                                "answers": row["answers"], "value": word, "blind_id": word["id"]}
                        field = prior.role_field(item, {word["id"]: registered[index]}, word_map, "registered_native_role")
                        data = prior.attempt(base, item, field, numbers, image, context, renderer, reader)
                        fields.append(item)
                        proofs.append(data)
                    pair["optical_receipts"] = [result for result, _ in proofs]
                    counts["optical_fields"] += sum(selected is not None for _, selected in proofs)
                    if any(selected is None for _, selected in proofs):
                        pair["reason"] = "Original numeric or role OCR, sham optics, or guarded patch support did not qualify in both fields."
                        continue
                    counts["optical_pages_before_no_stray_numbers"] += 1
                    if any(selected[0]["other_printed_digits"] for _, selected in proofs):
                        pair["reason"] = "An extra printed digit lies in at least one native connected crop."
                        continue
                    counts["strict_connected_pages"] += 1
                    variants = []
                    for item, (_, (measurement, rasters)) in zip(fields, proofs, strict=True):
                        item["layout"] = {"source_box": measurement["source_box_xyxy"]}
                        family = {arm: prior.connected.native.view_spec(variant, "connected_field", out / "images" /
                                       f"{item['value']['id']}_{document}_{arm}.png", 16) for arm, variant in rasters.items()}
                        variants.append({"original_id": item["id"], "arms": family, "label_support_xyxy": measurement["label_support_xyxy"],
                                         "numeric_keep_xyxy": measurement["digit_support_xyxy"]})
                    context_spec = prior.connected.native.view_spec(context, "whole_context", out / "images" / f"{document}_context.png", 16)
                    packages.append({"parent": parent, "context": context_spec, "fields": variants, "no_extra_printed_numbers": True})
                    chosen.append((parent, document, str(pdf), identity, raw, words, fields, geometry, proof))
                    break
    review_items, pairs, packets = guide.baseline.materialize(out, chosen)
    assay = out / "report.json"
    save(out / "review/pair_index.json", {"pairs": pairs})
    save(out / "review/method.json", {"instructions": guide.baseline.BLIND_METHOD, "value_mark": "orange"})
    save(out / "views.json", {"items": packages, "strict_parents": len(packages), "local_visual_k": [K, K],
                              "expected_total_visual_k": 98, "vlm_requests": 0})
    save(out / "manifest.json", {"items": review_items, "pairs": pairs, "review_packets": packets, "vlm_requests": 0})
    save(assay, {"scope": "Nine original DUDE TRAIN author-registration complements. No QA outcomes accessed.", "counts": counts,
                 "pages": audit, "prior_catalog": history, "held_budget": 98, "pending_semantic_review": len(pairs), "model_requests": 0})
    pins = {Path(copy2(__file__, out / Path(__file__).name)), Path(prior.__file__), Path(guide.__file__), Path(prior.connected.__file__),
            prior.connected.RENDERER, source, pool_path, lineage_path, guide.OUTPUT / "freeze.json", guide.SOURCE / "freeze.json",
            *historical_pins, *model_pins}
    pins.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(pins)]})
    print("DUDE connected reserve", dict(counts), verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    freeze(cli.parse_args().out.resolve())
