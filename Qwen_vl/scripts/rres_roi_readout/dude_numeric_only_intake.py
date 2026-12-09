"""Freeze native DUDE TRAIN pages for fixed whole-context label and numeric-only crop review."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from csv import DictReader
import hashlib
from hashlib import md5, sha256
from io import StringIO
from pathlib import Path
from shutil import copy2
from subprocess import PIPE, STDOUT, check_output
import re
import sys

import fitz
import requests

from scripts.rres_auto_roi import locator

# Import the CPU detector's own OpenCV before the generic image dependencies.
if "cv2" not in sys.modules:
    locator._pinned_module("cv2", locator.CV_ROOT, "5.0.0")

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import chartqa_field_ocr_reserve as detected
from scripts.rres_roi_readout import dude_sample_field_intake as official
from scripts.rres_roi_readout import tatdqa_appended_label_band_intake as appended
from scripts.rres_roi_readout import tatdqa_native_context_label_intake as label_intake
from scripts.rres_roi_readout import tatdqa_numeric_only_intake as baseline
from scripts.rres_roi_readout.stroke_filter_prepare import pin


SOURCE = official.SOURCE
OUTPUT = official.SUPPLY.ROOT / "cpu_dude_numeric_only_intake_20261203"
REVISION = "b3662175d3b2482d711f18559b7acc2a5bccc600"
LINEAGE = f"https://huggingface.co/datasets/jordyvl/DUDE_loader/resolve/{REVISION}/licenses_metadata_datalineage.csv"
LINEAGE_SHA = "fbe2888343b3b7f137201b679355a54035b70cebddba19ed0d0374807b2299e9"
# Unedited questions from the frozen metadata that ask for named amounts, measurements, or rates.
DOCUMENT_PREFIXES = "0c9d 1942 28ec 5ac0 62d5 7179 7c3a 88ac 8ad8 a632 b84c d342 dbd2 e814".split()
NON_ROLE = {"beginning", "during", "great", "mentioned", "number", "percentage", "person", "what", "with", "value"}
QUESTION_EXCLUSIONS = re.compile(r"(?i)\b(where|which|who|postal|\bzip\b|what year|whats? is the (?:date|fy)|"
                                 r"part number|serial number|account number|when was|how many (?:days|months|years))\b")
MAX_PDF_BYTES = 1_500_000


def download(url, cap):
    with requests.get(url, stream=True, timeout=(8, 10)) as result:
        result.raise_for_status()
        payload = bytearray()
        for block in result.iter_content(65_536):
            payload.extend(block)
            if len(payload) > cap:
                raise ValueError(f"source exceeds bounded {cap}-byte cap")
        return bytes(payload), result.url


def native_pdf(row):
    document, source = row
    source_url = source["url"]
    if not re.fullmatch(r"https://www\.documentcloud\.org/documents/[A-Za-z0-9_-]+", source_url):
        raise ValueError("Unavailable canonical publisher mapping for registered document")
    proof = {"document_id": document, "source_lineage_url": source_url}
    try:
        body, resolved = download(f"{source_url}.pdf", MAX_PDF_BYTES)
        proof.update(publisher_pdf_url=resolved, pdf_sha256=sha256(body).hexdigest(), pdf_bytes=len(body),
                     pdf_document_md5=md5(body, usedforsecurity=False).hexdigest())
    except (requests.RequestException, ValueError) as error:
        return None, {**proof, "status": "pdf_unavailable", "detail": str(error)}
    if not body.startswith(b"%PDF-") or proof["pdf_document_md5"] != document:
        return None, {**proof, "status": "pdf_content_identity_differs"}
    return body, {**proof, "status": "exact_official_document_md5"}


def pdf_words(page, frame):
    sx, sy = frame[0] / page.rect.width, frame[1] / page.rect.height
    result = []
    for idx, line in enumerate(page.get_text("words")):
        raw_box, word = fitz.Rect(*line[:4]), line[4]
        box = raw_box * page.rotation_matrix
        result.append({"id": f"pdf-{idx}", "text": word, "normalized": baseline.ocr.witness.normalize(word),
                       "bbox": [box.x0 * sx, box.y0 * sy, box.width * sx, box.height * sy],
                       "confidence": 100., "locating_source": "embedded_pdf_text", "block": line[5], "line": line[6]})
    return result


def detected_words(image, detector, reader):
    known, traces = detected.detect_words(image, detector, reader)
    confident = {tuple(word["bbox"]): word for word in known}
    words = []
    for index, probe in enumerate(traces):
        a, b, c, d = probe["source_box_xyxy"]
        box = (a, b, c - a, d - b)
        word = confident.get(box, {"id": f"det-{index}", "text": "", "normalized": "", "bbox": box, "confidence": 0.})
        words.append({**word, "locating_source": "ppocr_detected_span"})
    return words


def same_number(text):
    # Filter in official numeric syntax. Harmless trailing sentence punctuation is removed.
    return baseline.source_intake.numeric(text.rstrip("."))


def option(row, reference_box, words, image, reader):
    question, gold = row["question"], same_number(row["answers"][0])
    if QUESTION_EXCLUSIONS.search(question) or gold is None:
        return {"reason": "ineligible_original_question_intent_or_format"}
    exact = [word for word in words if same_number(word["text"]) == gold]
    anchored = [word for word in exact if baseline.native.intersection_area(
        baseline.native.box_from_xywh(word["bbox"]), reference_box) >= .5 * word["bbox"][2] * word["bbox"][3]]
    if len(exact) != 1 or len(anchored) != 1:
        return {"reason": "number_not_unique_at_official_200dpi_box", "exact_printed_hits": len(exact),
                "anchored_hits": len(anchored)}
    value = anchored[0]
    box = baseline.ocr.tight_box(baseline.native.box_from_xywh(value["bbox"]), (0, 0, *image.size))
    reading = baseline.ocr.witness.transcribe(*reader, image.crop(box))
    if not baseline.ocr.trusted(value["text"], reading):
        return {"reason": "tight_source_ppocr_below_frozen_gate", "source_numeric_ocr": reading}
    question_tokens = set(re.findall(r"[a-z]{4,}", question.casefold())) - NON_ROLE
    labels = [word for word in words if question_tokens.intersection(re.findall(r"[a-z]{4,}", word["normalized"]))]
    if not labels:
        return {"reason": "no_raw_printed_question_label_lexeme", "source_numeric_ocr": reading}
    key, percent = gold
    field = {"id": f"DUDE_TRAIN:{row['questionId']}", "question_id": row["questionId"], "question": question,
             "answers": row["answers"], "key": str(key), "percent": percent, "scale": "source_printed",
             "value": value, "label_options": labels, "source_numeric_ocr": reading, "official_answer_box": reference_box}
    return {"reason": "registered_number_and_raw_label_lexeme", "field": field}


def run(out):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = detected.compat_file_digest
    if verify_freeze(SOURCE) != official.SOURCE_SHA:
        raise ValueError("Official DUDE pair inventory changed")
    lineage, _ = download(LINEAGE, 650_000)
    if sha256(lineage).hexdigest() != LINEAGE_SHA:
        raise ValueError("Published source lineage changed")
    rows = {row["url_md5 (filename)"]: row for row in DictReader(StringIO(lineage.decode()))}
    original = {row["questionId"]: row for row in read(SOURCE / "DUDE_gt_release-candidate_trainval.json")}
    source = read(SOURCE / "report.json")
    registry = [official.OUTPUT, official.SUPPLY.ROOT / "cpu_dude_mirror_field_intake_20261203"]
    for directory in registry:
        verify_freeze(directory)
    examined = {row["document_id"] for row in read(registry[0] / "report.json")["audit"]}
    examined.update(row["mirror_page_id"].rsplit("_", 1)[0] for row in read(registry[1] / "report.json")["pages"])
    groups = {}
    for prefix in DOCUMENT_PREFIXES:
        options = [p for p in source["pairs"] if p["docId"].startswith(prefix) and p["split"] == "train"]
        doc = {p["docId"] for p in options}
        if len(doc) != 1:
            raise ValueError(f"Ambiguous pinned original document prefix {prefix}")
        document = doc.pop()
        if document in examined or document in source["archive_document_matches"]:
            raise ValueError("Targeted roster includes a previously prepared parent")
        groups[document] = options
    with ThreadPoolExecutor(max_workers=6) as workers:
        fetched = list(workers.map(native_pdf, ((doc, rows[doc]) for doc in groups)))
    print("Publication-matched DUDE PDFs:", Counter(proof["status"] for _, proof in fetched), flush=True)
    info, broad, history_pins, history = official.SUPPLY.intake.old_identities()
    dependencies = set(history_pins)
    for directory, key, identifier in ((registry[0], "audit", "document_id"), (registry[1], "pages", "mirror_page_id")):
        report = directory / "report.json"
        for row in read(report)[key]:
            broad.add(row[identifier], row["identity"], str(report))
        dependencies.update((report, directory / "freeze.json"))
    renderer = baseline.native.frozen_renderer()
    reader_path, reader_deps = baseline.ocr.model_files()
    reader = baseline.ocr.recognizer(reader_path)
    detector = locator.Locator()
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    out.mkdir(exist_ok=False)
    (out / "raw").mkdir()
    (out / "documents").mkdir()
    (out / "licenses_metadata_datalineage.csv").write_bytes(lineage)
    snap = Path(copy2(__file__, out / Path(__file__).name))
    near, exact, stats, attempts, chosen = NearIndex(), set(), Counter(), [], []
    fitz.TOOLS.set_small_glyph_heights(True)
    for body, proof in fetched:
        stats[proof["status"]] += 1
        attempts.append(proof)
        if body is None:
            continue
        document = proof["document_id"]
        pdf = out / "documents" / f"{document}.pdf"
        pdf.write_bytes(body)
        proof["pages"] = []
        with fitz.open(stream=body, filetype="pdf") as source_pdf:
            candidates = groups[document]
            for index in sorted({p["page"] for p in candidates}):
                parent = f"DUDE_TRAIN:{document}/{index}"
                payload, image = official.rendered(pdf, index)
                identity = visual_identity(payload)
                signatures = {identity[k] for k in ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")}
                prior = official.SUPPLY.intake.historical_match(
                    {"parent": parent, "source_url": proof["source_lineage_url"], "source_image_id": document},
                    identity, info, broad)
                within = near.match(identity["dhash64"], identity["image_size"]) or bool(signatures & exact)
                trace = {"parent": parent, "page": index, "identity": identity, "historical_match": prior,
                         "within_pilot_match": within, "pairs": []}
                proof["pages"].append(trace)
                if prior or within:
                    stats["known_prior_or_duplicate_page"] += 1
                    continue
                near.add(identity["dhash64"], identity["image_size"], parent)
                exact.update(signatures)
                words = pdf_words(source_pdf[index], image.size)
                trace["word_box_source"] = "embedded_pdf_text" if words else "ppocr_detected_spans"
                if not words:
                    words = detected_words(image, detector, reader)
                trace["word_count"] = len(words)
                fields = {}
                for pair in (row for row in candidates if row["page"] == index):
                    found = [option(original[qid], box, words, image, reader)
                             for qid, box in zip(pair["question_ids"], pair["answer_boxes_xyxy"], strict=True)]
                    states = [row["reason"] for row in found]
                    trace["pairs"].append({"question_ids": pair["question_ids"], "states": states})
                    stats.update(states)
                    if all("field" in row for row in found):
                        fields.update((row["field"]["id"], row["field"]) for row in found)
                if len(fields) >= 2:
                    stats["registered_dual_source_optical_pages"] += 1
                    if trace["word_box_source"] == "embedded_pdf_text":
                        layout = label_intake.page_options(list(fields.values()), words, image.size, renderer, smart_resize, stats)
                        if layout:
                            cue_pair, cue_geometry = layout
                            cue_ocr = label_intake.independent_cue_ocr(payload, cue_pair, cue_geometry, renderer, reader)
                            trace["native_context_label_candidate"] = {"fields": cue_pair, "geometry": cue_geometry,
                                                                       "label_readings": cue_ocr}
                            stats["strict_two_native_label_closures"] += 1
                            stats["strict_two_source_labels_exact_confident"] += all(row["source_confident"] for row in cue_ocr)
                            stats["strict_two_low_context_labels_exact_confident"] += all(row["context_confident"] for row in cue_ocr)
                        band_candidate = appended.select_options(list(fields.values()), words, image.size, renderer,
                                                                  smart_resize, stats, fixed_k=12, total_k=None)
                        if band_candidate:
                            _, band_pair, band_geometry = band_candidate
                            band_ocr = appended.label_ocr(payload, band_pair, renderer, reader)
                            trace["appended_label_band_candidate"] = {"fields": band_pair, "geometry": band_geometry,
                                                                       "label_readings": band_ocr}
                            stats["appended_12_token_band_geometry_pages"] += 1
                            stats["appended_12_token_band_exact_source_and_rendered_label_pages"] += all(
                                row["passes_exact_on_both"] for row in band_ocr)
                record = baseline.page_pair(list(fields.values()), words, image.size, renderer, stats)
                if not record:
                    continue
                stats["two_disjoint_numeric_only_crops"] += 1
                # Scan-based PP-OCR may miss real neighbors. Keep scan records in the audit only.
                if trace["word_box_source"] != "embedded_pdf_text":
                    stats["scan_word_box_completeness_unverified"] += 1
                    continue
                # Reject pairings never present in the author's frozen same-page geometry index.
                if not any({row["question_id"] for row in record} == set(pair["question_ids"])
                           for pair in candidates if pair["page"] == index):
                    stats["pair_missing_official_box_registration"] += 1
                    continue
                geometry = baseline.train.dataset.geometry(image.size, record[0]["value"]["bbox"], smart_resize, renderer)
                if geometry is None:
                    stats["whole_context_budget_excluded"] += 1
                    continue
                trace["selected"] = True
                chosen.append((parent, document, str(pdf), identity, payload, words, record, geometry, proof.copy() | {"pages": [trace]}))
                break
    items, pairs, packets = baseline.materialize(out, chosen)
    save(out / "review/pair_index.json", {"pairs": pairs})
    save(out / "review/method.json", {"instructions": baseline.BLIND_METHOD, "value_mark": "orange"})
    common = {"study_kind": "original_dude_train_native_numeric_only_crops_labels_fixed_in_whole_page",
              "source_split": "official TRAIN subset", "label_preview": "Exact raw question lexeme; blind role review pending",
              "vlm_requests": 0, "training": False, "model_outcomes_read": False}
    save(out / "manifest.json", {**common, "items": items, "pairs": pairs, "review_packets": packets,
                                 "review_pair_index": str(out / "review/pair_index.json")})
    save(out / "report.json", {**common, "counts": dict(stats), "selected_parents": len(chosen), "attempts": attempts,
                               "scope": "Fixed author-metadata semantic screen; 14 targeted original source PDFs, one page per document",
                               "lineage_revision": REVISION, "annotation_freeze_sha256": official.SOURCE_SHA,
                               "source_raster_policy": "Publisher original PDF raw MD5 equals DUDE docId; Poppler 200 DPI",
                               "poppler": check_output(["pdftoppm", "-v"], stderr=STDOUT, text=True).splitlines()[0],
                               "pymupdf": fitz.__version__, "python": sys.executable,
                               "prior_catalog": history, "blind_admission": "pending image/question review"})
    dependencies.update({snap, SOURCE / "freeze.json", SOURCE / "report.json", *reader_deps,
                         Path(detector.metadata["model_path"]), Path(locator.__file__), Path(official.__file__),
                         Path(detected.__file__), Path(baseline.__file__), Path(label_intake.__file__),
                         Path(appended.__file__), baseline.native.RENDERER,
                         UPSTREAM / ".runtime/python/qwen_vl_utils/vision_process.py"})
    dependencies.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(dependencies)]})
    print("DUDE native intake", dict(stats), "selected", len(chosen), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    run(parser.parse_args().out.resolve())
