"""Freeze a bounded never-opened DUDE validation nonfinancial numeric intake."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from csv import DictReader
from hashlib import md5, sha256
import hashlib
from math import prod
from pathlib import Path
import re
from shutil import copy2
from subprocess import SubprocessError
from urllib.parse import quote

import requests

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import chartqa_human25_numeric_optics as numeric
from scripts.rres_roi_readout import dude_numeric_only_intake as stock
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = stock.OUTPUT.parent
PREREG = ROOT / "cpu_dude_val_nonfinancial_numeric_prereg_20261203"
ACQUIRED = ROOT / "cpu_dude_val_nonfinancial_numeric_pdf_20261203"
LARGE = ROOT / "cpu_dude_val_nonfinancial_numeric_large_pdf_20261203"
OUT = ROOT / "cpu_dude_val_nonfinancial_numeric_20261203"
SOURCE_NAME = "DUDE_gt_release-candidate_trainval.json"
LINEAGE = stock.OUTPUT / "licenses_metadata_datalineage.csv"
SEED = "dude-val-nonfinancial-original-pair-86tok-20261203-v1"
MAX_DOCUMENTS = 16
ARCHIVE_MAX_BYTES = 12_000_000
STAGES = ((stock.official.OUTPUT, "audit", "document_id"),
          (ROOT / "cpu_dude_mirror_field_intake_20261203", "pages", "mirror_page_id"),
          (stock.OUTPUT, "attempts", "document_id"),
          (ROOT / "cpu_dude_native_connected_reserve_20261203_v2", "pages", "document_id"))

# Judged from the frozen original questions and the publisher lineage labels before opening any new PDF.
ACCEPT = {"adc843": "Two different printed proportions for distinct survey setting categories, provisional direct lookups.",
          "c0245f": "Published active-duty and geographic totals can be independent printed fields, provisional direct lookup.",
          "e0363d": "Two labeled cardinal eligibility counts for Europe and Italy.",
          "f09483": "Two distinct printed warehouse inventory/approval counts in an operating report, provisional direct lookup."}
EXCLUSIONS = {
    "026e41": "business capital and revenue", "1ef803": "telephone and postal identifiers", "230630": "meeting ID and telephone number",
    "259df5": "unresolved first original question and model/product identifier", "326ef1": "publication year and a question that supplies its own number",
    "34404f": "property identifier and financial millage rate", "39dff2": "document and postal identifiers",
    "41df43": "publication year and volume identifier", "7a0762": "no independently named first category or topic in the question",
    "9b4c03": "document identifier and year", "a778ea": "event/award ordering and visual object counting",
    "bb5f2d": "mortgage and day number", "c3160e": "account and document identifiers", "c5fdb9": "financial expenses",
    "d073f1": "financial budget/forecast", "d61b13": "part or postal identifiers", "dedf16": "document identifier and publication year",
    "e6b4aa": "underspecified printed value and document identifier", "e6e226": "postal identifier and check amount",
    "ed7c57": "bar registration identifiers", "fc03b3": "financial capital budget and expenditure",
}


def rank(*parts):
    return sha256("/".join((SEED, *parts)).encode()).hexdigest()


def prior_documents():
    documents, paths = defaultdict(list), set()
    for folder, key, identifier in STAGES:
        verify_freeze(folder)
        p = folder / "report.json"
        paths.update((p, folder / "freeze.json"))
        for old in read(p)[key]:
            identity = old[identifier].split("_", 1)[0] if identifier == "mirror_page_id" else old[identifier]
            documents[identity].append(str(p))
    return documents, paths


def freeze(out, result, depends):
    files = {result, Path(copy2(__file__, out / Path(__file__).name)), *depends}
    files.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(p) for p in sorted(files)]})
    return verify_freeze(out)


def preregister():
    if verify_freeze(stock.SOURCE) != stock.official.SOURCE_SHA or sha(LINEAGE) != stock.LINEAGE_SHA:
        raise ValueError("The author question or publication lineage inventory changed")
    earlier, dependencies = prior_documents()
    data = read(stock.SOURCE / "report.json")
    original = {row["questionId"]: row for row in read(stock.SOURCE / SOURCE_NAME)}
    with LINEAGE.open(encoding="utf-8") as handle:
        lineage = {row["url_md5 (filename)"]: row for row in DictReader(handle)}
    choices = defaultdict(list)
    for pair in data["pairs"]:
        if pair["split"] == "val":
            choices[pair["docId"]].append(pair)
    if len(choices) != 33:
        raise ValueError("The official 33-document validation census changed")
    counts, candidates, excluded = Counter(official_val_documents=len(choices)), [], []
    for document, pairs in choices.items():
        prefix = document[:6]
        if document in earlier or document in data["archive_document_matches"]:
            excluded.append({"docId": document, "status": "previous_project_visual_source_exposure", "known_registries": earlier[document]})
            counts["previous_project_visual_source_exposure"] += 1
            continue
        if prefix not in ACCEPT:
            excluded.append({"docId": document, "status": "metadata_outside_direct_nonfinancial_scope", "reason": EXCLUSIONS[prefix]})
            counts["metadata_outside_direct_nonfinancial_scope"] += 1
            continue
        def key(pair):
            aliases = [original[qid]["answers"][0] for qid in pair["question_ids"]]
            same_notation = ("," in aliases[0]) == ("," in aliases[1]) and ("." in aliases[0]) == ("." in aliases[1])
            return not same_notation, rank(*pair["question_ids"])

        found = min(pairs, key=key)
        origin = lineage.get(document)
        candidates.append({**found, "seed_rank": rank(document), "metadata_case": ACCEPT[prefix], "publisher_lineage": origin,
                           "questions": [{"question_id": qid, "question": original[qid]["question"], "answers": original[qid]["answers"]}
                                         for qid in found["question_ids"]]})
        counts["source_lineage_present"] += int(origin is not None)
    candidates.sort(key=lambda row: row["seed_rank"])
    chosen = candidates[:MAX_DOCUMENTS]
    counts["registered_original_nonfinancial_sources"] = len(chosen)
    PREREG.mkdir(exist_ok=False)
    path = PREREG / "protocol_and_roster.json"
    save(path, {"scope": "Never-opened DUDE author validation nonfinancial numeric pair feasibility. Only original questions and official answer cells.",
                "counts": counts, "selection_seed": SEED, "maximum_pdf_sources": MAX_DOCUMENTS, "selected": chosen,
                "excluded_documents": excluded, "additional_eligible_outside_limit": [row["docId"] for row in candidates[MAX_DOCUMENTS:]],
                "protocol": {"source_identity": "Use only author-pinned document lineage (DocumentCloud or publisher archival item) and exact PDF bytes MD5 equals DUDE DocID. No substitution with reconstructed mirror pages.",
                             "exposure": "Exclude earlier DUDE sample binary, mirror scans, TRAIN intake and connected reserve at document ID and cross-source page fingerprints. Known project exposure differs from model pretraining visibility, which is unmeasured.",
                             "pair": "One original official same-page pair per document; prefer same lexical number notation then hash. Exclude financial amounts, identifiers, arithmetic-looking and under-specified roles. Keep lineage missing and optical failure in the denominator.",
                             "bytes": "Publisher PDF only, bounded 1.5 MB for DocumentCloud and 12 MB for archival item exact file. No broad archive downloads. 200 DPI native single page rendered as in historical DUDE.",
                             "optics": "70+8+8 stock visual tokens; two independent original numbers exact raw pixels, no repeated values, no extra adjacent word in either local receiver, both source restorations exact and signed 16px matched sham incorrect with at least 75% moved energy.",
                             "strict": "Both original digits are independently OCR-incorrect in both the registered common low whole page and respective unedited crop. Single direction or dual-readable examples separate.",
                             "blind": "Original raw page/role and digit marks only, no model output, residual control or author aliases to the reviewer."},
                "model_outcomes_consulted": False, "vlm_requests": 0})
    digest = freeze(PREREG, path, {stock.SOURCE / "freeze.json", stock.SOURCE / "report.json", stock.SOURCE / SOURCE_NAME, LINEAGE, *dependencies})
    print("DUDE original VAL prereg", dict(counts), [row["docId"][:6] for row in chosen], digest, flush=True)


def publisher_asset(row):
    document, origin = row["docId"], row["publisher_lineage"]
    if origin is None:
        return None, {"document_id": document, "status": "no_pinned_publisher_lineage_for_document"}
    if origin["stage"] == "documentcloud":
        return stock.native_pdf((document, origin))
    match = re.fullmatch(r"https://archive\.org/details/([A-Za-z0-9_.-]+)(?:/page/[^/]+/mode/2up)?", origin["url"])
    receipt = {"document_id": document, "source_lineage_url": origin["url"]}
    if origin["stage"] != "archive" or not match:
        return None, {**receipt, "status": "lineage_not_an_author_verified_publisher_pdf_route"}
    item = match[1]
    metadata_url = f"https://archive.org/metadata/{item}"
    try:
        response = requests.get(metadata_url, timeout=(7, 14))
        response.raise_for_status()
        message = response.json()
        receipt.update(archive_item_metadata_url=metadata_url, archive_item_metadata_bytes_sha256=sha256(response.content).hexdigest())
        offers = [f for f in message["files"] if f.get("name", "").lower().endswith(".pdf")]
        receipt["archive_visible_pdfs"] = [{"name": offer["name"], "md5": offer.get("md5"), "size": offer.get("size"),
                                            "source": offer.get("source")} for offer in offers]
        exact = [offer for offer in offers if offer.get("md5") == document]
        if len(exact) != 1:
            return None, {**receipt, "status": "no_unique_archive_pdf_with_official_document_md5"}
        asset = exact[0]
        if int(asset["size"]) > ARCHIVE_MAX_BYTES:
            return None, {**receipt, "status": "exact_archived_pdf_exceeds_bounded_source_cap"}
        body, resolved = stock.download(f"https://archive.org/download/{item}/{quote(asset['name'], safe='')}", ARCHIVE_MAX_BYTES)
    except (requests.RequestException, KeyError, ValueError) as failure:
        return None, {**receipt, "status": "archive_publisher_pdf_route_unavailable", "route_error": f"{type(failure).__name__}: {failure}"}
    md = md5(body, usedforsecurity=False).hexdigest()
    receipt.update(publisher_pdf_url=resolved, pdf_sha256=sha256(body).hexdigest(), pdf_bytes=len(body), pdf_document_md5=md)
    if not body.startswith(b"%PDF-") or int(asset["size"]) != len(body) or md != document:
        return None, {**receipt, "status": "pdf_content_identity_differs"}
    return body, {**receipt, "status": "exact_official_document_md5"}


def fetch():
    registered = verify_freeze(PREREG)
    selected = read(PREREG / "protocol_and_roster.json")["selected"]
    ACQUIRED.mkdir(exist_ok=False)
    (ACQUIRED / "documents").mkdir()
    with ThreadPoolExecutor(max_workers=4) as workers:
        fetched = list(workers.map(publisher_asset, selected))
    receipts = []
    for payload, receipt in fetched:
        if payload is not None:
            path = ACQUIRED / "documents" / f"{receipt['document_id']}.pdf"
            path.write_bytes(payload)
            receipt["source_file"] = str(path)
        receipts.append(receipt)
    out = ACQUIRED / "report.json"
    counts = Counter(row["status"] for row in receipts)
    save(out, {"preregistered_freeze_sha256": registered, "counts": counts, "receipts": receipts, "vlm_requests": 0})
    digest = freeze(ACQUIRED, out, {PREREG / "freeze.json", PREREG / "protocol_and_roster.json"})
    print("DUDE VAL publisher PDF acquisition", dict(counts), digest, flush=True)


def fetch_large():
    source_pin = verify_freeze(ACQUIRED)
    registered = {row["docId"]: row for row in read(PREREG / "protocol_and_roster.json")["selected"]}
    packet = read(ACQUIRED / "report.json")
    pending = [entry for entry in packet["receipts"] if entry["status"] == "pdf_unavailable" and "bounded" in entry.get("detail", "")]
    if len(pending) != 1 or pending[0]["document_id"] not in registered:
        raise ValueError("This recovery applies only to the one preregistered publisher source above the inherited size cap")
    doc, cap = pending[0]["document_id"], 13_000_000
    url = registered[doc]["publisher_lineage"]["url"] + ".pdf"
    LARGE.mkdir(exist_ok=False)
    policy = LARGE / "recovery_policy.json"
    save(policy, {"original_acquisition_sha256": source_pin, "document_id": doc, "publisher_pdf_url": url, "maximum_bytes": cap,
                  "why": "The publisher HEAD response declares 12,496,534 bytes and ETag equal to the registered document MD5. "
                         "Only the original transfer cap changes; exact full-body MD5 remains mandatory."})
    receipt = {"document_id": doc, "source_lineage_url": registered[doc]["publisher_lineage"]["url"]}
    try:
        header = requests.head(url, allow_redirects=True, timeout=(7, 12))
        header.raise_for_status()
        length, tag = int(header.headers["Content-Length"]), header.headers.get("ETag", "").strip('"')
        receipt.update(publisher_reported_content_length=length, publisher_reported_etag=tag)
        if length <= stock.MAX_PDF_BYTES or length > cap or tag != doc:
            raise ValueError("Unexpected size or identity for the preregistered larger publisher PDF")
        body, resolved = stock.download(url, cap)
        digest = md5(body, usedforsecurity=False).hexdigest()
        receipt.update(publisher_pdf_url=resolved, pdf_sha256=sha256(body).hexdigest(), pdf_bytes=len(body), pdf_document_md5=digest)
        if digest != doc or len(body) != length or not body.startswith(b"%PDF-"):
            raise ValueError("Publisher full body did not reproduce exact official DocID and length")
        file = LARGE / f"{doc}.pdf"
        file.write_bytes(body)
        receipt.update(status="exact_official_document_md5", source_file=str(file))
    except (requests.RequestException, ValueError, KeyError) as failure:
        receipt.update(status="bounded_larger_publisher_retry_failed", reason=f"{type(failure).__name__}: {failure}")
    report = LARGE / "report.json"
    save(report, {"prior_acquisition_sha256": source_pin, "receipt": receipt, "model_requests": 0})
    pin_id = freeze(LARGE, report, {ACQUIRED / "freeze.json", PREREG / "freeze.json", policy})
    print("DUDE one bounded larger source retry", receipt["status"], pin_id, flush=True)


def measured():
    from qwen_vl_utils import smart_resize

    intake, acquired, recovery = (verify_freeze(p) for p in (PREREG, ACQUIRED, LARGE))
    roster = read(PREREG / "protocol_and_roster.json")["selected"]
    first = read(ACQUIRED / "report.json")
    second = read(LARGE / "report.json")
    if first["preregistered_freeze_sha256"] != intake or second["prior_acquisition_sha256"] != acquired:
        raise ValueError("Publisher MD5 attempt and fixed source roster are mismatched")
    primary = {row["document_id"]: row for row in first["receipts"]}
    retry = second["receipt"]
    known = dict(primary)
    known[retry["document_id"]] = retry
    originals = {row["questionId"]: row for row in read(stock.SOURCE / SOURCE_NAME)}
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = stock.detected.compat_file_digest
    info, broad, dependencies, history = stock.official.SUPPLY.intake.old_identities()
    for folder, key, _ in STAGES:
        previous = folder / "report.json"
        for old in read(previous)[key]:
            pages = ([old] if "identity" in old else old.get("pages", []))
            for page in pages:
                if "identity" in page:
                    broad.add(page.get("parent", old.get("document_id", old.get("mirror_page_id"))), page["identity"], str(previous))
        dependencies.update((previous, folder / "freeze.json"))
    renderer, reader = None, None
    local_assets = set()
    OUT.mkdir(exist_ok=False)
    for item in ("raw", "source_rasters", "images", "review"):
        (OUT / item).mkdir()
    rows, packets, candidates, near = [], [], [], NearIndex()
    counts = Counter(registered_documents=len(roster))
    for row in roster:
        document, page = row["docId"], row["page"]
        parent = f"DUDE_VAL:{document}/{page}"
        receipt = known[document]
        case = {"parent": parent, "docId": document, "source_original_questions": row["questions"],
                "initial_pdf_acquisition": primary[document], "final_pdf_acquisition": receipt}
        rows.append(case)
        if receipt["status"] != "exact_official_document_md5":
            case["status"] = receipt["status"]
            counts[case["status"]] += 1
            continue
        counts["exact_author_pdf_sources"] += 1
        path = Path(receipt["source_file"])
        raw_pdf = path.read_bytes()
        if md5(raw_pdf, usedforsecurity=False).hexdigest() != document or sha(path) != receipt["pdf_sha256"]:
            raise ValueError("Exact original publisher PDF no longer matches its official DocID")
        try:
            payload, image = stock.official.rendered(path, page)
        except (SubprocessError, ValueError) as failure:
            case.update(status="author_page_200dpi_render_failed", render_error=str(failure))
            counts[case["status"]] += 1
            continue
        identity = visual_identity(payload)
        old = stock.official.SUPPLY.intake.historical_match(
            {"parent": parent, "source_url": receipt["source_lineage_url"], "source_image_id": document}, identity, info, broad)
        same = near.match(identity["dhash64"], identity["image_size"])
        case.update(identity=identity, historical_match=old, within_panel_match=same)
        if old or same:
            case["status"] = "known_exposed_or_duplicate_rendered_page"
            counts[case["status"]] += 1
            continue
        near.add(identity["dhash64"], identity["image_size"], parent)
        counts["distinct_exact_native_rasters"] += 1
        raster = OUT / "source_rasters" / f"{document}_{page}.png"
        raster.write_bytes(payload)
        case["source_raster"] = {"path": str(raster), "wh": list(image.size), "sha256": sha(raster)}
        if reader is None:
            model, local_assets = stock.baseline.ocr.model_files()
            reader = stock.baseline.ocr.recognizer(model)
            renderer = stock.baseline.native.frozen_renderer()
        stock.fitz.TOOLS.set_small_glyph_heights(True)
        with stock.fitz.open(stream=raw_pdf, filetype="pdf") as pdf:
            words = stock.pdf_words(pdf[page], image.size)
        complete_vector = bool(words)
        case["word_box_scope"] = "embedded_pdf_text" if complete_vector else "raster_ocr_audit_only"
        if not words:
            detector = stock.locator.Locator()
            local_assets = set(local_assets) | {Path(detector.metadata["model_path"])}
            words = stock.detected_words(image, detector, reader)
        case["native_word_count"] = len(words)
        targets = [stock.option(originals[qid], bound, words, image, reader)
                   for qid, bound in zip(row["question_ids"], row["answer_boxes_xyxy"], strict=True)]
        for target in targets:
            if "field" in target:
                field = target["field"]
                field["id"] = field["id"].replace("DUDE_TRAIN:", "DUDE_VAL:", 1)
        case["registered_raw_fields"] = targets
        counts.update(f"original_field/{target['reason']}" for target in targets)
        if not all("field" in target for target in targets):
            case["status"] = "original_raw_printer_or_exact_referrer_not_confirmed_for_both"
            counts[case["status"]] += 1
            continue
        counts["paired_raw_original_fields_confirmed"] += 1
        if not complete_vector:
            case["status"] = "scan_word_box_completeness_unverified"
            counts[case["status"]] += 1
            continue
        fields = [target["field"] for target in targets]
        record = stock.baseline.page_pair(fields, words, image.size, renderer, counts)
        if record is None:
            case["status"] = "no_two_clean_disjoint_original_8_token_receivers"
            counts[case["status"]] += 1
            continue
        counts["two_independent_original_8_token_receivers"] += 1
        geom = stock.baseline.train.dataset.geometry(image.size, record[0]["value"]["bbox"], smart_resize, renderer)
        if geom is None or prod(geom["context_grid_hw"]) != 70:
            case["status"] = "different_native_whole_page_grid_budget"
            case["actual_geometry"] = geom
            counts[case["status"]] += 1
            continue
        h, w = geom["context_grid_hw"]
        context_wh = w * 32, h * 32
        fit = renderer.fitted_size(*image.size, context_wh)
        base, offset = renderer.canvas(image, context_wh, fit)
        edited = [numeric.measure_receiver(image, base, fit, offset, field["layout"],
                  {"printed": field["value"]["text"], "source_digit_xyxy": stock.baseline.native.box_from_xywh(field["value"]["bbox"])},
                  reader, renderer) for field in record]
        proofs = [entry[1] for entry in edited]
        case.update(fixed_visual_k=[70, 8, 8], context_geometry=geom, independent_optical_receipts=proofs)
        counts["both_numeric_receivers_measured_at_86K"] += 1
        valid = all(p["true_exact_confident"] and not p["sham_exact"] and p["moved_energy_fraction"] >= .75 for p in proofs)
        if not valid:
            case["status"] = "one_or_more_exact_dose_optical_controls_failed"
            counts[case["status"]] += 1
            continue
        strict = all(not p["whole_exact"] and not p["low_exact"] for p in proofs)
        case["status"] = "strict_new_readability_in_both_directions" if strict else "existing_readability_sensitivity_only"
        counts[case["status"]] += 1
        frozen = OUT / "images" / document
        frozen.mkdir()
        context = numeric.DIGIT.native.view_spec(base, "whole_context", frozen / "context.png", 16)
        views = [{arm: numeric.DIGIT.native.view_spec(raster_img, f"local_{i}", frozen / f"{i}_{arm}.png", 16)
                  for arm, raster_img in rasters.items()} for i, (rasters, _) in enumerate(edited)]
        packages = [{"selected_original": i, "order": code, "original_question_ids": [field["id"] for field in record],
                     "arms": {arm: [context, *(views[index][arm if index == i else numeric.ARMS[0]] for index in order)]
                              for arm in numeric.ARMS}} for i in range(2) for code, order in numeric.DIGIT.ORDERS.items()]
        packets.append({"parent": parent, "same_three_views_for_both_original_questions": packages, "total_visual_k": 86})
        candidates.append((parent, document, str(path), identity, payload, words, record, geom, receipt))
    items, pairs, blind = stock.baseline.materialize(OUT, candidates)
    review = OUT / "review"
    save(review / "pair_index.json", {"pairs": pairs})
    save(review / "method.json", {"instructions": stock.baseline.BLIND_METHOD + " Confirm source topic is nonfinancial and both inputs match "
                                  "two uniquely identified printed numeric roles. Inspect the unedited page for additional occurrences of either value.",
                                  "source_split": "DUDE author validation"})
    save(OUT / "manifest.json", {"items": items, "pairs": pairs, "blind_packets": blind, "shared_inputs": packets, "model_requests": 0})
    result = OUT / "report.json"
    save(result, {"preregistered_sha256": intake, "initial_acquisition_sha256": acquired, "bounded_recovery_sha256": recovery,
                  "counts": counts, "rows": rows, "history_fingerprint_scope": history, "native_visual_k": [70, 8, 8],
                  "blind_packets": blind, "model_outcomes_read": False, "vlm_requests": 0})
    final = freeze(OUT, result, {PREREG / "freeze.json", ACQUIRED / "freeze.json", LARGE / "freeze.json", stock.SOURCE / "freeze.json",
                          Path(stock.__file__), Path(numeric.__file__), Path(stock.baseline.__file__), stock.baseline.native.RENDERER,
                          *dependencies, *local_assets})
    print("DUDE author VAL fixed 86K feasibility", dict(counts), final, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--register", action="store_true")
    modes.add_argument("--fetch", action="store_true")
    modes.add_argument("--fetch-large", action="store_true")
    modes.add_argument("--optics", action="store_true")
    args = cli.parse_args()
    if args.register:
        preregister()
    elif args.fetch:
        fetch()
    elif args.fetch_large:
        fetch_large()
    else:
        measured()
