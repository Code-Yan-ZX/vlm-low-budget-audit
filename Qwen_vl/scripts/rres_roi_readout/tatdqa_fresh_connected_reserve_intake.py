"""Publish answer-blind TAT-DQA packets after strict connected native optical checks."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from xml.etree.ElementTree import ParseError
import hashlib

from PIL import Image
from lxml import etree

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_appended_label_band_affine as affine
from scripts.rres_roi_readout import tatdqa_connected_metadata_reserve as metadata
from scripts.rres_roi_readout import tatdqa_fresh_connected_fields as fresh
from scripts.rres_roi_readout import tatdqa_native_connected_fields as connected
from scripts.rres_roi_readout import tatdqa_native_cue_geometry as geometry
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = fresh.ROOT / "cpu_tatdqa_connected_native_reserve_intake_20261203_v2"
METADATA_SHA = "ebd1d700de7846c288ead7b0a007ee3719b3371ff24273d978cdde0e981fe3fd"
source = metadata.source


def register_pdf(pdf, page, frame):
    try:
        return affine.pdf_raster(pdf, page, frame)
    except ParseError:
        # Some PDF text control characters make Poppler's XML unparsable.
        p = str(page)
        xml = affine.command(["pdftotext", "-f", p, "-l", p, "-bbox-layout", "-enc", "UTF-8", str(pdf), "-"])
        decoded = etree.fromstring(xml, etree.XMLParser(recover=True, no_network=True, resolve_entities=False))
        page_node, = (node for node in decoded.iter() if isinstance(node.tag, str) and node.tag.endswith("}page"))
        pts = [float(page_node.get(key)) for key in ("width", "height")]
        payload = affine.command(["pdftoppm", "-scale-to-x", str(frame[0]), "-scale-to-y", str(frame[1]),
                                  "-f", p, "-l", p, "-png", "-singlefile", str(pdf)])
        with Image.open(BytesIO(payload)) as png:
            actual = list(png.size)
        dims = [a - f for a, f in zip(actual, frame, strict=True)]
        trace = {"annotator_wh": frame, "rendered_wh": actual, "dimension_delta": dims,
                 "embedded_xml_requires_recovery": True, "pdf_sha256": sha(pdf)}
        if any(abs(item) > 1 for item in dims) or abs((pts[0] / pts[1]) / (frame[0] / frame[1]) - 1) > .015:
            return None, None, trace | {"reason": "pdf_registration_outside_dimension_tolerance"}
        px = [a / s for a, s in zip(actual, pts, strict=True)]
        words = [{"normalized": source.pilot.train.dataset.normalize("".join(node.itertext())),
                  "rendered_xyxy": affine.scale_box([float(node.get(key)) for key in ("xMin", "yMin", "xMax", "yMax")], px)}
                 for node in page_node.iter() if isinstance(node.tag, str) and node.tag.endswith("}word")]
        return payload, words, trace | {"annotator_to_rendered_scale_xy": [a / f for a, f in zip(actual, frame, strict=True)],
                                       "pdf_points_to_rendered_scale_xy": px, "pdf_points_page_wh": pts, "pdf_page": page}


def reassociate(candidate, fields, scale):
    chosen = []
    for metadata_field in candidate["fields"]:
        item = fields[metadata_field["authored_query_id"]]
        cue = metadata_field["original_cue"]
        value = affine.scaled_word(item["value"], scale)
        if geometry.xyxy(item["value"]["bbox"]) != metadata_field["original_number_bbox"]:
            raise ValueError("Mapped author answer word no longer agrees with the geometry census")
        new_support = fresh.int_box(geometry.xyxy(value["bbox"]))
        chosen.append({**item, "id": item["id"].replace("TATDQA_DEV:", "TATDQA_TRAIN:", 1), "value": value,
                       "layout": {"source_box": new_support},
                       "exact_semantic_qualifier": {**cue, "source_xyxy": affine.scale_box(cue["source_xyxy"], scale)}})
    return chosen


def stage(cache, meta, out):
    from qwen_vl_utils import smart_resize
    from collections import Counter

    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = geometry.compat_file_digest
    if out.exists() or verify_freeze(meta) != METADATA_SHA:
        raise ValueError("Expected the fixed fresh metadata pool and new intake directory")
    raw_docs = source.confirmation.OUT / "source/tatdqa_dataset_train.json"
    if sha(raw_docs) != source.confirmation.QA_SHA256:
        raise ValueError("Official authored questions have changed")
    docs = {doc["doc"]["uid"]: doc for doc in read(raw_docs)}
    _, info, broad, historical_paths, provenance = source.prior.cohort()
    paired, fresh_receipts = fresh.source_pairs()
    exclude_reports = {pair[0]["source_document"] for pair, _, _ in paired}
    known = set()
    for pair, _, _ in paired:
        row = pair[0]
        broad.add(row["parent"], row["source_identity"], "fresh_connected_candidate_control")
    planned = read(meta / "report.json")["candidate_pages"]
    chosen, attempts, source_files = [], [], []
    reader_name, reader_deps = fresh.ocr.model_files()
    reader = fresh.ocr.recognizer(reader_name)
    renderer = source.native.frozen_renderer()
    cache_pdfs = cache / "pdfs_12"
    cache_receipt = cache_pdfs / "pdf_receipts.json"
    cached = read(cache_receipt)["members"]
    out.mkdir(exist_ok=False)
    (out / "raw").mkdir()
    exact_pdfs = out / "source"
    exact_pdfs.mkdir()
    with TemporaryDirectory(prefix="ccf-tat-connected-reserve-") as isolated:
        temporary = Path(isolated)
        archive = source.confirmation.PartialZip(temporary)

        def fetch(member):
            pdf = cache_pdfs / Path(member).name
            if member in cached and pdf.is_file():
                if sha(pdf) != cached[member]["member_sha256"]:
                    raise ValueError("Cached TAT TRAIN PDF differs from the verified range receipt")
                return pdf.read_bytes()
            return archive.read(member)

        candidates = [row for row in planned if row["source_document"] not in exclude_reports]
        paths = [f"train/{row['parent'].split(':', 1)[1].split('/', 1)[0]}.pdf" for row in candidates]
        with ThreadPoolExecutor(max_workers=6) as pool:
            pdfs = list(pool.map(fetch, paths))
        for row, member, data in zip(candidates, paths, pdfs, strict=True):
            origin_doc = Path(member).stem
            document = row["source_document"]
            attempt = {"parent": row["parent"], "source_document": document, "member": member}
            attempts.append(attempt)
            if document in known:
                attempt["rejection"] = "same_underlying_report_already_selected"
                continue
            registered_file = cache / f"{origin_doc}.json"
            if sha(registered_file) != row["ocr_member_sha256"]:
                raise ValueError("The exact metadata member changed")
            page_num = int(row["parent"].rsplit("/", 1)[1])
            annotation = read(registered_file)["pages"][page_num - 1]
            frame = annotation["bbox"][2:]
            original_words = source.pilot.source_intake.page_words(annotation)
            answer_fields = {f["id"]: f for f in source.pilot.source_intake.answer_mapping(
                docs[origin_doc]["questions"], annotation, original_words, Counter())}
            pdf = temporary / Path(member).name
            pdf.write_bytes(data)
            payload, embedded, receipt = register_pdf(pdf, page_num, frame)
            attempt["registration"] = receipt
            if payload is None:
                continue
            identity = source.pilot.visual_identity(payload)
            witness = source.pilot.train.intake.historical_match(
                {"parent": row["parent"], "source_url": document, "source_image_id": f"{origin_doc}_{page_num}.png"},
                identity, info, broad)
            attempt.update({"identity": identity, "history_matches": witness})
            if witness:
                attempt["rejection"] = "prior_project_identity"
                continue
            scale = receipt["annotator_to_rendered_scale_xy"]
            words = [affine.scaled_word(word, scale) for word in original_words]
            pair = reassociate(row, answer_fields, scale)
            pdf_centers = [affine.pdf_intersection(field["value"], embedded) for field in pair]
            attempt["pdf_answer_registration"] = pdf_centers
            if any(len(matches) != 1 for matches in pdf_centers):
                attempt["rejection"] = "ambiguous_embedded_word_center"
                continue
            with Image.open(BytesIO(payload)) as encoded:
                raw = encoded.convert("RGB")
            geometry_row = source.pilot.train.dataset.geometry(raw.size, pair[0]["value"]["bbox"], smart_resize, renderer)
            if geometry_row is None:
                attempt["rejection"] = "actual_context_shape_unavailable"
                continue
            gh, gw = geometry_row["context_grid_hw"]
            if gh * gw != fresh.CONTEXT_K:
                attempt["rejection"] = "registered_context_budget_changed_after_pdf_rendering"
                continue
            wh = (gw * 32, gh * 32)
            fit = renderer.fitted_size(*raw.size, wh)
            low, offset = renderer.canvas(raw, wh, fit)
            for index, field in enumerate(pair):
                field.update(parent=row["parent"], official_ocr_words=words, blind_id=f"as_yet_unpublished_{index}")
            eligibility, _ = fresh.try_case(pair, "original_registered_qualifiers", raw, low,
                                             {"context_fitted_wh": fit, "context_origin_xy": offset}, renderer, reader)
            attempt["optics"] = eligibility
            if not eligibility["strict_alphabetic_two_values_only"]:
                continue
            known.add(document)
            broad.add(row["parent"], identity, "new_connected_reserve")
            chosen.append((row["parent"], document, member, identity, payload, words, pair, geometry_row, receipt))
            pdf_path = exact_pdfs / pdf.name
            pdf_path.write_bytes(data)
            source_files.extend((pdf_path, Path(copy2(registered_file, exact_pdfs / registered_file.name))))
        requests = exact_pdfs / "pdf_range_receipts.json"
        save(requests, {"new_archive": archive.reads, "cache_receipt_sha256": sha(cache_receipt)})
    items, pairs, packets = source.pilot.materialize(out, chosen)
    public = out / "review"
    public.mkdir(exist_ok=True)
    save(public / "method.json", {"instructions": source.pilot.BLIND_METHOD, "value_mark": "orange",
                                  "source_split": source.confirmation.SPLIT})
    save(public / "pair_index.json", {"pairs": pairs})
    manifest, report = out / "manifest.json", out / "report.json"
    save(manifest, {"vlm_requests": 0, "study_kind": "prospective_strict_connected_native_tatdqa_reserve",
                    "items": items, "pairs": pairs, "review_packets": packets})
    save(report, {"vlm_requests": 0, "metadata_freeze_sha256": METADATA_SHA, "published_blind_pages": len(pairs),
                  "attempts": attempts, "excluded_reports": sorted(exclude_reports), "historical_catalog": provenance,
                  "still_required": "Independent answer-blind human review of every public packet before VLM input approval."})
    snap = Path(copy2(__file__, out / Path(__file__).name))
    pins = {snap, raw_docs, cache_receipt, meta / "freeze.json", meta / "report.json", *historical_paths,
            *fresh_receipts, *reader_deps, *source_files, source.native.RENDERER}
    pins.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(pins)]})
    print("Fresh connected optical and raw reserve", len(pairs), "public blind pages", verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--metadata", type=Path, default=metadata.OUT)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    stage(args.cache.resolve(strict=True), args.metadata.resolve(strict=True), args.out.resolve())
