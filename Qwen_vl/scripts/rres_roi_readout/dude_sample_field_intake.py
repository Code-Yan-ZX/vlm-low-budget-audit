"""Check known DUDE author-sample pages on original QA, printed words and native geometry."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
from pathlib import Path, PurePosixPath
from shutil import copy2
from subprocess import PIPE, STDOUT, check_output, run
import sys
import tarfile

from PIL import Image

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import chartqa_field_ocr_reserve as reuse
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import source_lowfail_infovqa_field_train_crossed as crossed
from scripts.rres_roi_readout.stroke_filter_prepare import box_from_xywh, intersection_area, pin, rgb_sha


SUPPLY = crossed.supply
RELEASE = "bfa5bcd170ed554092161beba3ce5e8a335b6931"
SOURCE = SUPPLY.ROOT / "cpu_dude_numeric_pair_supply_20261203"
OUTPUT = SUPPLY.ROOT / "cpu_dude_sample_field_intake_20261203"
SOURCE_SHA = "e34bdcf6d9ad25f747597e586015be65a75129e7e66ea929cea6f0ffa0791f66"
ASSETS = {
    "DUDE_sample_dataset.json": "06ec2b9712369a2366b67cc2933d7620b0cbf2f7267379458f84a23042eb1037",
    "DUDE_sample_pdfs.tar.gz": "e1dc13cbfd8ebf2aa27d1a10f8634955e1442f7c439afbd0a58a525f9bcdb04e",
    "DUDE_sample_OCR.tar.gz": "84eb4a6c090a7b9d0c6d507de7417633de4865aa8769f1380026feea24d37f02",
}
DPI = 200


def collect_archive(path, docs, suffix, containing):
    values = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or containing not in PurePosixPath(member.name).parts or not member.name.endswith(suffix):
                continue
            document = PurePosixPath(member.name).name.removesuffix(suffix)
            if document in docs:
                if document in values:
                    raise ValueError(f"Repeated official archive member for {document}")
                values[document] = (member.name, archive.extractfile(member).read())
    if values.keys() != docs:
        raise ValueError(f"Missing official sample members in {path}")
    return values


def rendered(pdf, page):
    args = ["pdftoppm", "-r", str(DPI), "-f", str(page + 1), "-l", str(page + 1), "-png", "-singlefile", str(pdf)]
    result = run(args, stdout=PIPE, stderr=PIPE, check=True, timeout=25)
    with Image.open(BytesIO(result.stdout)) as image:
        if image.format != "PNG" or image.mode != "RGB":
            raise ValueError(f"Expected the official loader's 200-DPI raster mode at page {page}")
        return result.stdout, image.copy()


def words_for_page(response, page, frame):
    result = []
    for item in response:
        for word in item["Blocks"]:
            if word["BlockType"] != "WORD" or word["Page"] != page + 1:
                continue
            geo = word["Geometry"]
            box = [geo["BoundingBox"][key] for key in ("Left", "Top", "Width", "Height")]
            result.append({"id": word["Id"], "text": word["Text"], "normalized": SUPPLY.dataset.normalize(word["Text"]),
                           "confidence": word["Confidence"], "bbox_normalized_xywh": box,
                           "bbox": [coordinate * frame[i % 2] for i, coordinate in enumerate(box)],
                           "polygon_normalized_xy": [[xy["X"], xy["Y"]] for xy in geo["Polygon"]]})
    return result


def option(row, words, image, answer_box, reader):
    found = SUPPLY.name_candidates(words, row["question"], row["answers"])
    if found is None:
        return None, "official_answer_word_not_exact_unique_confident"
    value, labels = found
    xywh = value["bbox"]
    coords = box_from_xywh(xywh)
    if intersection_area(coords, answer_box) < .50 * xywh[2] * xywh[3]:
        return None, "official_answer_box_does_not_overlap_textract_word"
    box = ocr.tight_box(coords, (0, 0, *image.size))
    digits = ocr.witness.transcribe(*reader, image.crop(box))
    if not ocr.trusted(value["text"], digits):
        return None, "source_raster_tight_numeric_ctc_failed"
    labels = [word for word in labels if SUPPLY.base.native_closures(value, word, image.size)]
    if not labels:
        return None, "no_native_closure_for_an_exact_question_label"
    return {"id": "DUDE_" + row["questionId"], "question_id": row["questionId"], "question": row["question"],
            "answers": row["answers"], "value": value, "label_options": labels, "official_answer_box": answer_box,
            "source_numeric_ocr": digits}, "visible_exact_numeric_with_native_label_option"


def run_intake(samples, source, out):
    if verify_freeze(source) != SOURCE_SHA or any(sha(samples / name) != digest for name, digest in ASSETS.items()):
        raise ValueError("The official sample files or candidate inventory differ")
    sample_ids = {row["docId"] for row in read(samples / "DUDE_sample_dataset.json")}
    source_report = read(source / "report.json")
    scope = [pair for pair in source_report["pairs"] if pair["docId"] in sample_ids
             and pair["docId"] not in source_report["archive_document_matches"]]
    official_rows = {row["questionId"]: row for row in read(source / "DUDE_gt_release-candidate_trainval.json")}
    ids = {pair["docId"] for pair in scope}
    pdfs = collect_archive(samples / "DUDE_sample_pdfs.tar.gz", ids, ".pdf", "sample")
    ocr_files = collect_archive(samples / "DUDE_sample_OCR.tar.gz", ids, "_original.json", "Amazon Textract")
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = reuse.compat_file_digest
    info, broad, history_pins, history = SUPPLY.intake.old_identities()
    reader_path, reader_deps = ocr.model_files()
    reader = ocr.recognizer(reader_path)
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    renderer = SUPPLY.dataset.stock.TOOLS.frozen_renderer()
    out.mkdir(exist_ok=False)
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    original = out / "author_sample"
    original.mkdir()
    pinned_archives = [Path(copy2(samples / name, original / name)) for name in ASSETS]
    documents = out / "documents"
    documents.mkdir()
    raw = out / "raw"
    raw.mkdir()
    for document in sorted(pdfs):
        (documents / f"{document}.pdf").write_bytes(pdfs[document][1])
        (documents / f"{document}_textract.json").write_bytes(ocr_files[document][1])
    grouped = defaultdict(list)
    for pair in scope:
        grouped[pair["docId"], pair["page"]].append(pair)
    siblings, seen_hash, counts = NearIndex(), set(), Counter()
    prepared, patterns, audit, public = [], [], [], []
    for (document, page), candidates in sorted(grouped.items()):
        parent = f"DUDE_VAL:document:{document}:page:{page}"
        pdf = documents / f"{document}.pdf"
        pdf_md5 = hashlib.md5(pdf.read_bytes(), usedforsecurity=False).hexdigest()
        payload, image = rendered(pdf, page)
        identity = visual_identity(payload)
        hashes = {identity[key] for key in ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")}
        trace = {"document_id": document, "page": page, "pdf_member": pdfs[document][0], "ocr_member": ocr_files[document][0],
                 "pdf_md5": pdf_md5, "doc_id_equals_pdf_md5": pdf_md5 == document, "identity": identity, "pairs": []}
        audit.append(trace)
        trace["historical_match"] = SUPPLY.intake.historical_match({"parent": parent, "source_url": "", "source_image_id": document},
                                                                   identity, info, broad)
        trace["within_sample_match"] = siblings.match(identity["dhash64"], identity["image_size"]) or bool(hashes & seen_hash)
        if trace["historical_match"] or trace["within_sample_match"]:
            counts["physical_exclusions"] += 1
            continue
        siblings.add(identity["dhash64"], identity["image_size"], parent)
        seen_hash.update(hashes)
        raw_path = raw / f"{document}_page{page}.png"
        raw_path.write_bytes(payload)
        words = words_for_page(read(documents / f"{document}_textract.json"), page, image.size)
        parent_pairs = []
        for candidate in candidates:
            options, reasons = zip(*(option(official_rows[qid], words, image, box, reader)
                                     for qid, box in zip(candidate["question_ids"], candidate["answer_boxes_xyxy"], strict=True)))
            evidence = {"official_question_ids": candidate["question_ids"], "individual_conditions": reasons}
            trace["pairs"].append(evidence)
            if all(field is not None for field in options):
                counts["exact_dual_label_value_pairs_before_crossed"] += 1
                geometry = crossed.roster({document: options}, {document: (image.size, words)}, smart_resize, renderer)
                if geometry:
                    parent_pairs.extend(geometry[document])
        if not parent_pairs:
            continue
        grouped_pairs = {document: parent_pairs}
        layout, _ = crossed.prefer_eight_token_pairs(grouped_pairs, {document: (image.size, words)}, renderer)
        primary = grouped_pairs[document][0]
        counts[layout[document]] += 1
        counts["pixel_provisional_pairs"] += 1
        # Sample-release identity is bound by author archive SHA, member, page, and two exact OCR witnesses.
        # The authoritative original-byte docId interpretation is retained as a reported limitation.
        batch = out / "review" / "batch_01"
        (batch / "images").mkdir(parents=True, exist_ok=True)
        blind_parent = "DF-" + SUPPLY.ranked(parent)[:12].upper()
        plain = Path("images") / f"{blind_parent}_page.jpg"
        crossed.val.chart_view(image, (0, 0, *image.size), (), (1600, 1800)).save(batch / plain, quality=92, subsampling=0)
        blind_ids = []
        for field in primary["items"]:
            blind = "DQ-" + SUPPLY.ranked(field["id"])[:12].upper()
            blind_ids.append(blind)
            case = {**field, "parent": parent, "blind_id": blind, "blind_parent_id": blind_parent, "page": page,
                    "source_doc_id": document, "sample_pdf_md5_matches_author_docid": pdf_md5 == document,
                    "source_wh": list(image.size), "official_ocr_words": words,
                    "raw": {"path": str(raw_path), "wh": list(image.size), "sha256": sha(raw_path),
                            "rgb_sha256": rgb_sha(image), "dhash64": identity["dhash64"], "exif_orientation": 1}}
            prepared.append(case)
            public.append(crossed.val.stimulus(image, batch, case, str(plain)))
        patterns.append({"blind_parent_id": blind_parent, "blind_ids": blind_ids,
                         "blind_pair_id": "DP-" + SUPPLY.ranked("/".join(blind_ids))[:12].upper()})
    if public:
        save(batch / "stimuli.json", {"items": public, "vlm_requests": 0, "model_outcomes_read": False})
        save(batch / "freeze.json", {"files": [pin(f) for f in sorted(batch.rglob("*")) if f.is_file()]})
        save(out / "review/pair_index.json", {"pairs": patterns})
    save(out / "manifest.json", {"items": prepared, "pairs": patterns, "provisional_sample_release": True,
                                 "independent_confirmation": False, "source_split": "VAL", "vlm_requests": 0})
    save(out / "report.json", {"author_binary_release": RELEASE, "annotation_freeze_sha256": SOURCE_SHA,
                               "overlap_pages": len(grouped), "overlap_pairs": len(scope), "counts": dict(counts),
                               "scope": "Official sample raster and OCR; original PDF byte identity and referents separately gated",
                               "pdftoppm_version": check_output(["pdftoppm", "-v"], stderr=STDOUT).decode(errors="ignore"),
                               "history": history, "audit": audit, "no_vlm_outputs_accessed": True, "gpu_requests": 0})
    pins = {snapshot, source / "freeze.json", source / "report.json", *history_pins, *reader_deps, *pinned_archives,
            *[path for path in out.rglob("*") if path.is_file()]}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(pins)]})
    print(f"Official sample {len(grouped)} pages / {len(scope)} pairs, {dict(counts)}; frozen {verify_freeze(out)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run_intake(args.samples.resolve(strict=True), args.source.resolve(strict=True), args.out.resolve())
