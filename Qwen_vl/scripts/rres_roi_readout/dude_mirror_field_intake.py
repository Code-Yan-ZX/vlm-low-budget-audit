"""Bounded DUDE raster audit on separately attributed retrieval-mirror JPEGs."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
from io import BytesIO
from pathlib import Path
from shutil import copy2
import sys

from PIL import Image

from scripts.rres_auto_roi import locator
from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import UPSTREAM, read, save, verify_freeze
from scripts.rres_roi_readout import chartqa_field_ocr_reserve as ocr
from scripts.rres_roi_readout import dude_sample_field_intake as official
from scripts.rres_roi_readout.stroke_filter_prepare import pin


REVISION = "d8eb10e9341f949e2e62a0cb70601584177e3256"
OUT = official.SUPPLY.ROOT / "cpu_dude_mirror_field_intake_20261203"
# Determine the possible registration from page aspect alone, before reading any numerals.
PORTRAIT_PDF_FRAMES_200DPI = ((1700, 2200), (1654, 2339), (1700, 2800), (2339, 3308))
FRAME_RATIO_TOLERANCE = .003


def reference_frame(size):
    width, height = size
    frames = [frame if height >= width else frame[::-1] for frame in PORTRAIT_PDF_FRAMES_200DPI]
    matches = [frame for frame in frames if abs(height * frame[0] / (width * frame[1]) - 1) <= FRAME_RATIO_TOLERANCE]
    return matches[0] if len(matches) == 1 else None


def select(metadata, available):
    candidates = {}
    for row in metadata["pairs"]:
        if len(row["matching_original_questions"]) == 2:
            key = f"{row['document']}_{row['page']}"
            candidates.setdefault(key, []).append(row)
    fixed = list(candidates)[:8]
    if len(fixed) != 8 or set(fixed) != {path.stem for path in available.glob("*.img")}:
        raise ValueError("Mirror pixels do not match the fixed exact-two-question, row-indexed pilot")
    return {key: candidates[key] for key in fixed}


def check(work, out):
    source = official.SOURCE
    if verify_freeze(source) != official.SOURCE_SHA:
        raise ValueError("The official source annotation roster changed")
    meta = read(work / "mirror_metadata_report.json")
    if meta["revision"] != REVISION:
        raise ValueError("The mirror index must belong to the registered immutable revision")
    fixed = select(meta, work / "mirror_pages")
    pair_index = {frozenset(pair["question_ids"]): pair for pair in read(source / "report.json")["pairs"]}
    qa = {row["questionId"]: row for row in read(source / "DUDE_gt_release-candidate_trainval.json")}
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = ocr.compat_file_digest
    info, broad, history_pins, history = official.SUPPLY.intake.old_identities()
    author = official.OUTPUT
    verify_freeze(author)
    for row in read(author / "report.json")["audit"]:
        broad.add(row["document_id"], row["identity"], str(author / "report.json"))
    detector = locator.Locator()
    reader_path, reader_deps = ocr.ocr.model_files()
    reader = ocr.ocr.recognizer(reader_path)
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    renderer = official.SUPPLY.dataset.stock.TOOLS.frozen_renderer()
    out.mkdir(exist_ok=False)
    snap = Path(copy2(__file__, out / Path(__file__).name))
    receipts = [Path(copy2(work / name, out / name)) for name in
                ("mirror_metadata_report.json", "tree_emrekuruu.json", "mirror_columns.py", "mirror_image_probe.py")]
    pages = out / "pages"
    pages.mkdir()
    near, hashes, findings, counts = NearIndex(), set(), [], Counter()
    for key, candidates in fixed.items():
        path = Path(copy2(work / "mirror_pages" / f"{key}.img", pages / f"{key}.jpg"))
        payload = path.read_bytes()
        identity = visual_identity(payload)
        with Image.open(BytesIO(payload)) as raw:
            if raw.format != "JPEG" or raw.width != 800:
                raise ValueError(f"Unexpected mirror representation {key}")
            image = raw.convert("RGB")
        parent = "DUDE_MIRROR:" + key
        exact_hashes = {identity[key] for key in ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")}
        prior = official.SUPPLY.intake.historical_match({"parent": parent, "source_image_id": key, "source_url": ""},
                                                       identity, info, broad)
        duplicate = near.match(identity["dhash64"], identity["image_size"]) or bool(exact_hashes & hashes)
        frame = reference_frame(image.size)
        row = {"mirror_page_id": key, "path": str(path), "identity": identity, "known_project_match": prior,
               "within_pilot_match": duplicate, "inferred_200dpi_reference_frame": frame, "pairs": []}
        findings.append(row)
        if prior or duplicate:
            counts["physical_identity_excluded"] += 1
            continue
        near.add(identity["dhash64"], identity["image_size"], parent)
        hashes.update(exact_hashes)
        if not frame:
            counts["reference_frame_unverified"] += 1
            continue
        words, row["ocr"] = ocr.detect_words(image, detector, reader)
        for evidence in candidates:
            pair = pair_index[frozenset(evidence["matching_original_questions"])]
            xscale, yscale = image.width / frame[0], image.height / frame[1]
            scaled = [[x * xscale, y * yscale, xx * xscale, yy * yscale] for x, y, xx, yy in pair["answer_boxes_xyxy"]]
            options, states = zip(*(official.option(qa[qid], words, image, box, reader)
                                    for qid, box in zip(pair["question_ids"], scaled, strict=True)))
            trial = {"official_questions": pair["question_ids"], "scaled_official_boxes_xyxy": scaled, "states": states}
            row["pairs"].append(trial)
            counts.update(states)
            if not all(options):
                continue
            geometry = official.crossed.roster({key: options}, {key: (image.size, words)}, smart_resize, renderer)
            if geometry:
                trial["crossed_geometry"] = geometry[key][0]
                counts["provisional_crossed_candidates"] += 1
    save(out / "report.json", {"mirror_repository": "emrekuruu/DUDE", "mirror_revision": REVISION,
                               "scale_basis": "unambiguous standard paper aspect and 800px mirror width; estimated reference frame",
                               "official_pdf_or_pixel_identity_verified": False, "complete_word_boxes_available": False,
                               "counts": dict(counts), "pages": findings, "historical_inventory": history,
                               "vlm_requests": 0, "model_outcomes_consulted": False, "physical_admission": False})
    deps = {snap, source / "freeze.json", author / "freeze.json", author / "report.json", out / "report.json",
            Path(detector.metadata["model_path"]), Path(locator.__file__), *history_pins, *reader_deps, *receipts, *pages.glob("*.jpg")}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(deps)]})
    print("Mirror intake", len(findings), "pages", dict(counts), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    check(args.work.resolve(strict=True), args.out.resolve())
