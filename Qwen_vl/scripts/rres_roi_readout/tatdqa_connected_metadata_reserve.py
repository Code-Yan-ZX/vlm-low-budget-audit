"""Screen the remaining pinned TAT-DQA metadata for connected row/column crops."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_appended_label_band_intake as source
from scripts.rres_roi_readout import tatdqa_fresh_connected_fields as fresh
from scripts.rres_roi_readout import tatdqa_native_connected_fields as connected
from scripts.rres_roi_readout import tatdqa_native_cue_geometry as geometry
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin


OUT = fresh.ROOT / "cpu_tatdqa_connected_metadata_reserve_20261203"
MIN_GLYPH_BOX_PX = 6


def candidates(words, fields, frame, renderer, stats):
    records = []
    digit_words = {w["id"]: geometry.xyxy(w["bbox"]) for w in words if any(c.isdigit() for c in w["text"])}
    for a, b in combinations(fields, 2):
        if (a["key"] == b["key"] or a["percent"] != b["percent"] or a["scale"] != b["scale"]
                or source.pilot.format_rank(a, b) != (0, 0) or a["question"] == b["question"]):
            continue
        stats["two_original_questions_same_format"] += 1
        left = source.cue_candidates(a, b, words)
        right = source.cue_candidates(b, a, words)
        for cue_a, cue_b in product(left, right):
            cues = (cue_a, cue_b)
            if not source.aligned(*cues) or any(any(c.isdigit() for c in cue["text"]) for cue in cues):
                continue
            stats["two_alphabetic_aligned_native_cues"] += 1
            spans = []
            for item, cue in zip((a, b), cues, strict=True):
                value_id = item["value"]["id"]
                target = digit_words[value_id]
                cue_box = cue["source_xyxy"]
                bounds = geometry.union([target, cue_box])
                if any(intersection_area(bounds, box) for uid, box in digit_words.items() if uid != value_id):
                    break
                shape, fit = fresh.band.fit_canvas(renderer, bounds, connected.CANVASES[fresh.LOCAL_K])
                projected_height = min(target[3] - target[1], cue_box[3] - cue_box[1]) * fit[1] / (bounds[3] - bounds[1])
                if projected_height < MIN_GLYPH_BOX_PX:
                    break
                spans.append({"authored_query_id": item["id"], "question": item["question"], "original_cue": cue,
                              "original_number_bbox": target, "connected_bbox": bounds, "canvas_wh": shape,
                              "fitted_wh": fit, "smaller_projected_box_height_px": projected_height})
            if len(spans) == 2:
                rank = (-min(item["smaller_projected_box_height_px"] for item in spans),
                        -sum(len(cue["author_word_ids"]) for cue in cues), a["id"], b["id"])
                records.append((rank, spans))
    return min(records, key=lambda r: r[0]) if records else None


def run(cache, out):
    from qwen_vl_utils import smart_resize

    source_hash = verify_freeze(source.SOURCE)
    cache_manifest = read(cache / "receipt.json")
    if (cache_manifest["native_screen_freeze_sha256"] != source_hash or out.exists()):
        raise ValueError("Expected the exact official metadata cache and a new reserve output")
    reserved, files = fresh.source_pairs()
    excluded = {pair[0]["parent"].split(":", 1)[1].split("/", 1)[0] for pair, _, _ in reserved}
    # The separately rejected VMware page is also held out of the reserve.
    excluded.update(row["parent"].split(":", 1)[1].split("/", 1)[0]
                    for row in read(fresh.ROOT / "cpu_tatdqa_appended_label_band12_affine_intake_20261203/manifest.json")["items"])
    corpus = source.confirmation.OUT / "source/tatdqa_dataset_train.json"
    if sha(corpus) != source.confirmation.QA_SHA256:
        raise ValueError("Author QA release changed")
    docs = {record["doc"]["uid"]: record for record in read(corpus)}
    renderer = source.native.frozen_renderer()
    counts, possible, member_hashes = Counter(), [], {}
    ordered = read(source.SOURCE / "report.json")["candidate_doc_ids"]
    for uid in ordered:
        if uid in excluded:
            continue
        file = cache / f"{uid}.json"
        expected = cache_manifest["member_receipts"][f"train/{uid}.json"]["member_sha256"]
        if sha(file) != expected:
            raise ValueError("An official pinned OCR archive member changed")
        member_hashes[uid] = expected
        counts["documents"] += 1
        doc = docs[uid]
        for index, page in enumerate(read(file)["pages"], 1):
            words = source.pilot.source_intake.page_words(page)
            fields = source.pilot.source_intake.answer_mapping(doc["questions"], page, words, Counter())
            if len(fields) < 2:
                continue
            frame = page["bbox"][2:]
            setup = source.pilot.train.dataset.geometry(frame, fields[0]["value"]["bbox"], smart_resize, renderer)
            if not setup or setup["context_grid_hw"][0] * setup["context_grid_hw"][1] != fresh.CONTEXT_K:
                continue
            counts["paired_metadata_pages_with_70_context_tokens"] += 1
            possible_pair = candidates(words, fields, frame, renderer, counts)
            if possible_pair:
                rank, rows = possible_pair
                possible.append((rank, {"parent": f"TATDQA_TRAIN:{uid}/{index}",
                                        "source_document": source.confirmation.name(doc),
                                        "ocr_member_sha256": expected, "fields": rows}))
    out.mkdir(exist_ok=False)
    path = out / "report.json"
    save(path, {"scope": "Outcome-independent source annotations only, no blind review, rendered pixels or CPU optics.",
                "selected_fresh_or_rejected_source_doc_ids_excluded": sorted(excluded),
                "source_census_freeze_sha256": source_hash, "visual_k": [70, 14, 14],
                "counts": {**counts, "candidate_pages": len(possible)},
                "candidate_pages": [row for _, row in sorted(possible, key=lambda r: r[0])],
                "source_ocr_member_hashes": member_hashes, "vlm_requests": 0})
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    receipt = Path(copy2(cache / "receipt.json", out / "official_ocr_archive_receipt.json"))
    files.extend((path, snapshot, receipt, corpus, source.SOURCE / "freeze.json", source.SOURCE / "report.json"))
    save(out / "freeze.json", {"files": [pin(p) for p in files]})
    print(dict(counts), "candidate_pages", len(possible), verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    run(args.cache.resolve(strict=True), args.out.resolve())
