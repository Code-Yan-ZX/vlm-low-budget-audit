"""Screen a higher-resolution appended author row/column label band on fresh TAT-DQA pages."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import combinations, product
from math import ceil, floor
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import re
import sys

from PIL import Image

from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_native_context_label_intake as prior
from scripts.rres_roi_readout.stroke_filter_prepare import pin


pilot, native, confirmation = prior.pilot, prior.native, prior.confirmation
OUT = confirmation.ROOT / "cpu_tatdqa_appended_label_band_intake_20261203"
SOURCE = prior.OUT
YEAR = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)")
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
CANVASES = {8: ((128, 64), (64, 128)), 12: ((192, 64), (128, 96), (96, 128), (64, 192)),
            16: ((256, 64), (128, 128), (64, 256))}


def tokens(text):
    return WORDS.findall(pilot.train.dataset.normalize(text))


def cue_candidates(asked, rival, words):
    terms = pilot.source_intake.terms
    own = (terms(asked["question"]) | set(YEAR.findall(asked["question"]))) - (
        terms(rival["question"]) | set(YEAR.findall(rival["question"])))
    sequence = tokens(asked["question"])
    target = native.box_from_xywh(asked["value"]["bbox"])
    block_words = {}
    for word in words:
        block_words.setdefault(word["block"], []).append(word)
    found = []
    for block in block_words.values():
        for i in range(len(block)):
            for n in range(1, min(4, len(block) - i) + 1):
                section = block[i:i + n]
                text = " ".join(word["text"] for word in section)
                terms_in_label = tokens(text)
                if not terms_in_label or not own.intersection(terms_in_label) or not any(
                        sequence[idx:idx + len(terms_in_label)] == terms_in_label
                        for idx in range(len(sequence) - len(terms_in_label) + 1)):
                    continue
                if pilot.source_intake.numeric(text) is not None and not YEAR.fullmatch(text.strip()):
                    continue
                boxes = [native.box_from_xywh(word["bbox"]) for word in section]
                if not all(min(x[3], y[3]) > max(x[1], y[1]) for x, y in combinations(boxes, 2)):
                    continue
                source = (min(x[0] for x in boxes), min(x[1] for x in boxes), max(x[2] for x in boxes), max(x[3] for x in boxes))
                axis = prior.in_field_axis(source, target)
                if axis is None:
                    continue
                near = min(abs(source[0] + source[2] - target[0] - target[2]), abs(source[1] + source[3] - target[1] - target[3]))
                found.append({"source_xyxy": source, "text": text, "axis": axis, "author_word_ids": [word["id"] for word in section],
                              "semantic_year": bool(YEAR.fullmatch(text.strip())), "near": near,
                              "question_qualifiers": sorted(own.intersection(terms_in_label))})
    return sorted(found, key=lambda row: (-len(row["question_qualifiers"]), -len(row["author_word_ids"]), row["near"], row["source_xyxy"]))


def aligned(first, second):
    if first["axis"] != second["axis"] or first["text"].casefold() == second["text"].casefold():
        return False
    a, b = (row["source_xyxy"] for row in (first, second))
    if first["axis"] == "row":
        return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) <= max(a[1], b[1])
    return min(a[3], b[3]) > max(a[1], b[1]) and min(a[2], b[2]) <= max(a[0], b[0])


def layout_band(cues, values, words, frame, renderer, fixed_k):
    a, b = (cue["source_xyxy"] for cue in cues)
    margin = .3 * min(a[3] - a[1], b[3] - b[1])
    source = (max(0, floor(min(a[0], b[0]) - margin)), max(0, floor(min(a[1], b[1]) - margin)),
              min(frame[0], ceil(max(a[2], b[2]) + margin)), min(frame[1], ceil(max(a[3], b[3]) + margin)))
    if any(native.intersection_area(source, value) for value in values):
        return None
    cue_ids = {key for cue in cues for key in cue["author_word_ids"]}
    other_numbers = [word["id"] for word in words if word["id"] not in cue_ids
                     and pilot.source_intake.numeric(word["text"]) is not None
                     and native.intersection_area(source, native.box_from_xywh(word["bbox"]))]
    variants = []
    canvas_choices = ((fixed_k, CANVASES[fixed_k]),) if fixed_k else ((8, CANVASES[8]), (16, CANVASES[16]))
    for tokens_k, options in canvas_choices:
        for canvas in options:
            fit = renderer.fitted_size(source[2] - source[0], source[3] - source[1], canvas)
            origin = tuple((outer - inner) // 2 for outer, inner in zip(canvas, fit, strict=True))
            projected = [native.project_box(cue["source_xyxy"], source, fit, origin) for cue in cues]
            shortest = min(min(box[2] - box[0], box[3] - box[1]) for box in projected)
            if shortest >= native.MIN_SIDE:
                variants.append((tokens_k, -shortest, canvas, fit, origin, projected))
    if not variants:
        return None
    k, height, canvas, fit, origin, projections = min(variants)
    return {"source_box": source, "canvas_wh": canvas, "fitted_wh": fit, "origin_xy": origin,
            "content_xyxy": (*origin, origin[0] + fit[0], origin[1] + fit[1]), "visual_tokens": k,
            "label_tight_projected_boxes": projections, "printed_target_boxes_outside_band": True,
            "other_printed_numeric_words_in_band": other_numbers, "min_projected_glyph_side": -height}


def select_options(questions, words, frame, renderer, resize, stats, fixed_k, total_k):
    layouts = {item["id"]: pilot.numeric_layouts(item, words, frame, renderer) for item in questions}
    candidates = []
    for a, b in sorted(combinations(questions, 2), key=lambda p: prior.stable("/".join(row["id"] for row in p))):
        if (a["key"] == b["key"] or a["percent"] != b["percent"] or a["scale"] != b["scale"]
                or pilot.format_rank(a, b) != (0, 0) or a["question"] == b["question"]):
            continue
        native_pair = next(((x, y) for x, y in product(layouts[a["id"]], layouts[b["id"]])
                            if not native.intersection_area(x["source_box"], y["source_box"])), None)
        if native_pair is None:
            continue
        stats["same_format_native_digit_pairs"] += 1
        geometry = pilot.train.dataset.geometry(frame, a["value"]["bbox"], resize, renderer)
        if geometry is None:
            continue
        height, width = geometry["context_grid_hw"]
        if total_k is not None and height * width + 16 + fixed_k != total_k:
            stats["excluded_by_exact_total_tokens"] += 1
            continue
        qualified = [cue_candidates(x, y, words) for x, y in ((a, b), (b, a))]
        stats["pairs_with_two_exact_question_qualifiers"] += all(qualified)
        variants = []
        values = [native.box_from_xywh(f["value"]["bbox"]) for f in (a, b)]
        for x, y in product(*qualified):
            if not aligned(x, y):
                continue
            stats["aligned_two_qualifier_options"] += 1
            band = layout_band((x, y), values, words, frame, renderer, fixed_k)
            if band:
                band["image_grid_thw"] = [1, band["canvas_wh"][1] // 16, band["canvas_wh"][0] // 16]
                band["expected_total_visual_tokens"] = height * width + 16 + band["visual_tokens"]
                key = (len(band["other_printed_numeric_words_in_band"]), band["visual_tokens"], -band["min_projected_glyph_side"],
                       band["source_box"])
                variants.append((key, x, y, band))
        if variants:
            key, left, right, band = min(variants, key=lambda row: row[0])
            pair = [{**field, "id": field["id"].replace("TATDQA_DEV:", "TATDQA_TRAIN:", 1), "layout": layout,
                     "exact_semantic_qualifier": cue, "label_band": band} for field, layout, cue in
                    zip((a, b), native_pair, (left, right), strict=True)]
            candidates.append((key, pair, geometry))
    return min(candidates, key=lambda row: row[0]) if candidates else None


def label_ocr(payload, pair, renderer, reader):
    with Image.open(BytesIO(payload)) as image:
        real = image.convert("RGB")
    geometry = pair[0]["label_band"]
    rendered, origin = renderer.canvas(real, geometry["canvas_wh"], geometry["fitted_wh"], box=geometry["source_box"])
    if tuple(origin) != tuple(geometry["origin_xy"]):
        raise ValueError("On-disk band origin differs from projected geometry")
    verified = []
    for item, target in zip(pair, geometry["label_tight_projected_boxes"], strict=True):
        cue = item["exact_semantic_qualifier"]
        source = pilot.ocr.tight_box(cue["source_xyxy"], (0, 0, *real.size))
        projected = pilot.ocr.tight_box(target, geometry["content_xyxy"])
        readings = {name: pilot.ocr.witness.transcribe(*reader, img.crop(box)) for name, img, box in
                    (("source", real, source), ("appended", rendered, projected))}
        passed = all(pilot.ocr.trusted(cue["text"], reading) for reading in readings.values())
        verified.append({"proposal": cue, "readings": readings, "passes_exact_on_both": passed})
    return verified


def stage(cached, out, fixed_k, total_k):
    pin_source = verify_freeze(SOURCE)
    receipt = read(cached / "receipt.json")
    report = read(SOURCE / "report.json")
    if receipt["native_screen_freeze_sha256"] != pin_source:
        raise ValueError("Fresh OCR projection does not rebind the frozen native context complement")
    ids = report["candidate_doc_ids"]
    source_docs = {r["doc"]["uid"]: r for r in read(confirmation.OUT / "source/tatdqa_dataset_train.json")}
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    renderer, stats, options = native.frozen_renderer(), Counter(), []
    for uid in ids:
        member = f"train/{uid}.json"
        f = cached / f"{uid}.json"
        if sha(f) != receipt["member_receipts"][member]["member_sha256"]:
            raise ValueError("Author OCR source changed between fresh projections")
        doc = source_docs[uid]
        for num, page in enumerate(read(f)["pages"], 1):
            words = pilot.source_intake.page_words(page)
            fields = pilot.source_intake.answer_mapping(doc["questions"], page, words, Counter())
            if len(fields) < 2:
                continue
            frame = page["bbox"][2:]
            if selected := select_options(fields, words, frame, renderer, smart_resize, stats, fixed_k, total_k):
                rank, pair, geometry = selected
                parent = f"TATDQA_TRAIN:{uid}/{num}"
                options.append(((*rank[:3], prior.stable(parent)), parent, confirmation.name(doc), f"train/{uid}.pdf",
                                num, frame, words, pair, geometry))
    if stats["same_format_native_digit_pairs"] != report["counts"]["same_format_and_two_numeric_layouts"]:
        raise ValueError("Digit geometry did not replay the exact predeclared fresh subcohort")
    stats["geometry_pages"] = len(options)
    for k in CANVASES:
        stats[f"geometry_pages_{k}_tokens"] = sum(row[-2][0]["label_band"]["visual_tokens"] == k for row in options)
    print("Preflight", dict(stats), flush=True)
    chosen, attempts, evidence, dependencies, additional_history = [], [], [], [], {}
    out.mkdir(exist_ok=False)
    (out / "raw").mkdir()
    (out / "source").mkdir()
    if options:
        _, info, broad, dependencies, additional_history = prior.cohort()
        reader_file, reader_deps = pilot.ocr.model_files()
        dependencies = set(dependencies) | set(reader_deps)
        reader = pilot.ocr.recognizer(reader_file)
        with TemporaryDirectory(prefix="tatdqa-appended-label-band-") as temp:
            root = Path(temp)
            archive = confirmation.PartialZip(root)
            paths = list(dict.fromkeys(row[3] for row in options))
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(archive.read, paths))
            eligible, attempts = pilot.shortlist(archive, options, info, broad, len(options), root, reader)
            for entry in eligible:
                parent, _, member, _, payload, _, pair, _, _ = entry
                reviewed = label_ocr(payload, pair, renderer, reader)
                evidence.append({"parent": parent, "label_readings": reviewed})
                if all(row["passes_exact_on_both"] for row in reviewed):
                    for item, result in zip(pair, reviewed, strict=True):
                        item["appended_label_ocr"] = result
                    chosen.append(entry)
                    (out / "source" / Path(member).name).write_bytes(archive.cache[member])
                    copy2(cached / Path(member).with_suffix(".json").name, out / "source")
            save(out / "source" / "pdf_member_receipts.json", archive.reads)
    items, pairs, packets = pilot.materialize(out, chosen)
    public = out / "review"
    public.mkdir(exist_ok=True)
    save(public / "pair_index.json", {"pairs": pairs})
    save(public / "method.json", {"instructions": pilot.BLIND_METHOD, "value_mark": "orange", "source_split": confirmation.SPLIT})
    common = {"source_split": confirmation.SPLIT, "study_kind": "separate_native_digit_crops_and_appended_continuous_label_band",
              "registered_appended_band_tokens": fixed_k, "registered_total_visual_tokens": total_k,
              "unchanged_original_context_and_number_rasters_by_design": True, "bf16_packing_verified": False,
              "model_outcomes_read": False, "training": False, "vlm_requests": 0}
    save(out / "manifest.json", {**common, "items": items, "pairs": pairs, "review_packets": packets})
    save(out / "report.json", {**common, "prior_native_context_freeze_sha256": pin_source, "stage_counts": stats,
                               "physical_attempts": attempts, "appended_label_ocr": evidence, "new_blind_pages": len(pairs),
                               "archive_history": additional_history,
                               "geometric_band_candidates": [{"parent": r[1], "band": r[-2][0]["label_band"],
                                                              "qualifiers": [f["exact_semantic_qualifier"] for f in r[-2]]} for r in options]})
    snap = Path(copy2(__file__, out / Path(__file__).name))
    cached_receipt = Path(copy2(cached / "receipt.json", out / "source" / "ocr_range_receipts.json"))
    pins = {snap, cached_receipt, SOURCE / "report.json", SOURCE / "freeze.json", Path(prior.__file__), Path(pilot.__file__),
            native.RENDERER, *dependencies}
    pins.update(p for p in out.rglob("*") if p.is_file())
    save(out / "freeze.json", {"files": [pin(p) for p in sorted(pins)]})
    print("Appended-band intake", len(pairs), "blind pages", verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cached", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--band-k", type=int, choices=tuple(CANVASES))
    parser.add_argument("--total-visual-k", type=int)
    opts = parser.parse_args()
    if opts.total_visual_k is not None and opts.band_k is None:
        parser.error("--total-visual-k requires a fixed --band-k")
    stage(opts.cached.resolve(strict=True), opts.out.resolve(), opts.band_k, opts.total_visual_k)
