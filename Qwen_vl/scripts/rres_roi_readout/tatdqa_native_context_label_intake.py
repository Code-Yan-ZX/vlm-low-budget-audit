"""Prospective TAT-DQA TRAIN rank-complement intake for native row and column cues."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import json
import sys

from PIL import Image

from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_numeric_confirmation_intake as confirmation
from scripts.rres_roi_readout.stroke_filter_prepare import pin


pilot, native = confirmation.pilot, confirmation.pilot.native
SOURCE = confirmation.OUT
OUT = confirmation.ROOT / "cpu_tatdqa_native_context_label_intake_20261203"
SALT = "tatdqa-native-context-label-rank-complement-v1"
PDF_LIMIT = 24
PARENT_LIMIT = 8


def stable(value):
    return sha256(f"{SALT}/{value}".encode()).hexdigest()


def cohort():
    before = verify_freeze(SOURCE)
    report = read(SOURCE / "report.json")
    already_opened = set(report["fixed_doc_ids"])
    info, broad, pins, history, forbidden_reports = confirmation.inherited_catalog()
    for row in report["physical_attempts"]:
        forbidden_reports.add(row["source_document"])
        if row.get("identity"):
            broad.add(row["parent"], row["identity"], str(SOURCE / "report.json"))
    newer = SOURCE.with_name("cpu_tatdqa_numeric_confirmation_exposure_20261203")
    verify_freeze(newer)
    for entry in read(newer / "report.json")["source_inventories"]:
        folder = SOURCE.parent / entry["directory"]
        for path in (folder / "report.json", folder / "intake.json"):
            if not path.is_file():
                continue
            data = read(path)
            for key in ("identity_audit", "audit", "pages", "physical_identity_checks", "rows"):
                for index, row in enumerate(data.get(key, [])):
                    if row.get("identity"):
                        broad.add(row.get("parent") or f"{folder.name}/{index}", row["identity"], str(path))
            pins.add(path)
    data = SOURCE / "source/tatdqa_dataset_train.json"
    if sha(data) != confirmation.QA_SHA256:
        raise ValueError("The author annotations no longer match the selected revision")
    rows = [doc for doc in read(data) if confirmation.initial_q_rows(doc)
            and confirmation.name(doc) not in forbidden_reports and doc["doc"]["uid"] not in already_opened]
    rows.sort(key=lambda doc: stable(doc["doc"]["uid"]))
    pins.update((SOURCE / "freeze.json", SOURCE / "report.json", newer / "freeze.json", newer / "report.json", data))
    return rows, info, broad, pins, {"prior_train_intake": before, "prior_opened_train_ocr_ids": len(already_opened),
                                     "prior_physical_report_names": len(forbidden_reports), "canonical_history": history}


def context_projection(frame, geometry, renderer):
    rows, cols = geometry["context_grid_hw"]
    canvas = (cols * 32, rows * 32)
    fit = renderer.fitted_size(*frame, canvas)
    origin = tuple((whole - active) // 2 for whole, active in zip(canvas, fit, strict=True))
    content = (*origin, origin[0] + fit[0], origin[1] + fit[1])
    return canvas, fit, origin, content


def in_field_axis(label, value):
    lx0, ly0, lx1, ly1 = label
    vx0, vy0, vx1, vy1 = value
    ylim = .65 * max(ly1 - ly0, vy1 - vy0)
    xcross = min(lx1, vx1) > max(lx0, vx0)
    if lx1 <= vx0 and abs((ly0 + ly1 - vy0 - vy1) / 2) <= ylim:
        return "row"
    if ly1 <= vy0 and xcross:
        return "column"
    return None


def native_cues(field, other, words, projected, content, numeric, frequency):
    only_own = pilot.source_intake.terms(field["question"]) - pilot.source_intake.terms(other["question"])
    value = native.box_from_xywh(field["value"]["bbox"])
    candidates = []
    for label in words:
        if label["normalized"] not in only_own or frequency[label["normalized"]] != 1:
            continue
        source = native.box_from_xywh(label["bbox"])
        axis = in_field_axis(source, value)
        if axis is None:
            continue
        box = projected[label["id"]]
        if min(box[2] - box[0], box[3] - box[1]) < 2:
            continue
        guard = native.integer_box(box, margin=2)
        if tuple(native.clip_box(guard, content)) != tuple(guard):
            continue
        cell = native.lattice_closure(guard, 32)
        if any(native.intersection_area(cell, number) for number in numeric):
            continue
        if any(word["id"] != label["id"] and native.intersection_area(guard, projected[word["id"]]) for word in words):
            continue
        distance = abs(source[0] + source[2] - value[0] - value[2]) + abs(source[1] + source[3] - value[1] - value[3])
        candidates.append({"word": label, "relation": axis, "source_xyxy": source,
                           "projected_xyxy": box, "guard_xyxy": guard, "merger_closure_xyxy": cell,
                           "source_block_same_as_value": label["block"] == field["value"]["block"],
                           "source_distance": distance})
    return sorted(candidates, key=lambda row: (not row["source_block_same_as_value"], row["source_distance"], row["word"]["id"]))


def page_options(questions, words, frame, renderer, resize, stats):
    freq = Counter(word["normalized"] for word in words)
    layouts = {item["id"]: pilot.numeric_layouts(item, words, frame, renderer) for item in questions}
    for a, b in sorted(combinations(questions, 2), key=lambda p: stable("/".join(row["id"] for row in p))):
        if (a["key"] == b["key"] or a["percent"] != b["percent"] or a["scale"] != b["scale"]
                or pilot.format_rank(a, b) != (0, 0) or a["question"] == b["question"]):
            continue
        stats["same_normalized_format_pairs"] += 1
        matching = next(((x, y) for x, y in product(layouts[a["id"]], layouts[b["id"]])
                         if not native.intersection_area(x["source_box"], y["source_box"])), None)
        if matching is None:
            continue
        stats["same_format_and_two_numeric_layouts"] += 1
        geometry = pilot.train.dataset.geometry(frame, a["value"]["bbox"], resize, renderer)
        if geometry is None:
            continue
        _, fit, origin, content = context_projection(frame, geometry, renderer)
        projected = {word["id"]: native.project_box(native.box_from_xywh(word["bbox"]), (0, 0, *frame), fit, origin) for word in words}
        numerals = [projected[word["id"]] for word in words if pilot.source_intake.numeric(word["text"]) is not None]
        cues = [native_cues(x, y, words, projected, content, numerals, freq) for x, y in ((a, b), (b, a))]
        stats["pairs_with_one_clean_aligned_context_cue"] += any(cues)
        if native_pair := next(((x, y) for x, y in product(*cues)
                                if not native.intersection_area(x["merger_closure_xyxy"], y["merger_closure_xyxy"])), None):
            out = []
            for field, layout, cue in zip((a, b), matching, native_pair, strict=True):
                out.append({**field, "id": field["id"].replace("TATDQA_DEV:", "TATDQA_TRAIN:", 1),
                            "layout": layout, "label": cue["word"], "native_context_cue": cue})
            return out, geometry
    return None


def independent_cue_ocr(payload, pair, geometry, renderer, reader):
    with Image.open(BytesIO(payload)) as raw:
        full = raw.convert("RGB")
    canvas, fit, origin, bounds = context_projection(full.size, geometry, renderer)
    compressed, render_origin = renderer.canvas(full, canvas, fit)
    if render_origin != origin:
        raise ValueError("Stock context content positions changed")
    receipts = []
    for item in pair:
        cue = item["native_context_cue"]
        source = pilot.ocr.tight_box(cue["source_xyxy"], (0, 0, *full.size))
        low = pilot.ocr.tight_box(cue["projected_xyxy"], bounds)
        readings = {role: pilot.ocr.witness.transcribe(*reader, image.crop(roi)) for role, image, roi in
                    (("source", full, source), ("context", compressed, low))}
        reference = cue["word"]["text"]
        receipts.append({"question_id": item["id"], "printed": reference, "word_readings": readings,
                         "source_confident": pilot.ocr.trusted(reference, readings["source"]),
                         "context_confident": pilot.ocr.trusted(reference, readings["context"])})
    return receipts


def stage(out):
    rows, info, broad, pins, history = cohort()
    stats = Counter(metadata_complement_documents=len(rows), distinct_report_names=len({confirmation.name(d) for d in rows}))
    print(dict(stats), flush=True)
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    renderer = native.frozen_renderer()
    reader_file, reader_deps = pilot.ocr.model_files()
    reader = pilot.ocr.recognizer(reader_file)
    with TemporaryDirectory(prefix="tatdqa-native-context-") as temp:
        work = Path(temp)
        archive = confirmation.PartialZip(work)
        paths = [f"train/{doc['doc']['uid']}.json" for doc in rows]
        with ThreadPoolExecutor(max_workers=12) as pool:
            documents = list(pool.map(archive.read, paths))
        possible = []
        for doc, content in zip(rows, documents, strict=True):
            uid = doc["doc"]["uid"]
            for p, page in enumerate(json.loads(content)["pages"], 1):
                words = pilot.source_intake.page_words(page)
                questions = pilot.source_intake.answer_mapping(doc["questions"], page, words, stats)
                if len(questions) < 2:
                    continue
                stats["pages_with_two_author_number_spans"] += 1
                frame = page["bbox"][2:]
                if result := page_options(questions, words, frame, renderer, smart_resize, stats):
                    pair, geometry = result
                    parent = f"TATDQA_TRAIN:{uid}/{p}"
                    possible.append((stable(parent), parent, confirmation.name(doc), f"train/{uid}.pdf", p, frame, words, pair, geometry))
        stats["pages_with_two_clean_context_label_cells_and_numeric_rois"] = len(possible)
        print(dict(stats), flush=True)
        selected = sorted(possible)[:PDF_LIMIT]
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(archive.read, dict.fromkeys(row[3] for row in selected)))
        numerically_valid, attempts = pilot.shortlist(archive, selected, info, broad, PDF_LIMIT, work, reader)
        chosen, lexical = [], []
        for entry in numerically_valid:
            parent, _, _, _, payload, _, pair, geometry, _ = entry
            evidence = independent_cue_ocr(payload, pair, geometry, renderer, reader)
            lexical.append({"parent": parent, "readings": evidence})
            if all(row["source_confident"] for row in evidence):
                for item, audit in zip(pair, evidence, strict=True):
                    item["native_context_cue"]["cpu_ocr"] = audit
                chosen.append(entry)
        out.mkdir(exist_ok=False)
        (out / "raw").mkdir()
        sources = out / "source"
        sources.mkdir()
        copy2(archive.index, sources / archive.index.name)
        for _, _, member, *_ in chosen[:PARENT_LIMIT]:
            for file in (member, Path(member).with_suffix(".json").as_posix()):
                (sources / Path(file).name).write_bytes(archive.cache[file])
    items, pairs, packets = pilot.materialize(out, chosen[:PARENT_LIMIT])
    public = out / "review"
    public.mkdir(exist_ok=True)
    save(public / "pair_index.json", {"pairs": pairs})
    save(public / "method.json", {"instructions": pilot.BLIND_METHOD, "value_mark": "orange",
                                  "source_split": confirmation.SPLIT,
                                  "extra_manual_check": "Identify the row or column label visibly linking the marked number to the original question."})
    stats.update(numerically_and_physically_verified=len(numerically_valid), source_labels_ocr_verified=len(chosen),
                 two_context_labels_ocr_verified=sum(all(c["native_context_cue"]["cpu_ocr"]["context_confident"] for c in entry[6]) for entry in chosen))
    common = {"source_split": confirmation.SPLIT, "source_release": confirmation.REVISION,
              "study_kind": "paired_native_context_row_or_column_labels_and_separate_numeric_rois", "model_outcomes_read": False,
              "training": False, "vlm_requests": 0}
    save(out / "manifest.json", {**common, "items": items, "pairs": pairs, "review_packets": packets})
    save(out / "report.json", {**common, "counts": stats, "prior_catalog": history, "physical_attempts": attempts,
                               "label_cpu_ocr": lexical, "candidate_doc_ids": [r["doc"]["uid"] for r in rows],
                               "source_zip_ranges": archive.reads, "source_zip_lfs_sha256": confirmation.ARCHIVE_LFS,
                               "source_zip_url": confirmation.URL, "blind_admission": "pending"})
    snap = Path(copy2(__file__, out / Path(__file__).name))
    pins.update({snap, Path(confirmation.__file__), Path(pilot.__file__), Path(native.__file__), native.RENDERER, *reader_deps})
    pins.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(p) for p in sorted(pins)]})
    print(dict(stats), "public pages", len(pairs), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    stage(args.out.resolve())
