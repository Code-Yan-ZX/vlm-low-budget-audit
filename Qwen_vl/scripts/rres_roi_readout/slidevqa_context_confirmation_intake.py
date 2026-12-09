"""Materialize the next fixed-ranked SlideVQA pages and audit explicit whole-context cues."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from shutil import copy2
import json
import sys

from PIL import Image

from scripts.rres_auto_roi import locator
from scripts.rres_keep_where.data import visual_identity
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import slidevqa_field_intake as old
from scripts.rres_roi_readout import slidevqa_numeric_gold_adapter as gold
from scripts.rres_roi_readout import tatdqa_numeric_confirmation_intake as archive
from scripts.rres_roi_readout import tatdqa_numeric_only_intake as base
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


OUT = old.OUT.with_name("cpu_slidevqa_context_confirmation_intake_20261203")
START, STOP = 8, 18
SALT = "slidevqa-context-confirmation-v1"


def opaque(prefix, value):
    return prefix + sha256(f"{SALT}/{value}".encode()).hexdigest()[:12].upper()


def value_options(page, words, authors, image, reader, stats):
    fields = []
    score = base.source_intake.score
    for q in page["questions"]:
        row = authors[q["id"]]
        if (row["question"] != q["question"] or row["evidence_pages"] != [page["page"]]
                or row["image_urls"][page["page"] - 1] != page["image_url"]):
            raise ValueError("Original frozen slide question and page mapping diverged")
        truth = score.numeric(row["answer"], q["question"])
        if truth is None or truth[1] == "dot_separated_date":
            continue
        stats["numeric_author_questions"] += 1
        options = [word for word in words if score.numeric(word["text"], q["question"]) == truth]
        if len(options) != 1:
            continue
        word = options[0]
        box = old.ocr.tight_box(base.native.box_from_xywh(word["bbox"]), (0, 0, *image.size))
        readout = old.ocr.witness.transcribe(*reader, image.crop(box))
        if old.ocr.trusted(word["text"], readout):
            fields.append({"id": f"SlideVQA_dev:{q['id']}", "question": q["question"], "question_id": q["id"],
                           "answers": list(dict.fromkeys([row["answer"], word["text"]])), "value": word,
                           "source_digit_ctc": readout, "numeric_key": str(truth[0])})
            stats["unique_source_ocr_digits"] += 1
    return fields


def cue_witnesses(item, rival, words, raw, low, origin, fit, reader):
    terms = base.source_intake.terms
    unique = terms(item["question"]) - terms(rival["question"])
    frame = (*origin, origin[0] + fit[0], origin[1] + fit[1])
    digit = {row["value"]["id"] for row in (item, rival)}
    proposals = []
    for word in words:
        if word["id"] in digit or not (shared := terms(word["text"]) & unique):
            continue
        raw_box = base.native.box_from_xywh(word["bbox"])
        if any(base.native.intersection_area(raw_box, base.native.box_from_xywh(row["value"]["bbox"])) for row in (item, rival)):
            continue
        source = old.ocr.tight_box(raw_box, (0, 0, *raw.size))
        tight = old.ocr.tight_box(base.native.project_box(raw_box, (0, 0, *raw.size), fit, origin), frame)
        a, b = [old.ocr.witness.transcribe(*reader, view.crop(box)) for view, box in ((raw, source), (low, tight))]
        if old.ocr.trusted(word["text"], a):
            proposals.append({"printed_candidate": word["text"], "question_terms": sorted(shared), "source_xyxy": source,
                              "context_xyxy": tight, "source_reading": a, "context_reading": b,
                              "context_exact_confident": old.ocr.trusted(word["text"], b)})
    return sorted(proposals, key=lambda row: (not row["context_exact_confident"], -len(row["question_terms"]), row["source_xyxy"]))


def qualified_pair(fields, words, image, renderer, smart_resize, reader, stats):
    choices = []
    layouts = {field["id"]: base.numeric_layouts(field, words, image.size, renderer) for field in fields}
    for a, b in combinations(fields, 2):
        if a["numeric_key"] == b["numeric_key"] or a["value"]["id"] == b["value"]["id"]:
            continue
        stats["distinct_printed_author_pairs"] += 1
        for first, second in product(layouts[a["id"]], layouts[b["id"]]):
            if base.native.intersection_area(first["source_box"], second["source_box"]) != 0:
                continue
            geometry = base.train.dataset.geometry(image.size, a["value"]["bbox"], smart_resize, renderer)
            if not geometry:
                break
            height, width = geometry["context_grid_hw"]
            canvas = (width * 32, height * 32)
            fit = renderer.fitted_size(*image.size, canvas)
            context, origin = renderer.canvas(image, canvas, fit)
            cues = [cue_witnesses(x, y, words, image, context, origin, fit, reader) for x, y in ((a, b), (b, a))]
            count = sum(bool(c) and c[0]["context_exact_confident"] for c in cues)
            stats["native_numeric_geometry_pairs"] += 1
            fields = [{**field, "layout": layout, "geometry": geometry, "context_cue_witnesses": evidence}
                      for field, layout, evidence in zip((a, b), (first, second), cues, strict=True)]
            choices.append((count, sum(bool(c) for c in cues), fields))
            break
    return max(choices, key=lambda row: row[:2]) if choices else None


def stage(work, out):
    if verify_freeze(old.SOURCE) != old.SOURCE_SHA or verify_freeze(gold.AUTHORS) != gold.AUTHORS_SHA:
        raise ValueError("Expected the exact author-ranked projection and authoritative gold source")
    verify_freeze(old.OUT)
    source_report = read(old.SOURCE / "report.json")
    qa_source = gold.AUTHORS / "dev.jsonl"
    if sha(qa_source) != source_report["source"]["computed_sha256"]:
        raise ValueError("Author DEV question and gold bytes differ from the released snapshot")
    authors = {row["qa_id"]: row for row in map(json.loads, qa_source.read_text().splitlines())}
    excluded = {row["doc_id"] for row in source_report["source_archive_identity_hits"]}
    ordered = sorted((row for row in source_report["broad_same_slide_candidates"] if row["doc_id"] not in excluded),
                     key=lambda row: sha256(f"{row['doc_id']}/{row['page']}".encode()).hexdigest())
    if {(r["doc_id"], r["page"]) for r in ordered[:START]} != {(r["doc_id"], r["page"]) for r in read(old.OUT / "intake.json")["rows"]}:
        raise ValueError("The initial eight ranked slides changed")
    probes = read(work / "receipts.json")
    info, broad, pins, history, _ = archive.inherited_catalog()
    previous = ((old.OUT, "intake.json", "rows", "doc_id"),
                (archive.OUT, "report.json", "physical_attempts", "parent"))
    checked_decks = {r["doc_id"] for r in ordered[:START]}
    for directory, filename, group, key in previous:
        verify_freeze(directory)
        path = directory / filename
        pins.update((path, directory / "freeze.json"))
        for row in read(path)[group]:
            if row.get("identity"):
                broad.add(row[key], row["identity"], str(path))
    detector = locator.Locator()
    reader_path, deps = old.ocr.model_files()
    reader = old.ocr.recognizer(reader_path)
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    renderer = base.native.frozen_renderer()
    out.mkdir(exist_ok=False)
    (out / "author_images").mkdir()
    (out / "raw").mkdir()
    stats, inventory, chosen = Counter(), [], []
    for rank, (row, probe) in enumerate(zip(ordered[START:STOP], probes, strict=True), START + 1):
        if any(row[key] != probe[key] for key in ("doc_id", "page", "image_url")):
            raise ValueError("Downloaded image differs from its fixed candidate rank")
        trace = {"rank": rank, "acquisition": {k: v for k, v in probe.items() if k != "path"}}
        inventory.append(trace)
        if not probe.get("path"):
            stats["author_public_url_unavailable"] += 1
            continue
        path = Path(probe["path"])
        if sha(path) != probe["sha256"]:
            raise ValueError("The acquired author slide bytes changed")
        parent = f"SlideVQA_dev:{row['doc_id']}/{row['page']}"
        archived = Path(copy2(path, out / "author_images" / f"rank_{rank:02d}{path.suffix}"))
        identity = visual_identity(archived.read_bytes())
        hit = base.train.intake.historical_match({"parent": parent, "source_url": row["image_url"], "source_image_id": row["doc_id"]},
                                                 identity, info, broad)
        trace.update(identity=identity, history_match=hit, previous_deck=row["doc_id"] in checked_decks, author_file=str(archived))
        if hit or row["doc_id"] in checked_decks:
            stats["identity_or_deck_excluded"] += 1
            continue
        broad.add(parent, identity, str(archived))
        stats["independent_author_slides"] += 1
        with Image.open(archived) as raw:
            image = raw.convert("RGB")
        words, detailed = old.prior.detect_words(image, detector, reader)
        trace["cpu_ocr"] = detailed
        fields = value_options(row, words, authors, image, reader, stats)
        trace["exact_original_fields"] = len(fields)
        selected = qualified_pair(fields, words, image, renderer, smart_resize, reader, stats)
        if selected is None:
            continue
        context_cues, source_cues, fields = selected
        trace.update(pair_ids=[field["id"] for field in fields], context_cue_count=context_cues, source_cue_count=source_cues)
        stats["geometry_parents"] += 1
        stats["two_source_cue_candidates"] += source_cues == 2
        stats["two_context_cue_candidates"] += context_cues == 2
        # Geometry suffices for a number-referent review. Exact OCR cue evidence stays private as a physical stratum.
        checked_decks.add(row["doc_id"])
        chosen.append((parent, row, archived, image, words, context_cues, fields))
    items, pairs, packets = publish(out, chosen)
    index = out / "review" / "pair_index.json"
    index.parent.mkdir(exist_ok=True)
    save(index, {"pairs": pairs})
    save(out / "review" / "method.json", {"instructions": base.BLIND_METHOD, "value_mark": "orange",
                                         "source_split": "author SlideVQA development split"})
    common = {"source_release": old.supply.REV, "source_split": "author SlideVQA development split",
              "context_cues_are_automatic_not_semantic_admission": True, "model_outcomes_read": False, "vlm_requests": 0}
    save(out / "manifest.json", {**common, "items": items, "pairs": pairs, "review_packets": packets})
    save(out / "report.json", {**common, "fixed_candidate_ranks": [START + 1, STOP], "counts": stats,
                               "historical_physical_catalog": history, "physical_intake_rows": inventory})
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    pins.update({snapshot, old.SOURCE / "freeze.json", gold.AUTHORS / "freeze.json", qa_source, *deps, locator.MODEL_PATH})
    pins.update(p for p in out.rglob("*") if p.is_file())
    save(out / "freeze.json", {"files": [pin(p) for p in sorted(pins)]})
    print(dict(stats), "public candidate pairs", len(pairs), verify_freeze(out), flush=True)


def publish(out, chosen):
    items, pairs, receipts = [], [], []
    for index, (parent, page, author, image, words, cue_count, fields) in enumerate(chosen, 1):
        batch = out / "review" / f"batch_{index:02d}"
        (batch / "images").mkdir(parents=True)
        chart_id = opaque("SN-", parent)
        path = out / "raw" / f"{chart_id}.png"
        image.save(path)
        original = {"path": str(path), "sha256": sha(path), "wh": list(image.size), "rgb_sha256": rgb_sha(image)}
        overview = Path("images") / "whole.jpg"
        base.review.chart_view(image, (0, 0, *image.size), (), (1600, 1800)).save(batch / overview, quality=92, subsampling=0)
        public, qids = [], []
        for field in fields:
            blind = opaque("SQ-", field["id"])
            row = {**field, "parent": parent, "raw": original, "source_wh": list(image.size), "blind_id": blind,
                   "blind_parent_id": chart_id, "source_author_image": pin(author), "source_page_url": page["image_url"],
                   "source_deck": page["doc_id"], "source_deck_url": page["deck_url"], "detected_ocr_words": words,
                   "parent_context_exact_cue_count": cue_count}
            items.append(row)
            qids.append(blind)
            public.append(base.stimuli(image, batch, row, str(overview)))
        pairs.append({"blind_pair_id": opaque("SP-", parent), "blind_parent_id": chart_id, "blind_ids": qids})
        save(batch / "stimuli.json", {"items": public, "vlm_requests": 0, "model_outcomes_read": False})
        save(batch / "freeze.json", {"files": [pin(p) for p in sorted(batch.rglob("*")) if p.is_file()]})
        receipts.append({"batch": batch.name, "questions": len(qids), "freeze_sha256": verify_freeze(batch)})
    return items, pairs, receipts


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=OUT)
    opts = cli.parse_args()
    stage(opts.work.resolve(strict=True), opts.out.resolve())
