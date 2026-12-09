"""Run and score a CPU-only ceiling for field-level PDF source selection."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import re
from shutil import copy2
from time import perf_counter
import unicodedata

import fitz

from scripts.rres_pdf_fields import extractbench_intake as intake
from scripts.rres_pdf_fields import hybrid_ocr as hybrid
from scripts.rres_repair.common import read, save, sha, status, verify_freeze


SOURCES = ("drawn", "selectable", "regional", "all_residual", "raster")
DEFAULT_RUN = intake.OUT.with_name("cpu_extractbench_field_readings_20261203")


def register(run, panel):
    pin = verify_freeze(panel)
    run.mkdir(parents=True, exist_ok=False)
    snapshot = run / "snapshot"
    snapshot.mkdir()
    save(run / "protocol.json", {"source_panel": str(panel), "panel_sha256": pin, "source_arms": SOURCES,
                                "training": False, "gpu_requests": 0,
                                "score": ("Screening only. Exact rendered phrase match after Unicode case/line-space cleanup "
                                          "at the author box. Readings do not see annotations. Require a native-only correct "
                                          "anchor and a raster-only, independently grounded rescue on the same physical page."),
                                "minimum_pages_with_joint_advantage": 4, "minimum_independent_rescues": 8})
    files = [run / "protocol.json", panel / "freeze.json", *(Path(copy2(src, snapshot)) for src in (__file__, hybrid.__file__))]
    save(run / "freeze.json", {"files": [{"path": str(f), "sha256": sha(f)} for f in files]})


def generate(run, panel, engine):
    inventory = read(panel / "manifest.json")["items"]
    out = run / "private_readings"
    out.mkdir(exist_ok=True)
    for index, item in enumerate(inventory, 1):
        result = out / f"{item['key']}.json"
        if result.is_file():
            continue
        source = panel / "pdf" / item["pdf_name"]
        if sha(source) != item["pdf_sha256"]:
            raise ValueError("A registered PDF changed")
        with fitz.open(source) as document:
            page = document[item["panel_page"] - 1]
            readings = {}
            clocks = {}
            native = engine.native(page, include_hidden=True)
            readings.update(selectable=native, drawn=[r for r in native if r.source == "native_drawn"])
            for key, reader in (("raster", lambda: engine.ocr(page)), ("regional", lambda: engine.hybrid(page)),
                                ("all_residual", lambda: engine.hybrid(page, all_residual=True))):
                start = perf_counter()
                readings[key] = reader() if key == "raster" or readings["drawn"] else readings["raster"]
                clocks[key] = (perf_counter() - start) * 1000
            save(result, {"private": True, "pdf_sha256": item["pdf_sha256"], "page_rect": list(page.rect),
                          "derotation": list(page.derotation_matrix), "image_regions": [list(box) for box in hybrid.raster_regions(page)],
                          "arm_readings": {key: [asdict(r) for r in rows] for key, rows in readings.items()}, "diagnostic_wall_ms": clocks})
        status(run, "cpu_reading", pages_done=index, pages_registered=len(inventory), gpu_requests=0)


def normalized(text):
    replacements = str.maketrans({"−": "-", "‘": "'", "’": "'", "“": '"', "”": '"'})
    return " ".join(unicodedata.normalize("NFKC", text).translate(replacements).casefold().split())


def coverage(subject, by):
    return (subject & by).get_area() / subject.get_area() if subject.get_area() else 0.0


def matches(readings, box, reference):
    """Ground quoted spans at the expected box; keep numerals' punctuation and sign."""
    reference = normalized(reference)
    no_space = reference.replace(" ", "")
    joined = []
    # For a multiword OCR line, use a conservative character-window position and check its overlap.
    phrase = re.escape(reference).replace(r"\ ", r"\s*")
    numeric = re.fullmatch(r"[+-]?\d[\d.,]*%?", reference)
    literal = re.compile(r"(?<![\w.,+-])" + phrase + r"(?![\w.,%])" if numeric else r"(?<!\w)" + phrase + r"(?!\w)")
    for word in readings:
        word_box = fitz.Rect(word["box"])
        if coverage(box, word_box) < 0.15 and coverage(word_box, box) < 0.35:
            continue
        form = normalized(word["text"])
        if coverage(word_box, box) >= 0.35 and form:
            joined.append((word_box.y0, word_box.x0, form, word_box))
        for hit in literal.finditer(form):
            left = word_box.x0 + word_box.width * hit.start() / len(form)
            right = word_box.x0 + word_box.width * hit.end() / len(form)
            subspan = fitz.Rect(left, word_box.y0, right, word_box.y1)
            if coverage(subspan, box) >= 0.30 and coverage(box, subspan) >= 0.20:
                return True
    for items in (sorted(joined), sorted(joined, key=lambda r: (r[1], r[0], r[2]))):
        if len(items) < 2:
            continue
        texts = "".join(item[2].replace(" ", "") for item in items)
        if texts == no_space:
            return True
    return False


def score_example(item, record, references):
    native_size = fitz.Rect(record["page_rect"])
    transform = fitz.Matrix(*record["derotation"])
    results = []
    for field, inputs in references.items():
        flags = dict.fromkeys(SOURCES, False)
        image_backed = False
        boxes = []
        for e in inputs:
            x, y, w, h = e["box_xywh"]
            width, height = native_size.width, native_size.height
            displayed = fitz.Rect(x * width, y * height, (x + w) * width, (y + h) * height) & native_size
            box = displayed * transform
            if box.is_empty:
                raise ValueError("Grounding box is outside the source page")
            boxes.append(list(box))
            image_backed |= any(coverage(box, fitz.Rect(region)) >= 0.5 for region in record["image_regions"])
            for key, rows in record["arm_readings"].items():
                flags[key] |= matches(rows, box, e["quote"])
        results.append({"field": field, "boxes_unrotated": boxes, "raster_overlaps_grounding": image_backed,
                        "exact_phrase": flags})
    anchors = [row for row in results if row["exact_phrase"]["drawn"] and not row["exact_phrase"]["raster"]]
    rescues = [row for row in results if row["raster_overlaps_grounding"] and row["exact_phrase"]["raster"]
               and not row["exact_phrase"]["regional"] and not row["exact_phrase"]["all_residual"]]
    unique = []
    location_boxes = []
    for row in rescues:
        boxes = [fitz.Rect(box) for box in row["boxes_unrotated"]]
        if all(max(coverage(box, other), coverage(other, box)) < 0.50 for box in boxes for other in location_boxes):
            unique.append(row["field"])
            location_boxes.extend(boxes)
    return {"key": item["key"], "branch": item["branch"], "fields": len(results), "fields_score": results,
            "has_drawn_words": bool(record["arm_readings"]["drawn"]), "image_regions": len(record["image_regions"]),
            "native_only_anchor_count": len(anchors), "full_ocr_rescues_over_hybrids": len(rescues),
            "distinct_rescues_over_both_hybrids": len(unique), "independent_rescue_paths": unique}


def score(run, panel):
    items = read(panel / "manifest.json")["items"]
    references = read(panel / "references_private.json")
    readings = sorted((run / "private_readings").glob("*.json"))
    if len(readings) != len(items):
        raise RuntimeError("Read all source pages before opening annotation scoring")
    scores = []
    counts = Counter()
    for item in items:
        record = read(run / "private_readings" / f"{item['key']}.json")
        if record["pdf_sha256"] != item["pdf_sha256"] or set(record["arm_readings"]) != set(SOURCES):
            raise ValueError("Readings were collected for a different frozen input")
        scored = score_example(item, record, references[item["key"]])
        scores.append(scored)
        for field in scored["fields_score"]:
            count_key = f"{scored['branch']}/fields"
            counts[count_key] += 1
            for arm, good in field["exact_phrase"].items():
                counts[f"{scored['branch']}/{arm}_correct"] += good
    qualified = [row for row in scores if row["native_only_anchor_count"] and row["distinct_rescues_over_both_hybrids"]]
    locations = sum(row["distinct_rescues_over_both_hybrids"] for row in qualified)
    save(run / "report.json", {"scope": "Exploratory CPU phrase visibility with scorer-only boxes. No field extraction model or official benchmark metric.",
                               "registered_pages": len(items), "registered_fields": sum(row["fields"] for row in scores),
                               "automated_text_match_counts": dict(counts), "mixed_rescue_pages": len(qualified),
                               "unique_rescues_on_mixed_pages": locations, "needs_blind_visual_review": len(qualified) >= 4 and locations >= 8,
                               "pages": scores, "training": False, "gpu_requests": 0})
    evidence = [run / "freeze.json", run / "report.json", run / "runtime.json", panel / "freeze.json", *readings]
    save(run / "scored_freeze.json", {"files": [{"path": str(f), "sha256": sha(f)} for f in evidence]})
    status(run, "complete", pages_done=len(items), opportunity_pages=len(qualified), opportunity_locations=locations, gpu_requests=0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=intake.OUT)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    panel, run = args.panel.resolve(), args.run.resolve()
    if not run.exists():
        register(run, panel)
    verify_freeze(run)
    if (run / "report.json").is_file():
        raise FileExistsError("Results already exist")
    contract = read(run / "protocol.json")
    if contract["panel_sha256"] != verify_freeze(panel):
        raise ValueError("The intake freeze does not match this run")
    engine = hybrid.PageReader()
    if any(provider != "CPUExecutionProvider" for provider in engine.metadata["providers"]):
        raise ValueError("A non-CPU OCR provider was selected")
    save(run / "runtime.json", engine.metadata | {"pymupdf": fitz.VersionBind})
    generate(run, panel, engine)
    score(run, panel)


if __name__ == "__main__":
    main()
