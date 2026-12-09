"""Try scorer-provided crops on both-hybrid misses as an explicit ceiling."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2

import fitz
from PIL import Image

from scripts.rres_pdf_fields import extractbench_intake as intake, extractbench_opportunity as study, hybrid_ocr
from scripts.rres_repair.common import read, save, sha, verify_freeze


DEFAULT = study.DEFAULT_RUN.with_name("cpu_extractbench_reference_crop_ceiling_20261203")
PADDINGS = (1.5, 3.0)
DPI = 230


def region_reply(page, box, padding, recognizer):
    crop = (fitz.Rect(box) + (-padding, -padding, padding, padding)) * page.rotation_matrix & page.rect
    if crop.is_empty:
        return ""
    bitmap = page.get_pixmap(dpi=DPI, clip=crop, colorspace=fitz.csRGB, alpha=False)
    image = Image.frombytes("RGB", (bitmap.width, bitmap.height), bitmap.samples)
    return hybrid_ocr.ocr_words.transcribe(*recognizer, image)["text"]


def eligible(row):
    flags = row["exact_phrase"]
    return row["raster_overlaps_grounding"] and not flags["regional"] and not flags["all_residual"]


def run_probe(out, trial, panel, anchor):
    if out.exists():
        raise FileExistsError(out)
    report, pin = trial / "report.json", trial / "scored_freeze.json"
    if read(trial / "status.json")["stage"] != "complete":
        raise ValueError("The registered source reader is incomplete")
    for row in read(pin)["files"]:
        if sha(row["path"]) != row["sha256"]:
            raise ValueError("An original reader receipt changed")
    verify_freeze(panel)
    if sha(hybrid_ocr.RECOGNIZER) != hybrid_ocr.ocr_words.MODEL_SHA:
        raise ValueError("The independent CPU OCR reader changed")
    source = {item["key"]: item for item in read(panel / "manifest.json")["items"]}
    provenance = read(panel / "references_private.json")
    out.mkdir(parents=True)
    protocol = out / "protocol.json"
    save(protocol, {"padding_pt": PADDINGS, "dpi": DPI, "training": False, "gpu_requests": 0, "anchor": anchor,
                    "scope": ("Diagnostic only: use the ground-truth field crop to see whether the frozen OCR recognizer can "
                              "read both masked-hybrid misses. Require a directly matched drawn field on the page. "
                              "The native-only anchor additionally requires that whole-page OCR misses that field. "
                              "A rescue must match the reference on both crop paddings.")})
    code = Path(copy2(__file__, out))
    inputs = [pin, panel / "freeze.json", hybrid_ocr.RECOGNIZER, protocol, code]
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in inputs]})
    engine = hybrid_ocr.ocr_models.recognizer(hybrid_ocr.RECOGNIZER)
    all_rows = []
    aggregate = Counter(dict.fromkeys(("pages_with_hybrid_miss", "tested_fields", "pages_with_crop_rescue",
                                      "crop_rescued_fields"), 0))
    for page_summary in read(report)["pages"]:
        uid = page_summary["key"]
        has_anchor = (page_summary["native_only_anchor_count"] if anchor == "native-only" else
                      any(row["exact_phrase"]["drawn"] for row in page_summary["fields_score"]))
        if not has_anchor:
            continue
        candidates = [row for row in page_summary["fields_score"] if eligible(row)]
        if not candidates:
            continue
        item = source[uid]
        with fitz.open(panel / "pdf" / item["pdf_name"]) as document:
            page = document[item["panel_page"] - 1]
            qualified = []
            for candidate in candidates:
                truth = provenance[uid][candidate["field"]]
                matches = []
                for box, gold in zip(candidate["boxes_unrotated"], truth, strict=True):
                    reference = study.normalized(gold["quote"]).replace(" ", "")
                    matches.append([study.normalized(region_reply(page, box, padding, engine)).replace(" ", "") == reference
                                    for padding in PADDINGS])
                exact = any(all(flags) for flags in matches)
                qualified.append({"field": candidate["field"], "registered_gen_source_matches": matches,
                                  "both_paddings_exact": exact, "also_full_ocr_exact": candidate["exact_phrase"]["raster"]})
            count = sum(field["both_paddings_exact"] for field in qualified)
            aggregate.update({"pages_with_hybrid_miss": 1, "tested_fields": len(candidates),
                              "pages_with_crop_rescue": int(count > 0), "crop_rescued_fields": count})
            all_rows.append({"key": uid, "fields": qualified})
    destination = out / "report.json"
    save(destination, {"counts": dict(aggregate), "pages": all_rows, "training": False, "gpu_requests": 0})
    save(out / "scored_freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in (out / "freeze.json", destination)]})
    print(dict(aggregate), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--run", type=Path, default=study.DEFAULT_RUN)
    parser.add_argument("--panel", type=Path, default=intake.OUT)
    parser.add_argument("--anchor", choices=("native-only", "any-drawn"), default="native-only")
    args = parser.parse_args()
    run_probe(args.out.resolve(), args.run.resolve(), args.panel.resolve(), args.anchor)


if __name__ == "__main__":
    main()
