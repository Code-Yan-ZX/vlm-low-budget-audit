"""Audit lexical cues for two existing SlideVQA low-resolution whole-page inputs."""

from argparse import ArgumentParser
from math import ceil, floor
from pathlib import Path
from shutil import copy2
import hashlib

from PIL import Image

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as native
from scripts.rres_roi_readout import slidevqa_field_adjudicate as fields
from scripts.rres_roi_readout.chartqa_field_ocr_reserve import compat_file_digest
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure


RUN = fields.OUT.with_name("slidevqa_selective_digit_context_qwen3_20261203_v2")
OUT = fields.OUT.with_name("cpu_slidevqa_context_cue_audit_20261203_v2")
RUN_SHA = "c4077262ac38c05d953f6ebf0e67272551ce337f78c229bcabf30bc75daa6ede"
FIELD_SHA = "c1d9d8ff133a536274a231130bb36fe21e16133024865b0156a7434068b0e2b5"
CASES = {
    1: {
        "strategies": {
            "row_names": ["row_elites", "row_gen_pop"],
            "response_legend_text": ["legend_alive_well", "legend_suffering"],
            "off_field_words": ["publisher_atlantic", "event_month", "forum_ideas"],
        },
        "bindings": {
            "SlideVQA_dev:1175": "Elites bottom row × blue Alive and Well legend entry",
            "SlideVQA_dev:1612": "Gen Pop top row × red Suffering legend entry",
        },
        "words": {
            "row_elites": ("Elites", (87, 429, 121, 445)),
            "row_gen_pop": ("Gen Pop", (67, 265, 119, 280)),
            "legend_alive_well": ("Alive and Well", (438, 160, 522, 175)),
            "legend_suffering": ("Suffering", (545, 161, 599, 175)),
            "publisher_atlantic": ("Atlantic", (785, 540, 847, 555)),
            "event_month": ("June", (867, 52, 894, 66)),
            "forum_ideas": ("IDEAS", (977, 542, 1001, 560)),
        },
        "other_numeric_guards": {
            "other_blue_digit": (223, 266, 241, 280), "other_red_digit": (677, 433, 693, 444),
            "event_year": (899, 52, 935, 68), "page_digit": (14, 554, 29, 573),
            "footnote_identifier": (49, 559, 72, 569),
        },
        "notes": ["Preserve both colored legend swatches, bar fills, and both row and column geometry.",
                  "The title repeats Suffering, so removing that legend word alone leaves topic-level lexical evidence.",
                  "Atlantic is a semantically unrelated publisher credit. June is adjacent to an event year and "
                  "needs rechecking if its tight support is dilated. IDEAS has weak OCR confidence."],
    },
    4: {
        "strategies": {
            "book_revenue_semantics": ["revenue_word", "selling_word", "books_word"],
            "ship_daily_semantics": ["ship_word", "ship_daily_phrase"],
            "off_field_words": ["website_word", "opportunity_word", "customer_trust_phrase", "market_leader"],
        },
        "bindings": {
            "SlideVQA_dev:233": "Client column × bullet about revenues from selling books",
            "SlideVQA_dev:234": "Client column × bullet about items shipped per day, excluding its per-minute statistic",
        },
        "words": {
            "revenue_word": ("revenues", (168, 340, 247, 360)),
            "selling_word": ("selling", (350, 339, 425, 360)),
            "books_word": ("books", (81, 364, 135, 385)),
            "ship_word": ("shipped", (130, 554, 203, 575)),
            "ship_daily_phrase": ("Items shipped per day", (82, 553, 278, 575)),
            "website_word": ("Website", (82, 519, 163, 540)),
            "opportunity_word": ("Opportunity", (550, 539, 659, 568)),
            "customer_trust_phrase": ("Lack of customer trust", (548, 630, 742, 650)),
            "market_leader": ("market leader", (138, 399, 267, 421)),
        },
        "other_numeric_guards": {
            "founded_year": (164, 278, 223, 301), "product_categories": (132, 301, 154, 322),
            "online_share": (156, 440, 211, 464), "users": (298, 478, 384, 503),
            "website_visits": (213, 517, 273, 540), "website_year": (288, 516, 355, 539),
            "ship_per_minute": (393, 553, 417, 575), "delivery_cities": (271, 613, 302, 636),
            "revenue_amount": (164, 649, 219, 675), "revenue_year": (271, 649, 367, 675),
            "estimated_amount": (245, 685, 332, 711), "estimated_year": (359, 685, 417, 711),
            "online_user_frequency": (600, 276, 714, 302), "online_users_year": (632, 311, 705, 335),
            "online_users": (703, 311, 914, 336), "online_access_age": (643, 334, 713, 358),
            "increase": (658, 377, 726, 400), "cagr": (590, 452, 664, 473),
            "cagr_years": (697, 453, 841, 477),
        },
        "notes": ["Keep the shared Client column header and its bounding panel intact.",
                  "Books occurs in multiple bullets. Selling in the specific revenue bullet is a tighter physical target "
                  "and the wrapped books word is a useful complementary but native-overlapping target.",
                  "Website is a nearby unrelated label in the same color panel. Opportunity and Lack of customer trust "
                  "are unrelated candidates in the Category panel with different background and position.",
                  "An explicit daily qualifier is more specific than Items alone; preserve both 30,000 and per-minute 17."],
    },
}


def project(raw_box, source_wh, fit, offset, frame):
    projected = native.project_box(raw_box, (0, 0, *source_wh), fit, offset)
    return [max(frame[0], floor(projected[0])), max(frame[1], floor(projected[1])),
            min(frame[2], ceil(projected[2])), min(frame[3], ceil(projected[3]))]


def overlaps(box, numerics, patch=None):
    support = lattice_closure(box, patch) if patch else box
    return [name for name, target in numerics.items() if intersection_area(support, target)]


def row_audit(chart, context, reader, renderer):
    case = CASES[chart["rank"]]
    source_path = Path(chart["acquisition"]["path"])
    with Image.open(source_path) as source:
        raw = source.convert("RGB")
    low = read_rgb(context)
    fit = renderer.fitted_size(*raw.size, low.size)
    replay, offset = renderer.canvas(raw, low.size, fit)
    if replay.tobytes() != low.tobytes():
        raise ValueError("Deterministic frozen context raster did not replay pixel-exactly")
    frame = (*offset, offset[0] + fit[0], offset[1] + fit[1])
    numeric_spans = dict(case["other_numeric_guards"], **{
        field["id"]: field["value"]["box_xyxy"] for field in chart["fields"]
    })
    numeric_context = {key: project(box, raw.size, fit, offset, frame) for key, box in numeric_spans.items()}
    regions = {}
    for key, (text, box) in case["words"].items():
        low_box = project(box, raw.size, fit, offset, frame)
        source_test, low_test = (ocr.witness.transcribe(*reader, image.crop(region))
                                 for image, region in ((raw, box), (low, low_box)))
        records = {"text": text, "source_xyxy": list(box), "context_xyxy": low_box,
                   "context_area_px": (low_box[2]-low_box[0])*(low_box[3]-low_box[1]),
                   "source_text_ocr": source_test, "low_context_text_ocr": low_test,
                   "source_exact_confident": ocr.trusted(text, source_test),
                   "low_context_exact_confident": ocr.trusted(text, low_test),
                   "raw_digit_overlap": overlaps(box, numeric_spans), "context_pixel_digit_overlap": overlaps(low_box, numeric_context),
                   "context_native_16px_patch_digit_overlap": overlaps(low_box, numeric_context, 16),
                   "context_merger_32px_cell_digit_overlap": overlaps(low_box, numeric_context, 32)}
        if records["raw_digit_overlap"] or records["context_pixel_digit_overlap"]:
            raise ValueError(f"A lexical region touches protected literal digit pixels at {chart['rank']}/{key}")
        regions[key] = records
    return {"rank": chart["rank"], "doc_id": chart["doc_id"], "source_image": chart["acquisition"],
            "source_image_identity": chart["identity"], "context_image": context, "context_fit_wh": fit,
            "context_origin_xy": offset, "context_content_xyxy": frame,
            "source_numeric_guards": numeric_spans, "context_numeric_guards": numeric_context,
            "lexical_regions": regions, "bindings": case["bindings"], "strategies": case["strategies"],
            "notes": case["notes"]}


def run(src_run, field_source, out):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = compat_file_digest
    if verify_freeze(src_run) != RUN_SHA or verify_freeze(field_source) != FIELD_SHA or out.exists():
        raise ValueError("Expected the old physical-input freezes and an independent output directory")
    registry = {Path(row["path"]).resolve(): row["sha256"] for row in read(src_run / "freeze.json")["files"]}
    manifest_path = src_run / "manifest.json"
    if registry.get(manifest_path) != sha(manifest_path):
        raise ValueError("The original frozen input manifest changed")
    manifest = read(manifest_path)
    by_parent = {}
    for row in manifest["items"]:
        context = row["arms"]["anchor_low"]["views"][0]
        if registry.get(Path(context["path"]).resolve()) != context["sha256"]:
            raise ValueError("The requested context is absent from the original input freeze")
        if by_parent.setdefault(row["parent"], context) != context:
            raise ValueError("The fixed context varied across old requests")
    reader_path, deps = ocr.model_files()
    reader, renderer = ocr.recognizer(reader_path), frozen_renderer()
    results = []
    for chart in read(field_source / "manifest.json")["accepted"]:
        parent = f"SlideVQA_dev:{chart['doc_id']}/page{chart['page']}"
        if parent in by_parent:
            results.append(row_audit(chart, by_parent[parent], reader, renderer))
    if {row["rank"] for row in results} != set(CASES):
        raise ValueError("The two registered SlideVQA contexts were unavailable")
    out.mkdir(exist_ok=False)
    report = out / "report.json"
    save(report, {"scope": "Existing exposed pages. Source/context geometry and lexical OCR only. No model answers or GPU.",
                  "source_runtime_freeze_sha256": RUN_SHA, "source_field_freeze_sha256": FIELD_SHA, "rows": results,
                  "runtime_validation_scope": "Verified complete v2 input freeze, exact bound manifest and context rasters.",
                  "boundary": "Select source-verified sufficient lexical cues against exact same-footprint dose controls. "
                              "Other-word edits alone cannot balance background contrast or location. Require actual "
                              "rendered equality outside the designed mask and physical numeric pixels, preserve both "
                              "local numeric tensors and report any shared context patches explicitly. Reject empty "
                              "or unreadable semantic stimuli under optical verification. Restore original role-specific "
                              "text in a separate positive control if rendering permits."})
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    paths = {report, snapshot, RENDERER, src_run / "manifest.json", src_run / "freeze.json",
             field_source / "manifest.json", field_source / "freeze.json", *deps}
    paths.update(Path(value["path"]) for row in results for value in (row["source_image"], row["context_image"]))
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths)]})
    print("SlideVQA two-context cue audit freeze", verify_freeze(out))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--fields", type=Path, default=fields.OUT)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    run(args.run.resolve(strict=True), args.fields.resolve(strict=True), args.out.resolve())


if __name__ == "__main__":
    main()
