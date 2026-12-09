"""Freeze prospective connected-field optics from blinded fresh TAT-DQA sources."""

from argparse import ArgumentParser
import hashlib
from math import ceil, floor
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as native
from scripts.rres_roi_readout import tatdqa_native_cue_band as band
from scripts.rres_roi_readout import tatdqa_native_connected_fields as connected
from scripts.rres_roi_readout import tatdqa_native_cue_geometry as geometry
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = geometry.ROOT
OUT = ROOT / "cpu_tatdqa_fresh_native_connected_fields98_20261203"
SOURCES = (
    ("", "491024efa8c60caa25152e49f6f5fc4f8831d81cca50c256f8c40246f8f03c72",
     "b72f9ae2d8ef128f7201e1675ac37354eae46c4aba6a9d16639b555edca33213"),
    ("_affine", "afad9c2e2d13260a162c5d6ab64825658a9d6558b884741089cf169796d0a364",
     "b34468f4c69f44f40782f788f30b0290935cfdd34ffb22343b610b76c1a49f87"),
)
CONTEXT_K, LOCAL_K = 70, 14

# Verified against the same public whole-page table in the blind review. These
# column headers intentionally do not restore the numeric year qualifiers.
BLACK_KNIGHT_COLUMN = {
    "TQ-42D591D40B2A": [("Software", [691, 219, 753, 237]), ("Solutions", [690, 239, 754, 257])],
    "TQ-2902E258A7D9": [("Total", [1063, 239, 1099, 257])],
}


def int_box(box):
    return [floor(box[0]), floor(box[1]), ceil(box[2]), ceil(box[3])]


def source_pairs():
    pairs, files = [], []
    for tag, intake_sha, blind_sha in SOURCES:
        root = ROOT / f"cpu_tatdqa_appended_label_band12{tag}_intake_20261203"
        blind = ROOT / f"cpu_tatdqa_appended_label_band12{tag}_blind_20261203"
        if verify_freeze(root) != intake_sha or verify_freeze(blind) != blind_sha:
            raise ValueError("The original source or independent review receipt changed")
        review, manifest = read(blind / "merged_review.json"), read(root / "manifest.json")
        if review["intake_freeze_sha256"] != intake_sha or review["vlm_requests"] or manifest["vlm_requests"]:
            raise ValueError("Fresh source admission is not an outcome-independent registered pair")
        lookup = {row["blind_id"]: row for row in manifest["items"]}
        approved = {row["blind_id"] for row in review["decisions"] if row["status"] == "accept"}
        registered = {tuple(pair["blind_ids"]) for pair in manifest["pairs"]}
        for pair in review["pairs"]:
            if pair["status"] != "accept":
                continue
            uids = tuple(pair["blind_ids"])
            if uids not in registered or not set(uids) <= approved:
                raise ValueError("An approved pair was not in the admitted original roster")
            pairs.append(([lookup[uid] for uid in uids], intake_sha, blind_sha))
        files.extend((root / "freeze.json", root / "manifest.json", blind / "freeze.json", blind / "merged_review.json"))
    if len(pairs) != 2:
        raise ValueError("The frozen fresh direct-field roster should have exactly two pages")
    return pairs, files


def registered_labels(item, words):
    cue = item["exact_semantic_qualifier"]
    source = int_box(cue["source_xyxy"])
    label_words = [words[uid] for uid in cue["author_word_ids"]]
    if (" ".join(word["text"] for word in label_words) != cue["text"]
            or geometry.union([int_box(geometry.xyxy(word["bbox"])) for word in label_words]) != source):
        raise ValueError("Registered cue text or bbox does not match the author word geometry")
    return [{"text": cue["text"], "source_xyxy": source}], set(cue["author_word_ids"]), cue["axis"]


def additional_columns(item, words):
    exact = BLACK_KNIGHT_COLUMN[item["blind_id"]]
    for text, box in exact:
        (expected,) = [word for word in words.values() if word["text"] == text and int_box(geometry.xyxy(word["bbox"])) == box]
        if any(c.isdigit() for c in expected["text"]):
            raise ValueError("Supplemental alphabetic columns may not change a literal numeral")
    return ([{"text": text, "source_xyxy": box} for text, box in exact], set(), "column")


def try_case(pair, case, raw, context, page, renderer, reader):
    words = {word["id"]: word for word in pair[0]["official_ocr_words"]}
    guarded = {uid: {"word_id": uid, "text": word["text"], "source_xyxy": int_box(geometry.xyxy(word["bbox"]))}
               for uid, word in words.items() if any(c.isdigit() for c in word["text"])}
    results, attempts = [], []
    for item in pair:
        lines, cue_ids, axis = (registered_labels(item, words) if case == "original_registered_qualifiers"
                                else additional_columns(item, words))
        numeric_cue_ids = cue_ids & guarded.keys()
        target = item["value"]["id"]
        numbers = {uid: value for uid, value in guarded.items() if uid not in numeric_cue_ids}
        if target not in numbers or {it["value"]["id"] for it in pair} & numeric_cue_ids:
            raise ValueError("A registered answer number would have been edited as a cue")
        field = {"value_annotation_id": target, "lexical_lines": lines}
        outer = geometry.union([numbers[target]["source_xyxy"], *[line["source_xyxy"] for line in lines]])
        records = []
        selected = None
        chosen_padding = None
        for margins in connected.PADDING:
            box = band.protected_rect(outer, (0, 0, *raw.size), margins)
            proof, rasters = connected.measure_candidate(page, field, numbers, raw, context,
                                                         box, LOCAL_K, renderer, reader)
            records.append({**proof, "padding_ltrb": margins})
            if proof["eligible"]:
                if selected is None:
                    selected = proof, rasters
                    chosen_padding = margins
                if not proof["other_printed_digits"]:
                    selected = proof, rasters
                    chosen_padding = margins
                    break
        attempts.append({"original_id": item["id"], "blind_id": item["blind_id"],
                         "value_annotation_id": target, "question": item["question"], "axis": axis,
                         "numeric_qualifier_edited": bool(numeric_cue_ids), "source_label_lines": lines,
                         "chosen_padding_ltrb": chosen_padding, "attempts": records})
        results.append(selected)
    complete = all(results)
    strict = complete and all(not x[0]["other_printed_digits"] for x in results) and not any(x["numeric_qualifier_edited"] for x in attempts)
    return ({"variant": case, "both_fields_pass": complete, "strict_alphabetic_two_values_only": strict,
             "fields": attempts}, results if complete else [])


def build(out):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = geometry.compat_file_digest
    if out.exists():
        raise FileExistsError("Preserving the existing fresh connected raster output")
    pairs, files = source_pairs()
    renderer = frozen_renderer()
    model, dependencies = ocr.model_files()
    reader = ocr.recognizer(model)
    pages, selected = [], []
    for pair, intake_sha, blind_sha in pairs:
        first, second = pair
        if (first["parent"] != second["parent"] or first["raw"] != second["raw"]
                or first["official_ocr_words"] != second["official_ocr_words"] or first["geometry"] != second["geometry"]):
            raise ValueError("The fresh questions do not share one fixed parent image and annotation raster")
        raw = read_rgb(first["raw"])
        grid_h, grid_w = first["geometry"]["context_grid_hw"]
        if grid_h * grid_w != CONTEXT_K:
            raise ValueError("The original fresh context does not support exact 70 visual tokens")
        wh = (grid_w * 32, grid_h * 32)
        fit = renderer.fitted_size(*raw.size, wh)
        raster, origin = renderer.canvas(raw, wh, fit)
        page = {"parent": first["parent"], "blind_parent": first["blind_parent_id"],
                "source_document": first["source_document"], "raw": first["raw"], "context_fitted_wh": fit,
                "context_origin_xy": origin, "source_intake_sha256": intake_sha, "blind_review_sha256": blind_sha,
                "cases": []}
        pages.append(page)
        cases = ["original_registered_qualifiers"]
        if all(item["blind_id"] in BLACK_KNIGHT_COLUMN for item in pair):
            cases.append("alphabetic_column_header_sensitivity")
        for case in cases:
            record, data = try_case(pair, case, raw, raster, page, renderer, reader)
            page["cases"].append(record)
            if data:
                selected.append((page, pair, case, record, raster, data))
        files.append(Path(first["raw"]["path"]))
    out.mkdir(exist_ok=False)
    photos = out / "images"
    photos.mkdir()
    items = []
    for page, pair, case, record, raster, data in selected:
        pid = page["blind_parent"]
        context = native.view_spec(raster, "whole_context", photos / f"{pid}_{case}_context.png", 16)
        fields = []
        for index, (item, (physical, images)) in enumerate(zip(pair, data, strict=True)):
            specs = {arm: native.view_spec(image, f"connected_field_{index}",
                                          photos / f"{pid}_{case}_{index}_{arm}.png", 16)
                     for arm, image in images.items()}
            fields.append({"original_id": item["id"], "blind_id": item["blind_id"], "question": item["question"],
                           "answers": item["answers"], "printed_number": item["value"]["text"], "arms": specs,
                           "label_support_xyxy": physical["label_support_xyxy"],
                           "numeric_keep_xyxy": physical["digit_support_xyxy"]})
        items.append({"parent": page["parent"], "blind_parent": pid, "variant": case,
                      "strict_two_numbers_only": record["strict_alphabetic_two_values_only"],
                      "context": context, "fields": fields})
    counts = {"blindly_approved_pages": len(pages), "optical_pages": len({row["parent"] for row in items}),
              "strict_pages": len({row["parent"] for row in items if row["strict_two_numbers_only"]}),
              "optically_qualified_variants": len(items)}
    proof, views = out / "report.json", out / "views.json"
    save(proof, {"scope": "Prospective and independent with respect to project VLM outcomes. Two frozen original-question pages.",
                 "visual_k": [CONTEXT_K, LOCAL_K, LOCAL_K], "counts": counts, "pages": pages,
                 "treatment": "Only the qualifier support changes among arms. Both answer targets are native-restored in all arms. "
                              "Where a printed year is an assigned qualifier it is recorded independently of all guarded answer values. "
                              "Any other printed numeral in an ROI downgrades that variant to sensitivity."})
    save(views, {"items": items, "context_visual_k": CONTEXT_K, "local_visual_k": [LOCAL_K, LOCAL_K],
                 "actual_visual_k_expected": CONTEXT_K + 2 * LOCAL_K, "vlm_requests": 0, "counts": counts})
    fixed = [proof, views, Path(copy2(__file__, out / Path(__file__).name)), RENDERER, *dependencies, *files,
             *(p for p in photos.glob("*.png"))]
    for module in (geometry, band, connected):
        source = Path(module.__file__).resolve()
        fixed.append(Path(copy2(source, out / source.name)))
    save(out / "freeze.json", {"files": [pin(p) for p in sorted(set(fixed))]})
    print(counts, verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    build(cli.parse_args().out.resolve())
