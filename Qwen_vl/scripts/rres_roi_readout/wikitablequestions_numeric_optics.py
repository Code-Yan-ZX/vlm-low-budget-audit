"""Freeze and check three complete WikiTableQuestions source table digit receivers on CPU."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from pathlib import Path
from shutil import copy2

from PIL import Image

from scripts.rres_keep_where.data import visual_identity
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import chartqa_human25_numeric_optics as native
from scripts.rres_roi_readout import wikitablequestions_direct_digit_supply as source
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, rgb_sha


ROOT = source.ROOT
EXTENT = ROOT / "cpu_wikitablequestions_numeric384_render_extent_20261203"
PREREG = ROOT / "cpu_wikitablequestions_numeric3_optics_prereg_20261203"
OUT = ROOT / "cpu_wikitablequestions_numeric3_optics_20261203"
SUPPLY_SHA = "6c3d0a4e45640d7390156c30271a14db08e0bdaca9f961360a64c101f04ced00"
EXTENT_SHA = "22dd5e1f7605d18bda8538ece5178cf87321b304dd8c2be9758dec9a7c97631e"
CONTEXT_SIZES = [(k * 32, 72 // k * 32) for k in (1, 2, 3, 4, 6, 8, 9, 12, 18, 24, 36, 72)]
STAGE_METHOD = (native.PRESENT.BLIND_METHOD + " Inspect every cell, header and caption of the locally rendered original Wikipedia table "
                "for an independent second occurrence of either target numeral. Verify both unchanged original questions each point "
                "directly to the indicated printed cell with an independently identifiable row/column role and require no calculation.")


def preregister():
    if (verify_freeze(source.OUT), verify_freeze(EXTENT)) != (SUPPLY_SHA, EXTENT_SHA):
        raise ValueError("The verified public archive or its static browser views changed")
    supply = read(source.OUT / "report.json")
    cards = {row["table_id"]: row for row in supply["table_attempts"] if row.get("browser_render_receipt")}
    selected, excluded = [], []
    for row in read(EXTENT / "report.json")["receipts"]:
        if not row["complete_two_matching_renders"]:
            raise ValueError("Both independent source HTML renders must agree")
        raw, compact = row["views"]
        if not raw["reused_initial"]:
            excluded.append({"table_id": row["table_id"], "why": "large table requiring extended viewport; held out prospectively"})
            continue
        card = cards[row["table_id"]]
        parent = "WTQ_TRAIN:" + row["table_id"]
        selected.append({"table_id": row["table_id"], "parent": parent, "topic": row["article_title"],
                         "source_receipt": card["raw_source_receipt"], "raw_view": raw, "compact_view": compact,
                         "original_pair": card["selected_pair"]})
    if len(selected) != 3 or len(excluded) != 1:
        raise ValueError("Unexpected composition of initially complete small tables")
    PREREG.mkdir(exist_ok=False)
    path = PREREG / "protocol_and_roster.json"
    save(path, {"selected": selected, "held_out_large_table": excluded, "source_supply_sha256": SUPPLY_SHA,
                "full_render_extent_sha256": EXTENT_SHA, "fixed_merged_visual_tokens": [72, 14, 14], "visual_patch": 16,
                "whole_context_geometry": "Crop the entire preverified table content bounding box with 20 pixels of original blank page margin; "
                                          "choose the 72-token native rectangle with maximum aspect-preserving source content area. No chart elements are removed.",
                "context_wh_options": CONTEXT_SIZES,
                "optical_gate": "Each of the two original uniquely printed values must also have exact tightly localized raw OCR, with no "
                                "additional detected occurrence. Two clean disjoint 14-token numeric-only source receivers, fixed from source geometry. "
                                "With the raw-source restoration, each true value must be exact confident while its paired signed RGB dose sham fails exact. "
                                "Move at least 75% of total residual energy, hold whole view and opposite crop unchanged, and copy original reference controls exactly.",
                "separate_strata": "Register independent fixed-box whole and low-local number OCR. Full strict source-only readability requires "
                                    "both original numbers to be wrong or empty in both low inputs. Source-only blind review of extra digits remains mandatory.",
                "original_prompt_scope": "The exact same three-view ordered images serve both source questions for each selected original numeral, in both local orders.",
                "raster_scope": "Local static browser rendering of original visible cells, with frozen CSS and crop of outer white canvas.",
                "outcomes_used": False, "vlm_requests": 0})
    dependencies = {path, source.OUT / "freeze.json", EXTENT / "freeze.json", Path(copy2(__file__, PREREG / Path(__file__).name))}
    save(PREREG / "freeze.json", {"files": [pin(path) for path in sorted(dependencies)]})
    print("WikiTableQuestions three-small-table optical preregister", verify_freeze(PREREG), flush=True)


def study(out):
    study_id = verify_freeze(PREREG)
    protocol = read(PREREG / "protocol_and_roster.json")
    detector = native.work.author.locator.Locator()
    model, dependencies = native.OCR.model_files()
    reader = native.OCR.recognizer(model)
    renderer = native.DIGIT.native.frozen_renderer()
    out.mkdir(exist_ok=False)
    for token in ("raw", "source_table_png", "images", "review"):
        (out / token).mkdir()
    cards, reviewable, admitted, packages = [], [], [], []
    tally = Counter(registered_original_tables=len(protocol["selected"]))
    for case in protocol["selected"]:
        parent = case["parent"]
        info = {"parent": parent, "source_article": case["topic"], "published_original_qa": case["original_pair"]}
        cards.append(info)
        view, equal_view = case["raw_view"], case["compact_view"]
        if view["rgb_sha256"] != equal_view["rgb_sha256"] or sha(Path(view["png"])) != view["png_sha256"]:
            raise ValueError("Source raster no longer matches the verified original table")
        with Image.open(view["png"]) as raster:
            x0, y0, x1, y1 = view["nonwhite_bounds"]
            trim = max(0, x0 - 20), max(0, y0 - 20), min(raster.width, x1 + 20), min(raster.height, y1 + 20)
            image = raster.convert("RGB").crop(trim)
        leaf = "_".join(source.LEAF.fullmatch(case["table_id"]).groups())
        cropped = out / "source_table_png" / f"{leaf}.png"
        image.save(cropped)
        info["source_file"] = {"path": str(cropped), "sha256": sha(cropped), "rgb_sha256": rgb_sha(image), "wh": list(image.size), "crop_xyxy": trim}
        words, full, tiles = native.screen_source.tiled_evidence(image, detector, reader)
        observed = [*full, *tiles]
        targets = [native.raw_number({"authored_answer": q["printed_number"]}, observed, image, reader) for q in case["original_pair"]]
        info.update(raw_browser_ocr=full, native_browser_strip_ocr=tiles, exact_number_probes=targets)
        tally["raw_tables_ocr_attempted"] += 1
        if any("source_digit_xyxy" not in x for x in targets):
            info["admission"] = "one_or_more_tight_raw_number_ocr_not_exact_confident"
            tally[info["admission"]] += 1
            continue
        tally["two_raw_numbers_exact"] += 1
        if (any(x["detected_different_source_locations"] for x in targets)
                or intersection_area(targets[0]["source_digit_xyxy"], targets[1]["source_digit_xyxy"])):
            info["admission"] = "extra_detected_source_number_or_overlapping_original_cells"
            tally[info["admission"]] += 1
            continue
        tally["two_distinct_raw_numbers_no_detected_extra_occurrences"] += 1
        ctx_size, fit = native.assay.optical.CONNECTED.connected.band.fit_canvas(renderer, (0, 0, *image.size), CONTEXT_SIZES)
        context, shift = renderer.canvas(image, ctx_size, fit)
        geom = native.assay.paired_geometry(image, targets, observed, renderer)
        fields = []
        for i, (qa, target) in enumerate(zip(case["original_pair"], targets, strict=True)):
            box = target["source_digit_xyxy"]
            fields.append({"id": f"WTQ_TRAIN:{qa['question_id']}", "question": qa["question"], "answers": [qa["author_answer"]],
                           "value": {"text": target["printed"], "bbox": native.assay.optical.previous.xywh(box)},
                           "layout": geom[i] if geom else {"source_box": box}})
        encoded = cropped.read_bytes()
        meta = case["source_receipt"]["metadata"]
        package = (parent, str(meta["id"]), case["table_id"], visual_identity(encoded), encoded, words, fields,
                   {"context_grid_hw": [ctx_size[1] // 32, ctx_size[0] // 32]}, case["source_receipt"])
        reviewable.append(package)
        if geom is None:
            info["admission"] = "no_two_clean_fixed_native_digit_receivers"
            tally[info["admission"]] += 1
            continue
        measurements = [native.measure_receiver(image, context, fit, shift, layout, target, reader, renderer)
                        for layout, target in zip(geom, targets, strict=True)]
        proofs = [proof for _, proof in measurements]
        tally["both_receivers_packed_and_checked"] += 1
        info.update(receiver_geometry=geom, optical_receipts=proofs)
        if not all(p["true_exact_confident"] and not p["sham_exact"] and p["moved_energy_fraction"] >= .75 for p in proofs):
            info["admission"] = "one_or_more_true_or_equal_dose_sham_ocr_checks_failed"
            tally[info["admission"]] += 1
            continue
        tally["both_true_and_sham_optical_gates_passed"] += 1
        stricter = all(not p["whole_exact"] and not p["low_exact"] for p in proofs)
        info["admission"] = "new_readability_both_digits" if stricter else "existing_readability_sensitivity"
        tally[info["admission"]] += 1
        admitted.append(package)
        packages.append(native.package_assets(out, {"parent": parent, "image_name": f"{leaf}.png", "fields": fields}, context, measurements, info))
    _, pairs, packets = native.PRESENT.materialize(out, admitted or reviewable)
    save(out / "review/pair_index.json", {"pairs": pairs})
    save(out / "review/method.json", {"instructions": STAGE_METHOD, "source_split": "WikiTableQuestions original TRAIN"})
    save(out / "shared_exact_inputs.json", {"items": packages, "original_source_blind_review_pending": bool(admitted), "vlm_requests": 0})
    result = out / "report.json"
    save(result, {"counts": tally, "cases": cards, "preregistered_panel_sha256": study_id, "fixed_merged_visual_tokens": [72, 14, 14],
                  "browser_rasters_frozen": True, "model_outputs_used": False, "vlm_requests": 0,
                  "blind_packet_scope": "dual-optics eligible" if admitted else "source-only" if reviewable else "empty", "blind_packets": packets})
    deps = {PREREG / "freeze.json", PREREG / "protocol_and_roster.json", EXTENT / "freeze.json", source.OUT / "freeze.json",
            Path(copy2(__file__, out / Path(__file__).name)), Path(native.__file__), Path(native.assay.__file__),
            native.assay.optical.CONNECTED.connected.RENDERER, Path(detector.metadata["model_path"]), *dependencies}
    deps.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(deps)]})
    print("WikiTableQuestions fixed 100-token optics", dict(tally), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze-roster", action="store_true")
    modes.add_argument("--optics", action="store_true")
    opts = parser.parse_args()
    if opts.freeze_roster:
        preregister()
    else:
        study(OUT)
