"""Qualify prospectively bonded ScreenQA source labels with repeat and native crop controls."""

from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal
from io import BytesIO
from pathlib import Path
import re
from shutil import copy2

from scripts.rres_keep_where.data import visual_identity
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import screenqa_native_connected_intake as previous
from scripts.rres_roi_readout import screenqa_native_connected_reserve_source as source
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb


OUT = source.ROOT / "cpu_screenqa_native_connected_reserve_optics_20261203"
CONNECTED, PRESENT = previous.CONNECTED, previous.present
OCR = CONNECTED.connected.ocr
NUMERALS = re.compile(r"(?<![0-9.])[+\-−]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?%?(?![0-9.])")


def numeric_tokens(text):
    return [Decimal(value.replace(",", "").removesuffix("%").replace("−", "-")) for value in NUMERALS.findall(text)]


def recognize(image, reader, box):
    return OCR.witness.transcribe(*reader, image.crop(tuple(box)))


def positions(row, image, reader):
    observations = [*row["full_detection"], *row["tiled_native_detection"]]
    targets, repeats = [], []
    for index, field in enumerate(row["registered_pair"]):
        official = field["registered_bbox_xyxy"]
        name = field["registered_text"]
        (wanted,) = numeric_tokens(name)
        exact = [e for e in observations if OCR.trusted(name, e["ocr"])]
        nominated = [p["source_box_xyxy"] for p in exact if intersection_area(p["source_box_xyxy"], official)]
        rect = official
        reading = field["source_independent_ocr"]
        for box in sorted(nominated, key=lambda b: -intersection_area(b, official)):
            probe = recognize(image, reader, box)
            if OCR.trusted(name, probe):
                rect, reading = box, probe
                break
        source_value = {"official_human_bounds_xyxy": official, "source_digit_xyxy": rect, "source_reading": reading,
                        "source_exact_confident": OCR.trusted(name, reading), "printed": name}
        targets.append(source_value)
        for e in observations:
            r, box = e["ocr"], e["source_box_xyxy"]
            if wanted in numeric_tokens(r["text"]) and not intersection_area(box, official) and not intersection_area(box, rect):
                duplicates = [old for old in repeats if old["field_index"] == index and intersection_area(old["source_box_xyxy"], box)]
                if duplicates:
                    continue
                repeats.append({"field_index": index, "numeric_token_found": str(wanted), "source_box_xyxy": box,
                                "ocr": r, "strong": r["mean_ctc_confidence"] is not None and
                                r["mean_ctc_confidence"] >= OCR.MEAN and r["min_ctc_confidence"] >= OCR.MIN})
    return targets, repeats


def run(labels, out, source_dir=source.OUT):
    source_pin = verify_freeze(source_dir)
    registered = read(labels)
    if registered["source_freeze_sha256"] != source_pin:
        raise ValueError("Label proposals do not match the frozen original screenshots")
    originals = read(source_dir / "report.json")
    chosen_labels = {row["screen_id"]: row for row in registered["role_geometry"]}
    renderer = CONNECTED.connected.frozen_renderer()
    model, models = OCR.model_files()
    reader = OCR.recognizer(model)
    from qwen_vl_utils import smart_resize

    out.mkdir(exist_ok=False)
    for dirname in ("raw", "images"):
        (out / dirname).mkdir()
    counts, evidence, chosen, packages = Counter(scoped_source_screens=len(originals["pages"])), [], [], []
    for row in originals["pages"]:
        sid, parent = row["screen_id"], row["parent"]
        case = {"parent": parent, "screen_id": sid, "app_package": row["app_package"]}
        if "target_spatial_stratum" in row:
            case["target_spatial_stratum"] = row["target_spatial_stratum"]
        evidence.append(case)
        if "source_file" not in row:
            counts["physical_or_source_identity_excluded"] += 1
            case["admission"] = "not_fetched_or_duplicate_source"
            continue
        image = read_rgb(row["source_file"])
        targets, repeats = positions(row, image, reader)
        visible_repeats = registered["visible_additional_occurrences"].get(str(sid), [])
        case.update(numeric_regions=targets, detected_source_repeats=repeats, visually_confirmed_source_repeats=visible_repeats)
        if not all(t["source_exact_confident"] for t in targets):
            counts["source_number_ocr_excluded"] += 1
            case["admission"] = "original_source_numeral_not_exact_confident"
            continue
        counts["both_source_numerals_exact"] += 1
        if repeats or visible_repeats:
            counts["repeated_source_value_excluded"] += 1
            case["admission"] = "detected_second_location_for_at_least_one_value"
            if visible_repeats:
                case["repeat_stratum"] = "visible_duplicate_confirmed_on_the_original_screen"
            else:
                case["repeat_stratum"] = "contains_high_confidence_duplicate" if any(r["strong"] for r in repeats) else "weak_duplicate_sensitivity"
            continue
        counts["no_detected_source_repeat"] += 1
        if sid not in chosen_labels:
            counts["no_close_distinct_role_registration"] += 1
            case["admission"] = "no_role_geometry"
            case["role_geometry_exclusion"] = registered["known_exclusions"].get(str(sid), "No pre-outcome close printed labels registered.")
            continue
        attachment = chosen_labels[sid]
        fields, guards = [], {}
        for i, (qa, target) in enumerate(zip(row["registered_pair"], targets, strict=True)):
            uid = f"{parent}/number/{i}"
            val = {"id": uid, "text": target["printed"], "bbox": previous.xywh(target["source_digit_xyxy"])}
            guards[uid] = {"word_id": uid, "text": val["text"], "source_xyxy": target["source_digit_xyxy"]}
            fields.append({"id": f"{parent}/original/{i}", "question": qa["question"], "answers": qa["official_aliases"],
                           "human_ground_truth": qa["human_ground_truth"], "value": val, "blind_id": ""})
        for index, e in enumerate([*row["full_detection"], *row["tiled_native_detection"]]):
            tokens, box = numeric_tokens(e["ocr"]["text"]), e["source_box_xyxy"]
            others = [g for g in guards.values() if intersection_area(box, g["source_xyxy"])]
            if not tokens or any(tokens == numeric_tokens(g["text"]) for g in others):
                continue
            key = f"ocr-guard-{index}"
            if not any(intersection_area(box, x["source_xyxy"]) and tokens == numeric_tokens(x["text"]) for x in guards.values()):
                guards[key] = {"word_id": key, "text": e["ocr"]["text"], "source_xyxy": box}
        geo = PRESENT.train.dataset.geometry(image.size, fields[0]["value"]["bbox"], smart_resize, renderer)
        h, w = geo["context_grid_hw"] if geo else (0, 0)
        if h * w != previous.GLOBAL_K:
            case["admission"] = "native_context_does_not_match_the_frozen_screen_budget"
            counts["budget_exclusions"] += 1
            continue
        dims = w * 32, h * 32
        fit = renderer.fitted_size(*image.size, dims)
        context, point = renderer.canvas(image, dims, fit)
        base = {"context_fitted_wh": fit, "context_origin_xy": point}
        optical = []
        for item, label in zip(fields, attachment["labels"], strict=True):
            lines = [{"text": lex["text"], "source_xyxy": lex["source_xyxy"]} for lex in label]
            field = {"id": item["id"], "value_annotation_id": item["value"]["id"], "question": item["question"],
                     "lexical_lines": lines, "alignment": "independently visible adjacent original UI label"}
            receipt, packed = CONNECTED.attempt(base, item, field, guards, image, context, renderer, reader)
            receipt["raw_label_ocr"] = [recognize(image, reader, line["source_xyxy"]) for line in lines]
            optical.append((receipt, packed))
        counts["native_role_pairs_measured"] += 1
        counts["field_optical_passes"] += sum(packed is not None for _, packed in optical)
        case["optical"] = [receipt for receipt, _ in optical]
        if any(data is None for _, data in optical):
            counts["dual_role_optical_failed"] += 1
            case["admission"] = "raw_low_sham_label_or_digit_optical_gate_failed"
            continue
        if any(receipt["other_printed_digits"] for _, (receipt, _) in optical):
            counts["other_printed_numeral_in_one_or_more_windows"] += 1
            case["admission"] = "additional_printed_numeral_inside_connected_footprint"
            continue
        counts["strict_optical_pending_blind"] += 1
        case["admission"] = "strict_native_optical_eligible_pending_independent_blind"
        specs = []
        for i, (item, (_, (receipt, rasters))) in enumerate(zip(fields, optical, strict=True)):
            item["layout"] = {"source_box": receipt["source_box_xyxy"]}
            arms = {arm: CONNECTED.connected.native.view_spec(value, "connected_field", out / "images" /
                    f"{sid}_{i}_{arm}.png", 16) for arm, value in rasters.items()}
            specs.append({"original_id": item["id"], "arms": arms, "label_support_xyxy": receipt["label_support_xyxy"],
                          "numeric_keep_xyxy": receipt["digit_support_xyxy"]})
        ctx = CONNECTED.connected.native.view_spec(context, "whole_context", out / "images" / f"{sid}_context.png", 16)
        packages.append({"parent": parent, "app_package": row["app_package"], "context": ctx, "fields": specs})
        raw = BytesIO()
        image.save(raw, format="PNG")
        png = raw.getvalue()
        chosen.append((parent, f"RICO/{sid}", row["source_file"]["path"], visual_identity(png), png,
                       row["full_recognized_words"], fields, geo, row["source_receipt"]))
    items, pairs, batches = PRESENT.materialize(out, chosen)
    for field in items:
        field["source_rico_image_provenance"] = field.pop("source_pdf_proof")
        field.pop("source_pdf_archive_member")
    method = PRESENT.BLIND_METHOD + (
        " Independently check the original whole screen for a second location of either marked number, including another field "
        "with a different role. Examine the connected crops for any third printed number. Use only these original question and image files.")
    save(out / "review/pair_index.json", {"pairs": pairs})
    save(out / "review/method.json", {"instructions": method})
    save(out / "manifest.json", {"items": items, "pairs": pairs, "review_packets": batches, "vlm_requests": 0})
    save(out / "views.json", {"items": packages, "strict_optics_pending_blind": len(packages),
                              "prior_context_visual_k": previous.GLOBAL_K, "local_visual_k": [previous.LOCAL_K] * 2,
                              "expected_total_visual_k": previous.GLOBAL_K + 2 * previous.LOCAL_K, "vlm_requests": 0})
    result = out / "report.json"
    save(result, {"counts": counts, "candidate_attempts": evidence, "reserve_source_freeze_sha256": source_pin,
                  "role_registration": registered["method"], "repeat_gate": "All recognized exact numeric tokens in native tiled OCR. "
                  "Any separate location, including weak readings, excludes primary admission. Independent full-screen review is still required.",
                  "optical_gate": "Same stock true and exact signed-dose label sham. Numeric OCR exact in all arms and real label exact only.",
                  "model_outcomes_accessed": False, "vlm_requests": 0})
    sources = {Path(copy2(__file__, out / Path(__file__).name)), Path(copy2(labels, out / "role_registration.json")),
               source_dir / "report.json", source_dir / "freeze.json", Path(CONNECTED.__file__),
               Path(previous.__file__), Path(CONNECTED.connected.__file__), CONNECTED.connected.RENDERER, *models}
    sources.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(sources)]})
    print("ScreenQA nonoverlapping connected source reserve", dict(counts), verify_freeze(out), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    run(args.labels.resolve(strict=True), args.out.resolve())
