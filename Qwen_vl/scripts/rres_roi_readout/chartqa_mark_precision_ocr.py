"""Measure whether a native printed mark-label survives the same low grid."""

from math import isfinite
from pathlib import Path
import re
import unicodedata

from scripts.rres_auto_roi import locator


NUMBER = re.compile(r"[+−-]?\s*[$€£]?\s*(?:\d+(?:[,.]\d+)*|\.\d+)(?:\s*[%kmb])?\Z", re.IGNORECASE)


def load_reader():
    """Initialize the existing English detector and recognizer exactly once on CPU."""
    # Some downstream helpers transitively import OpenCV. Load the pinned build first.
    detector = locator.Locator()
    from scripts.rres_roi_readout import chartqa_field_ocr_reserve as chart_ocr
    from scripts.rres_roi_readout import infovqa_field_ocr_strata as known_box

    model, _ = known_box.model_files()
    return detector, known_box.recognizer(model), chart_ocr.detect_words, known_box


def dependency_paths(ocr):
    detector, _, detect_words, known_box = ocr
    _, reading_files = known_box.model_files()
    return sorted({Path(__file__).resolve(), Path(locator.__file__).resolve(),
                   Path(detector.metadata["model_path"]), Path(detect_words.__code__.co_filename).resolve(),
                   Path(known_box.__file__).resolve(), Path(detector.cv2.__file__).resolve(), *reading_files})


def xyxy(box):
    if isinstance(box, dict):
        if "bbox" in box:
            return xyxy(box["bbox"])
        values = (box.get("x"), box.get("y"), box.get("w", box.get("width")), box.get("h", box.get("height")))
    else:
        values = box
    if len(values) != 4 or any(v is None or not isfinite(float(v)) for v in values):
        raise ValueError("Expected a finite xywh mark or axis label")
    x, y, w, h = map(float, values)
    if w <= 0 or h <= 0:
        raise ValueError("Expected a positive xywh mark or axis label")
    return x, y, x + w, y + h


def intersection_fraction(a, b):
    """Measure overlap against the smaller box, so containing labels count."""
    area = lambda x: (x[2] - x[0]) * (x[3] - x[1])
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / min(area(a), area(b))


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def projected_boxes(box, native_size, low_size, known_box):
    xy = [coord * low_size[i % 2] / native_size[i % 2] for i, coord in enumerate(box)]
    tight = known_box.tight_box(xy, (0, 0, *low_size))
    expanded = known_box.tight_box((tight[0] - 1, tight[1] - 1, tight[2] + 1, tight[3] + 1), (0, 0, *low_size))
    return xy, tight, expanded


def percent_only_mismatch(expected, measured):
    left, right = (unicodedata.normalize("NFKC", s).strip().casefold() for s in (expected, measured))
    return (left.endswith("%") != right.endswith("%")
            and left.removesuffix("%").rstrip() == right.removesuffix("%").rstrip())


def measure_ocr(image, low_image, row, ocr):
    """Return all lexical evidence and reserve the semantic mark-value decision for review."""
    detector, reader, detect_words, known_box = ocr
    if image.mode != "RGB" or low_image.mode != "RGB" or row["direction"] not in ("right", "up"):
        raise ValueError("Expected pair-matched RGB and a rightward or upward bar")
    expected = str(row["answer"]).strip()
    if not NUMBER.fullmatch(expected):
        raise ValueError("The OCR control expects a single decimal, percent, or K/M/B literal")
    mark = xyxy(row["mark_bbox"])
    forbidden = [xyxy(tick["bbox"]) for tick in row["tick_rows"]] + [xyxy(box) for box in row.get("category_boxes", [])]
    lateral = 1 if row["direction"] == "right" else 0
    _, native = detect_words(image, detector, reader)
    _, low = detect_words(low_image, detector, reader)
    native_locations, matches = [], []
    for index, word in enumerate(native):
        box, detected = word["source_box_xyxy"], word["ocr"]
        axis = center(box)[lateral]
        in_band = mark[lateral] <= axis <= mark[lateral + 2]
        excluded = [i for i, label in enumerate(forbidden) if intersection_fraction(box, label) >= .20]
        exact = known_box.exact(expected, detected)
        if not NUMBER.fullmatch(detected["normalized_text"]) and not exact:
            continue
        spot = {"native_span_index": index, "box_xyxy": box, "detector_read": detected,
                "target_category_band": in_band, "axis_or_category_label_overlaps": excluded,
                "detector_exact": exact, "detector_exact_confident": known_box.trusted(expected, detected),
                "detector_percent_only_mismatch": percent_only_mismatch(expected, detected["normalized_text"])}
        native_locations.append(spot)
        if not in_band or excluded or not spot["detector_exact_confident"]:
            continue
        native_crop = known_box.witness.transcribe(*reader, image.crop(box))
        spot["native_crop_read"] = native_crop
        spot["crop_exact_confident"] = known_box.trusted(expected, native_crop)
        if not spot["crop_exact_confident"]:
            continue
        xy, tight, expanded = projected_boxes(box, image.size, low_image.size, known_box)
        tight_read = known_box.witness.transcribe(*reader, low_image.crop(tight))
        expanded_read = tight_read if expanded == tight else known_box.witness.transcribe(*reader, low_image.crop(expanded))
        local = []
        for other_index, other in enumerate(low):
            other_box = other["source_box_xyxy"]
            x, y = center(other_box)
            overlap = intersection_fraction(xy, other_box)
            if overlap >= .50 and expanded[0] <= x <= expanded[2] and expanded[1] <= y <= expanded[3]:
                local.append({"low_span_index": other_index, "box_xyxy": other_box, "overlap_min_area": overlap,
                              "ocr": other["ocr"], "exact": known_box.exact(expected, other["ocr"]),
                              "percent_only_mismatch": percent_only_mismatch(expected, other["ocr"]["normalized_text"])})
        low_exact_crop = any(known_box.exact(expected, value) for value in (tight_read, expanded_read))
        low_exact_detector = any(value["exact"] for value in local)
        matches.append({**spot, "projected_label_xyxy": xy, "tight_low_xyxy": tight, "expanded_low_xyxy": expanded,
                        "tight_low_read": tight_read, "expanded_low_read": expanded_read,
                        "independent_low_detector_at_label": local, "low_exact_crop": low_exact_crop,
                        "low_exact_detector": low_exact_detector, "low_miss": not (low_exact_crop or low_exact_detector),
                        "low_percent_only_mismatch": any(percent_only_mismatch(expected, r["normalized_text"]) for r in (tight_read, expanded_read))
                        or any(r["percent_only_mismatch"] for r in local)})
    count = len(matches)
    mark_label = matches[0] if count == 1 else None
    low_miss = bool(mark_label and mark_label["low_miss"])
    reason = ("candidate_native_label_low_miss" if low_miss else
              "candidate_native_label_low_readable" if count == 1 else
              "multiple_native_exact_candidates_pending_visual_review" if count else
              "no_unique_printed_value_established_by_native_ocr")
    return {"native_wh": list(image.size), "low_wh": list(low_image.size), "mark_xyxy": mark,
            "excluded_axis_category_xyxy": forbidden, "native_detector_spans": native, "independent_low_detector_spans": low,
            "native_numeric_locations": native_locations, "native_exact_candidates": matches,
            "qualification": reason, "native_exact": count > 0, "unique_native_candidate": count == 1,
            "native_exact_candidate_count": count, "low_miss": low_miss,
            "native_in_band_percent_only_mismatch_count": sum(v["detector_percent_only_mismatch"] and v["target_category_band"]
                                                               and not v["axis_or_category_label_overlaps"] for v in native_locations),
            "low_percent_only_mismatch": mark_label["low_percent_only_mismatch"] if mark_label else None,
            "low_exact_crop": mark_label["low_exact_crop"] if mark_label else None,
            "low_exact_detector": mark_label["low_exact_detector"] if mark_label else None,
            "requires_manual_mark_value_review": True, "physical_print_presence": None}
