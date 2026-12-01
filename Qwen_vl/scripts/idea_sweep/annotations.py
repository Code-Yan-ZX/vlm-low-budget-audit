"""Input OCR/geometry silver annotations and TRAIN-only edit proposals.

The structures here are not gold semantic fields, human legibility labels, or
proof that an edit is irrelevant. Answers are accessed only by the two explicit
fit-only functions at the bottom. All image/token geometry uses the supplied
source-to-output matrix, never an idealized square-resize approximation.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import re
import unicodedata
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=8)
def _read_ocr_column(path: str, size: int, mtime_ns: int):
    # Column projection excludes image bytes, answers, and other metadata.
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=["ocr_results"]).column("ocr_results")


def clear_ocr_cache():
    _read_ocr_column.cache_clear()


def read_source_ocr(item):
    if item.get("dataset") != "DocVQA_TRAIN":
        return None, "dataset_has_no_connected_source_OCR"
    if not item.get("source_parquet") or "source_row" not in item:
        return None, "missing_source_parquet_or_row"
    path = Path(item["source_parquet"]).resolve()
    if not path.is_file():
        return None, "source_parquet_missing"
    row = item["source_row"]
    if isinstance(row, bool) or not isinstance(row, (int, np.integer)) or row < 0:
        raise ValueError("source_row must be a nonnegative integer")
    stat = path.stat()
    try:
        column = _read_ocr_column(str(path), stat.st_size, stat.st_mtime_ns)
    except (KeyError, ValueError) as exc:
        return None, "missing_or_invalid_ocr_column:" + type(exc).__name__
    if row >= len(column):
        raise ValueError("source_row exceeds the parquet OCR column")
    raw = column[int(row)].as_py()
    if not isinstance(raw, dict) or not isinstance(raw.get("lines"), list):
        return None, "source_OCR_missing_or_unrecognized"
    if raw.get("unit", "pixel").lower() not in ("pixel", "pixels"):
        return None, "source_OCR_coordinates_not_pixels"
    return raw, None


def _matrix(affine):
    value = affine["source_to_output"] if isinstance(affine, Mapping) else affine
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape == (2, 3):
        matrix = np.vstack((matrix, [0.0, 0.0, 1.0]))
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("A finite 3x3 source_to_output affine matrix is required")
    if not np.allclose(matrix[2], [0, 0, 1], rtol=0, atol=1e-12) or abs(np.linalg.det(matrix[:2, :2])) < 1e-12:
        raise ValueError("Expected an invertible affine, not a perspective mapping")
    return matrix


def _polygon(value):
    points = np.asarray(value, dtype=np.float64)
    if points.ndim == 1 and len(points) == 8:
        points = points.reshape(4, 2)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Expected four finite source OCR polygon corners")
    if _area(points.tolist()) <= 0:
        raise ValueError("Empty OCR polygon")
    return points


def transform_polygon(polygon, affine):
    points = np.asarray(polygon, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite Nx2 polygon points")
    return (np.c_[points, np.ones(len(points))] @ _matrix(affine).T)[:, :2].tolist()


def _area(polygon):
    if len(polygon) < 3:
        return 0.0
    return abs(sum(a[0] * b[1] - b[0] * a[1]
                   for a, b in zip(polygon, polygon[1:] + polygon[:1]))) / 2


def _clip(polygon, axis, boundary, greater):
    if not polygon:
        return []
    result = []
    previous = polygon[-1]
    previous_inside = previous[axis] >= boundary if greater else previous[axis] <= boundary
    for current in polygon:
        current_inside = current[axis] >= boundary if greater else current[axis] <= boundary
        if current_inside != previous_inside:
            t = (boundary - previous[axis]) / (current[axis] - previous[axis])
            point = [previous[d] + t * (current[d] - previous[d]) for d in (0, 1)]
            point[axis] = boundary
            result.append(point)
        if current_inside:
            result.append(list(current))
        previous, previous_inside = current, current_inside
    return result


def polygon_token_indices(polygon, *, grid=(32, 32), output_size=(1024, 1024)):
    """All cells with strictly positive polygon intersection area; row-major."""
    gh, gw = map(int, grid)
    ow, oh = map(int, output_size)
    if min(gh, gw, ow, oh) <= 0:
        raise ValueError("Positive grid/output dimensions required")
    points = np.asarray(polygon, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Invalid polygon")
    sx, sy = ow / gw, oh / gh
    min_x, min_y = points.min(0)
    max_x, max_y = points.max(0)
    indices = []
    for gy in range(max(0, math.floor(min_y / sy)), min(gh, math.ceil(max_y / sy))):
        for gx in range(max(0, math.floor(min_x / sx)), min(gw, math.ceil(max_x / sx))):
            overlap = points.tolist()
            for axis, edge, greater in ((0, gx * sx, True), (0, (gx + 1) * sx, False),
                                        (1, gy * sy, True), (1, (gy + 1) * sy, False)):
                overlap = _clip(overlap, axis, edge, greater)
            if _area(overlap) > 1e-9:
                indices.append(gy * gw + gx)
    return indices


def _bounds(points):
    points = np.asarray(points)
    return [float(points[:, 0].min()), float(points[:, 1].min()),
            float(points[:, 0].max()), float(points[:, 1].max())]


def _word_height(points):
    points = np.asarray(points)
    return float((np.linalg.norm(points[3] - points[0]) + np.linalg.norm(points[2] - points[1])) / 2)


def _angle(points):
    delta = np.asarray(points[1]) - points[0]
    angle = abs(math.degrees(math.atan2(delta[1], delta[0]))) % 180
    return min(angle, 180 - angle)


def _quality(raw):
    confidence = raw.get("confidence")
    return not (isinstance(confidence, str) and confidence.lower() == "low")


def _field_bundles(words):
    """Nearest input-OCR label to numeric value; no question/answer access."""
    result = []
    for value in words:
        if not value["quality_eligible"] or not re.search(r"\d", value["text"]):
            continue
        vx0, vy0, vx1, vy1 = value["source_box_xyxy"]
        height = max(vy1 - vy0, 1)
        candidates = []
        for label in words:
            if label["word_id"] == value["word_id"] or not label["quality_eligible"]:
                continue
            if sum(c.isalpha() for c in label["text"]) < 2 or re.search(r"\d", label["text"]):
                continue
            lx0, ly0, lx1, ly1 = label["source_box_xyxy"]
            if label["line_id"] == value["line_id"] and lx1 <= vx0 + height * 0.25 and vx0 - lx1 <= 6 * height:
                candidates.append((0, max(0, vx0 - lx1), label["word_id"], label))
            elif ly1 <= vy0 and vy0 - ly1 <= 2 * height and min(vx1, lx1) > max(vx0, lx0):
                candidates.append((1, vy0 - ly1, label["word_id"], label))
        if not candidates:
            continue
        label = min(candidates, key=lambda c: c[:3])[3]
        if len(set(value["token_indices"] + label["token_indices"])) < 2:
            continue
        result.append(dict(value=value["token_indices"], support=label["token_indices"],
                           value_word_id=value["word_id"], support_word_ids=[label["word_id"]],
                           value_text=value["text"], support_text=label["text"],
                           source="input_OCR_nearest_left_or_above_label_silver",
                           semantic_field_validated=False, answer_dependent=False))
    return result


def _line_tokens(points, grid, output_size):
    """Grid traversal split exactly at cell boundaries; include both endpoints."""
    gh, gw = grid
    ow, oh = output_size
    p0, p1 = np.asarray(points, dtype=float)
    delta = p1 - p0
    values = [0.0, 1.0]
    for axis, count, length in ((0, gw, ow), (1, gh, oh)):
        if delta[axis]:
            values.extend(t for boundary in np.linspace(0, length, count + 1)
                          if 0 < (t := (boundary - p0[axis]) / delta[axis]) < 1)
    values = sorted(set(values))
    samples = [p0, p1] + [p0 + delta * ((a + b) / 2) for a, b in zip(values, values[1:])]
    ids = []
    for x, y in samples:
        if 0 <= x <= ow and 0 <= y <= oh:
            gx, gy = min(gw - 1, math.floor(x / ow * gw)), min(gh - 1, math.floor(y / oh * gh))
            ids.append(gy * gw + gx)
    return sorted(set(ids))


def extract_connector_paths(image, affine, *, grid=(32, 32), output_size=(1024, 1024),
                            source_word_polygons=(), min_length_px=None, max_lines=32):
    """Actual Canny/Hough source-image segments; these are unverified connectors.

    OCR polygons are blanked in the edge map to reduce text-stroke detections.
    No graph edge, arrow direction, or semantic endpoint is invented.
    """
    try:
        import cv2
    except ImportError:
        return dict(available=False, reason="opencv_unavailable", paths=[], records=[])
    raster = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(raster, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    for polygon in source_word_polygons:
        points = np.rint(polygon).astype(np.int32)
        cv2.fillPoly(edges, [points], 0)
    minimum = max(30, round(min(image.size) * 0.06)) if min_length_px is None else int(min_length_px)
    if minimum <= 0 or max_lines <= 0:
        raise ValueError("Positive line extraction limits required")
    segments = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(15, minimum // 2),
                               minLineLength=minimum, maxLineGap=3)
    records, seen = [], set()
    if segments is not None:
        # OpenCV builds expose either [N, 1, 4] or [N, 4]. Normalize both
        # without changing endpoint coordinates or inventing missing segments.
        ordered = sorted((tuple(map(int, segment)) for segment in np.asarray(segments).reshape(-1, 4)),
                         key=lambda q: (-math.hypot(q[2] - q[0], q[3] - q[1]), q))
        for x0, y0, x1, y1 in ordered:
            points = [[x0, y0], [x1, y1]]
            transformed = transform_polygon(points, affine)
            tokens = _line_tokens(transformed, grid, output_size)
            key = tuple(tokens)
            if len(tokens) < 2 or key in seen:
                continue
            seen.add(key)
            endpoints = [_line_tokens([point, point], grid, output_size) for point in transformed]
            records.append(dict(source_endpoints_xy=points, output_endpoints_xy=transformed,
                                endpoint_token_indices=endpoints, token_indices=tokens,
                                semantic_connector_validated=False))
            if len(records) == max_lines:
                break
    return dict(available=True, reason=None, method="Canny60_160_HoughP_source_pixels_text_masked",
                min_length_source_px=minimum, paths=[r["token_indices"] for r in records],
                records=records, semantic_connector_validated=False, answer_dependent=False)


def build_structure_metadata(item, affine, grid=(32, 32), *, output_size=(1024, 1024),
                             readability_affine=None, readability_height_px=10.0,
                             readability_width_per_char_px=3.0, include_connectors=True):
    """Build input-only silver structures, optionally using the exact 512 affine.

    Without readability_affine, legibility geometry describes downsampling the
    *current raster* to height 512. It is explicitly not an exact second call to
    smart_resize; the high-resolution token mapping always remains exact.
    """
    matrix = _matrix(affine)
    gh, gw = map(int, grid)
    ow, oh = map(int, output_size)
    if min(gh, gw, ow, oh) <= 0 or readability_height_px <= 0 or readability_width_per_char_px <= 0:
        raise ValueError("Positive grid, output and readability thresholds required")
    raw, reason = read_source_ocr(item)
    with Image.open(item["image_path"]) as source:
        image = source.convert("RGB")
    if raw is not None and (int(raw.get("width", image.width)) != image.width or int(raw.get("height", image.height)) != image.height):
        raw, reason = None, "source_OCR_dimensions_do_not_match_image_no_guessed_rescale"
    if readability_affine is None:
        low = np.diag([512 / oh, 512 / oh, 1.0]) @ matrix
        readability_geometry = "current_output_raster_uniformly_scaled_to_height512"
    else:
        low = _matrix(readability_affine)
        readability_geometry = "provided_exact_low_resolution_source_to_output"
    words, lines, rejected = [], [], []
    if raw is not None:
        for line_index, line in enumerate(raw["lines"]):
            lid = str(line_index)
            try:
                polygon = _polygon(line["bounding_box"])
                projected = transform_polygon(polygon, matrix)
            except (KeyError, ValueError, TypeError) as exc:
                rejected.append(dict(line_id=lid, reason="invalid_line_polygon:" + type(exc).__name__))
                continue
            line_record = dict(line_id=lid, text=str(line.get("text", "")), word_ids=[],
                               source_polygon=polygon.tolist(), source_box_xyxy=_bounds(polygon),
                               output_polygon=projected, output_box_xyxy=_bounds(projected),
                               token_indices=polygon_token_indices(projected, grid=grid, output_size=output_size))
            for word_index, word in enumerate(line.get("words", [])):
                wid = f"{lid}:{word_index}"
                try:
                    polygon = _polygon(word["bounding_box"])
                    text = str(word["text"]).strip()
                    if not text:
                        raise ValueError("Empty text")
                    bounds = _bounds(polygon)
                    if bounds[0] < 0 or bounds[1] < 0 or bounds[2] > image.width or bounds[3] > image.height:
                        raise ValueError("OCR polygon outside original image")
                    projected = transform_polygon(polygon, matrix)
                    projected_low = transform_polygon(polygon, low)
                    tokens = polygon_token_indices(projected, grid=grid, output_size=output_size)
                    if not tokens:
                        raise ValueError("OCR outside output grid")
                except (KeyError, ValueError, TypeError) as exc:
                    rejected.append(dict(word_id=wid, reason="invalid_word:" + str(exc)))
                    continue
                height = _word_height(projected_low)
                width = float((np.linalg.norm(np.asarray(projected_low[1]) - projected_low[0])
                               + np.linalg.norm(np.asarray(projected_low[2]) - projected_low[3])) / 2)
                characters = max(1, sum(not c.isspace() for c in text))
                quality = _quality(word)
                readable = quality and height >= readability_height_px and width / characters >= readability_width_per_char_px and _angle(polygon) <= 15
                words.append(dict(word_id=wid, line_id=lid, text=text, source_polygon=polygon.tolist(),
                                  source_box_xyxy=bounds, output_polygon=projected,
                                  output_box_xyxy=_bounds(projected), token_indices=tokens,
                                  source_ocr_confidence=word.get("confidence"), quality_eligible=quality,
                                  projected_ocr_height_512=height,
                                  projected_width_per_char_512=width / characters,
                                  readability_silver=bool(readable)))
                line_record["word_ids"].append(wid)
            lines.append(line_record)
    eligible = [w for w in words if w["quality_eligible"]]
    # Never slice a word's indices to manufacture a small group. Oversize words
    # remain available separately, with their complete geometry and exclusion.
    small = [w for w in eligible if 2 <= len(w["token_indices"]) <= 4]
    small.sort(key=lambda w: (len(w["token_indices"]), w["word_id"]))
    atomic = list(dict.fromkeys(tuple(w["token_indices"]) for w in small))
    known, readable = [False] * (gh * gw), [True] * (gh * gw)
    for word in words:
        for token in word["token_indices"]:
            known[token] = True
            readable[token] &= word["readability_silver"]
    readable = [k and r for k, r in zip(known, readable)]
    connectors = (extract_connector_paths(image, matrix, grid=grid, output_size=output_size,
                                          source_word_polygons=[w["source_polygon"] for w in words])
                  if include_connectors else dict(available=False, reason="extraction_disabled", paths=[], records=[]))
    return dict(available=raw is not None and bool(words), reason=reason or (None if words else "no_valid_OCR_words"),
                item_id=item.get("item_id"), grid_hw=[gh, gw], output_size_wh=[ow, oh],
                source_size_wh=list(image.size), source_to_output=matrix.tolist(),
                source_parquet=item.get("source_parquet"), source_row=item.get("source_row"),
                words=words, lines=lines, atomic_groups=[list(g) for g in atomic],
                atomic_group_word_ids=[w["word_id"] for w in small],
                atomic_groups_oversize=[w["token_indices"] for w in eligible if len(w["token_indices"]) > 4],
                atomic_groups_policy="complete 2-4-token OCR words only; oversize words recorded separately, never truncated",
                field_bundles=_field_bundles(words), connector_paths=connectors["paths"], connectors=connectors,
                readability_mask=readable, readability_known_mask=known,
                readability_geometry=readability_geometry,
                readability_height_threshold_px=float(readability_height_px),
                readability_width_per_char_threshold_px=float(readability_width_per_char_px),
                rejected=rejected, answer_dependent=False,
                provenance="provided source OCR and source pixels; input-only silver; not human legibility or gold fields")


def _fit_only(item):
    if item.get("role") != "fit" or item.get("original_split") != "train":
        raise ValueError("Answer-dependent annotation/edit construction is restricted to fit TRAIN items")


def _canonical(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text)).casefold()).strip(" \t\n\"'()[]{}:;!?")


def _answer_matches(item, metadata):
    words_by_id = {w["word_id"]: w for w in metadata["words"]}
    answers = sorted({_canonical(a) for a in item.get("answers", []) if _canonical(a)})
    matches, seen = [], set()
    for line in metadata["lines"]:
        words = [words_by_id[wid] for wid in line["word_ids"] if wid in words_by_id]
        for start in range(len(words)):
            for stop in range(start + 1, min(len(words), start + 20) + 1):
                text = _canonical(" ".join(w["text"] for w in words[start:stop]))
                if text in answers:
                    ids = tuple(w["word_id"] for w in words[start:stop])
                    if ids not in seen:
                        seen.add(ids)
                        matches.append(dict(answer=text, line_id=line["line_id"], word_ids=list(ids),
                                            token_indices=sorted({t for w in words[start:stop] for t in w["token_indices"]}),
                                            readability_silver=all(w["readability_silver"] for w in words[start:stop])))
    return matches


def training_answer_readability(item, metadata, *, allow_validation=False):
    """Fit labels, or explicitly enabled val-only diagnostics, never test labels.

    Validation diagnostics may not enter training or checkpoint selection.
    The flag never authorizes dev, screen, or confirm answer access.
    """
    validation = allow_validation and item.get("role") == "val" and item.get("original_split") == "train"
    if not validation:
        _fit_only(item)
    matches = _answer_matches(item, metadata)
    return dict(available=bool(matches), reason=None if matches else "no_exact_contiguous_OCR_answer_match",
                matches=matches, answer_dependent=True,
                scope="validation_diagnostic_only" if validation else "fit_TRAIN_only",
                training_eligible=not validation, checkpoint_selection_eligible=False,
                any_matched_occurrence_passes_silver=any(m["readability_silver"] for m in matches) if matches else None,
                human_legibility_verified=False,
                interpretation="OCR box height/character width proxy; does not establish information-theoretic recoverability")


@dataclass(frozen=True)
class FieldEditCandidate:
    source_image: Image.Image
    original_image: Image.Image
    edited_image: Image.Image
    edit_mask: Image.Image
    token_edit_mask: list[bool]
    metadata: dict[str, Any]


def _intersects(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _font_path():
    candidates = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                  "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"]
    return next((p for p in candidates if Path(p).is_file()), None)


def _render_replacement(image, region, old_text, new_text, font_path):
    x0, y0, x1, y1 = region
    patch = np.asarray(image)[y0:y1, x0:x1]
    border = np.concatenate((patch[0], patch[-1], patch[:, 0], patch[:, -1]))
    background = tuple(np.median(border, axis=0).astype(np.uint8).tolist())
    flat = patch.reshape(-1, 3)
    distances = np.linalg.norm(flat.astype(float) - np.asarray(background), axis=1)
    ink = flat[distances >= max(25, np.percentile(distances, 85))]
    if not len(ink):
        return None
    foreground = tuple(np.median(ink, axis=0).astype(np.uint8).tolist())
    if np.linalg.norm(np.asarray(foreground, dtype=float) - np.asarray(background)) < 25:
        return None
    font = ImageFont.truetype(font_path, 100)
    boxes = [font.getbbox(text) for text in (old_text, new_text)]
    if any(box[2] <= box[0] or box[3] <= box[1] for box in boxes):
        return None
    factor = min(min((x1 - x0) / (b[2] - b[0]), (y1 - y0) / (b[3] - b[1])) for b in boxes)
    outputs = []
    for text, box in zip((old_text, new_text), boxes):
        output = image.copy()
        ImageDraw.Draw(output).rectangle((x0, y0, x1 - 1, y1 - 1), fill=background)
        glyph = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), background)
        ImageDraw.Draw(glyph).text((-box[0], -box[1]), text, font=font, fill=foreground)
        width, height = max(1, round(glyph.width * factor)), max(1, round(glyph.height * factor))
        glyph = glyph.resize((width, height), Image.Resampling.LANCZOS)
        output.paste(glyph, (x0 + (x1 - x0 - width) // 2, y0 + (y1 - y0 - height) // 2))
        outputs.append(output)
    return outputs, dict(background_rgb=list(background), foreground_rgb=list(foreground),
                         font=font_path, shared_glyph_scale=factor,
                         both_original_and_replacement_rerendered=True)


def propose_field_edit(item, metadata, *, seed=11, font_path=None, allow_validation=False):
    """Return (candidate, reason), never claim the replacement is irrelevant.

    Source, rerendered control, and edited image must all retain correct full-
    model QA before this pair is admitted to a consistency training objective.
    Protection uses fit-only answers plus question words; deployment does not.
    """
    validation = allow_validation and item.get("role") == "val" and item.get("original_split") == "train"
    if not validation:
        _fit_only(item)
    matches = _answer_matches(item, metadata)
    if not matches:
        return None, "cannot_protect_unlocalized_answer"
    if not metadata.get("available"):
        return None, "missing_valid_OCR"
    stopwords = {"what", "which", "where", "when", "does", "this", "that", "with", "from", "have", "many", "much", "there", "their", "please", "answer", "the", "are", "was", "for", "and", "how"}
    query_terms = {w for w in re.findall(r"[^\W_]+", _canonical(item["question"]))
                   if (len(w) >= 3 or w.isdigit()) and w not in stopwords}
    protected_lines = {m["line_id"] for m in matches}
    for word in metadata["words"]:
        if query_terms.intersection(re.findall(r"[^\W_]+", _canonical(word["text"]))):
            protected_lines.add(word["line_id"])
    protected = [line for line in metadata["lines"] if line["line_id"] in protected_lines]
    protected_tokens = {t for line in protected for t in line["token_indices"]}
    protected_boxes = [line["source_box_xyxy"] for line in protected]
    with Image.open(item["image_path"]) as source:
        image = source.convert("RGB")
    candidates = []
    for word in metadata["words"]:
        if not word["quality_eligible"] or word["line_id"] in protected_lines or _angle(word["source_polygon"]) > 5:
            continue
        text = word["text"]
        if not 1 <= sum(c.isdigit() for c in text) <= 10 or any(ord(c) > 127 for c in text):
            continue
        b = word["source_box_xyxy"]
        region = [max(0, math.floor(b[0]) - 1), max(0, math.floor(b[1]) - 1),
                  min(image.width, math.ceil(b[2]) + 1), min(image.height, math.ceil(b[3]) + 1)]
        if min(region[2] - region[0], region[3] - region[1]) < 4 or any(_intersects(region, box) for box in protected_boxes):
            continue
        if any(other["word_id"] != word["word_id"] and _intersects(region, other["source_box_xyxy"])
               for other in metadata["words"]):
            continue
        polygon = [[region[0], region[1]], [region[2], region[1]], [region[2], region[3]], [region[0], region[3]]]
        tokens = polygon_token_indices(transform_polygon(polygon, metadata["source_to_output"]),
                                       grid=metadata["grid_hw"], output_size=metadata["output_size_wh"])
        if protected_tokens.intersection(tokens):
            continue
        digest = hashlib.sha256(f"{seed}:{item.get('item_id')}:{word['word_id']}".encode()).hexdigest()
        offset = 1 + int(digest[:2], 16) % 9
        replacement = "".join(str((int(c) + offset) % 10) if c.isdigit() else c for c in text)
        candidates.append((digest, word, region, tokens, replacement))
    font_path = font_path or _font_path()
    if not font_path or not Path(font_path).is_file():
        return None, "no_available_font_for_real_replacement"
    for _, word, region, tokens, replacement in sorted(candidates, key=lambda c: c[0]):
        rendered = _render_replacement(image, region, word["text"], replacement, font_path)
        if rendered is None:
            continue
        (original, edited), rendering = rendered
        if np.array_equal(np.asarray(original), np.asarray(edited)):
            continue
        mask = Image.new("L", image.size)
        ImageDraw.Draw(mask).rectangle((region[0], region[1], region[2] - 1, region[3] - 1), fill=255)
        token_mask = [False] * math.prod(metadata["grid_hw"])
        for token in tokens:
            token_mask[token] = True
        info = dict(source_word_id=word["word_id"], original_text=word["text"], replacement_text=replacement,
                    source_edit_box_xyxy=region, edited_token_indices=tokens,
                    protected_line_ids=sorted(protected_lines), protected_token_indices=sorted(protected_tokens),
                    source_to_output=metadata["source_to_output"], seed=seed, rendering=rendering,
                    candidate_requires_full_qa_validation=True,
                    required_validation_images=["source_image", "original_image", "edited_image"],
                    validation_rule="full model must answer all three images correctly against original fit answer",
                    irrelevant=False, irrelevance_verified=False, training_eligible=False,
                    answer_dependent=True,
                    scope="validation_diagnostic_only" if validation else "fit_TRAIN_candidate_only",
                    validation_only=bool(validation),
                    checkpoint_selection_requires_full_qa_validation=bool(validation))
        return FieldEditCandidate(image, original, edited, mask, token_mask, info), None
    return None, "no_unprotected_renderable_numeric_OCR_field"
