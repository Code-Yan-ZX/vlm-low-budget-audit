"""Measure exposed-panel automatic crop reachability with a CPU glyph heuristic."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image

from scripts.rres_auto_roi.locator import Locator, question_hints
from scripts.rres_repair.common import read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
INPUTS = ROOT / "cpu_operational_oracle_20261202"
PILOT = ROOT / "operational_oracle_20261202_v2"
OUTPUT = ROOT / "cpu_operational_locator_cc_20261202"
EDGE = 704
MAX_GLYPHS = 220
MIN_SCORE = .43
MARGIN = .035
METHODS = ("ppocr", "glyph_top", "glyph_confident", "ppocr_else_glyph", "glyph_pool")


def intersect(a, b):
    return max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def overlap(a, b):
    return intersect(a, b) / min(area(a), area(b))


def padded(box, width, height):
    x0, y0, x1, y1 = box
    dx, dy = .18 * (x1 - x0), .24 * (y1 - y0)
    return [max(0., (x0 - dx) / width), max(0., (y0 - dy) / height),
            min(1., (x1 + dx) / width), min(1., (y1 + dy) / height)]


def source_gray(image, cv2):
    width, height = image.size
    shrink = min(1., EDGE / max(width, height))
    canvas = (max(1, round(width * shrink)), max(1, round(height * shrink)))
    return cv2.resize(np.asarray(image.convert("L")), canvas, interpolation=cv2.INTER_AREA)


def components(gray, cv2):
    """Two local thresholds for bright and dark strokes at two source scales."""
    height, width = gray.shape
    candidates = {}
    for size in (15, 31):
        for inverse in (False, True):
            signal = 255 - gray if inverse else gray
            mask = cv2.adaptiveThreshold(signal, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, size, -7)
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for x, y, w, h, pixels in stats[1:].tolist():
                if not (2 <= w <= width * .18 and 3 <= h <= height * .20 and .11 <= w / h <= 2.2):
                    continue
                fill = pixels / (w * h)
                if not (.16 <= fill <= .92 and pixels >= 6):
                    continue
                box = (x, y, x + w, y + h)
                tile = gray[y:y + h, x:x + w]
                contrast = (int(tile.max()) - int(tile.min())) / 255
                estimate = contrast * (1 - .42 * abs(fill - .46))
                if estimate >= .14:
                    key = (x // 2, y // 2, w // 2, h // 2)
                    previous = candidates.get(key)
                    if previous is None or estimate > previous[0]:
                        candidates[key] = (estimate, box)
    ordered = sorted(candidates.values(), key=lambda entry: (-entry[0], entry[1]))
    return sorted((entry[1] for entry in ordered[:MAX_GLYPHS]), key=lambda box: ((box[0] + box[2]) / 2, box[1]))


def line_boxes(glyphs):
    """Grow nearby same-baseline, similar-height runs and retain their prefixes."""
    rows = {box: 1 for box in glyphs}
    for index, left in enumerate(glyphs):
        x0, y0, x1, y1 = left
        h, center = y1 - y0, (y0 + y1) / 2
        cursor, hits = x1, 1
        for target in glyphs[index + 1:]:
            xx0, yy0, xx1, yy1 = target
            th = yy1 - yy0
            if (xx0 + xx1) / 2 > cursor + 2.0 * h:
                break
            if not (-.12 * h <= xx0 - cursor <= 1.05 * h and .48 <= th / h <= 1.85
                    and abs((yy0 + yy1) / 2 - center) <= .42 * max(th, h)):
                continue
            cursor, y0, y1 = xx1, min(y0, yy0), max(y1, yy1)
            hits += 1
            box = x0, y0, cursor, y1
            rows[box] = max(hits, rows.get(box, 0))
            if hits == 7:
                break
    return rows


def contrast_locate(image, native_wh, question, cv2):
    started = perf_counter()
    hints = question_hints(question)
    gray = source_gray(image, cv2)
    height, width = gray.shape
    # Evaluate source evidence that would be attenuated at the stock native raster's scale.
    native = cv2.resize(np.asarray(image.convert("L")), tuple(native_wh), interpolation=cv2.INTER_AREA)
    replay = cv2.resize(native, (width, height), interpolation=cv2.INTER_CUBIC)
    detail = cv2.absdiff(gray, replay)
    glyphs = components(gray, cv2)
    ranked = []
    shape_hint = {"numeric": 1.8, "short_text": 2.7, "line": 3.2}[hints["field"]]
    for box, count in line_boxes(glyphs).items():
        x0, y0, x1, y1 = box
        h, w = y1 - y0, x1 - x0
        tile = gray[y0:y1, x0:x1]
        contrast = min(float(tile.std()) / 56, 1.)
        deficit = min(float(detail[y0:y1, x0:x1].mean()) / 40, 1.)
        native_height = h * native_wh[1] / height
        if not 1.4 <= native_height <= 72:
            continue
        risk = 1. / (1. + abs(math.log(native_height / 7.0)))
        span = ({"numeric": .24, "short_text": .10, "line": .08}[hints["field"]] if count == 1
                else min(.36 + .15 * (count - 2), .88))
        aspect = 1. / (1. + .60 * abs(math.log((w / h) / shape_hint)))
        center = ((x0 + x1) / (2 * width), (y0 + y1) / (2 * height))
        anchors = [hints[key] for key in ("x", "y")]
        deltas = [(position - point) ** 2 for position, point in zip(anchors, center) if position is not None]
        proximity = math.exp(-4 * sum(deltas) / len(deltas)) if deltas else math.exp(-2 * sum((p - .5) ** 2 for p in center))
        score = .26 * contrast + .24 * deficit + .18 * span + .11 * aspect + .09 * risk + .12 * proximity
        roi = padded(box, width, height)
        if area(roi) <= .24:
            ranked.append({"roi": roi, "score": score, "contrast": contrast, "detail_loss": deficit,
                           "native_glyph_height_est": native_height, "glyph_count": count})
    ranked.sort(key=lambda value: (-value["score"], value["roi"]))
    shortlist = []
    for entry in ranked:
        if not any(overlap(entry["roi"], old["roi"]) > .85 for old in shortlist):
            shortlist.append(entry)
        if len(shortlist) == 32:
            break
    return shortlist, len(glyphs), (perf_counter() - started) * 1000


def decisions(ranked):
    if not ranked:
        return None, None, None, "no_glyph_proposal"
    first = ranked[0]
    alternate = next((row for row in ranked[1:] if overlap(first["roi"], row["roi"]) < .30), None)
    margin = first["score"] - alternate["score"] if alternate else None
    if first["score"] < MIN_SCORE:
        return first["roi"], None, margin, "weak_top_glyph"
    if margin is not None and margin < MARGIN:
        return first["roi"], None, margin, "ambiguous_separated_glyphs"
    return first["roi"], first["roi"], margin, "glyph_selected"


def prepare(out):
    if out.exists():
        raise FileExistsError(f"Preserving original outcome-exposed proposal experiment: {out}")
    manifest = INPUTS / "manifest.json"
    inputs = read(manifest)["items"]
    # Copy only image, question and stock grids into the ranking stage.
    fields = ("id", "parent", "question", "raw")
    sources = [{**{key: row[key] for key in fields}, "native": row["arms"]["native"],
                "context_view": row["arms"]["context_lowcrop"]["views"][0],
                "known_feasible_k": row["arms"]["context_lowcrop"]["actual_visual_k"]} for row in inputs]
    if len(sources) != len({row["parent"] for row in sources}) or len(sources) != 56:
        raise ValueError("The proposal experiment is restricted to the 56 exposed TextVQA parents")
    detector = Locator()
    rows = []
    out.mkdir(parents=True)
    for row in sources:
        raw = INPUTS / row["raw"]["path"]
        if sha(raw) != row["raw"]["sha256"]:
            raise ValueError(f"Original encoded image changed: {raw}")
        with Image.open(raw) as image:
            image.load()
            pp = detector.locate(image, row["question"])
            native = row["native"]
            choices, count, ms = contrast_locate(image, native["views"][0]["wh"], row["question"], detector.cv2)
        context_k = math.prod(row["context_view"]["grid"]) // 4
        visual_k = context_k + 16
        if not visual_k == row["known_feasible_k"] <= native["actual_visual_k"]:
            raise ValueError("The automatically proposed rectangle cannot change its paired input budget")
        top, qualified, margin, reason = decisions(choices)
        hints = question_hints(row["question"])
        rows.append({"id": row["id"], "parent": row["parent"], "explicit_anchor": hints["x"] is not None or hints["y"] is not None,
                     "original_wh": row["raw"]["wh"], "native_k": native["actual_visual_k"], "crop_visual_k": visual_k,
                     "ppocr": pp["roi"], "ppocr_reason": pp["reason"], "ppocr_ms": pp["elapsed_ms"],
                     "glyph_top": top, "glyph_confident": qualified, "glyph_margin": margin, "glyph_reason": reason,
                     "ppocr_else_glyph": pp["roi"] or qualified, "glyph_ms": ms, "glyph_count": count, "glyph_pool": choices})
    path = out / "proposals.json"
    save(path, {"rows": rows, "qualifying_score": MIN_SCORE, "ambiguity_margin": MARGIN, "source_edge": EDGE,
                "max_connected_components": MAX_GLYPHS, "max_proposals_per_image": 32,
                "source_manifest_sha256": sha(manifest), "labels_or_qa_used": False, "gpu_requests": 0,
                "ppocr_runtime": detector.metadata})
    script = Path(__file__).resolve()
    files = [{"path": str(value), "sha256": sha(value), "size": value.stat().st_size} for value in (path, manifest, script)]
    save(out / "freeze.json", {"files": files})
    print(path, flush=True)


def reach(box, field, wh):
    if box is None:
        return 0., 0.
    width, height = wh
    cov = intersect(box, field) / area(field)
    # Image-aspect letterbox makes the same crop 112px by at most 112px without distortion.
    extent = max(width * (box[2] - box[0]), height * (box[3] - box[1]))
    target_height = height * (field[3] - field[1]) * 112 / extent
    return cov, target_height


def score(out):
    freeze = verify_freeze(out)
    target_rows = {row["id"]: row for row in read(INPUTS / "manifest.json")["items"]}
    historical = PILOT / "analysis/report.json"
    panel = read(historical)
    exposed = {row["id"]: row for row in panel["quality"]["rows"]}
    records = []
    for proposed in read(out / "proposals.json")["rows"]:
        uid = proposed["id"]
        row = target_rows[uid]
        values = exposed[uid]["consensus"]
        field = row["bbox_normalized_xyxy"]
        metrics = {}
        for method in METHODS:
            boxes = [entry["roi"] for entry in proposed[method]] if method == "glyph_pool" else [proposed[method]]
            seen = [reach(box, field, proposed["original_wh"]) for box in boxes]
            metrics[method] = {"selected": any(box is not None for box in boxes),
                               "cover_half": any(value >= .50 for value, _ in seen),
                               "cover_full": any(value >= .99 for value, _ in seen),
                               "full_at_8px": any(value >= .99 and pixels >= 8 for value, pixels in seen)}
        records.append({"id": uid, "height_band": row["height_band"], "anchor": proposed["explicit_anchor"],
                        "ppocr_abstains": proposed["ppocr"] is None, "glyph_reason": proposed["glyph_reason"],
                        "ppocr_ms": proposed["ppocr_ms"], "glyph_ms": proposed["glyph_ms"],
                        "oracle_gain_over_topic": values["context_sourcecrop"] > values["question_uniform118"], "methods": metrics})
    groups = {"all": records, "tiny": [r for r in records if r["height_band"] == "h00_06"],
              "no_query_anchor": [r for r in records if not r["anchor"]], "ppocr_abstains": [r for r in records if r["ppocr_abstains"]],
              "glyph_ambiguous": [r for r in records if r["glyph_reason"] == "ambiguous_separated_glyphs"],
              "oracle_repairs_over_topic": [r for r in records if r["oracle_gain_over_topic"]]}
    summary = {label: {"parents": len(rows), "methods": {
        method: dict(Counter(k for row in rows for k, value in row["methods"][method].items() if value)) for method in METHODS
    }} for label, rows in groups.items()}
    if len(groups["oracle_repairs_over_topic"]) != 10:
        raise ValueError("Expected the ten frozen outcome-exposed oracle improvements")
    report = {"proposal_freeze_sha256": freeze, "exposure": "development_56_original_questions",
              "historical_report_sha256": sha(historical), "summary": summary, "rows": records,
              "cpu_medians_ms": {"ppocr_detector_only": median(row["ppocr_ms"] for row in records),
                                 "glyph_detector_only": median(row["glyph_ms"] for row in records)},
              "full_coverage_minimum": .99, "raster_legibility_proxy_pixels": 8,
              "comparison": "Geometric reachability and optimistic proposal pool only; no new QA measured"}
    save(out / "report.json", report)
    print(out / "report.json", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("propose", "score"))
    parser.add_argument("--out-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    (prepare if args.command == "propose" else score)(args.out_dir.resolve())
