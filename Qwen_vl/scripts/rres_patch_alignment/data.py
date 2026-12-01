"""Prepare fixed-grid TextVQA pixel translations and paired numeric edits on CPU."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.rres_auto_roi.data import TRAIN_PIN
from scripts.rres_field_distill.data import FIELD_EXCLUDE, FIELD_QUERY, TEXT, norm, text_candidates
from scripts.rres_keep_where.data import native_geometry, source_values, visual_identity
from scripts.rres_patch_alignment.exposure import KEEP_WHERE, RUN, load_index
from scripts.rres_repair.common import ROOT, UPSTREAM, read, sha
from scripts.rres_repair.prepare import PROMPT_SUFFIX, save, write_new


OCR = ROOT / "Qwen_vl/outputs/rres_field_distill/run_20261122/data/source_cache/TextOCR_0.1_train.json"
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
SALT = "rres-patch-alignment-20261127"
BORDER = 28
PATCH = 14
MERGER = 28
WINDOW = 112
HALO = 3
EDITED_PER_STRATUM = 32
NATURAL_PER_STRATUM = 16
STRATA = (("x", 1), ("x", -1), ("y", 1), ("y", -1))
LOW_ARMS = {"center_a": -7, "patch_14": 0, "center_b": 7, "merge_28": 14}
ARMS = (*LOW_ARMS, "upsample")
NATURAL_ARMS = (*ARMS, "stock_native")
NUMERIC = re.compile(r"[0-9]{1,8}\Z")
DIGIT_FIELD = re.compile(r"(?=[a-z0-9]*[0-9])[a-z0-9]{1,8}\Z")
NATURAL_WORD = re.compile(r"[a-z0-9][a-z0-9.-]{0,8}\Z")
SPACE = re.compile(r"(?<!\w){}(?!\w)")
LOW_CONTRAST_LIMIT = 20


def order(label, value):
    return sha256(f"{SALT}/{label}/{value}".encode()).digest()


def source_question_matches(row, annotations):
    question = norm(row["question"])
    if not question.startswith(("what ", "which ")) or not FIELD_QUERY.search(question) or FIELD_EXCLUDE.search(question):
        return None
    votes = Counter(norm(answer) for answer in row["answers"])
    value = min(votes, key=lambda answer: (-votes[answer], answer))
    if (len(row["answers"]) != 10 or votes[value] < 8 or not NATURAL_WORD.fullmatch(value)
            or re.search(SPACE.pattern.format(re.escape(value)), question)):
        return None
    words = [norm(annotation["utf8_string"]) for annotation in annotations]
    matched = [i for i, word in enumerate(words) if word == value]
    if len(matched) != 1 or (set(words) & (set(votes) - {value, ""})):
        return None
    index, = matched
    return value, votes[value], annotations[index]


def candidate_rows(groups, ocr, excluded_parents=()):
    by_kind = {"edited_field": [], "natural": []}
    for parent, rows in groups.items():
        if parent in excluded_parents:
            continue
        annotation_ids = ocr["imgToAnns"].get(parent)
        if not annotation_ids:
            continue
        size = ocr["imgs"][parent]
        annotations = [ocr["anns"][uid] for uid in annotation_ids]
        for row in rows:
            if (row["image_width"], row["image_height"]) != (size["width"], size["height"]):
                continue
            matched = source_question_matches(row, annotations)
            if matched is None:
                continue
            value, votes, annotation = matched
            x, y, w, h = annotation["bbox"]
            if not all(math.isfinite(n) for n in (x, y, w, h)) or not (w > 0 and h > 0):
                continue
            witness = {"row": row, "field": value, "votes": votes, "annotation_id": annotation["id"],
                       "source_box": [x, y, x+w, y+h],
                       "display_field": annotation["utf8_string"].strip(),
                       "source_words": [norm(word["utf8_string"]) for word in annotations]}
            by_kind["natural"].append(witness)
            overlaps_other_word = any(
                other["id"] != annotation["id"] and
                max(x, other["bbox"][0]) < min(x+w, other["bbox"][0] + other["bbox"][2]) and
                max(y, other["bbox"][1]) < min(y+h, other["bbox"][1] + other["bbox"][3])
                for other in annotations
            )
            display = witness["display_field"]
            if DIGIT_FIELD.fullmatch(value) and display.isascii() and display.lower() == value and not overlaps_other_word:
                by_kind["edited_field"].append(witness)
    for name, rows in by_kind.items():
        rows.sort(key=lambda item: order(name, f"{item['row']['image_id']}/{item['row']['question_id']}"))
    return by_kind


def guarded_thumbnail(image, wh):
    original = np.asarray(image.resize(wh), dtype=np.uint8)
    low = original.copy()
    height, width = low.shape[:2]
    if min(height, width) <= 2 * BORDER + 32:
        raise ValueError("The native canvas is too small for a common guard band")
    border = np.ones(low.shape[:2], dtype=bool)
    border[BORDER:-BORDER, BORDER:-BORDER] = False
    color = np.rint(np.median(low[border], axis=0)).astype(np.uint8)
    low[border] = color
    return low, color.tolist(), original


def scaled_box(box, old_wh, new_wh):
    sx, sy = (n / max(o, 1) for o, n in zip(old_wh, new_wh))
    x0, y0, x1, y1 = box
    return math.floor(sx*x0), math.floor(sy*y0), math.ceil(sx*x1), math.ceil(sy*y1)


def point_range(box, coordinate):
    return box[coordinate], box[coordinate + 2]


def trans(box, dx, dy):
    return [box[0]+dx, box[1]+dy, box[2]+dx, box[3]+dy]


def box_bounds(mask):
    yy, xx = np.where(mask)
    if not len(xx):
        return None
    return [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)]


def containing_cell(lo, hi, period):
    return lo // period if lo // period == (hi-1) // period else None


def boundary_count(box, axis, period):
    lo, hi = point_range(box, axis)
    return (hi-1) // period - lo // period


def exact_window(box):
    x, y = (containing_cell(*point_range(box, coordinate), WINDOW) for coordinate in (0, 1))
    return [x, y] if x is not None and y is not None else None


def phase_plan(ink, supports, field, wh, axis, sign, require_perpendicular, require_same_window=True):
    """Find an integer-only registration for the four raster phases."""
    k = 0 if axis == "x" else 1
    j = 1 - k
    lo, hi = point_range(ink, k)
    if not 4 <= hi-lo <= PATCH-2:
        return None
    field = [field[0]-HALO, field[1]-HALO, field[2]+HALO, field[3]+HALO]
    if field[0] < BORDER or field[1] < BORDER or field[2] > wh[0]-BORDER or field[3] > wh[1]-BORDER:
        return None
    feasible = []
    # Each common shift remains within the original 28px constant border.
    for moving in sorted(range(-BORDER, BORDER+1), key=lambda value: (abs(value), value)):
        axis_shifts = [moving + sign * shift for shift in LOW_ARMS.values()]
        if max(map(abs, axis_shifts)) > BORDER:
            continue
        moved = [lo+moving, hi+moving]
        if (moved[1]-1)//PATCH - moved[0]//PATCH != 1:
            continue
        patch_line = (moved[0] // PATCH + 1) * PATCH
        if patch_line % MERGER == 0 or (moved[0] + moved[1]) // 2 != patch_line:
            continue
        if any(not (bounds[k] + moving < patch_line < bounds[k+2] + moving) for bounds in supports):
            continue
        for perpendicular in sorted(range(-BORDER//2, BORDER//2+1), key=lambda value: (abs(value), value)):
            if require_perpendicular and containing_cell(ink[j]+perpendicular, ink[j+2]+perpendicular, PATCH) is None:
                continue
            shifts = {name: ([p, perpendicular] if k == 0 else [perpendicular, p])
                      for name, p in zip(LOW_ARMS, axis_shifts, strict=True)}
            moved_ink = {name: trans(ink, *shift) for name, shift in shifts.items()}
            moved_context = {name: trans(field, *shift) for name, shift in shifts.items()}
            if any(box[0] < 0 or box[1] < 0 or box[2] > wh[0] or box[3] > wh[1] for box in moved_context.values()):
                continue
            if any(boundary_count(moved_ink[name], k, PATCH) != int(name in ("patch_14", "merge_28"))
                   or boundary_count(moved_ink[name], k, MERGER) != int(name == "merge_28")
                   for name in LOW_ARMS):
                continue
            context_windows = {name: exact_window(box) for name, box in moved_context.items()}
            glyph_windows = {name: exact_window(box) for name, box in moved_ink.items()}
            one_window = (all(value is not None for value in context_windows.values())
                          and len({tuple(value) for value in context_windows.values()}) == 1)
            if require_same_window and not one_window:
                continue
            feasible.append((abs(moving) + abs(perpendicular), abs(perpendicular), moving, perpendicular, {
                "axis": axis, "sign": sign, "translations_xy": shifts,
                "field_box_xyxy": moved_context, "ink_box_xyxy": moved_ink,
                "window_112": {"context": context_windows, "ink": glyph_windows,
                               "same_window_all_arms": one_window},
                "grid_straddles_moving_axis": {
                    name: {"patch14": boundary_count(box, k, PATCH), "merge28": boundary_count(box, k, MERGER)}
                    for name, box in moved_ink.items()},
            }))
            break
    return min(feasible, key=lambda result: result[:4])[-1] if feasible else None


def replacement_candidates(candidate):
    value = candidate["field"]
    others = set(candidate["source_words"]) | {norm(answer) for answer in candidate["row"]["answers"]}
    question = norm(candidate["row"]["question"])
    options = []
    for index, prior in enumerate(value):
        if prior not in "0123456789":
            continue
        if len(value) == 4 and value.startswith(("19", "20")) and index < 2:
            continue
        for digit in "0123456789":
            if digit == prior or (index == 0 and len(value) > 1 and digit == "0" and prior != "0"):
                continue
            replacement = value[:index] + digit + value[index+1:]
            if replacement not in others and not re.search(SPACE.pattern.format(re.escape(replacement)), question):
                options.append((index, replacement))
    return sorted(options, key=lambda pair: order("edit", f"{candidate['row']['question_id']}/{pair[1]}"))


def glyph_alpha(font, digit, width, height):
    box = font.getbbox(digit)
    raster = Image.new("L", (box[2]-box[0], box[3]-box[1]))
    ImageDraw.Draw(raster).text((-box[0], -box[1]), digit, font=font, fill=255)
    raster = raster.crop(raster.getbbox())
    tx = min(width, max(2, round(height * raster.width / raster.height)))
    alpha = np.asarray(raster.resize((tx, height), Image.Resampling.LANCZOS), dtype=np.uint8)
    return alpha


def common_backdrop(low, box):
    x0, y0, x1, y1 = box
    patch = low[y0-4:y1+4, x0-4:x1+4].copy()
    mask = np.zeros(patch.shape[:2], dtype=np.uint8)
    mask[4:-4, 4:-4] = 255
    backdrop = cv2.inpaint(patch, mask, 2, cv2.INPAINT_TELEA)[4:-4, 4:-4]
    source = low[y0:y1, x0:x1]
    luma = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    light = float(np.median(cv2.cvtColor(backdrop, cv2.COLOR_RGB2GRAY)))
    dark_quantile, bright_quantile = np.quantile(luma, [0.15, 0.85])
    brighter = bright_quantile-light > light-dark_quantile
    samples = source[luma >= bright_quantile] if brighter else source[luma <= dark_quantile]
    if max(bright_quantile-light, light-dark_quantile) < LOW_CONTRAST_LIMIT or not len(samples):
        return None
    return backdrop, np.rint(np.median(samples, axis=0)).astype(np.uint8)


def ink_into(canvas, common, alpha, x0, y0, ink, mask):
    h, w = alpha.shape
    destination = canvas[y0:y0+h, x0:x0+w]
    a = alpha[:, :, None].astype(np.float32) / 255
    destination[:] = np.rint(destination * (1-a) + ink * a).astype(np.uint8)
    mask[y0:y0+h, x0:x0+w] = (alpha >= 80) & (np.max(np.abs(
        destination.astype(np.int16) - common[y0:y0+h, x0:x0+w].astype(np.int16)), axis=2) >= 18)


def rendered_edits(low, field_box, candidate, font):
    """Share every RGB pixel except the edited digit glyph."""
    x0, y0, x1, y1 = field_box
    value = candidate["field"]
    display_value = candidate["display_field"]
    w, h = x1-x0, y1-y0
    if (h < 7 or h > 32 or w < 5*len(value) or w > 25*len(value)):
        return
    colors = common_backdrop(low, field_box)
    if colors is None:
        return
    backdrop, ink = colors
    common = low.copy()
    common[y0:y1, x0:x1] = backdrop
    ink_height = min(11, h - 2)
    columns = [round(x0 + i*w/len(value)) for i in range(len(value)+1)]
    cy = (y0+y1-ink_height) // 2

    def render_single(previous, index, digit):
        frame = previous.copy()
        slots = columns[index+1] - columns[index]
        alpha = glyph_alpha(font, digit, slots-2, ink_height)
        left = (columns[index]+columns[index+1]-alpha.shape[1]) // 2
        mask = np.zeros(low.shape[:2], dtype=bool)
        ink_into(frame, common, alpha, left, cy, ink, mask)
        return frame, mask

    # Draw all shared characters once. Only the changed character is rendered twice.
    anchor = common
    for index, digit in enumerate(display_value):
        anchor, _ = render_single(anchor, index, digit)
    emitted = 0
    for index, changed in replacement_candidates(candidate):
        base_left, base_right = columns[index:index+2]
        edit_common = anchor.copy()
        edit_common[y0:y1, base_left:base_right] = common[y0:y1, base_left:base_right]
        frame_a, visible_a = render_single(edit_common, index, value[index])
        frame_b, visible_b = render_single(edit_common, index, changed[index])
        changed_mask = np.any(frame_a != frame_b, axis=2)
        changed_box = box_bounds(changed_mask)
        ink_boxes = list(map(box_bounds, (visible_a, visible_b, changed_mask)))
        if any(box is None for box in ink_boxes) or int(changed_mask.sum()) < 12:
            continue
        if not (base_left <= changed_box[0] < changed_box[2] <= base_right):
            raise ValueError("An edit changed RGB outside the target character cell")
        ink_box = box_bounds(visible_a | visible_b | changed_mask)
        yield {"a": frame_a, "b": frame_b}, {"a": value, "b": changed}, {
            "field_box_native_xyxy": list(field_box), "edited_character_index": index,
            "field_type": "numeric" if NUMERIC.fullmatch(value) else "alphanumeric",
            "changed_rgb_box_native_xyxy": changed_box,
            "changed_rgb_pixels": int(changed_mask.sum()),
            "visible_ink_pixels": {"a": int(visible_a.sum()), "b": int(visible_b.sum())},
            "visible_ink_boxes_native_xyxy": {"a": ink_boxes[0], "b": ink_boxes[1]},
            "ink_rgb": ink.tolist(), "font_height_px": ink_height,
        }, ink_box, ink_boxes
        emitted += 1
        if emitted == 8:
            break


def encoded_png(frame):
    stream = BytesIO()
    Image.fromarray(frame).save(stream, format="PNG", compress_level=2)
    return stream.getvalue()


def save_view(data, frame):
    payload = encoded_png(frame)
    digest = sha256(payload).hexdigest()
    path = data / "images" / f"{digest}.png"
    write_new(path, payload)
    h, w = frame.shape[:2]
    assert h % MERGER == 0 and w % MERGER == 0
    return {
        "image_path": str(path), "image_sha256": digest,
        "rgb_sha256": sha256(frame.tobytes()).hexdigest(), "wh": [w, h],
        "grid": [1, h//PATCH, w//PATCH], "visual_tokens": h*w//(MERGER*MERGER),
    }


def phase_views(data, frame, plan):
    views = {}
    h, w = frame.shape[:2]
    for name, (dx, dy) in plan["translations_xy"].items():
        shifted = np.roll(frame, (dy, dx), axis=(0, 1))
        if not np.array_equal(np.roll(shifted, (-dy, -dx), axis=(0, 1)), frame):
            raise ValueError("The intervention was not an exact RGB permutation")
        views[name] = save_view(data, shifted)
        if name == "center_a":
            upsample = np.asarray(Image.fromarray(shifted).resize((2*w, 2*h), Image.Resampling.BICUBIC))
    views["upsample"] = save_view(data, upsample)
    return views


def real_item(data, candidate, original, pair, answers, metadata, phases, guard, untouched, edit):
    row = candidate["row"]
    raw_hash = metadata["image_sha256"]
    raw_path = data / "source" / f"{raw_hash}{metadata['suffix']}"
    write_new(raw_path, original)
    uid = f"TextVQA_TRAIN_{row['question_id']}"
    items = []
    targets = {}
    for variant, frame in pair.items():
        item = {
            "id": f"{uid}__{variant}", "dataset": "TextVQA_TRAIN",
            "parent": f"TextVQA:image:{row['image_id']}", "source_image_id": row["image_id"],
            "source_image_path": str(raw_path), "source_image_sha256": raw_hash,
            "source_pixel_sha256": metadata["pixel_sha256"], "source_dhash64": metadata["dhash64"],
            "source_wh": metadata["image_size"], "source_parquet": row["source_parquet"], "source_row": row["source_row"],
            "question": row["question"], "prompt": row["question"] + PROMPT_SUFFIX,
            "cohort": "edited_field" if variant in ("a", "b") else "natural", "variant": variant,
            "views": phase_views(data, frame, phases),
            "phase": phases | {"annotation_id": candidate["annotation_id"], "border_rgb": guard,
                               "stock_native_rgb_sha256": sha256(untouched.tobytes()).hexdigest(), "guard_px": BORDER,
                               "support_kind": "rendered_changed_glyph" if edit else "human_textocr_box_proxy"},
        }
        if edit:
            item["phase"]["edit"] = edit
        else:
            item["views"]["stock_native"] = save_view(data, untouched)
            item["stock_reference"] = {"arm": "stock_native", "image_path": str(raw_path), "image_sha256": raw_hash}
        items.append(item)
        expected = answers[variant]
        targets[item["id"]] = {
            "answers": [expected] if edit else row["answers"], "exact_answer": expected,
            "source_answer": candidate["field"], "source_consensus_votes": candidate["votes"],
        }
    return items, targets


def build(run, require_natural=False):
    cv2.setNumThreads(1)
    data = run / "data"
    rejected = {kind: Counter() for kind in ("edited_field", "natural")}
    complete = {kind: Counter() for kind in rejected}
    quota = {"edited_field": EDITED_PER_STRATUM, "natural": NATURAL_PER_STRATUM}
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    hist_parents, hist_encoded, hist_rgb, near = load_index(run)
    shards = sorted(TEXT.glob("train-*.parquet"))
    pin = {row["path"]: row["sha256"] for row in read(TRAIN_PIN)["source_shards"]}
    if set(map(str, shards)) != pin.keys():
        raise ValueError("The 20 official TRAIN shards differ from the pinned roster")
    if any(sha(path) != pin[str(path)] for path in shards):
        raise ValueError("A pinned official TRAIN source digest changed")
    groups = text_candidates(shards)
    print(f"Indexed {len(groups)} official TRAIN parents", flush=True)
    with OCR.open("rb") as handle:
        ocr = json.load(handle)
    candidates = candidate_rows(groups, ocr, hist_parents)
    del ocr, groups
    inventory = {kind: {"questions": len(rows), "parents": len({row["row"]["image_id"] for row in rows})}
                 for kind, rows in candidates.items()}
    print(f"Eligible unexposed annotation inventory: {inventory}", flush=True)
    font = ImageFont.truetype(str(FONT), 64)
    items, targets, selected = [], {}, set()
    windows_rejected = {kind: Counter() for kind in rejected}

    def try_admit(candidate, payload, kind):
        question = candidate["row"]
        parent = question["image_id"]
        if parent in selected:
            rejected[kind]["reused_parent"] += 1
            return
        metadata = visual_identity(payload)
        if metadata["image_sha256"] in hist_encoded or {metadata["pixel_sha256"], metadata["qwen_rgb_pixel_sha256"]} & hist_rgb:
            rejected[kind]["historical_exact"] += 1
            return
        if near.match(metadata["dhash64"], metadata["image_size"]):
            rejected[kind]["perceptual_near"] += 1
            return
        if metadata["image_size"] != [question["image_width"], question["image_height"]] or metadata["image_mode"] != "RGB":
            rejected[kind]["source_frame"] += 1
            return
        grid = native_geometry(smart_resize, metadata["image_size"])["rres20"]["grid"]
        wh = [grid[2]*PATCH, grid[1]*PATCH]
        field = scaled_box(candidate["source_box"], metadata["image_size"], wh)
        if (field[0] < BORDER + HALO or field[1] < BORDER + HALO
                or field[2] > wh[0] - BORDER - HALO or field[3] > wh[1] - BORDER - HALO):
            rejected[kind]["target_guard_band"] += 1
            return
        with Image.open(BytesIO(payload)) as image:
            low, guard, untouched = guarded_thumbnail(image, wh)
        if kind == "edited_field":
            variants = rendered_edits(low, field, candidate, font)
        else:
            variants = [({"base": low}, {"base": candidate["field"]}, None, list(field), [list(field)])]
        options = sorted((stratum for stratum in STRATA if complete[kind][stratum] < quota[kind]),
                         key=lambda stratum: (complete[kind][stratum], order("stratum", f"{parent}/{stratum}")))
        rendered = found_geometry = False
        for frames, expected, edit, ink, supports in variants:
            rendered = True
            for axis, sign in options:
                phase = phase_plan(ink, supports, field, wh, axis, sign, bool(edit))
                if phase is None:
                    witness = phase_plan(ink, supports, field, wh, axis, sign, bool(edit), False)
                    windows_rejected[kind][(axis, sign)] += int(witness is not None)
                    continue
                found_geometry = True
                new_items, new_targets = real_item(data, candidate, payload, frames, expected, metadata, phase,
                                                   guard, untouched, edit)
                items.extend(new_items)
                targets.update(new_targets)
                selected.add(parent)
                hist_encoded.add(metadata["image_sha256"])
                hist_rgb.update((metadata["pixel_sha256"], metadata["qwen_rgb_pixel_sha256"]))
                near.add(metadata["dhash64"], metadata["image_size"], f"new:{parent}")
                complete[kind][(axis, sign)] += 1
                return
        if not rendered:
            rejected[kind]["could_not_render_supported_pair"] += 1
        elif not found_geometry:
            rejected[kind]["ink_geometry_or_112_window"] += 1

    for kind in ("edited_field", "natural"):
        rows = candidates[kind]
        for begin in range(0, len(rows), 500):
            chunk = rows[begin:begin+500]
            raw_rows = [candidate["row"] for candidate in chunk]
            payloads = {locator: row["image"]["bytes"] for locator, row in source_values(raw_rows, ["image"])}
            for candidate in chunk:
                if sum(complete[kind].values()) == len(STRATA) * quota[kind]:
                    break
                q = candidate["row"]
                try_admit(candidate, payloads[(q["source_parquet"], q["source_row"])], kind)
            print(f"{kind} considered {min(begin+500, len(rows))}/{len(rows)} "
                  f"with {sum(complete[kind].values())} families, rejects {dict(rejected[kind])}", flush=True)
            if sum(complete[kind].values()) == len(STRATA) * quota[kind]:
                break
        if kind == "edited_field" or require_natural:
            if any(complete[kind][stratum] != quota[kind] for stratum in STRATA):
                raise ValueError(f"Frozen per-stratum quota unmet for {kind}: {dict(complete[kind])}")
    edited = [item for item in items if item["cohort"] == "edited_field" and item["variant"] == "a"]
    unique = sorted(edited, key=lambda item: order("gates", item["id"]))
    gates = [next(item["id"] for item in unique if (item["phase"]["axis"], item["phase"]["sign"]) == stratum)
             for stratum in STRATA]
    natural = sorted((item for item in items if item["cohort"] == "natural"),
                     key=lambda item: order("stock_gate", item["id"]))
    if natural:
        gates.append(natural[0]["id"])
    timing = [item["id"] for item in sorted((item for item in edited if item["id"] not in gates),
                                           key=lambda item: order("timing", item["id"]))[:16]]
    pairs = [item for item in edited if item["id"] in gates] + sorted(edited, key=lambda item: order("contact", item["id"]))[:12]
    write_contact_sheet(data, items, targets, pairs)
    exposures = run / "data/exposure.json"
    save(data / "targets_private.json", {"targets": targets})
    save(data / "preparation_audit.json", {
        "inventory": inventory, "rejected": {kind: dict(value) for kind, value in rejected.items()},
        "candidate_assignments_rejected_by_112_guard": {
            kind: {f"{axis}/{sign}": count for (axis, sign), count in counts.items()}
            for kind, counts in windows_rejected.items()},
        "source": {"train_shards_sha256": pin, "TextOCR": str(OCR), "TextOCR_sha256": sha(OCR),
                   "font": str(FONT), "font_sha256": sha(FONT), "history": str(exposures),
                   "history_sha256": sha(exposures)},
        "guard_px": BORDER, "field_context_halo_px": HALO, "window_px": WINDOW,
        "edited_field_types": dict(Counter(item["phase"]["edit"]["field_type"] for item in edited)),
        "render_recipe": {"source_box_height_limits_px": [7, 32],
                          "source_average_character_slot_width_limits_px": [5, 25],
                          "max_rendered_glyph_height_px": 11, "minimum_source_contrast": LOW_CONTRAST_LIMIT,
                          "minimum_changed_rgbs": 12},
        "arms": list(ARMS), "natural_arms": list(NATURAL_ARMS), "base_shift_offsets_px_times_sign": LOW_ARMS,
        "notes": [
            "The original real TextVQA TRAIN question and original JPEG are preserved. The untouched original stock-native bicubic thumbnail has a constant RGB replacement guard around the outer 28 px; all four low conditions are exact integer moves of a common guarded raster, with no nonconstant wrap and no interpolation until the positive upsample.",
            "Both edited versions share the same inpainted field background and fixed character placements. The original answer and the edited answer differ in exactly one digit. The two low rasters differ only in that character cell; visible foreground masks and the union of actual changed pixels are audited. The original photo is an unscored witness.",
            "Both patch-border actions straddle one 14px seam along the intervention axis; only merge_28 additionally straddles a 28px merge seam. The two centered actions are seven pixels on each side of patch_14 with equal K. All four contexts stay in one unchanged 112px window. Absolute position and other image content move with the raster.",
            "Natural support uses a human TextOCR word box proxy instead of exact ink. Candidates are enriched for high-consensus literal OCR answers and geometry, separate from the edited pair panel. No scoring or inference was used during panel selection. Project overlap applies to resolvable data and near-duplicate heuristic only; model pretraining exposure is unknown.",
        ],
    })
    manifest = {"items": items, "gates": gates, "timing": timing, "arms": list(ARMS), "natural_arms": list(NATURAL_ARMS),
                "counts": {kind: {"families": sum(counts.values()),
                                  "strata": {f"{axis}/{sign}": counts[(axis, sign)] for axis, sign in STRATA}}
                           for kind, counts in complete.items()}}
    save(data / "manifest.json", manifest)
    print(f"Prepared {manifest['counts']}, {len(items)} item rows and {len(gates)} gates", flush=True)


def write_contact_sheet(data, items, targets, selected):
    index = {item["id"]: item for item in items}
    sheet = Image.new("RGB", (1040, 100*len(selected)), "white")
    draw = ImageDraw.Draw(sheet)
    for offset, item in enumerate(selected):
        y = offset * 100
        base_id = item["id"].rsplit("__", 1)[0]
        for column, variant in enumerate(("a", "b")):
            sample = index[f"{base_id}__{variant}"]
            label = targets[sample["id"]]["exact_answer"]
            draw.text((column*520+4, y+2), f"{sample['id']}  {label}  "
                      f"{sample['phase']['axis']} {sample['phase']['sign']:+d}", fill="black")
            for cell, arm in enumerate(LOW_ARMS):
                x = column*520+cell*130
                box = sample["phase"]["field_box_xyxy"][arm]
                with Image.open(sample["views"][arm]["image_path"]) as source:
                    region = source.crop(box)
                region = region.resize((min(122, region.width*4), min(67, region.height*4)),
                                       Image.Resampling.NEAREST)
                sheet.paste(region, (x+4, y+27))
                draw.text((x+4, y+14), arm, fill="black")
    stream = BytesIO()
    sheet.save(stream, format="PNG")
    write_new(data / "rendered_field_contact.png", stream.getvalue())


def estimate():
    groups = text_candidates(sorted(TEXT.glob("train-*.parquet")))
    previous = read(KEEP_WHERE / "data/manifest.json")
    with OCR.open("rb") as handle:
        ocr = json.load(handle)
    candidates = candidate_rows(groups, ocr, {item["source_image_id"] for item in previous["items"]})
    print({kind: [len(rows), len({row["row"]["image_id"] for row in rows})] for kind, rows in candidates.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--estimate", action="store_true")
    parser.add_argument("--require-natural", action="store_true")
    args = parser.parse_args()
    if args.estimate:
        estimate()
    else:
        build(args.run_dir.resolve(), args.require_natural)
