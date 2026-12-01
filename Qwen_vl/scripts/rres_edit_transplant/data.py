"""Freeze paired native and same-pixel dense rasters for edit transplantation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageFont

from scripts.rres_keep_where.data import visual_identity
from scripts.rres_patch_alignment.data import (
    BORDER, FONT, LOW_CONTRAST_LIMIT, MERGER, OCR, TEXT, TRAIN_PIN, candidate_rows,
    guarded_thumbnail, native_geometry, rendered_edits, save_view, scaled_box, source_values,
    text_candidates,
)
from scripts.rres_patch_alignment.exposure import RUN as PRIOR, load_index
from scripts.rres_repair.common import ROOT, UPSTREAM, read, sha
from scripts.rres_repair.prepare import PROMPT_SUFFIX, save, write_new


RUN = ROOT / "Qwen_vl/outputs/rres_edit_transplant/run_20261127"
SALT = "rres-edit-transplant-20261127"
COUNTS = {"prior": 48, "fresh": 48}
ARMS = ("center_a", "upsample")
HALO = 1


def rank(stage, identity):
    return sha256(f"{SALT}/{stage}/{identity}".encode()).digest()


def box(mask):
    ys, xs = np.where(mask)
    if not len(xs):
        raise ValueError("Two edit versions must differ in visible RGB")
    return [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)]


def enlarged(frame):
    height, width = frame.shape[:2]
    return np.asarray(Image.fromarray(frame).resize((width*2, height*2), Image.Resampling.BICUBIC))


def bitmap(view):
    path = Path(view["image_path"])
    if sha(path) != view["image_sha256"]:
        raise ValueError(f"Source PNG checksum changed: {path}")
    with Image.open(path) as image:
        if image.mode != "RGB" or list(image.size) != view["wh"]:
            raise ValueError(f"Invalid source PNG shape: {path}")
        rgb = np.asarray(image)
    if sha256(rgb.tobytes()).hexdigest() != view["rgb_sha256"]:
        raise ValueError(f"Source PNG RGB checksum changed: {path}")
    return rgb


def choose_token_boxes(ink, measured, source_wh, parent):
    # Project the measured bicubic spread back into low-image coordinates before
    # adding the one-cell halo, ensuring low/high share the same spatial footprint.
    high_contact = measured["upsample"]
    high_in_low = [high_contact[0]//2, high_contact[1]//2, (high_contact[2]+1)//2, (high_contact[3]+1)//2]
    low_contact = measured["center_a"]
    envelope = [
        min(ink[0], low_contact[0], high_in_low[0]), min(ink[1], low_contact[1], high_in_low[1]),
        max(ink[2], low_contact[2], high_in_low[2]), max(ink[3], low_contact[3], high_in_low[3]),
    ]
    columns, rows = (side // MERGER for side in source_wh)
    x0, y0 = (max(0, p // MERGER - HALO) for p in envelope[:2])
    x1, y1 = (min(bound, (p + MERGER - 1) // MERGER + HALO)
              for p, bound in zip(envelope[2:], (columns, rows), strict=True))
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Empty edit descendant box")
    target = [x0, y0, x1, y1]
    w, h = x1-x0, y1-y0
    off = []
    for y in range(rows-h+1):
        for x in range(columns-w+1):
            if x + w + 1 <= x0 or x >= x1 + 1 or y + h + 1 <= y0 or y >= y1 + 1:
                off.append((abs(x-x0)+abs(y-y0), rank("offtarget", f"{parent}/{x}/{y}"), [x, y, x+w, y+h]))
    if not off:
        raise ValueError("No equal-shape off-target region with a one-cell gap")
    low = {"target": target, "offtarget": min(off)[2]}
    high = {name: [2*p for p in vector] for name, vector in low.items()}
    return low, high


def phase_metadata(views, rgb, ink, field, parent):
    measured = {arm: box(np.any(rgb["a"][arm] != rgb["b"][arm], axis=2)) for arm in ARMS}
    low = measured["center_a"]
    if not (field[0] <= low[0] < low[2] <= field[2] and field[1] <= low[1] < low[3] <= field[3]):
        raise ValueError("Low-resolution edit spills outside the registered source field")
    wh = views["a"]["center_a"]["wh"]
    if (views["a"]["upsample"]["wh"] != [2*dimension for dimension in wh]
            or any(views["a"][arm]["wh"] != views["b"][arm]["wh"] for arm in ARMS)):
        raise ValueError("Unmatched visual grids across the edit pair")
    if any(not np.array_equal(rgb[version]["upsample"], enlarged(rgb[version]["center_a"])) for version in ("a", "b")):
        raise ValueError("High condition must be bicubic from the exact low RGB")
    low_boxes, high_boxes = choose_token_boxes(ink, measured, wh, parent)
    return {
        "phase": {"ink_box_xyxy": {"center_a": ink, "upsample": measured["upsample"]},
                  "field_box_xyxy": {"center_a": field, "upsample": [2*v for v in field]},
                  "changed_rgb_box_xyxy": measured,
                  "changed_rgb_pixels": {
                      arm: int(np.any(rgb["a"][arm] != rgb["b"][arm], axis=2).sum()) for arm in ARMS}},
        "token_boxes_low": low_boxes,
        "token_boxes_high": high_boxes,
    }


def prior_panel():
    previous = read(PRIOR / "data/manifest.json")
    previous_targets = read(PRIOR / "data/targets_private.json")["targets"]
    excluded = {item["source_image_id"] for item in previous["items"]}
    families = defaultdict(dict)
    for item in previous["items"]:
        if item["cohort"] == "edited_field":
            families[item["parent"]][item["variant"]] = item
    if len(excluded) != 192 or len(families) != 128 or any(set(pair) != {"a", "b"} for pair in families.values()):
        raise ValueError("Previous experiment does not match its frozen 192-parent roster")
    items, targets = [], {}
    for parent in sorted(families, key=lambda identity: rank("prior", identity))[:COUNTS["prior"]]:
        pair = families[parent]
        views = {version: {arm: item["views"][arm] for arm in ARMS} for version, item in pair.items()}
        rgb = {version: {arm: bitmap(view) for arm, view in item.items()} for version, item in views.items()}
        phase = pair["a"]["phase"]
        phase_record = phase_metadata(views, rgb, phase["ink_box_xyxy"]["center_a"],
                                      phase["field_box_xyxy"]["center_a"], parent)
        phase_record["phase"]["guard_px"] = phase["guard_px"]
        phase_record["phase"]["border_rgb"] = phase["border_rgb"]
        phase_record["phase"]["prior_field_annotation_id"] = phase["annotation_id"]
        for version, item in sorted(pair.items()):
            items.append(item | phase_record | {"cohort": "prior", "views": views[version]})
            targets[item["id"]] = previous_targets[item["id"]]
    return items, targets, previous, excluded


def fresh_panel(run, previous, excluded):
    from qwen_vl_utils import smart_resize

    data = run / "data"
    parents, encoded, pixels, near = load_index(PRIOR)
    parents.update(excluded)
    for item in previous["items"]:
        encoded.add(item["source_image_sha256"])
        pixels.add(item["source_pixel_sha256"])
        near.add(item["source_dhash64"], item["source_wh"], item["parent"])
    shards = sorted(TEXT.glob("train-*.parquet"))
    pins = {row["path"]: row["sha256"] for row in read(TRAIN_PIN)["source_shards"]}
    if pins.keys() != set(map(str, shards)) or any(sha(path) != pins[str(path)] for path in shards):
        raise ValueError("Pinned TextVQA TRAIN shards changed")
    groups = text_candidates(shards)
    annotations = json.loads(OCR.read_bytes())
    candidates = candidate_rows(groups, annotations, parents)["edited_field"]
    del groups, annotations
    candidates.sort(key=lambda candidate: rank("fresh", f"{candidate['row']['image_id']}/{candidate['row']['question_id']}"))
    print(f"Candidate fresh questions={len(candidates)}, parents={len({x['row']['image_id'] for x in candidates})}", flush=True)

    rejected = Counter()
    items, targets, used = [], {}, set()
    font = ImageFont.truetype(str(FONT), 64)
    for begin in range(0, len(candidates), 320):
        chunk = candidates[begin:begin+320]
        raw_rows = [candidate["row"] for candidate in chunk]
        payloads = {locator: image["image"]["bytes"] for locator, image in source_values(raw_rows, ["image"])}
        for candidate in chunk:
            row = candidate["row"]
            source_id = row["image_id"]
            if source_id in used:
                rejected["used_parent"] += 1
                continue
            payload = payloads[row["source_parquet"], row["source_row"]]
            info = visual_identity(payload)
            if (info["image_sha256"] in encoded
                    or {info["pixel_sha256"], info["qwen_rgb_pixel_sha256"]} & pixels
                    or near.match(info["dhash64"], info["image_size"])):
                rejected["exact_or_near_exposure"] += 1
                continue
            if (info["image_mode"] != "RGB" or info["image_size"] != [row["image_width"], row["image_height"]]):
                rejected["source_frame"] += 1
                continue
            grid = native_geometry(smart_resize, info["image_size"])["rres20"]["grid"]
            width, height = grid[2]*14, grid[1]*14
            field = scaled_box(candidate["source_box"], info["image_size"], (width, height))
            if (field[0] < BORDER+4 or field[1] < BORDER+4
                    or field[2] > width-BORDER-4 or field[3] > height-BORDER-4):
                rejected["border_guard"] += 1
                continue
            with Image.open(BytesIO(payload)) as image:
                low, border, stock = guarded_thumbnail(image, (width, height))
            proposal = next(rendered_edits(low, field, candidate, font), None)
            if proposal is None:
                rejected["renderer"] += 1
                continue
            versions, answers, edit, ink, _ = proposal
            parent = f"TextVQA:image:{source_id}"
            rgb = {version: {"center_a": frame, "upsample": enlarged(frame)} for version, frame in versions.items()}
            views = {version: {arm: save_view(data, raster) for arm, raster in pair.items()}
                     for version, pair in rgb.items()}
            phase_record = phase_metadata(views, rgb, ink, list(field), parent)
            phase_record["phase"].update({
                "annotation_id": candidate["annotation_id"], "guard_px": BORDER, "border_rgb": border,
                "stock_native_rgb_sha256": sha256(stock.tobytes()).hexdigest(),
                "source_box_xyxy": candidate["source_box"], "edit": edit,
                "translations_xy": {"center_a": [0, 0]},
            })
            raw_path = data / "source" / f"{info['image_sha256']}{info['suffix']}"
            write_new(raw_path, payload)
            uid = f"TextVQA_TRAIN_{row['question_id']}"
            for version, expected in answers.items():
                item = {
                    "id": f"{uid}__{version}", "dataset": "TextVQA_TRAIN", "parent": parent,
                    "source_image_id": source_id, "source_image_path": str(raw_path),
                    "source_image_sha256": info["image_sha256"], "source_pixel_sha256": info["pixel_sha256"],
                    "source_dhash64": info["dhash64"], "source_wh": info["image_size"],
                    "source_parquet": row["source_parquet"], "source_row": row["source_row"],
                    "question": row["question"], "prompt": row["question"] + PROMPT_SUFFIX,
                    "cohort": "fresh", "variant": version, "views": views[version],
                }
                items.append(item | phase_record)
                targets[item["id"]] = {"answers": [expected], "exact_answer": expected,
                                       "source_answer": candidate["field"], "source_consensus_votes": candidate["votes"]}
            used.add(source_id)
            encoded.add(info["image_sha256"])
            pixels.update((info["pixel_sha256"], info["qwen_rgb_pixel_sha256"]))
            near.add(info["dhash64"], info["image_size"], f"new:{parent}")
            if len(used) == COUNTS["fresh"]:
                return items, targets, dict(rejected), pins
        print(f"Fresh edit pairs accepted: {len(used)}/{COUNTS['fresh']}, rejects={dict(rejected)}", flush=True)
    raise ValueError(f"Only {len(used)} fresh edited-family source parents qualified")


def build(run):
    cv2.setNumThreads(1)
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    prior, y_prior, previous, excluded = prior_panel()
    fresh, y_fresh, rejected, pins = fresh_panel(run, previous, excluded)
    if {item["source_image_id"] for item in fresh} & excluded or y_fresh.keys() & y_prior.keys():
        raise ValueError("Fresh and historical source parents/IDs overlap")
    items = prior + fresh
    targets = y_prior | y_fresh
    families = defaultdict(dict)
    for item in items:
        families[item["parent"]][item["variant"]] = item
    if len(families) != sum(COUNTS.values()) or len(items) != 2*len(families) or len(targets) != len(items):
        raise ValueError("Expected two intact variants and one fresh parent per family")
    for pair in families.values():
        a, b = pair["a"], pair["b"]
        answer_a, answer_b = (targets[item["id"]]["exact_answer"] for item in (a, b))
        differences = [(x, y) for x, y in zip(answer_a, answer_b, strict=True) if x != y]
        if len(differences) != 1 or not all(symbol in "0123456789" for symbol in differences[0]):
            raise ValueError("Answer versions are not a single character digit edit")
        if a["prompt"] != b["prompt"] or a["token_boxes_low"] != b["token_boxes_low"]:
            raise ValueError("A/B do not share the prompt or token region")
    gates = [min((item["id"] for item in items if item["cohort"] == cohort and item["variant"] == "a"),
                 key=lambda uid: rank("gate", uid)) for cohort in COUNTS]
    files = [
        PRIOR / "data/exposure.json", PRIOR / "data/manifest.json", PRIOR / "data/targets_private.json",
        PRIOR / "freeze.json", OCR, FONT, TRAIN_PIN,
    ]
    data = run / "data"
    save(data / "targets_private.json", {"targets": targets})
    save(data / "preparation_audit.json", {
        "selection_salt": SALT, "counts": COUNTS, "previous_source_parents_excluded_from_fresh": len(excluded),
        "prior_selection": "Parent hash over previous stimulus manifest only; no QA answers or outcomes accessed for selection",
        "fresh_selection": "New parent/question hash; source consensus / TextOCR overlap, common renderer and guard gates only",
        "fresh_rejected": rejected, "source_files_sha256": {str(path): sha(path) for path in files},
        "official_train_shards_sha256": pins, "minimum_source_contrast": LOW_CONTRAST_LIMIT,
        "low_post_merger_box_halo": HALO, "off_target_minimum_cell_gap": 1,
        "high_target_and_foil_correspondence": "Exactly two times the low post-merger box boundaries",
        "notes": [
            "Legacy source exposure includes unknown pretraining and unresolved path-level coverage.",
            "The two edited labels belong to a common low raster per family and differ in one digit. Fresh raster uses the same native stock thumbnail shape and 28px constant external rim, without positional registration shifts.",
            "The high raster is strictly bicubic 2× of each exact low raster. Actual A/B difference supports from both grids are used to form a common target envelope before applying the post-merger halo.",
            "The off-target box is deterministic, equal shaped and separated by at least one low cell. This is a spatial foil; pretrained visual self-attention may distribute edit effects outside the native descendant box.",
        ],
    })
    save(data / "manifest.json", {"items": items, "counts": COUNTS, "arms": list(ARMS), "gates": gates})
    print(f"Prepared {len(families)} parent pairs ({COUNTS}), {len(items)} items", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    build(parser.parse_args().run_dir.resolve())
