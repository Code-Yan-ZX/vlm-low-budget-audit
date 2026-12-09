"""Place two counterbalanced color frames without writing on annotated text."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from scripts.rres_natural_readout.worker import load_input
from scripts.rres_patch_alignment.worker import budget, rgb_sha
from scripts.rres_repair.common import read, save, sha, verify_freeze


COLORS = {"blue": (0, 110, 255), "orange": (242, 83, 0)}
LAYOUTS = {"target_blue": {"blue": "target", "orange": "distractor"},
           "target_orange": {"orange": "target", "blue": "distractor"}}
TASKS = {"char": "its first character", "word": "the word"}
PROFILES = ((2, 0), (1, 1), (1, 0))
GRID_TOKENS, AREA = 247, 193648
WORD = re.compile(r"[A-Za-z0-9]{2,12}\Z")
ANNOTATION_SHA256 = "ce7085d8bf24c2f13df852715c34494e6748cafcabb4bfc7a6e2bb320f58d23a"


def queries():
    return [{"arm": f"{layout}_{color}_{task}", "view": layout, "color": color, "task": task,
             "prompt": f"Read the word inside the {color} box. Return only {ending}."}
            for layout in LAYOUTS for color in COLORS for task, ending in TASKS.items()]


@lru_cache(maxsize=1)
def annotations(path):
    if sha(path) != ANNOTATION_SHA256:
        raise ValueError("The official HierText validation annotations do not match the pinned release")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return {image["image_id"]: image for image in json.load(stream)["annotations"]}


def project_page(row, pinned):
    image = pinned[row["image_id"]]
    if [image["image_width"], image["image_height"]] != row["source_wh"]:
        raise ValueError(f"Source geometry differs from official annotations: {row['id']}")
    width, height = row["actual_wh"]
    ow, oh = row["source_wh"]
    words = []
    for p, paragraph in enumerate(image["paragraphs"]):
        for ln, line in enumerate(paragraph["lines"]):
            for iw, word in enumerate(line["words"]):
                poly = [[x * width / ow, y * height / oh] for x, y in word["vertices"]]
                if not poly or not all(math.isfinite(n) for xy in poly for n in xy):
                    continue
                xs, ys = zip(*poly, strict=True)
                box = [max(0.,min(xs)), max(0.,min(ys)), min(width,max(xs)), min(height,max(ys))]
                if box[0] >= box[2] or box[1] >= box[3]:
                    continue
                words.append({"indices_zero_based": [p, ln, iw], "text": word["text"], "legible": word["legible"],
                              "handwritten": word["handwritten"], "polygon_native": poly, "bbox_native_xyxy": box,
                              "polygon_source": word["vertices"],
                              "bbox_height_native": box[3] - box[1]})
    return words


def rect_gap(left, right):
    x0, y0, x1, y1 = left
    u0, v0, u1, v1 = right
    return math.hypot(max(0., x0 - u1, u0 - x1), max(0., y0 - v1, v0 - y1))


def field_pair(row, words):
    target = next(w for w in words if w["indices_zero_based"] == row["indices_zero_based"])
    if target["text"] != row["word"] or not WORD.fullmatch(target["text"]):
        raise ValueError(f"Unqualified target annotation: {row['id']}")
    candidates = []
    for word in words:
        if (word["indices_zero_based"][:2] == target["indices_zero_based"][:2] and word["legible"]
                and not word["handwritten"] and WORD.fullmatch(word["text"])
                and word["text"][0].casefold() != target["text"][0].casefold()):
            gap = rect_gap(word["bbox_native_xyxy"], target["bbox_native_xyxy"])
            if gap >= 2.:
                candidates.append((gap, word["indices_zero_based"][2], word))
    if not candidates:
        return None
    distractor = min(candidates, key=lambda candidate: candidate[:2])[2]
    if row.get("distractor") and row["distractor"]["indices_zero_based"] != distractor["indices_zero_based"]:
        raise ValueError(f"Formal pair identity differs from the official re-derivation: {row['id']}")
    return {"target": target, "distractor": distractor}


def pixel_rectangle(box):
    x0, y0, x1, y1 = box
    return math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)


def frame_candidates(field, words, wh):
    width, height = wh
    x0, y0, x1, y1 = pixel_rectangle(field["bbox_native_xyxy"])
    others = np.zeros((height, width), dtype=bool)
    for word in words:
        if word["indices_zero_based"] != field["indices_zero_based"]:
            a, b, c, d = pixel_rectangle(word["bbox_native_xyxy"])
            others[b:d, a:c] = True
    candidates = []
    for thick, clearance in PROFILES:
        border = thick + clearance
        x, y, xx, yy = x0 - border, y0 - border, x1 + border, y1 + border
        if not (0 <= x < xx <= width and 0 <= y < yy <= height) or np.any(others[y:yy, x:xx]):
            continue
        mask = np.zeros((height, width), dtype=bool)
        mask[y:yy, x:xx] = True
        mask[y+thick:yy-thick, x+thick:xx-thick] = False
        candidates.append((mask, {"outer_xyxy": [x, y, xx, yy], "thickness": thick, "clearance": clearance,
                                   "pixels": int(mask.sum())}))
    return candidates


def safe_frames(fields, words, wh):
    target, distractor = (frame_candidates(fields[name], words, wh) for name in ("target", "distractor"))
    for left in target:
        for right in distractor:
            if not np.any(left[0] & right[0]):
                return {"target": left, "distractor": right}
    return None


def recipe(source, annotation, output):
    if output.exists():
        raise FileExistsError(f"Preserving the existing marker artifact: {output}")
    input_digest = verify_freeze(source.parent)
    rows = read(source)["items"]
    official = annotations(annotation)
    accepted, rejected = [], Counter()
    with TemporaryDirectory(prefix=".markers-", dir=output.parent) as temporary:
        stage = Path(temporary)
        for row in rows:
            words = project_page(row, official)
            fields = field_pair(row, words)
            if fields is None:
                rejected["no_admissible_same_line_pair"] += 1
                continue
            frames = safe_frames(fields, words, row["actual_wh"])
            if frames is None:
                rejected["no_disjoint_frames_outside_all_annotated_words"] += 1
                continue
            raw, _ = load_input(source.parent, row["raw"], materialized=False)
            view, rgb = load_input(source.parent, row["views"]["native"], materialized=True)
            grid, k, area = budget(view)
            if k != GRID_TOKENS or area != AREA or grid != row["grid_thw"] or list(rgb.size) != row["actual_wh"]:
                raise ValueError(f"Unexpected study grid: {row['id']}")
            target = stage / "images" / row["id"]
            target.mkdir(parents=True)
            raw_path = Path(shutil.copy2(raw["path"], target / "raw.jpg"))
            photographed = Path(shutil.copy2(view["path"], target / "native.png"))
            raw["path"] = str(raw_path.relative_to(stage))
            base = {**view, "path": str(photographed.relative_to(stage)), "actual_pixels": area}
            before = np.asarray(rgb)
            mask = frames["target"][0] | frames["distractor"][0]
            variants, views = {}, {"native": base}
            for name, layout in LAYOUTS.items():
                pixels = before.copy()
                for color, field in layout.items():
                    pixels[frames[field][0]] = COLORS[color]
                if not np.array_equal(pixels[~mask], before[~mask]):
                    raise ValueError(f"Unintended pixels changed in {row['id']}/{name}")
                variants[name] = pixels
                path = target / f"{name}.png"
                marked_image = Image.fromarray(pixels)
                marked_image.save(path)
                views[name] = {**base, "path": str(path.relative_to(stage)), "sha256": sha(path),
                               "rgb_sha256": rgb_sha(marked_image)}
            if not np.array_equal(np.any(variants["target_blue"] != variants["target_orange"], axis=2), mask):
                raise ValueError(f"Color swap differs outside its shared support: {row['id']}")
            for name, word in fields.items():
                x, y, xx, yy = pixel_rectangle(word["bbox_native_xyxy"])
                if np.any(mask[y:yy, x:xx]):
                    raise ValueError(f"Marker changed the annotated text rectangle: {row['id']}/{name}")
            marking = {name: frame[1] for name, frame in frames.items()}
            marking.update({"mask_sha256": sha256(mask.tobytes()).hexdigest(), "changed_between_layouts": int(mask.sum()),
                            "all_official_words_checked": len(words), "all_text_boxes_unchanged": True,
                            "outside_masks_unchanged": True, "layout_masks_equal": True})
            accepted.append({"id": row["id"], "parent": row["image_id"], "source_candidate_rank": row["candidate_rank"],
                             "views": views, "raw": raw, "fields": fields, "queries": queries(), "marker": marking})
        if len({entry["parent"] for entry in accepted}) != len(accepted):
            raise ValueError("Repeated HierText parents in the marker roster")
        receipt = {"source_manifest": str(source), "source_manifest_sha256": sha(source), "source_freeze_sha256": input_digest,
                   "annotation_sha256": ANNOTATION_SHA256, "attempted_parents": len(rows), "parents": len(accepted),
                   "rejected": dict(rejected), "gpu_requests": 0}
        save(stage / "manifest.json", {"schema": 1, "stage": "marker_geometry_prepared", "dataset": "HierText",
                                      "split": "validation", "colors_rgb": COLORS, "layouts": LAYOUTS,
                                      "items": accepted, "preparation": receipt})
        save(stage / "stage.json", {"stage": "marker_geometry_prepared", **receipt})
        paths = [{"path": str(output / p.relative_to(stage)), "sha256": sha(p), "size": p.stat().st_size}
                 for p in sorted(stage.rglob("*")) if p.is_file()]
        paths.extend({"path": str(p), "sha256": sha(p), "size": p.stat().st_size}
                     for p in (annotation, source.parent / "freeze.json", Path(__file__).resolve()))
        save(stage / "freeze.json", {"files": paths})
        if output.exists():
            raise FileExistsError(f"Preserving the existing marker artifact: {output}")
        stage.rename(output)
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("source", "annotation", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    recipe(args.source.resolve(strict=True), args.annotation.resolve(strict=True), output)
