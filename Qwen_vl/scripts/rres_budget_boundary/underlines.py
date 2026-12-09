"""Place two counterbalanced underlines outside all annotated word rectangles."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from scripts.rres_budget_boundary.markers import (
    ANNOTATION_SHA256, AREA, COLORS, GRID_TOKENS, LAYOUTS, TASKS, WORD,
    annotations, pixel_rectangle, project_page,
)
from scripts.rres_natural_readout.worker import load_input
from scripts.rres_patch_alignment.worker import budget, rgb_sha
from scripts.rres_repair.common import read, save, sha, verify_freeze


PROFILES = ((2, 1), (2, 0), (1, 1), (1, 0))


def queries():
    return [{"arm": f"{layout}_{color}_{task}", "view": layout, "color": color, "task": task,
             "prompt": f"Read the word directly above the {color} line. Return only {ending}."}
            for layout in LAYOUTS for color in COLORS for task, ending in TASKS.items()]


def gap_squared(left, right, row):
    lx, ly = zip(*left)
    rx, ry = zip(*right)
    dx = max(0, min(lx) - max(rx), min(rx) - max(lx))
    dy = max(0, min(ly) - max(ry), min(ry) - max(ly))
    sx, sy = (Fraction(after, before) for before, after in zip(row["source_wh"], row["actual_wh"], strict=True))
    return (dx * sx) ** 2 + (dy * sy) ** 2


def field_pair(row, words):
    target = next(w for w in words if w["indices_zero_based"] == row["indices_zero_based"])
    if target["text"] != row["word"] or not WORD.fullmatch(target["text"]):
        raise ValueError(f"Unqualified target annotation: {row['id']}")
    candidates = []
    for word in words:
        if (word["indices_zero_based"][:2] == target["indices_zero_based"][:2] and word["legible"]
                and not word["handwritten"] and WORD.fullmatch(word["text"])
                and word["text"][0].casefold() != target["text"][0].casefold()):
            gap = gap_squared(word["polygon_source"], target["polygon_source"], row)
            if gap >= 4:
                candidates.append((gap, word["indices_zero_based"][2], word))
    if not candidates:
        return None
    distractor = min(candidates, key=lambda candidate: candidate[:2])[2]
    if row.get("distractor") and row["distractor"]["indices_zero_based"] != distractor["indices_zero_based"]:
        raise ValueError(f"Formal pair identity differs from the official re-derivation: {row['id']}")
    return {"target": target, "distractor": distractor}


def bar_candidates(field, protected):
    height, width = protected.shape
    x0, _, x1, y1 = pixel_rectangle(field["bbox_native_xyxy"])
    span = x1 - x0
    trim = span // 4
    intervals = [(x0, x1)]
    if trim:
        intervals.extend(((x0 + trim, x1 - trim), (x0, x1 - 2 * trim), (x0 + 2 * trim, x1)))
    candidates = []
    for thick, clearance in PROFILES:
        y, yy = y1 + clearance, y1 + clearance + thick
        for x, xx in intervals:
            if not (0 <= x < xx <= width and xx - x >= 3 and 0 <= y < yy <= height) or np.any(protected[y1:yy, x:xx]):
                continue
            mask = np.zeros((height, width), dtype=bool)
            mask[y:yy, x:xx] = True
            candidates.append((mask, {"outer_xyxy": [x, y, xx, yy], "thickness": thick, "clearance": clearance,
                                       "pixels": int(mask.sum())}))
    return candidates


def safe_bars(fields, words, wh):
    width, height = wh
    protected = np.zeros((height, width), dtype=bool)
    for word in words:
        x, y, xx, yy = pixel_rectangle(word["bbox_native_xyxy"])
        protected[y:yy, x:xx] = True
    target, distractor = (bar_candidates(fields[name], protected) for name in ("target", "distractor"))
    for left in target:
        for right in distractor:
            if not np.any(left[0] & right[0]):
                if np.any((left[0] | right[0]) & protected):
                    raise ValueError("An underline touched an annotated text rectangle")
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
            bars = safe_bars(fields, words, row["actual_wh"])
            if bars is None:
                rejected["no_disjoint_underlines_outside_all_annotated_words"] += 1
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
            mask = bars["target"][0] | bars["distractor"][0]
            variants, views = {}, {"native": base}
            for name, layout in LAYOUTS.items():
                pixels = before.copy()
                for color, field in layout.items():
                    pixels[bars[field][0]] = COLORS[color]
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
            marking = {name: bar[1] for name, bar in bars.items()}
            marking.update({"kind": "underline", "mask_sha256": sha256(mask.tobytes()).hexdigest(), "changed_between_layouts": int(mask.sum()),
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
                     for p in (annotation, source.parent / "freeze.json"))
        for program in (Path(__file__).resolve(), Path(__file__).with_name("markers.py").resolve()):
            frozen_program = Path(shutil.copy2(program, stage / program.name))
            paths.append({"path": str(output / frozen_program.name), "sha256": sha(frozen_program),
                          "size": frozen_program.stat().st_size})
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
