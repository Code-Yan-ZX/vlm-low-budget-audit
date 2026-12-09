"""Bounded CPU-only feasibility screen for exact low-raster digit collisions."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageFont, __version__ as pillow_version

from scripts.rres_patch_alignment.data import FONT, common_backdrop, glyph_alpha
from scripts.rres_repair.common import UPSTREAM, read, save, sha


PHASES = ((0, 0), (1, 0), (0, 1), (-1, 0))
BUDGETS = {"native": None, "req8": 8, "req16": 16}
DIGITS = "0123456789"
BICUBIC = Image.Resampling.BICUBIC


def raster_hash(image):
    return sha256(image.tobytes()).hexdigest()


def frozen_rgb(root, item):
    raw = item["raw"]
    path = (root / raw["path"]).resolve(strict=True)
    if not path.is_relative_to(root) or sha(path) != raw["sha256"]:
        raise ValueError(f"Frozen raw byte identity changed for {item['id']}")
    with Image.open(path) as source:
        rgb = source.convert("RGB")
    if list(rgb.size) != raw["wh"] or raster_hash(rgb) != raw["rgb_sha256"]:
        raise ValueError(f"Frozen raw RGB identity changed for {item['id']}")
    return path, rgb


def word_canvas(rgb, item, font):
    width, height = rgb.size
    box = item["bbox_normalized_xyxy"]
    x0, y0 = math.floor(box[0] * width), math.floor(box[1] * height)
    x1, y1 = math.ceil(box[2] * width), math.ceil(box[3] * height)
    word = item["gold"]
    if not (4 <= x0 < x1 <= width - 4 and 4 <= y0 < y1 <= height - 4):
        return None, "source_box_border"
    cols = [round(i * (x1 - x0) / len(word)) for i in range(len(word) + 1)]
    narrowest = min(b - a for a, b in zip(cols, cols[1:]))
    ink_height = min(y1 - y0 - 2, round(narrowest * 1.55))
    if narrowest < 4 or ink_height < 5:
        return None, "source_box_too_small"
    colors = common_backdrop(np.asarray(rgb), (x0, y0, x1, y1))
    if colors is None:
        return None, "low_ink_contrast"
    backdrop, ink = colors

    def draw(patch, index, digit, phase):
        left, right = cols[index:index + 2]
        alpha = glyph_alpha(font, digit, right - left - 2, ink_height)
        y = (patch.shape[0] - alpha.shape[0]) // 2 + phase[1]
        x = (left + right - alpha.shape[1]) // 2 + phase[0]
        if not (left <= x < x + alpha.shape[1] <= right and 0 <= y < y + alpha.shape[0] <= patch.shape[0]):
            raise ValueError("Digit exceeded its shared character slot")
        a = alpha[:, :, None].astype(np.float32) / 255
        dest = patch[y:y + alpha.shape[0], x:x + alpha.shape[1]]
        dest[:] = np.rint(dest * (1 - a) + ink * a).astype(np.uint8)

    target = len(word) - 1
    common = backdrop.copy()
    for index, digit in enumerate(word[:-1]):
        draw(common, index, digit, (0, 0))

    def render(last, phase):
        patch = common.copy()
        draw(patch, target, last, phase)
        canvas = rgb.copy()
        canvas.paste(Image.fromarray(patch), (x0, y0))
        return canvas, patch[:, cols[-2]:cols[-1]]

    slot = [x0 + cols[-2], y0, x1, y1]
    return (render, slot, ink_height), None


def replacements(item):
    word = item["gold"]
    mentioned = set(re.findall(r"\b[0-9]+\b", item["question"])) | set(item["answers"])
    digits = [digit for digit in DIGITS if digit != word[-1] and word[:-1] + digit not in mentioned]
    return sorted(digits, key=lambda digit: sha256(f"raster-screen/{item['id']}/{digit}".encode()).digest())[:8]


def evaluate(item, manifest_root, examples, font, resize):
    raw_path, rgb = frozen_rgb(manifest_root, item)
    native = item["views"]["native"]
    if raster_hash(rgb.resize(tuple(native["wh"]), BICUBIC)) != native["rgb_sha256"]:
        raise ValueError(f"Native downsampling disagrees with frozen RGB for {item['id']}")
    canvas, rejection = word_canvas(rgb, item, font)
    arms = {}
    for arm, k in BUDGETS.items():
        if k is None:
            w, h = native["wh"]
        else:
            h, w = resize(rgb.height, rgb.width, factor=28, min_pixels=k * 784, max_pixels=k * 784)
        valid = min(w, h) >= 28 and not (w % 28 or h % 28) and w <= rgb.width and h <= rgb.height
        arms[arm] = {"wh": [w, h], "actual_k": (w * h) // 784, "tested": 0, "raster_equal": 0,
                     "rejections": {}, "closest_tested_rgb": None, "examples": []}
        if rejection or not valid:
            arms[arm]["rejections"][rejection or "invalid_resize_grid"] = 1
    row = {"id": item["id"], "parent": item["parent"], "stratum": item["stratum"], "arms": arms}
    if canvas is None:
        return row

    render, slot, ink_height = canvas
    row.update(source_slot_xyxy=slot, source_glyph_height=ink_height)
    candidates = replacements(item)
    row["replacement_count"] = len(candidates)
    baseline = [render(item["gold"][-1], phase) for phase in PHASES]
    for arm, result in arms.items():
        if result["rejections"]:
            continue
        result["projected_glyph_height"] = ink_height * result["wh"][1] / rgb.height
        wh = tuple(result["wh"])
        base_low = [image.resize(wh, BICUBIC) for image, _ in baseline]
        base_arr = [np.asarray(image).astype(np.int16) for image in base_low]
        base_hashes = [raster_hash(image) for image in base_low]
        rejection_counts = Counter()
        closest = None
        for digit in candidates:
            for index_b, phase_b in enumerate(PHASES):
                image_b, slot_b = render(digit, phase_b)
                low_b = image_b.resize(wh, BICUBIC)
                low_hash = raster_hash(low_b)
                for index_a, (image_a, slot_a) in enumerate(baseline):
                    changed = int(np.count_nonzero(np.any(slot_a != slot_b, axis=2)))
                    if changed < 12:
                        rejection_counts["fewer_than_12_changed_source_pixels"] += 1
                        continue
                    result["tested"] += 1
                    if index_a == index_b:
                        delta = np.abs(base_arr[index_a] - np.asarray(low_b))
                        witness = (int(delta.max()), int(np.count_nonzero(np.any(delta, axis=2))))
                        if closest is None or witness < closest:
                            closest = witness
                    if base_hashes[index_a] != low_hash or base_low[index_a].tobytes() != low_b.tobytes():
                        continue
                    result["raster_equal"] += 1
                    if result["examples"]:
                        continue
                    folder = examples / item["id"] / arm
                    folder.mkdir(parents=True, exist_ok=False)
                    files = {key: folder / f"{key}.png" for key in ("source_a", "source_b", "low")}
                    for key, image in zip(files, (image_a, image_b, low_b)):
                        image.save(files[key])
                    result["examples"].append({"paths": {k: str(v) for k, v in files.items()},
                                               "original_raw_path": str(raw_path), "rgb_sha256": low_hash,
                                               "labels": [item["gold"], item["gold"][:-1] + digit],
                                               "phases": [PHASES[index_a], PHASES[index_b]],
                                               "source_changed_pixels": changed})
        result["closest_tested_rgb"] = (0, 0) if result["raster_equal"] else closest
        result["rejections"] = dict(rejection_counts)
    return row


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest, out = args.manifest.resolve(strict=True), args.out_dir.resolve()
    items = [row for row in read(manifest)["items"] if re.fullmatch(r"[0-9]+", row["gold"])]
    if len(items) != 27 or len({item["parent"] for item in items}) != 27:
        raise ValueError("Expected exactly 27 distinct numeric parents in the frozen exposed pilot")
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    out.mkdir(parents=True, exist_ok=False)
    font = ImageFont.truetype(str(FONT), 64)
    rows = [evaluate(item, manifest.parent, out / "examples", font, smart_resize) for item in items]
    summary = {}
    for arm, requested in BUDGETS.items():
        results = [row["arms"][arm] for row in rows]
        rejections = Counter()
        for result in results:
            rejections.update(result["rejections"])
        summary[arm] = {
            "requested_k": requested, "actual_k_count_all": dict(sorted(Counter(r["actual_k"] for r in results).items())),
            "parent_count": len(results), "parents_tested": sum(r["tested"] > 0 for r in results),
            "pairs_tested": sum(r["tested"] for r in results), "pairs_equal": sum(r["raster_equal"] for r in results),
            "parents_with_collision": sum(r["raster_equal"] > 0 for r in results), "rejections": dict(rejections),
            "closest_tested_rgb_max_abs_then_changed_pixels": min((r["closest_tested_rgb"] for r in results
                                                                   if r["closest_tested_rgb"] is not None), default=None),
        }
    save(out / "report.json", {"manifest": str(manifest), "manifest_sha256": sha(manifest), "source_sha256": sha(Path(__file__)),
                               "pillow_version": pillow_version, "font_sha256": sha(FONT), "phases": PHASES,
                               "scope": "27 already-exposed parents, RGB geometry only", "ocr_validated": False,
                               "distance_receipt": "minimum over equal-phase pairs and all exact hits",
                               "human_validated": False, "vlm_used": False, "summary": summary, "parents": rows})
    print(summary, flush=True)


if __name__ == "__main__":
    main()
