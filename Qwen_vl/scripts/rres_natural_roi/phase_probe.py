"""Explore fixed native sampling phases on the already QA-exposed HierText ROI cohort."""

import argparse
from hashlib import sha256
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, __version__ as pillow_version

from scripts.rres_natural_readout.pixel_probe import RECOGNIZER_SHA, RECOGNIZER_URL, load_recognizer, transcribe
from scripts.rres_natural_roi.probe import content_image, normalized
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha, verify_freeze


PHASES = ((-.375, -.375), (-.375, .375), (.375, -.375), (.375, .375))
SALT = "rres-natural-phase-20261202/"
ARMS = ("H0", "H1", "H2", "H3", "source16")
CONTROLS = ("H0", "H2", "H3")
BICUBIC = Image.Resampling.BICUBIC


def rgb_at(path, expected):
    path = Path(path).resolve(strict=True)
    if sha(path) != expected:
        raise ValueError(f"Archived bytes differ: {path}")
    with Image.open(path) as image:
        return image.convert("RGB")


def edge_box(image, box, output_wh):
    """Pad original pixels at the edges without changing the requested affine box."""
    x0, y0, x1, y1 = box
    radius_x = 2 * max(1, (x1 - x0) / output_wh[0])
    radius_y = 2 * max(1, (y1 - y0) / output_wh[1])
    px = 2 + math.ceil(max(radius_x, radius_x - x0, radius_x + x1 - image.width))
    py = 2 + math.ceil(max(radius_y, radius_y - y0, radius_y + y1 - image.height))
    array = np.pad(np.asarray(image), ((py, py), (px, px), (0, 0)), mode="edge")
    return Image.fromarray(array).resize(output_wh, BICUBIC, box=(x0 + px, y0 + py, x1 + px, y1 + py))


def resample_at_phase(image, low_wh, phase):
    dx, dy = phase
    # In output coordinates, source location (j + .5) moves to (j + .5 - delta).
    sx, sy = dx * image.width / low_wh[0], dy * image.height / low_wh[1]
    return edge_box(image, (sx, sy, image.width + sx, image.height + sy), low_wh)


def crop_at_phase(image, roi, content_wh, phase):
    w, h = image.size
    x0, y0, x1, y1 = roi
    dx, dy = phase
    return edge_box(image, (w*x0-dx, h*y0-dy, w*x1-dx, h*y1-dy), content_wh)


def differences(image):
    pixels = np.asarray(image, dtype=np.float32)
    return np.diff(pixels, axis=1), np.diff(pixels, axis=0)


def first_difference_error(image, reference):
    return float(sum(np.square(delta - target).sum(dtype=np.float64)
                     for delta, target in zip(differences(image), reference, strict=True)))


def phase_inputs(manifest, item, padding):
    source = rgb_at(item["source_path"], item["source_sha256"])
    whole = rgb_at(item["whole_low_path"], item["whole_low_sha256"])
    if (list(source.size) != item["original_source_wh"] or whole.width * whole.height != 247 * 784
            or [1, whole.height // 14, whole.width // 14] != item["whole_low_grid"]
            or source.resize(whole.size, BICUBIC).tobytes() != whole.tobytes()):
        raise ValueError(f"Frozen stock low resize does not replay: {item['id']}")
    roi = item["roi_normalized_xyxy"]
    size = tuple(item["letterbox"]["16"]["content_wh"])
    baseline = content_image(manifest, item, "low16", padding)
    reference = content_image(manifest, item, "source16", padding)
    target = differences(reference)
    candidates = [crop_at_phase(resample_at_phase(source, whole.size, phase), roi, size, phase) for phase in PHASES]
    errors = [first_difference_error(candidate, target) for candidate in candidates]
    best = min(range(len(errors)), key=errors.__getitem__)
    hashed = int.from_bytes(sha256((SALT + item["parent"]).encode()).digest(), "big") % len(PHASES)
    phase = PHASES[best]
    low_only = crop_at_phase(resample_at_phase(whole, whole.size, phase), roi, size, phase)
    return {"H0": baseline, "H1": candidates[best], "H2": low_only, "H3": candidates[hashed], "source16": reference}, {
            "id": item["id"], "parent": item["parent"], "stratum": item["stratum"], "whole_native_grid": item["whole_low_grid"],
            "roi_normalized_xyxy": roi, "first_difference_squared_errors": errors, "H1_index": best, "H2_index": best, "H3_index": hashed,
            "H1_H3_same_phase": best == hashed,
            "first_difference_error_by_arm": {"H0": first_difference_error(baseline, target), "H1": errors[best],
                                               "H2": first_difference_error(low_only, target), "H3": errors[hashed]}}


def save_views(stage, item, images, gray):
    fields = item["letterbox"]["16"]
    target = stage / "images" / item["id"]
    target.mkdir(parents=True)
    paths = {}
    for name, image in images.items():
        canvas = Image.new("RGB", (fields["canvas"],)*2, gray)
        canvas.paste(image, tuple(fields["offset_xy"]))
        path = target / f"{name}.png"
        canvas.save(path)
        paths[name] = {"path": str(path.relative_to(stage)), "sha256": sha(path),
                       "rgb_sha256": sha256(canvas.tobytes()).hexdigest()}
    for name, frozen in (("H0", "low16"), ("source16", "source16")):
        if paths[name]["rgb_sha256"] != item["views"][frozen]["rgb_sha256"]:
            raise ValueError(f"Anchored RGB changed in {item['id']}/{name}")
    return paths


def compare_scores(a, b):
    delta = a - b
    repairs, harms = int((delta > 0).sum()), int((delta < 0).sum())
    return {**paired(a, b), "repairs": repairs, "harms": harms, "net": repairs - harms}


def summarize(rows):
    values = {arm: np.array([row["exact"][arm] for row in rows], dtype=float) for arm in ARMS}
    return {"parents": len(rows), "exact": {arm: int(x.sum()) for arm, x in values.items()},
            "contrasts": {**{f"H1_minus_{arm}": compare_scores(values["H1"], values[arm]) for arm in CONTROLS},
                          "source16_minus_H0": compare_scores(values["source16"], values["H0"])}}


def run(manifest, output):
    if output.exists():
        raise FileExistsError(f"Preserving an existing phase screen: {output}")
    data = read(manifest)
    items = data["items"]
    if (data["dataset"] != "HierText validation" or len(items) != 64
            or len({item["parent"] for item in items}) != len(items)):
        raise ValueError("Expected the existing 64-parent HierText QA-exposed roster")
    freeze = verify_freeze(manifest.parent)
    gray = tuple(data["geometry"]["letterbox_rgb"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phase-screen-", dir=output.parent) as tmp:
        stage = Path(tmp) / "prepared"
        rows, pixels = [], []
        for item in items:
            images, choice = phase_inputs(manifest, item, np.asarray(gray))
            views = save_views(stage, item, images, gray)
            rows.append({**choice, "views": views})
            pixels.append(images)
        choices_file = stage / "choices.json"
        save(choices_file, {"manifest_sha256": sha(manifest), "phases_xy_low_px": PHASES, "hash_salt": SALT,
                           "choice_uses_source16_pixels": True, "ocr_or_gold_used_in_phase_selection": False, "rows": rows})
        recognizer = load_recognizer()
        name = recognizer.get_inputs()[0].name
        alphabet = [""] + recognizer.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
        results = []
        for item, row, images in zip(items, rows, pixels, strict=True):
            text = {arm: transcribe(recognizer, name, alphabet, image) for arm, image in images.items()}
            gold = item["word"]
            results.append({**row, "gold": gold, "transcripts": text,
                            "exact": {arm: normalized(value) == normalized(gold) for arm, value in text.items()}})
        summary = summarize(results)
        checks = {control: summary["contrasts"][f"H1_minus_{control}"]["delta_pp"] >= 8
                  and summary["contrasts"][f"H1_minus_{control}"]["ci95_pp"][0] > 0 for control in ("H2", "H3")}
        groups = sorted({row["stratum"] for row in results})
        result = {"scope": "Exploratory fixed known-ROI CPU check on the 64 HierText photos already exposed to QA.",
                  "manifest_sha256": sha(manifest), "input_freeze_sha256": freeze, "choices_sha256": sha(choices_file),
                  "phase_script_sha256": sha(__file__), "pillow_version": pillow_version, "reader_sha256": RECOGNIZER_SHA,
                  "reader_url": RECOGNIZER_URL, "reader_received_labels_or_answers": False,
                  "method": "Raw fixed-grid phases are bicubic with edge padding and ROI shift subtracted. H1 is selected with original "
                            "source ROI first-difference error; H2 replays that phase from the previously sampled whole low RGB; H3 chooses a "
                            "fixed hash raw phase. H0 is the unchanged frozen low ROI. Recognition sees content without letterbox.",
                  "decision": {"pass": all(checks.values()), "minimum_delta_pp_each": 8, "lower_ci_positive_each": True, "checks": checks},
                  "overall": summary, "by_stratum": {group: summarize([row for row in results if row["stratum"] == group]) for group in groups},
                  "rows": results}
        save(stage / "report.json", result)
        pins = [{"path": str(output / path.relative_to(stage)), "sha256": sha(path), "size": path.stat().st_size}
                for path in sorted(stage.rglob("*")) if path.is_file()]
        pins.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
                    for path in (manifest, manifest.parent / "freeze.json", Path(__file__).resolve()))
        save(stage / "freeze.json", {"files": pins})
        stage.rename(output)
    print(summary["exact"], result["decision"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.manifest.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
