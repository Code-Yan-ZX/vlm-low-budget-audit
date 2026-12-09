"""Check complementary source sampling on the eight frozen collision witnesses."""

import argparse
from hashlib import sha256
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image, __version__ as PILLOW_VERSION

from scripts.rres_repair.common import read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2] / "outputs"
NATURAL_ROI = ROOT / "rres_natural_roi"
COLLISIONS = ROOT / "rres_patch_source" / "cpu_multiglyph_collision_20261202"
PHASES = NATURAL_ROI / "cpu_multiglyph_phase_20261202"
FIXED_PHASE = (3 / 8, 3 / 8)
BICUBIC = Image.Resampling.BICUBIC
ARMS = ("duplicate_stock", "shifted_seen", "complementary_source", "uniform_direct")


def rgb_digest(image):
    return sha256(image.tobytes()).hexdigest()


def load_rgb(path, digest):
    with Image.open(path) as image:
        if image.mode != "RGB" or rgb_digest(image) != digest:
            raise ValueError(f"Frozen RGB changed: {path}")
        return image.copy()


def counts_wh(area, aspect_ratio):
    sizes = [(width, area // width) for width in range(1, area + 1) if area % width == 0]
    return min(sizes, key=lambda wh: abs(math.log(wh[0] / wh[1] / aspect_ratio)))


def project(box, from_wh, to_wh):
    return tuple(value * to_wh[index % 2] / from_wh[index % 2] for index, value in enumerate(box))


def region(image, box, output_wh):
    left, top, right, bottom = box
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError(f"Invalid region {box} for raster {image.size}")
    return image.resize(output_wh, BICUBIC, box=box)


def inspect_pair(collision, phase, reader):
    low_wh = tuple(collision["native_wh"])
    source_wh = tuple(collision["source_wh"])
    low_box = tuple(round(value) for value in phase["original_low_roi_xyxy"])
    width, height = low_box[2] - low_box[0], low_box[3] - low_box[1]
    stock_view_samples = width * height
    source_box = project(low_box, low_wh, source_wh)
    direct_wh = counts_wh(2 * stock_view_samples, (source_box[2] - source_box[0]) / (source_box[3] - source_box[1]))
    glyph_box = tuple(collision["shared_source_ocr_crop_xyxy"])
    glyph_low = project(glyph_box, source_wh, low_wh)
    glyph_reference = phase["shared_glyph_crop_from_224_xyxy"]
    glyph_wh = (round(glyph_reference[2] - glyph_reference[0]), round(glyph_reference[3] - glyph_reference[1]))
    same_low = load_rgb(COLLISIONS / collision["paths"]["same_low"], collision["low_rgb_sha256"])
    crop_sha, aligned_ocr_sha, answers = {}, {}, {}
    for side, digest, label in zip(("source_a", "source_b"), collision["source_rgb_sha256_pair"],
                                   collision["labels"], strict=True):
        index = len(crop_sha)
        source = load_rgb(COLLISIONS / collision["paths"][side], digest)
        stock = source.resize(low_wh, BICUBIC)
        if stock.tobytes() != same_low.tobytes():
            raise ValueError(f"Stock 247-token collision failed exact replay: {collision['id']}")
        phase_images = {}
        for kind in ("raw_phase", "low_phase"):
            view = phase["whole247_views"][kind][index]
            image = load_rgb(PHASES / view["path"], view["rgb_sha256"])
            if image.size != low_wh:
                raise ValueError(f"Phase image grid changed: {collision['id']}")
            phase_images[kind] = image.crop(low_box)
        stock = stock.crop(low_box)
        direct = region(source, source_box, direct_wh)
        stock_glyph = tuple(value - low_box[i % 2] for i, value in enumerate(glyph_low))
        shifted_glyph = tuple(value - FIXED_PHASE[i % 2] for i, value in enumerate(stock_glyph))
        direct_glyph = project(tuple(value - source_box[i % 2] for i, value in enumerate(glyph_box)),
                               (source_box[2] - source_box[0], source_box[3] - source_box[1]), direct_wh)
        samples = {
            "duplicate_stock": (stock, stock),
            "shifted_seen": (stock, phase_images["low_phase"]),
            "complementary_source": (stock, phase_images["raw_phase"]),
            "uniform_direct": (direct,),
        }
        boxes = {
            "duplicate_stock": (stock_glyph, stock_glyph),
            "shifted_seen": (stock_glyph, shifted_glyph),
            "complementary_source": (stock_glyph, shifted_glyph),
            "uniform_direct": (direct_glyph,),
        }
        if any(sum(image.width * image.height for image in views) != 2 * stock_view_samples
               for views in samples.values()):
            raise ValueError(f"Per-arm crop sample count changed: {collision['id']}")
        crop_sha[label] = {arm: [rgb_digest(image) for image in views] for arm, views in samples.items()}
        aligned = {arm: [region(image, box, glyph_wh) for image, box in zip(views, boxes[arm], strict=True)]
                   for arm, views in samples.items()}
        aligned_ocr_sha[label] = {arm: [rgb_digest(image) for image in views] for arm, views in aligned.items()}
        if reader is not None:
            answers[label] = {}
            for arm, views in aligned.items():
                per_view = [reader.transcribe(view) for view in views]
                blended = reader.transcribe(Image.blend(*views, alpha=0.5)) if len(views) == 2 else per_view[0]
                answers[label][arm] = {"individual_views": per_view, "fixed_aligned_mean": blended,
                                       "any_view_exact": any(value.casefold() == label.casefold() for value in per_view),
                                       "fixed_aligned_mean_exact": blended.casefold() == label.casefold()}
    first_label, second_label = collision["labels"]
    first, second = crop_sha[first_label], crop_sha[second_label]
    differs = {arm: first[arm] != second[arm] for arm in ARMS}
    if differs["duplicate_stock"] or differs["shifted_seen"]:
        raise ValueError(f"A transform of the identical stock input separated the pair: {collision['id']}")
    ocr_differs = {arm: aligned_ocr_sha[first_label][arm] != aligned_ocr_sha[second_label][arm] for arm in ARMS}
    return {"id": collision["id"], "labels": collision["labels"], "stock_grid_wh": low_wh, "stock_window_xyxy": low_box,
            "direct_source_roi_xyxy": source_box, "uniform_direct_wh": direct_wh,
            "samples_per_arm_in_local_footprint": 2 * stock_view_samples, "glyph_reader_input_wh": glyph_wh,
            "local_crop_rgb_sha256": crop_sha, "pairs_separated_in_crop_rgb": differs,
            "aligned_glyph_rgb_sha256": aligned_ocr_sha, "pairs_separated_in_reader_rgb": ocr_differs, "ocr": answers}


def run(output, use_ocr):
    start = time.monotonic()
    if output.exists():
        raise FileExistsError(f"Preserving existing CPU results: {output}")
    freezes = {str(path): verify_freeze(path) for path in (COLLISIONS, PHASES)}
    collision_rows = read(COLLISIONS / "report.json")["parents"]
    phase_report = read(PHASES / "report.json")
    phase_rows = {row["id"]: row for row in phase_report["items"]}
    if tuple(phase_report["phase_in_native_grid_px"]) != FIXED_PHASE or len(phase_rows) != 8 or len(collision_rows) != 8:
        raise ValueError("Expected the eight archived collision witnesses and a fixed source phase")
    reader = None
    ocr_pins = None
    if use_ocr:
        import torch
        from scripts.rres_natural_boundary.readers import EASY_MODEL_SHA256, EASY_PINS, EasyReader

        torch.set_num_threads(2)
        reader = EasyReader(ROOT / "rres_natural_boundary" / "cpu_reader_assets")
        ocr_pins = {"archive_sha256": EASY_PINS, "weights_sha256": EASY_MODEL_SHA256, "torch": torch.__version__}
    records = [inspect_pair(row, phase_rows[row["id"]], reader) for row in collision_rows]
    summary = {field: {arm: sum(row[field][arm] for row in records) for arm in ARMS}
               for field in ("pairs_separated_in_crop_rgb", "pairs_separated_in_reader_rgb")}
    if use_ocr:
        for metric in ("any_view_exact", "fixed_aligned_mean_exact"):
            summary[metric] = {}
            for arm in ARMS:
                pairs = [[prediction[arm][metric] for prediction in row["ocr"].values()] for row in records]
                summary[metric][arm] = {"correct_labels": sum(sum(pair) for pair in pairs),
                                        "both_correct_pairs": sum(all(pair) for pair in pairs)}
    report = {
        "scope": "Eight previously constructed glyph pairs on photo backgrounds. CPU local sampling only.",
        "gpu_requests": 0, "image_downloads": 0, "phase_xy_in_low_grid_pixels": FIXED_PHASE,
        "sampling": "Each split has two equally sized native-grid windows; direct samples the same physical phase-zero "
                    "footprint in one balanced integer grid with the exact same total RGB sample count. "
                    "The archived offset view was formed before window extraction. Sample count is local.",
        "ocr": "Fixed EasyOCR on one shared physical tight glyph box projected into each raster. "
               "The mean averages the aligned views without labels. Any-view exact is an oracle diagnostic.",
        "pinned_ocr": ocr_pins, "pillow_version": PILLOW_VERSION, "inputs": freezes,
        "script_sha256": sha(__file__), "summary": summary, "rows": records, "wall_seconds": time.monotonic() - start,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".complementary-", dir=output.parent) as temporary:
        stage = Path(temporary) / "stage"
        save(stage / "report.json", report)
        stage.rename(output)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    run(args.output.resolve(), args.ocr)
