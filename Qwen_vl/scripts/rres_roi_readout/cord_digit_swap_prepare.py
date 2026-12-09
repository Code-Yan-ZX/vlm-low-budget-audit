"""Prepare independently readable CORD digit transpositions before VLM inference."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import chain, pairwise
from math import ceil, floor
from pathlib import Path
import re
from shutil import copy2
from tempfile import TemporaryDirectory
import unicodedata

import numpy as np
from PIL import Image

from scripts.rres_auto_roi.locator import ORT_ROOT, _pinned_module
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.estvqa_receiver_ocr_pregate import OCR_MODEL
from scripts.rres_roi_readout.read_the_object_field_stage import arm, stamp
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import MODEL_SHA, transcribe


BASE = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
STAGE = BASE / "cpu_cord_paired_price_stage_20261202"
INTAKE = BASE / "cpu_cord_ranged_archive_access_20261202"
WITNESS = BASE / "cpu_cord_digit_swap_witness_20261202"
OUTPUT = BASE / "cpu_cord_digit_swap_panel_20261202"
SCOPE = "CORD TRAIN development digit transpositions, physically staged first-six only"
SOURCE_PINS = {
    "stage": "7814239f7bf7a6202cc984980dffbb8cf304d0fa54b97e5514a4646daec37e75",
    "adjudication": "28891fe1c69ec74311cbc7dcc9e7ae8b1b59b61b457bde7714394836ff4423aa",
    "intake": "f3fcee4e9400cc0be18d8ba8d46590307e770b1cdce13f6c9f0f76bcf90bd90a",
    "witness": "6e6856cfdf2a1118d2f10fc62f61ea378f38db2094d7737be617322e5e57f136",
}

# Equal-size digit cells localized on the source canvas without edited OCR or VLM
# output. This is a development renderer for these six immutable receipts.
TILE_CELLS = {
    "train/459": ((175, 29, 183, 44), (183, 29, 191, 44)),
    "train/418": ((181, 14, 188, 29), (188, 14, 195, 29)),
}


def normalize(value):
    return "".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def digits(value):
    return re.sub(r"[^0-9]", "", normalize(value))


def contains_amount(value, text):
    normalized = normalize(text)
    return normalize(value) in normalized or any(
        digits(candidate) == digits(value)
        for candidate in re.findall(r"[0-9]+(?:[.,][0-9]+)*", normalized)
    )


def select_swap(fields):
    for field_index, field in enumerate(fields):
        old = field["price"]
        for first, second in pairwise(range(len(old))):
            a, b = old[first], old[second]
            if not (a in "0123456789" and b in "0123456789" and a != b):
                continue
            if first == 0 and b == "0":
                continue
            new = old[:first] + b + a + old[second + 1:]
            return field_index, (first, second), new
    return None


def project_box(box, source, size, origin, margin=0):
    left, top, right, bottom = source
    sx, sy = size[0] / (right - left), size[1] / (bottom - top)
    ox, oy = origin
    return (
        floor(ox + (box[0] - left) * sx) - margin,
        floor(oy + (box[1] - top) * sy) - margin,
        ceil(ox + (box[2] - left) * sx) + margin,
        ceil(oy + (box[3] - top) * sy) + margin,
    )


def intersects(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def enclosed(box, outer):
    return (outer[0] <= box[0] < box[2] <= outer[2]
            and outer[1] <= box[1] < box[3] <= outer[3])


def validate_tile_boxes(tiles, target, protected, crop_wh):
    first, second = tiles
    dims = lambda box: (box[2] - box[0], box[3] - box[1])
    canvas = (0, 0, *crop_wh)
    expanded_target = (target[0] - 1, target[1] - 1, target[2] + 1, target[3] + 1)
    if (dims(first) != dims(second) or intersects(first, second)
            or first[1] != second[1] or first[0] >= second[0]
            or not all(enclosed(box, expanded_target) and enclosed(box, canvas) for box in tiles)
            or any(intersects(box, guard) for box in tiles for guard in protected)):
        raise ValueError("Digit tiles escape the edited field, touch another field, or misalign")


def paste_tiles(base, boxes):
    pixels = np.asarray(base)
    alt, sham = base.copy(), base.copy()
    left, right = (base.crop(box) for box in boxes)
    sham.paste(left, boxes[0][:2])
    sham.paste(right, boxes[1][:2])
    alt.paste(right, boxes[0][:2])
    alt.paste(left, boxes[1][:2])
    support = np.zeros(pixels.shape[:2], dtype=bool)
    for x0, y0, x1, y1 in boxes:
        support[y0:y1, x0:x1] = True
    changed = (np.asarray(alt) != pixels).any(axis=-1)
    if changed[~support].any() or not changed.any() or not np.array_equal(np.asarray(sham), pixels):
        raise ValueError("Sham identity or isolated nonempty transposition support failed")
    return sham, alt, int(changed.sum())


def mask_context(base, target, protected):
    canvas = (0, 0, *base.size)
    c0, r0, c1, r1 = target
    if (not enclosed(target, canvas) or c0 < 2
            or any(intersects(target, box) for box in protected)):
        raise ValueError("Shared context price mask would leave the frame or touch another field")
    color = np.median(np.asarray(base)[r0:r1, c0-2:c0], axis=(0, 1)).astype(np.uint8)
    masked = base.copy()
    masked.paste(tuple(map(int, color)), target)
    diff = (np.asarray(masked) != np.asarray(base)).any(axis=-1)
    if not diff.any() or diff[:r0].any() or diff[r1:].any() or diff[:, :c0].any() or diff[:, c1:].any():
        raise ValueError("Context mask failed its nonempty localized pixel identity check")
    return masked


def verified_image(path, stamp):
    if sha(path) != stamp["sha256"]:
        raise ValueError(f"Frozen PNG bytes changed at {path}")
    with Image.open(path) as raster:
        rgb = raster.convert("RGB")
    if list(rgb.size) != stamp["wh"] or sha256(rgb.tobytes()).hexdigest() != stamp["rgb_sha256"]:
        raise ValueError(f"Frozen RGB changed at {path}")
    return rgb


def reader():
    if sha(OCR_MODEL) != MODEL_SHA:
        raise ValueError("The independent OCR checkpoint does not match the frozen reader")
    ort = _pinned_module("onnxruntime", ORT_ROOT, "1.22.0")
    config = ort.SessionOptions()
    config.intra_op_num_threads = 2
    config.inter_op_num_threads = 1
    config.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(OCR_MODEL), sess_options=config, providers=["CPUExecutionProvider"])
    alphabet = [""] + session.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    return session, alphabet, session.get_inputs()[0].name


def read_fields(ocr, images, fields, boxes, expected_prices):
    reads = {}
    for arm_name, image in images.items():
        arm_reads = []
        for idx, field in enumerate(fields):
            observed = {}
            for key, expected in (("name", field["name"]), ("price", expected_prices[arm_name][idx])):
                hit = transcribe(*ocr, image.crop(boxes[idx][key]))
                observed[key] = {
                    "expected": expected, "exact": normalize(hit["text"]) == normalize(expected), **hit,
                }
            arm_reads.append(observed)
        reads[arm_name] = arm_reads
    return reads


def absolute_arm(stage, value):
    return {**value, "views": [{**view, "path": str(stage / view["path"])} for view in value["views"]]}


def render_item(build, staged, annotation, assignment, ocr):
    index, digit_positions, new = assignment
    fields, geometry = staged["fields"], staged["crop_status"]
    old, other = fields[index]["price"], fields[1 - index]["price"]
    source_words = (word["text"] for line in annotation["valid_line"] for word in line["words"])
    source_lines = (" ".join(word["text"] for word in line["words"]) for line in annotation["valid_line"])
    prompts = (question["prompt"] for question in staged["questions"])
    if any(contains_amount(new, text) for text in chain(source_words, source_lines, prompts)):
        raise ValueError("Replacement already appears in the original annotation or immutable prompts")
    crops = {
        arm_name: absolute_arm(STAGE, staged["arms"][old_arm])
        for arm_name, old_arm in (("native", "native"), ("pristine", "context_sourcecrop"))
    }
    context_view, crop_view = crops["pristine"]["views"]
    context = verified_image(Path(context_view["path"]), context_view)
    original = verified_image(Path(crop_view["path"]), crop_view)
    project_local = (geometry["source_box"], geometry["crop_fit_wh"], geometry["crop_origin_xy"])
    boxes = [{key: project_box(field[key + "_box"], *project_local) for key in ("name", "price")} for field in fields]
    target = boxes[index]["price"]
    protected = [boxes[0]["name"], boxes[1]["name"], boxes[1 - index]["price"]]
    tiles = TILE_CELLS[staged["id"]]
    validate_tile_boxes(tiles, target, protected, original.size)
    sham, alt, changed = paste_tiles(original, tiles)
    context_projection = ((0, 0, *staged["source_wh"]), geometry["context_fit_wh"], geometry["context_origin_xy"])
    context_target = project_box(fields[index]["price_box"], *context_projection, margin=1)
    context_protected = [project_box(box, *context_projection) for box in
                         (fields[0]["name_box"], fields[1]["name_box"], fields[1 - index]["price_box"])]
    masked = mask_context(context, context_target, context_protected)
    expected_prices = {key: [field["price"] for field in fields]
                       for key in ("native", "pristine", "sham", "transposed")}
    expected_prices["transposed"][index] = new
    observed = read_fields(ocr, {"sham": sham, "transposed": alt}, fields, boxes, expected_prices)
    audit = {
        "id": staged["id"], "blind_id": staged["blind_id"], "edited_question_index": index,
        "old_price": old, "new_price": new, "other_price": other, "digit_positions": digit_positions,
        "digit_tiles_xyxy": tiles, "context_mask_xyxy": context_target, "changed_local_pixels": changed,
        "sham_local_matches_pristine_rgb": True, "unchanged_outside_digit_tiles": True,
        "replacement_absent_from_author_annotation_and_prompts": True, "cpu_ocr": observed,
    }
    if not all(value["exact"] for rows in observed.values() for row in rows for value in row.values()):
        return None, {**audit, "status": "excluded", "reason": "independent_variant_ocr_mismatch"}
    base = Path("images") / staged["blind_id"]
    masked_view = stamp(build, base / "shared_context.png", masked, context_view["requested_pixels"])
    for name, image in (("sham", sham), ("transposed", alt)):
        crops[name] = arm(masked_view, stamp(build, base / f"{name}.png", image, crop_view["requested_pixels"]))
    geometry_keys = ("grid_thw", "actual_visual_k", "packed_vision_rows", "image_slots")
    if (any(crops["sham"][key] != crops[name][key] for key in geometry_keys for name in ("pristine", "transposed"))
            or crops["sham"]["actual_visual_k"] != staged["combined_actual_tokens"]
            or not 0 <= crops["native"]["actual_visual_k"] - crops["sham"]["actual_visual_k"] <= 3
            or crops["sham"]["views"][1]["rgb_sha256"] != crop_view["rgb_sha256"]
            or crops["sham"]["views"][0] != crops["transposed"]["views"][0]
            or crops["sham"]["views"][1]["rgb_sha256"] == crops["transposed"]["views"][1]["rgb_sha256"]):
        raise ValueError("Paired context, sham, or visual budget identity changed")
    result = {key: staged[key] for key in (
        "id", "parent", "blind_id", "rank_in_screen", "split", "crop_status", "questions",
    )}
    result.update({
        "raw": {**staged["raw"], "path": str(STAGE / staged["raw"]["path"])},
        "edited_question_index": index, "old_price": old, "new_price": new, "other_price": other,
        "expected_prices": expected_prices, "arms": crops,
    })
    return result, {**audit, "status": "qualified"}


def prepare(output):
    if output.exists():
        raise FileExistsError(f"Preserving {output}")
    frozen = {"stage": STAGE, "adjudication": STAGE / "adjudication", "intake": INTAKE, "witness": WITNESS}
    pins = {key: verify_freeze(path) for key, path in frozen.items()}
    if pins != SOURCE_PINS:
        raise ValueError("The staged-price, adjudication, raw intake or witness freeze changed")
    staged = read(STAGE / "private_index.json")["items"]
    verdicts = {row["id"]: row for row in read(STAGE / "adjudication/report.json")["items"]}
    intake = {row["id"]: row for row in read(INTAKE / "manifest.json")["items"]}
    if (len(staged) != 6 or {row["id"] for row in staged} != verdicts.keys()
            or verdicts.keys() != intake.keys() or any(row["split"] != "train" for row in staged)):
        raise ValueError("Only the six physically staged and adjudicated TRAIN receipts are admissible")
    selections = {row["id"]: select_swap(row["fields"]) for row in staged}
    ocr = reader()
    pinned_files = {
        Path(__file__).resolve(), OCR_MODEL, *(path / "freeze.json" for path in frozen.values()),
        STAGE / "private_index.json", STAGE / "adjudication/report.json", INTAKE / "manifest.json",
    }
    qualified, attempts = [], []
    with TemporaryDirectory(dir=output.parent, prefix=".cord-digit-swap-") as scratch:
        build = Path(scratch) / "panel"
        build.mkdir()
        copy2(STAGE / "protocol.md", build / "protocol.md")
        save(build / "plan.json", {
            "scope": SCOPE, "source_freezes": pins, "gpu_requests": 0, "manual_digit_cells": TILE_CELLS,
            "selection_rule": "first item in question order with distinct adjacent digits and no new leading zero",
            "raw_assignments_before_edited_ocr": selections,
        })
        for row in staged:
            uid = row["id"]
            verdict = verdicts[uid]
            all_four_prior = all(crop["both_name_exact"] and crop["both_price_exact"] for crop in verdict["ocr"].values())
            status = {"id": uid, "blind_id": row["blind_id"], "status": "excluded"}
            if (verdict["blind_verdict"]["decision"] != "accept" or not all_four_prior
                    or not verdict["manual_source_both_exact"] or not verdict["manual_low_both_exact"]):
                attempts.append({**status, "reason": "staged_blind_or_dual_name_price_ocr_gate"})
                continue
            if selections[uid] is None:
                attempts.append({**status, "reason": "no_adjacent_digit_swap_without_leading_zero"})
                continue
            if uid not in TILE_CELLS:
                attempts.append({**status, "reason": "no_independently_localized_equal_size_digit_cells"})
                continue
            annotation_path = INTAKE / "provenance" / (Path(intake[uid]["raw_file"]).stem + ".json")
            if sha(annotation_path) != intake[uid]["annotation_sha256"]:
                raise ValueError(f"Author annotation changed for {uid}")
            pinned_files.add(annotation_path)
            try:
                photo, audit = render_item(build, row, read(annotation_path), selections[uid], ocr)
            except ValueError as error:
                attempts.append({**status, "reason": str(error)})
                continue
            attempts.append(audit)
            if photo is not None:
                qualified.append(photo)
                pinned_files.add(Path(photo["raw"]["path"]))
                pinned_files.update(Path(view["path"]) for spec in photo["arms"].values()
                                    for view in spec["views"] if Path(view["path"]).is_absolute())
        manifest = {"scope": SCOPE, "source_freezes": pins, "count_staged": len(staged), "gpu_requests": 0,
                    "items": qualified}
        save(build / "manifest.json", manifest)
        save(build / "report.json", {
            **{key: value for key, value in manifest.items() if key != "items"},
            "qualified_count": len(qualified), "attempts": attempts,
            "exclusions": Counter(row["reason"] for row in attempts if row["status"] == "excluded"),
            "manifest_sha256": sha(build / "manifest.json"), "plan_sha256": sha(build / "plan.json"),
        })
        relative_files = [{"path": str(output / path.relative_to(build)), "size": path.stat().st_size, "sha256": sha(path)}
                          for path in sorted(build.rglob("*")) if path.is_file()]
        external_files = [{"path": str(path), "size": path.stat().st_size, "sha256": sha(path)} for path in sorted(pinned_files)]
        save(build / "freeze.json", {"files": relative_files + external_files})
        build.rename(output)
    print(f"{len(qualified)}/{len(staged)} CORD CPU transpositions qualified. Freeze {verify_freeze(output)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    prepare(parser.parse_args().out.resolve())
