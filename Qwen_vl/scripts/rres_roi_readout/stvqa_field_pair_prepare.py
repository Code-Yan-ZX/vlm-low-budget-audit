"""Freeze and stage same-line ST-VQA target-versus-decoy comparisons on CPU."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from textwrap import wrap
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import operational_confirm_candidates as known
from scripts.rres_roi_readout import stvqa_field_pair_feasibility as geometry
from scripts.rres_roi_readout import stvqa_receiver_confirm_prepare as receiver
from scripts.rres_roi_readout import stvqa_transfer_prepare as source


OUTPUT = source.BUCKET / "cpu_stvqa_field_pair_confirm_20261202"
SALT = "rres-stvqa-same-line-field-pair-20261202"
TARGETS = {"h06_09": 10, "h09_12": 10, "h12_24": 14, "h24_64": 14}
FALLBACK = dict(zip(TARGETS, (9, 9, 12, 10), strict=True))
REVIEW_WINDOW = dict(zip(TARGETS, (16, 17, 21, 18), strict=True))
STRICT = "same_line_translated_crop_decoy_absent_question"
CANVAS = (112, 112)


def rank(purpose, value):
    return sha256(f"{SALT}/{purpose}/{value}".encode()).hexdigest()


def previous():
    former, legacy = receiver.registered_previous_sources()
    recent, paths = {}, set()
    for path in sorted((receiver.OUTPUT / "review").glob("*/private_index.json")):
        verify_freeze(path.parent)
        paths.add(path)
        for row in read(path)["items"]:
            if row["parent"] in recent or row["parent"] in former:
                raise ValueError(f"Prior ST-VQA physical rosters overlap at {row['parent']}")
            recent[row["parent"]] = row
    paths.update(Path(path) for path in legacy)
    if len(paths) != 11 or len(former) != 186 or len(recent) != 124:
        raise ValueError("The earlier 186 and 124 physically materialized ST-VQA rosters changed")
    audits = {path.with_name("physical_audit.json") for path in paths}
    failures = {row["id"]: {"reason": row["reason"], "source": str(audit)}
                for audit in audits for row in read(audit)["excluded"]}
    return {**former, **recent}, failures, tuple(sorted(paths | audits))


def contains_word(text, token):
    return bool(re.search(r"(?<!\w)" + re.escape(token) + r"(?!\w)", text))


def words_in_crop(crop, annotations, expected):
    return [word["id"] for word in annotations if word["id"] != expected
            and geometry.intersection(crop, geometry.corners(word["bbox"])) > 0]


def eligible_pair(row, geometry_row, pair, annotations, context_fit, context_origin, renderer):
    target_box = geometry.corners(row["ocr_bbox_xywh"])
    decoy_box = geometry.corners(pair["decoy_bbox_xywh"])
    target = geometry_row["target_crop_source_xyxy"]
    decoy = pair["decoy_crop_source_xyxy"]
    width, height = row["source_wh"]
    target_id, decoy_id = row["ocr_annotation_id"], pair["decoy_annotation_id"]
    decoy_word = next(word for word in annotations if word["id"] == decoy_id)
    decoy_text = geometry.norm(decoy_word["utf8_string"])
    aliases = {geometry.norm(value) for value in (*row["answers"], row["gold"])}
    if decoy_text in aliases or contains_word(geometry.norm(row["question"]), decoy_text):
        raise ValueError(f"Frozen lexical exclusion changed for {row['id']}/{decoy_id}")
    texts = [(word, geometry.norm(word.get("utf8_string", ""))) for word in annotations]
    duplicates = [word for word, text in texts if word["id"] != decoy_id and contains_word(text, decoy_text)]
    decoy_in_target = [word["id"] for word in [decoy_word, *duplicates]
                       if geometry.intersection(target, geometry.corners(word["bbox"])) > 0]
    gold_in_decoy = [word["id"] for word, text in texts if any(contains_word(text, alias) for alias in aliases)
                    and geometry.intersection(decoy, geometry.corners(word["bbox"])) > 0]
    if duplicates or decoy_in_target or gold_in_decoy:
        return None, {"duplicate_decoy_annotation_ids": [word["id"] for word in duplicates],
                      "decoy_annotation_ids_in_target_crop": decoy_in_target,
                      "gold_annotation_ids_in_decoy_crop": gold_in_decoy}

    def span(box):
        return box[2] - box[0], box[3] - box[1]

    def covers(box, word):
        return math.isclose(geometry.intersection(box, word), math.prod(span(word)), abs_tol=1e-8)

    target_low, decoy_low = (renderer.xyxy(tuple(value / bound for value, bound in zip(box, (width, height) * 2,
                      strict=True)), context_fit, context_origin) for box in (target, decoy))
    source_span = span(target)
    if (not all(math.isclose(x, y, abs_tol=1e-8) for x, y in zip(source_span, span(decoy), strict=True))
            or not all(math.isclose(x, y, abs_tol=1e-8) for x, y in zip(span(target_low), span(decoy_low), strict=True))
            or not covers(target, target_box) or not covers(decoy, decoy_box)
            or geometry.intersection(target, decoy_box) or geometry.intersection(decoy, target_box)):
        return None, {"invalid_translated_crop_geometry": True}
    fit = renderer.fitted_size(*source_span, CANVAS)
    origin = tuple((size - fitted) // 2 for size, fitted in zip(CANVAS, fit, strict=True))
    return {"target_annotation_id": target_id, "decoy_annotation_id": decoy_id,
            "decoy_label": decoy_word["utf8_string"], "decoy_normalized": decoy_text,
            "target_annotation_bbox_xywh": row["ocr_bbox_xywh"], "decoy_annotation_bbox_xywh": decoy_word["bbox"],
            "target_crop_source_xyxy": target, "decoy_crop_source_xyxy": decoy,
            "target_crop_context_xyxy": target_low, "decoy_crop_context_xyxy": decoy_low,
            "common_source_crop_wh": source_span, "common_context_crop_wh": span(target_low),
            "common_roi_fit_wh": fit, "common_roi_origin_xy": origin,
            "context_fit_wh": context_fit, "context_origin_xy": context_origin,
            "shared_crop_margin_area_px2": geometry.intersection(target, decoy),
            "other_annotation_ids_in_target_crop": words_in_crop(target, annotations, target_id),
            "other_annotation_ids_in_decoy_crop": words_in_crop(decoy, annotations, decoy_id),
            "decoy_occurrences_in_annotated_image": 1, "decoy_occurrences_in_annotated_target_crop": 0,
            "gold_occurrences_in_annotated_decoy_crop": 0,
            "height_ratio": pair["height_ratio"], "aspect_ratio": pair["aspect_ratio"],
            "decoy_native_height_px": pair["decoy_native_height_px"],
            "horizontal_gap_relative": pair["horizontal_gap_relative"],
            "vertical_overlap_relative": pair["vertical_overlap_relative"],
            "vertical_center_delta_relative": pair["vertical_center_delta_relative"]}, None


def queue(out):
    if out.exists():
        raise FileExistsError(f"Preserving the existing field comparison: {out}")
    geometry_pin = verify_freeze(geometry.OUTPUT)
    metadata_pin = verify_freeze(source.METADATA)
    screened, failures, paths = previous()
    inputs = source.METADATA / "manifest.json"
    document = geometry.OUTPUT / "report.json"
    available = {row["id"]: row for row in read(inputs)["items"]}
    screened_ids = {row["id"] for row in screened.values()} | failures.keys()
    with ZipFile(geometry.ARCHIVE) as archive:
        ocr = json.loads(archive.read("cocotext.v2.json"))
    renderer = source.review_tools.frozen_renderer()
    by_band = {band: [] for band in TARGETS}
    strict_counts, rejected, skipped = Counter(), [], Counter()
    for record in read(document)["panels"]["fresh_reserve_metadata"]:
        candidates = [pair for pair in record["candidates"] if STRICT in pair["passes"]]
        if not candidates:
            continue
        if record["id"] in screened_ids or record["parent"] in screened:
            skipped[record["band"]] += 1
            continue
        row = available[record["id"]]
        band = row["height_band"]
        if band not in by_band or row["parent"] != record["parent"]:
            raise ValueError(f"Unexpected field pair band or parent at {row['id']}")
        strict_counts[band] += 1
        annotations = [ocr["anns"][str(key)] for key in ocr["imgToAnns"][str(row["coco_id"])]]
        n = row["native"]["actual_visual_k"]
        c_h, c_w = row["context_grid_hw"]
        c_wh = 28 * c_w, 28 * c_h
        c_fit = renderer.fitted_size(*row["source_wh"], c_wh)
        c_origin = tuple((canvas - fitted) // 2 for canvas, fitted in zip(c_wh, c_fit, strict=True))
        shape = renderer.context_grid(row["native"]["grid_thw"])
        if (not 220 <= n <= 300 or shape is None or tuple(shape[-2:]) != (c_h, c_w)
                or not 0 <= n - (c_h * c_w + 16) == row["context_slack"] <= 3):
            raise ValueError(f"The native/four-crop context grid changed at {row['id']}")
        retained = []
        for pair in candidates:
            value, issue = eligible_pair(row, record, pair, annotations, c_fit, c_origin, renderer)
            if issue:
                rejected.append({"id": row["id"], "band": band, "decoy_annotation_id": pair["decoy_annotation_id"], **issue})
            else:
                retained.append(value)
        if not retained:
            continue
        picked = min(retained, key=lambda pair: (pair["horizontal_gap_relative"],
                     pair["vertical_center_delta_relative"], rank("decoy", f"{row['parent']}/{pair['decoy_annotation_id']}")))
        by_band[band].append({**row, "field_pair": picked, "valid_decoy_choices": len(retained),
                             "field_priority_sha256": rank(f"queue/{band}", row["parent"])})

    for band, rows in by_band.items():
        rows.sort(key=lambda row: (row["field_priority_sha256"], row["id"]))
        for index, row in enumerate(rows, 1):
            row["field_selection_rank"] = index
    items = [row for rows in by_band.values() for row in rows]
    if len(items) != len({row["parent"] for row in items}) or any(len(by_band[k]) < TARGETS[k] for k in TARGETS):
        raise ValueError("Insufficient unique geometry-eligible ST-VQA parents for the frozen design")
    dependencies = set(paths) | {Path(__file__).resolve(), Path(geometry.__file__).resolve(),
                   Path(receiver.__file__).resolve(), Path(source.__file__).resolve(), inputs, document,
                   geometry.ARCHIVE, source.review_tools.RENDERER, source.METADATA / "freeze.json", geometry.OUTPUT / "freeze.json"}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".field-queue-") as scratch:
        stage = Path(scratch) / "queue"
        stage.mkdir()
        save(stage / "queue.json", {"schema": 1, "scope": "Outcome-blind metadata eligibility, before JPEG verification and referent review",
             "sampling": {"targets": TARGETS, "fallback": FALLBACK, "first_review_window": REVIEW_WINDOW,
                          "rule": "First complete 48 quota by rank, else complete balanced 40 quota, else stop",
                          "salt": SALT, "decoy_priority": "minimum normalized horizontal gap, vertical center delta, then stable hash"},
             "source_freeze_sha256": metadata_pin, "geometry_freeze_sha256": geometry_pin,
             "native_crop_slots": 16, "qa_model_outcomes_accessed": False, "gpu_requests": 0, "items": items})
        save(stage / "audit.json", {"excluded_materialized_parent_count": len(screened),
             "excluded_materialized_parent_ids": sorted(screened), "additional_physically_tested_rejects": failures,
             "excluded_from_prior_strict_count_by_band": dict(skipped), "strict_after_prior_physical_screen_by_band": dict(strict_counts),
             "clean_after_lexical_and_geometry_audit": {band: len(rows) for band, rows in by_band.items()},
             "ineligible_pairs": rejected, "candidate_crop_fit_is_shared": True,
             "native_visual_budget_gap_counts": dict(Counter(row["context_slack"] for row in items)),
             "scope": "Annotated repetition check over all publisher strings, with blind visual checks pending"})
        pin = source.review_tools.entry
        save(stage / "freeze.json", {"files": [*(pin(path) for path in sorted(dependencies)),
                  *(pin(path, out / path.name) for path in sorted(stage.iterdir()))]})
        stage.rename(out)
    return verify_freeze(out)


def add_pair_rasters(stage, row, renderer):
    pair = row["field_pair"]
    context = row["arms"]["context_lowcrop"]["views"][0]
    native = row["arms"]["native"]["actual_visual_k"]
    arm = row["arms"]
    for old, new in (("context_lowcrop", "target_low"), ("context_sourcecrop", "target_source")):
        arm[new] = arm.pop(old)
    if (tuple(row["crop_status"]["crop_fit_wh"]) != tuple(pair["common_roi_fit_wh"])
            or tuple(row["crop_status"]["context_fit_wh"]) != tuple(pair["context_fit_wh"])
            or tuple(row["crop_status"]["context_origin_xy"]) != tuple(pair["context_origin_xy"])):
        raise ValueError(f"Physical target geometry differs from the frozen pair at {row['id']}")
    for name, input_view, box in (("decoy_low", context, pair["decoy_crop_context_xyxy"]),
                                 ("decoy_source", row["raw"], pair["decoy_crop_source_xyxy"])):
        with Image.open(stage / input_view["path"]) as opened:
            raster, origin = renderer.canvas(opened.convert("RGB"), CANVAS, pair["common_roi_fit_wh"], box)
        path = Path(row["raw"]["path"]).with_name(f"{name}.png")
        raster.save(stage / path)
        if origin != tuple(pair["common_roi_origin_xy"]):
            raise ValueError(f"Decoy letterbox placement drifted at {row['id']}")
        view = {"path": str(path), "role": name, "wh": list(CANVAS), "grid": [1, 8, 8],
                "requested_pixels": math.prod(CANVAS), "sha256": sha(stage / path),
                "rgb_sha256": sha256(raster.tobytes()).hexdigest()}
        arm[name] = renderer.arm([context, view])
    matched = [arm[key] for key in ("target_low", "target_source", "decoy_low", "decoy_source")]
    if (len({value["views"][1]["rgb_sha256"] for value in matched}) != 4
            or any(value["grid_thw"] != matched[0]["grid_thw"] or value["views"][0] != context
                   or not 0 <= native - value["actual_visual_k"] <= 3 for value in matched)):
        raise ValueError(f"Four source/field interventions are not distinct and matched at {row['id']}")


def draw_view(sheet, photo, bounds, boxes, position, maximum):
    raster = ImageOps.contain(photo.crop(bounds), maximum)
    sheet.paste(raster, position)
    draw = ImageDraw.Draw(sheet)
    sx, sy = raster.width / (bounds[2] - bounds[0]), raster.height / (bounds[3] - bounds[1])
    for tag, color, box in boxes:
        x, y, w, h = box
        point = (position[0] + (x - bounds[0]) * sx, position[1] + (y - bounds[1]) * sy)
        draw.rectangle((*point, point[0] + w * sx, point[1] + h * sy), outline=color, width=2)
        size = 16
        top = max(position[1], point[1] - size)
        draw.rectangle((point[0], top, point[0] + size, top + size), fill=color)
        draw.text((point[0] + 3, top), tag, fill="white")


def sheets(stage, rows):
    ordered = sorted(rows, key=lambda row: rank("review-order", row["blind_id"]))
    (stage / "sheets").mkdir()
    items = []
    for offset in range(0, len(ordered), 3):
        sheet = Image.new("RGB", (1500, 1140), "white")
        draw = ImageDraw.Draw(sheet)
        heading = ImageFont.truetype(str(source.review_tools.FONT_PATH), 20)
        for index, row in enumerate(ordered[offset:offset + 3]):
            top = index * 380
            for line, part in enumerate(wrap(f"{row['blind_id']}  |  {row['question']}", 116)):
                draw.text((15, top + 12 + line * 22), part, font=heading, fill="#111111")
            with Image.open(stage / row["raw"]["path"]) as opened:
                photo = opened.convert("RGB")
            pair = row["field_pair"]
            boxes = [(row["blind_target_tag"], "#1d4ed8" if row["blind_target_tag"] == "A" else "#a33e07",
                      pair["target_annotation_bbox_xywh"]),
                     (row["blind_decoy_tag"], "#1d4ed8" if row["blind_decoy_tag"] == "A" else "#a33e07",
                      pair["decoy_annotation_bbox_xywh"])]
            first, second = (geometry.corners(box) for _, _, box in boxes)
            spacing = max(first[3] - first[1], second[3] - second[1])
            zoom = (max(0, math.floor(min(first[0], second[0]) - 2 * spacing)),
                    max(0, math.floor(min(first[1], second[1]) - 3 * spacing)),
                    min(photo.width, math.ceil(max(first[2], second[2]) + 2 * spacing)),
                    min(photo.height, math.ceil(max(first[3], second[3]) + 3 * spacing)))
            draw_view(sheet, photo, (0, 0, *photo.size), boxes, (15, top + 76), (640, 291))
            draw_view(sheet, photo, zoom, boxes, (681, top + 76), (800, 291))
            draw.line((15, top + 375, 1485, top + 375), fill="#d0d3d9")
            path = Path("sheets") / f"sheet_{offset // 3 + 1:03}.jpg"
            items.append({"blind_id": row["blind_id"], "question": row["question"], "sheet": str(path), "row": index + 1})
        sheet.save(stage / path, quality=93, subsampling=0, optimize=True)
    save(stage / "stimuli.json", {"schema": 1, "items": items,
         "instructions": "Choose A or B only when one visible word unambiguously answers the original question, both words share "
          "the same visual line and physical carrier, and no other visible copy of the wrong word is apparent. "
          "Record both primary field and decision, with a short reason. Use uncertain when the referent or shared carrier is ambiguous. "
          "The colored outlines appear only in these review sheets. No annotations or model predictions are shown."})


def review(out, reserve):
    pin = verify_freeze(out)
    plan = read(out / "queue.json")
    name = "reserve_review" if reserve else "review"
    dest = out / name
    if dest.exists():
        raise FileExistsError(f"Preserving the staged field-pair capsule {dest}")
    screened, failures, _ = previous()
    registry, historical = source.geometry_tools.historical_registry()
    for parent, row in screened.items():
        known.index_row(registry, row, {}, f"materialized_prior_ST-VQA:{parent}")
    registry.parents.update(screened)
    first_pin = None
    if reserve:
        first_pin = verify_freeze(out / "review")
        for row in read(out / "review" / "private_index.json")["items"]:
            known.index_row(registry, row, {}, f"materialized_current_first_window:{row['parent']}")
            registry.parents.add(row["parent"])
    renderer, functions = source.review_tools.frozen_renderer(), source.geometry_tools.load_functions()
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import fetch_image

    candidates = [row for row in plan["items"] if (row["field_selection_rank"] > REVIEW_WINDOW[row["height_band"]]) == reserve]
    if any(row["parent"] in screened or row["id"] in failures for row in candidates):
        raise ValueError("The physical review batch overlaps previously screened ST-VQA parents")
    before = registry.snapshot_counts()
    with TemporaryDirectory(dir=out, prefix=f".{name}-") as scratch, ThreadPoolExecutor(max_workers=8) as pool:
        stage = Path(scratch) / name
        stage.mkdir()
        rows, exclusions, network_bytes = [], [], 0
        for item, (payload, receipt) in zip(candidates, pool.map(source.source_image, candidates), strict=True):
            reason = receipt.get("error")
            try:
                if payload is not None:
                    network_bytes += len(payload)
                    identity = source.pilot.visual_identity(payload)
                    reason = registry.reason(item["parent"], identity)
                    if reason is None and (identity["image_format"] != "JPEG" or identity["image_size"] != item["source_wh"]):
                        reason = "official_coordinate_frame_mismatch"
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                reason = str(error)
            if reason or payload is None:
                exclusions.append({"id": item["id"], "rank": item["field_selection_rank"], "reason": reason or "unavailable"})
                continue
            adjusted = source.adapt_geometry(item)
            rendered = source.geometry_tools.mockups(stage, adjusted, payload, renderer, functions)
            row = source.shared.full_row(stage, adjusted, receipt, rendered, identity, renderer, fetch_image)
            try:
                add_pair_rasters(stage, row, renderer)
            except ValueError as error:
                exclusions.append({"id": item["id"], "rank": item["field_selection_rank"], "reason": str(error)})
                continue
            color_order = int(rank("randomized-review-tag", row["parent"])[0], 16) % 2
            rows.append({**row, "height_band": item["height_band"], "blind_id": "FP-" + rank("opaque", row["parent"])[:10].upper(),
                         "blind_target_tag": "AB"[color_order], "blind_decoy_tag": "BA"[color_order]})
            registry.add(item["parent"], identity, row["id"])
        sheets(stage, rows)
        save(stage / "private_index.json", {"items": rows})
        save(stage / "physical_audit.json", {"queue_freeze_sha256": pin, "first_window_pin": first_pin,
             "candidates_checked": len(candidates), "accepted_by_band": dict(Counter(row["height_band"] for row in rows)),
             "excluded": exclusions, "identity_before": before, "identity_after": registry.snapshot_counts(),
             "historical_registry": historical, "received_jpeg_bytes": network_bytes,
             "qa_model_outcomes_accessed": False, "gpu_requests": 0})
        entry = source.review_tools.entry
        save(stage / "freeze.json", {"files": [*(entry(path, dest / path.relative_to(stage)) for path in sorted(stage.rglob("*"))
              if path.is_file()), entry(out / "freeze.json"), entry(Path(__file__).resolve())]})
        stage.rename(dest)
    return verify_freeze(dest)


def finalize(out, receipts):
    verify_freeze(out)
    dest = out / "admitted"
    if dest.exists():
        raise FileExistsError(f"Preserving the original field comparison manifest: {dest}")
    approvals, paths, decisions = [], set(), Counter()
    for folder in (out / "review", out / "reserve_review"):
        receipt = receipts / f"{folder.name}.json"
        if not folder.exists() and not receipt.is_file():
            continue
        if not receipt.is_file():
            raise ValueError(f"Blind review receipt is missing for physically staged {folder}")
        verify_freeze(folder)
        chosen = source.review_tools.load_decisions(receipt, folder)
        known_rows = read(folder / "private_index.json")["items"]
        if chosen.keys() != {row["blind_id"] for row in known_rows}:
            raise ValueError("Every downloaded and reviewed pair in the admitted window needs a verdict")
        paths.update({receipt, folder / "freeze.json"})
        for row in known_rows:
            verdict = chosen[row["blind_id"]]
            decisions[verdict["decision"]] += 1
            if verdict["decision"] == "accept" and verdict.get("answer_tag") == row["blind_target_tag"]:
                approvals.append({**row, "review": verdict, "review_bundle": folder.name})
            elif verdict["decision"] == "accept":
                decisions["accepted_but_selected_non_target"] += 1
    counts = Counter(row["height_band"] for row in approvals)
    selection = next((quotas for quotas in (TARGETS, FALLBACK) if all(counts[k] >= quotas[k] for k in quotas)), None)
    if selection is None:
        raise ValueError(f"The visually confirmed field-pair quotas cannot be satisfied: {dict(counts)}")
    ranked = sorted(approvals, key=lambda row: (row["height_band"], row["field_selection_rank"]))
    selected = [row for band, count in selection.items() for row in [x for x in ranked if x["height_band"] == band][:count]]
    if len(selected) != len({row["parent"] for row in selected}):
        raise ValueError("Final field comparisons must have unique parents")
    with TemporaryDirectory(dir=out, prefix=".field-admitted-") as scratch:
        stage = Path(scratch) / "admitted"
        stage.mkdir()
        for row in selected:
            folder = out / row["review_bundle"]
            image_dir = Path(row["raw"]["path"]).parent
            shutil.copytree(folder / image_dir, stage / image_dir)
            for view in [row["raw"], *(view for arm in row["arms"].values() for view in arm["views"])]:
                full = stage / view["path"]
                if sha(full) != view["sha256"] or sha(folder / view["path"]) != view["sha256"]:
                    raise ValueError(f"The frozen visual input changed: {full}")
        save(stage / "manifest.json", {"schema": 1, "scope": "Fresh ST-VQA original questions with blind-matched physical fields",
             "target_by_band": selection, "qualified_review_by_band": dict(counts), "review_decisions": dict(decisions),
             "qa_model_outcomes_accessed": False, "gpu_requests": 0, "items": selected})
        entry = source.review_tools.entry
        files = [entry(path) for path in sorted(paths | {out / "freeze.json", Path(__file__).resolve()})]
        files.extend(entry(path, dest / path.relative_to(stage)) for path in sorted(stage.rglob("*")) if path.is_file())
        save(stage / "freeze.json", {"files": files})
        stage.rename(dest)
    return verify_freeze(dest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for name in ("queue", "review", "finalize"):
        stage_parser = commands.add_parser(name)
        stage_parser.add_argument("--output", type=Path, default=OUTPUT)
        if name == "review":
            stage_parser.add_argument("--reserve", action="store_true")
        elif name == "finalize":
            stage_parser.add_argument("--receipts", type=Path, required=True)
    args = parser.parse_args()
    location = args.output.resolve()
    if args.stage == "queue":
        print(queue(location), flush=True)
    elif args.stage == "review":
        print(review(location, args.reserve), flush=True)
    else:
        print(finalize(location, args.receipts.resolve(strict=True)), flush=True)
