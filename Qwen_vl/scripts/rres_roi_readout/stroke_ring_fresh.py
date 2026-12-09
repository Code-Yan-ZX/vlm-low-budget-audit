"""Audit outcome-free ST-VQA supply and screen stored, unanswered photos on CPU."""

from collections import Counter
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import low_crop_stability_replay as reading
from scripts.rres_roi_readout import stroke_actual_transfer_prepare as actual
from scripts.rres_roi_readout import stroke_stvqa_reserve as reserve
from scripts.rres_roi_readout import stroke_stvqa_transfer_stage as stage
from scripts.rres_roi_readout import stvqa_receiver_ocr_witness as ocr


ROOT = actual.ROOT
OUTPUT = ROOT / "cpu_stroke_ring_fresh_supply_20261202"
METADATA = stage.SOURCE
STAGED = ROOT / "cpu_stroke_stvqa_transfer_final_20261202"
RECIPROCAL = ROOT / "cpu_stroke_actual_transfer_final_20261202"
READER = ROOT / "cpu_stvqa_receiver_ocr_witness_20261202"
LOCKED_WAVES = (stage.OUTPUT, stage.EXTENSION, stage.TARGETED)
PRIOR_RECEIVER = ROOT / "cpu_stvqa_receiver_confirm_20261202/enrollment_queue.json"
ARM_LOW, ARM_SOURCE = "context_lowcrop", "context_sourcecrop"
RING_RADIUS = 4
MATERIALIZED_STATE = "materialized_and_blind-reviewed; excluded from all inventoried QA ledgers"


def ledger_parents():
    """Index attempt identities, including failed and partially completed inference."""
    ledgers = sorted(path for path in ROOT.glob("*/requests.jsonl")
                     if "stvqa" in path.parent.name or "stroke_actual_transfer" in path.parent.name)
    parents = set()
    audit = {}
    for path in ledgers:
        selected = set()
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if parent := stage.parent_id(row):
                    selected.add(parent)
        parents.update(selected)
        audit[str(path)] = len(selected)
    return parents, audit, ledgers


def physical_exposure():
    appearances = list(stage.exposure_rows())
    parents = {parent for _, rows in appearances for row in rows if (parent := stage.parent_id(row))}
    inputs = {path for path, _ in appearances}
    for wave in LOCKED_WAVES:
        stage.verify_intake(wave)
        intake = read(wave / "intake.json")
        inputs.update({wave / "intake.json", wave / "intake_freeze.json"})
        parents.update(row["parent"] for rows in intake["intake"].values() for row in rows)
        parents.update(intake["prior_excluded_parents"])
    previous = read(PRIOR_RECEIVER)
    parents.update(row["parent"] for band, rows in previous["fixed_order_per_band"].items()
                   for row in rows[:previous["review_caps"][band] + stage.shared.PARALLEL])
    inputs.add(PRIOR_RECEIVER)
    for wave in LOCKED_WAVES:
        # Preserve actual byte, RGB and dHash evidence for fetched parents rejected by old dose screens.
        stage.verify_receipt(wave / "physical_freeze.json")
        inputs.add(wave / "physical_freeze.json")
        inputs.update(wave.glob("review/*/physical_audit.json"))
    return parents, inputs


def layout_for(item, coco):
    """Choose the first fixed layout containing a full 4-pixel target annulus."""
    geometry = actual.previous
    frame = tuple(item["source_wh"])
    coco_id = str(item["coco_id"])
    record = coco["imgs"][coco_id]
    annotation = coco["anns"][str(item["ocr_annotation_id"])]
    ids = [str(key) for key in coco["imgToAnns"][coco_id]]
    if frame != (record["width"], record["height"]) or str(annotation["id"]) not in ids:
        raise ValueError(f"Publisher word or frame changed at {item['id']}")
    word = geometry.box_from_xywh(annotation["bbox"])
    others = [coco["anns"][key] for key in ids if key != str(annotation["id"])]
    for extent in actual.STRICT_SHAPES:
        for offset in actual.LAYOUTS:
            source_box = actual.physical_box(word, frame, offset, extent)
            size = (source_box[2] - source_box[0], source_box[3] - source_box[1])
            scale = geometry.SIDE / max(size)
            fit = tuple(max(1, round(side * scale)) for side in size)
            origin = tuple((geometry.SIDE - side) // 2 for side in fit)
            bounds = (*origin, origin[0] + fit[0], origin[1] + fit[1])
            projected = geometry.project_box(word, source_box, fit, origin)
            short_side = min(projected[2] - projected[0], projected[3] - projected[1])
            if short_side < actual.MIN_PROJECTED_SIDE:
                continue
            target = geometry.integer_box(projected)
            ring = geometry.integer_box(projected, margin=RING_RADIUS)
            if geometry.clip_box(ring, bounds) != ring or ring == bounds:
                continue
            _, protected = geometry.protected_mask(others, source_box, fit, origin, bounds)
            if any(geometry.intersection_area(ring, row["protected_roi_xyxy"]) for row in protected):
                continue
            return {"source_box": source_box, "fit_wh": fit, "origin_xy": origin, "content_bounds_xyxy": bounds,
                    "target_xyxy": target, "expanded_target_xyxy": ring, "offset_word_wh": offset,
                    "extent_word_wh": extent, "projected_neighbors": protected, "short_side_px": short_side}
    return None


def roster(coco, occupied, hashes):
    pin = verify_freeze(reserve.OUTPUT)
    metadata_pin = verify_freeze(METADATA.parent)
    archive = reserve.OUTPUT / "report.json"
    source = read(archive)
    if source["source_metadata_freeze_sha256"] != metadata_pin:
        raise ValueError("The source metadata is outside its original reserve freeze")
    indexed = {row["id"]: row for row in read(METADATA)["items"]}
    result, counts, included = {}, {}, set()
    for band in actual.BANDS:
        counts[band] = Counter()
        result[band] = []
        for rank, row in enumerate(source["ordered_metadata_reserve"][band], 1):
            item = indexed[row["id"]]
            if item["parent"] != row["parent"] or item["height_band"] != band:
                raise ValueError(f"Frozen reserve differs from publisher metadata for {row['id']}")
            if row["parent"] in occupied:
                counts[band]["prior_exposure"] += 1
                continue
            if (layout := layout_for(item, coco)) is None:
                counts[band]["geometry_rejected"] += 1
                continue
            if row["parent"] in included:
                raise ValueError(f"Parent occurs twice in ring reserve: {row['parent']}")
            included.add(row["parent"])
            counts[band]["geometry_qualified"] += 1
            result[band].append({**row, "reserve_rank": rank, "layout": layout,
                                 "source_file_name": item["source_file_name"], "source_url": item["source_url"],
                                 "source_wh": item["source_wh"], "ocr_annotation_id": item["ocr_annotation_id"]})
    hashes.update({METADATA, METADATA.parent / "freeze.json", archive, reserve.OUTPUT / "freeze.json"})
    return {"scope": "Source-unopened reserve by recorded exposure. Metadata-only ring qualification.",
            "source_metadata_freeze_sha256": metadata_pin, "reserve_freeze_sha256": pin,
            "counts_by_band": counts, "ordered_candidates": result, "excluded_parents": sorted(occupied),
            "source_photo_accesses": 0, "vlm_requests": 0,
            "remaining_before_enrollment": ["official source retrieval", "byte, RGB and dHash recheck", "blind question/word referent review", "frozen OCR stratification"]}


def screen_stored(coco, qa_parents, opened):
    pin = verify_freeze(STAGED)
    previous = read(STAGED / "manifest.json")
    if previous["outcome_exposure"] != "previously_unanswered_in_project":
        raise ValueError("Expected a verified pre-QA source archive")
    tested = {row["parent"] for row in read(RECIPROCAL / "manifest.json")["items"]}
    if not tested <= qa_parents:
        raise ValueError("The expected previously run comparison is absent from the inventoried ledgers")
    model = READER / "en_PP-OCRv4_rec_mobile.onnx"
    if sha(model) != ocr.MODEL_SHA:
        raise ValueError("The pinned independent OCR recognizer changed")
    reader = reading.recognizer(model)
    dependencies = {Path(row["path"]): row["sha256"] for row in read(STAGED / "freeze.json")["files"]}
    attempts, predictions, counts = [], [], Counter()
    for item in previous["items"]:
        case = {key: item[key] for key in ("id", "parent", "height_band")}
        if item["parent"] in qa_parents or item["parent"] in tested:
            attempts.append({**case, "excluded": "prior VLM attempt"})
            continue
        if item["source_box_review"]["decision"] != "accept":
            raise ValueError(f"Expected previously blind-accepted input at {item['id']}")
        if (layout := layout_for(item, coco)) is None:
            attempts.append({**case, "excluded": "ring geometry"})
            continue
        raw = actual.frozen_spec(item["raw"], STAGED / "manifest.json", dependencies)
        source_arm = item["arms"][ARM_SOURCE]
        if source_arm["views"][0] != item["arms"][ARM_LOW]["views"][0]:
            raise ValueError(f"Low and original image contexts differ at {item['id']}")
        context = actual.frozen_spec(source_arm["views"][0], STAGED / "manifest.json", dependencies)
        opened.update({Path(raw["path"]), Path(context["path"])})
        original, low_context = (actual.previous.read_rgb(view) for view in (raw, context))
        geom = item["crop_status"]
        source_box = layout["source_box"]
        low_box = tuple(value * geom["context_fit_wh"][i % 2] / original.size[i % 2]
                        + geom["context_origin_xy"][i % 2] for i, value in enumerate(source_box))
        renders = {ARM_LOW: actual.previous.paste_crop(low_context, layout["fit_wh"], layout["origin_xy"], low_box),
                   ARM_SOURCE: actual.previous.paste_crop(original, layout["fit_wh"], layout["origin_xy"], source_box)}
        difference = np.any(np.asarray(renders[ARM_SOURCE]) != np.asarray(renders[ARM_LOW]), axis=2)
        x1, y1, x2, y2 = layout["expanded_target_xyxy"]
        near = actual.previous.raster_values(difference, layout["expanded_target_xyxy"]).sum()
        core = actual.previous.raster_values(difference, layout["target_xyxy"]).sum()
        changed = {"core": int(core), "annulus": int(near - core), "far": int(difference.sum() - near)}
        if min(changed.values()) == 0:
            attempts.append({**case, "excluded": "RGB-identical region", "changed": changed})
            continue
        # These are CPU recognizer observations on frozen rasters, and precede any VLM evaluation.
        regions = {"tight": layout["target_xyxy"], "guard4": [x1, y1, x2, y2]}
        readings = {key: {arm: ocr.transcribe(*reader, raster.crop(rect)) for arm, raster in renders.items()}
                    for key, rect in regions.items()}
        gold = ocr.normalize(item["gold"])
        exact = {key: {arm: value["normalized_text"] == gold for arm, value in pair.items()}
                 for key, pair in readings.items()}
        group = {region: ("both" if pair[ARM_SOURCE] and pair[ARM_LOW] else "source_only" if pair[ARM_SOURCE]
                          else "low_only" if pair[ARM_LOW] else "neither") for region, pair in exact.items()}
        counts[(item["height_band"], group["tight"])] += 1
        predictions.append({**case, "layout": layout, "low_context_crop_box": low_box,
                            "source_sha256": raw["sha256"], "source_rgb_sha256": raw["rgb_sha256"],
                            "source_dhash64": item["source_dhash64"],
                            "crop_rgb_sha256": {arm: actual.previous.rgb_sha(image) for arm, image in renders.items()},
                            "regions": regions, "changed_pixels": changed, "reference": item["gold"],
                            "readings": readings, "exact": exact, "groups": group})
    opened.update({STAGED / "manifest.json", STAGED / "freeze.json", RECIPROCAL / "manifest.json",
                   RECIPROCAL / "freeze.json", model, Path(ocr.__file__), Path(reading.__file__)})
    return {"scope": MATERIALIZED_STATE, "source_archive_freeze_sha256": pin, "attempts": attempts,
            "source_archive_parents": len(previous["items"]), "ocr_regions": ["tight", "guard4"],
            "ocr_provider": "CPUExecutionProvider", "ocr_answer_evaluations": 4 * len(predictions),
            "vlm_requests": 0, "new_source_fetches": 0, "group_counts_by_band": {
                band: {group: n for (candidate_band, group), n in counts.items() if band == candidate_band}
                for band in actual.BANDS}, "rows": predictions}


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Preserving existing ring input audit {OUTPUT}")
    if sha(actual.ANNOTATIONS) != actual.ANNOTATION_SHA:
        raise ValueError("Expected the pinned COCO-Text annotations")
    verify_freeze(RECIPROCAL)
    with ZipFile(actual.ANNOTATIONS) as archive:
        coco = json.loads(archive.read("cocotext.v2.json"))
    qa, ledger_counts, ledgers = ledger_parents()
    occupied, inputs = physical_exposure()
    inputs.update({actual.ANNOTATIONS, Path(actual.__file__), Path(actual.previous.__file__), Path(stage.__file__), *ledgers})
    untouched = roster(coco, occupied | qa, inputs)
    stored = screen_stored(coco, qa, inputs)
    with TemporaryDirectory(dir=OUTPUT.parent, prefix=".stroke-ring-fresh-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        copy2(__file__, bundle / Path(__file__).name)
        save(bundle / "unopened_reserve.json", untouched)
        save(bundle / "materialized_ocr.json", {"registered_qa_parent_count": len(qa), "ledger_parent_counts": ledger_counts, **stored})
        pins = [dict(ocr.bind(path), path=str(OUTPUT / path.name)) for path in sorted(bundle.iterdir())]
        save(bundle / "freeze.json", {"files": [*pins, *(ocr.bind(path) for path in sorted(inputs))]})
        bundle.rename(OUTPUT)
    print(untouched["counts_by_band"], stored["group_counts_by_band"], verify_freeze(OUTPUT), flush=True)


if __name__ == "__main__":
    main()
