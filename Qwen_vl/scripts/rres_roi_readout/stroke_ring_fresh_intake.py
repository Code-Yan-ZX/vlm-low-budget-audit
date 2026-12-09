"""Stage the first forty fresh ST-VQA ring candidates for blind source review."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from shutil import copy2

import numpy as np
from PIL import Image

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import stroke_ring_fresh as fresh


OUTPUT = fresh.ROOT / "cpu_stroke_ring_fresh_pilot_20261202"
WINDOWS = {"h06_09": 24, "h09_12": 16}
STAGE = fresh.stage
SHARED = STAGE.shared
TOOLS = STAGE.REVIEW
GEOMETRY = fresh.actual.previous
OCR = fresh.ocr
MODEL = fresh.READER / "en_PP-OCRv4_rec_mobile.onnx"


def seal():
    reserve_pin = verify_freeze(fresh.OUTPUT)
    reserve = read(fresh.OUTPUT / "unopened_reserve.json")
    occupied, exposure_paths = fresh.physical_exposure()
    ledgers = {}
    for path in sorted(fresh.ROOT.rglob("requests.jsonl")):
        with path.open(encoding="utf-8") as source:
            parents = {p for line in source if line.strip() and (p := STAGE.parent_id(json.loads(line)))}
        occupied.update(parents)
        if parents:
            ledgers[str(path)] = {"sha256": sha(path), "parent_count": len(parents)}
    selection = {band: [row for row in reserve["ordered_candidates"][band] if row["parent"] not in occupied][:count]
                 for band, count in WINDOWS.items()}
    if {band: len(rows) for band, rows in selection.items()} != WINDOWS:
        raise ValueError("The fixed pilot windows are incomplete")
    chosen = [row["parent"] for rows in selection.values() for row in rows]
    if len(chosen) != len(set(chosen)) or set(chosen) & occupied:
        raise ValueError("Selected source parents must be unique and absent from documented past exposure")
    OUTPUT.mkdir(exist_ok=False)
    snapshot = Path(copy2(__file__, OUTPUT / Path(__file__).name))
    protocol = {"source_reserve_freeze_sha256": reserve_pin, "window_counts": WINDOWS, "windows": selection,
                "selection_rule": "First eligible geometry ranks after current prior-parent exclusions. No replacements.",
                "sealed_before_source_download": True, "published_prior_request_ledgers": ledgers,
                "excluded_parents": sorted(occupied), "layout": "112x112 matched native-budget context/source crops from the frozen geometry shortlist",
                "primary_ocr": "PP-OCRv4 on the projected tight annotated word box",
                "secondary_ocr": "Same recognizer with the fixed four-pixel guard rectangle",
                "ocr_scoring": "NFKC, casefold and collapse whitespace for exact equality to metadata reference",
                "visual_referent_review": "Pending separately blinded original-photo referent review",
                "vlm_requests": 0, "training": False}
    intake = OUTPUT / "intake.json"
    save(intake, protocol)
    pins = {snapshot, intake, fresh.OUTPUT / "freeze.json", fresh.OUTPUT / "unopened_reserve.json",
            fresh.METADATA, fresh.METADATA.parent / "freeze.json", *exposure_paths, *(Path(path) for path in ledgers)}
    save(OUTPUT / "intake_freeze.json", {"files": [TOOLS.entry(path) for path in sorted(pins)]})
    print("intake frozen", STAGE.verify_intake(OUTPUT), WINDOWS, flush=True)


def historical_registry(excluded):
    registry, receipts = SHARED.geometry_tools.historical_registry()
    paths = dict(STAGE.exposure_rows())
    for wave in fresh.LOCKED_WAVES:
        STAGE.verify_receipt(wave / "physical_freeze.json")
        for path in wave.glob("review/*/physical_audit.json"):
            paths[path] = read(path)["attempts"]
    required = {"image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256", "dhash64", "image_size"}
    for path, rows in sorted(paths.items()):
        for row in rows:
            STAGE.known.index_row(registry, row, {}, str(path))
            identity = row.get("identity")
            if (parent := STAGE.parent_id(row)) and isinstance(identity, dict) and required <= identity.keys():
                registry.add(parent, identity, str(path))
    registry.parents.update(excluded)
    return registry, receipts, {str(path): sha(path) for path in sorted(paths)}


def save_png(path, image, grid, role):
    image.save(path)
    return {"path": str(path), "wh": list(image.size), "sha256": sha(path), "rgb_sha256": GEOMETRY.rgb_sha(image),
            "grid": grid, "requested_pixels": image.width * image.height, "role": role}


def render_case(item, selection, payload, identity, renderer, reader):
    layout = selection["layout"]
    with Image.open(BytesIO(payload)) as jpeg:
        orientation = jpeg.getexif().get(274, 1)
        original = jpeg.convert("RGB")
    rows, cols = item["context_grid_hw"]
    allocation = renderer.context_grid(item["geometry"]["A_grid"])
    if (allocation is None or allocation[:2] != (item["context_slack"], item["context_aspect_distortion"])
            or allocation[3:] != (rows, cols)):
        raise ValueError(f"Stock context allocation differs from the frozen metadata at {item['id']}")
    context_wh = (cols * 28, rows * 28)
    fit = renderer.fitted_size(*original.size, context_wh)
    context, origin = renderer.canvas(original, context_wh, fit)
    low_box = [value * fit[index % 2] / original.size[index % 2] + origin[index % 2]
               for index, value in enumerate(layout["source_box"])]
    crops = {fresh.ARM_LOW: GEOMETRY.paste_crop(context, layout["fit_wh"], layout["origin_xy"], low_box),
             fresh.ARM_SOURCE: GEOMETRY.paste_crop(original, layout["fit_wh"], layout["origin_xy"], layout["source_box"])}
    masks = np.any(np.asarray(crops[fresh.ARM_LOW]) != np.asarray(crops[fresh.ARM_SOURCE]), axis=2)
    core = int(GEOMETRY.raster_values(masks, layout["target_xyxy"]).sum())
    inside = int(GEOMETRY.raster_values(masks, layout["expanded_target_xyxy"]).sum())
    changed = {"core": core, "annulus": inside - core, "far": int(masks.sum()) - inside}
    blind_id = "SR-" + TOOLS.rank("stroke-ring-fresh-intake-wave1", item["parent"])[:10].upper()
    raw_rel = Path("raw") / f"{blind_id}.jpg"
    raw_path = OUTPUT / "review" / raw_rel
    raw_path.write_bytes(payload)
    destination = OUTPUT / "rasters" / blind_id
    destination.mkdir()
    common = save_png(destination / "whole_context.png", context, [1, rows * 2, cols * 2], "whole_context")
    views = {arm: save_png(destination / f"{arm}.png", crop, [1, 8, 8],
                           "roi_from_context" if arm == fresh.ARM_LOW else "roi_from_original") for arm, crop in crops.items()}
    arms = {arm: renderer.arm([common, view]) for arm, view in views.items()}
    exact_k = rows * cols + 16
    native_k = item["geometry"]["A_grid"][1] * item["geometry"]["A_grid"][2] // 4
    if any(arm["actual_visual_k"] != exact_k for arm in arms.values()) or native_k - exact_k != item["context_slack"]:
        raise ValueError(f"The matched receiver budget changed for {item['id']}")
    regions = {"tight": layout["target_xyxy"], "guard4": layout["expanded_target_xyxy"]}
    reference = OCR.normalize(item["gold"])
    readings = {key: {arm: OCR.transcribe(*reader, image.crop(box)) for arm, image in crops.items()}
                for key, box in regions.items()}
    groups = {key: ({(True, True): "both", (True, False): "source_only", (False, True): "low_only", (False, False): "neither"}
                    [tuple(pair[arm]["normalized_text"] == reference for arm in (fresh.ARM_SOURCE, fresh.ARM_LOW))])
              for key, pair in readings.items()}
    return {**selection, "question": item["question"], "prompt": item["prompt"], "gold": item["gold"],
            "ocr_bbox_xywh": item["ocr_bbox_xywh"], "glyph_height_native": item["glyph_height_native"], "blind_id": blind_id,
            "raw_rel": str(raw_rel), "raw": {"path": str(raw_path), "sha256": sha(raw_path), "wh": list(original.size),
                                             "rgb_sha256": GEOMETRY.rgb_sha(original), "exif_orientation": orientation},
            "source_dhash64": identity["dhash64"], "native_visual_k": native_k, "matched_visual_k": exact_k,
            "arms": arms, "context_fit_wh": fit, "context_origin_xy": origin, "low_context_crop_box": low_box,
            "changed_pixels": changed, "regions": regions, "ocr_readings": readings, "ocr_groups": groups,
            "ring_has_changed_pixels_in_all_three_regions": min(changed.values()) > 0}


def materialize():
    intake_pin = STAGE.verify_intake(OUTPUT)
    intake = read(OUTPUT / "intake.json")
    if sha(MODEL) != OCR.MODEL_SHA:
        raise ValueError("The historical PP-OCRv4 recognizer changed")
    metadata = {row["id"]: row for row in read(fresh.METADATA)["items"]}
    plan = [(band, selection, metadata[selection["id"]]) for band, rows in intake["windows"].items() for selection in rows]
    registry, history, fingerprints = historical_registry(intake["excluded_parents"])
    before = registry.snapshot_counts()
    renderer = TOOLS.frozen_renderer()
    reader = fresh.reading.recognizer(MODEL)
    (OUTPUT / "review" / "raw").mkdir(parents=True)
    (OUTPUT / "rasters").mkdir()
    rows, attempts = [], []
    with ThreadPoolExecutor(max_workers=SHARED.PARALLEL) as pool:
        pending = [pool.submit(SHARED.source_image, item) for _, _, item in plan]
        for (band, selection, item), request in zip(plan, pending, strict=True):
            payload, receipt = request.result()
            audit = {key: item[key] for key in ("parent", "id", "height_band")}
            audit.update(reserve_rank=selection["reserve_rank"], official_response=receipt)
            attempts.append(audit)
            if payload is None:
                audit["rejected"] = "official_transport_failure"
                continue
            try:
                identity = STAGE.pilot.visual_identity(payload)
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                audit.update(rejected="image_decode_failed", detail=str(error))
                continue
            audit["identity"] = identity
            if duplicate := registry.reason(item["parent"], identity):
                audit["rejected"] = duplicate
                if duplicate == "dhash":
                    audit["near_duplicate_witness"] = registry.near.match(identity["dhash64"], identity["image_size"])
                continue
            registry.add(item["parent"], identity, item["id"])
            if identity["image_format"] != "JPEG" or identity["image_size"] != item["source_wh"]:
                audit["rejected"] = "official_annotation_frame_mismatch"
                continue
            if item["parent"] != selection["parent"] or item["height_band"] != band or identity["image_sha256"] != receipt["encoded_sha256"]:
                raise ValueError(f"Selection or official identity changed at {item['id']}")
            row = render_case(item, selection, payload, identity, renderer, reader)
            audit["blind_id"] = row["blind_id"]
            rows.append({**row, "height_band": band})
    TOOLS.contact_sheets(OUTPUT / "review", rows)
    review = OUTPUT / "review"
    save(review / "freeze.json", {"files": [TOOLS.entry(path) for path in sorted(review.rglob("*")) if path.is_file()]})
    save(OUTPUT / "physical_audit.json", {"intake_freeze_sha256": intake_pin, "attempts": attempts, "registry_before": before,
         "registry_after": registry.snapshot_counts(), "registry_history": history, "supplemental_history_sha256": fingerprints,
         "rejections": Counter(row["rejected"] for row in attempts if "rejected" in row), "vlm_requests": 0})
    counts = {band: {key: Counter(row["ocr_groups"][key] for row in rows if row["height_band"] == band)
                     for key in ("tight", "guard4")} for band in WINDOWS}
    save(OUTPUT / "private_index.json", {"items": rows, "ocr_counts_by_band": counts, "n_attempted": len(attempts),
         "n_rendered": len(rows), "n_nonzero_three_regions": sum(row["ring_has_changed_pixels_in_all_three_regions"] for row in rows),
         "outcome_exposure": "no project VLM QA recorded; sampled from frozen rank order before image bodies",
         "ocr_provider": "CPUExecutionProvider", "ocr_model_sha256": OCR.MODEL_SHA,
         "blind_referent_review_status": "pending", "frozen_assay_enrollment": False, "vlm_requests": 0, "training": False})
    pins = {path for path in OUTPUT.rglob("*") if path.is_file()}
    pins.update({MODEL, TOOLS.RENDERER, Path(fresh.__file__), Path(GEOMETRY.__file__), Path(SHARED.__file__),
                 Path(STAGE.__file__), Path(TOOLS.__file__), Path(STAGE.known.__file__),
                 Path(SHARED.geometry_tools.__file__), Path(OCR.__file__), Path(fresh.reading.__file__)})
    save(OUTPUT / "freeze.json", {"files": [TOOLS.entry(path) for path in sorted(pins)]})
    print("CPU pilot frozen", verify_freeze(OUTPUT), "rendered", len(rows), "of", len(attempts), counts, flush=True)


if __name__ == "__main__":
    seal()
    materialize()
