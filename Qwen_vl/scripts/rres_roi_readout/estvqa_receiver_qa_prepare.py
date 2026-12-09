"""Bind the four-arm QA inputs for the frozen, OCR-untriggered EST-VQA cohort."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import ceil, prod
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import sys

from scripts.rres_crop_probe.inputs import dimensions
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout.operational_worker import ARMS, inside


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
SOURCE = ROOT / "cpu_estvqa_receiver_pregate_20261202"
OCR = ROOT / "cpu_estvqa_receiver_ocr_pregate_20261202"
OUTPUT = ROOT / "cpu_estvqa_receiver_qa_20261202"
ORIGINAL = {
    "source_freeze": "a39d0cfca2b9811baca6e9ffc6cdd8a16ccae16523dca0cfadcf8ea968a946d2",
    "official_join": "2c15c8bfe5d55b0c5a59ae104ba3e1ff6d08f17e30d5c0ca63ab396e452b0dcb",
    "ocr_freeze": "08152b971c24292ca1843227a6817f5f4d5d1ece49d07528ee13b8550a7499a6",
    "predictions": "dd95aff5a4f15075177ab3825ad7cd21c2105ee498ba02b8cf505d5f15c9ec08",
    "review_receipt": "ba48171a3eeb24b3ed1297d11099754a964020c6524bc72f5937c79cff618486",
}
SOURCE_KIND = "ESTVQA_TEST_K196_OCR_UNTRIGGERED"
STUDY = "estvqa_receiver_qa_20261202"
PROMPT_SUFFIX = "\nAnswer the question using a single word or phrase."
NATIVE_REQUEST = 196
UNIFORM_REQUEST = ceil(1.18 * NATIVE_REQUEST)
COUNTS = {"gate": 8, "qa": 64, "timing": 64}
BANDS = {"6–9": 6, "9–12": 10}


def by_identity(rows, field):
    index = {row[field]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate frozen cohort identity in {field}")
    return index


def rank_ids(items, category):
    return sorted((item["id"] for item in items), key=lambda uid: sha256(
        f"rres-estvqa-receiver-qa-20261202/{category}/{uid}".encode()).digest())


def panel_ids(items):
    groups = [[item for item in items if item["height_band"] == band] for band in BANDS]
    return ([rank_ids(group, "gate")[0] for group in groups],
            [uid for group in groups for uid in rank_ids(group, "timing")[:4]])


def cohort():
    freeze = {
        "source_freeze": verify_freeze(SOURCE), "ocr_freeze": verify_freeze(OCR),
        "official_join": sha(SOURCE / "private_download.json"),
        "predictions": sha(OCR / "predictions.json"), "review_receipt": sha(OCR / "review_receipt.json"),
    }
    if freeze != ORIGINAL:
        raise ValueError("Original EST-VQA images, blind review, or OCR threshold outcomes have changed")
    projected = read(OCR / "reviewed_crop_inputs.json")
    predictions = read(OCR / "predictions.json")
    official = read(SOURCE / "private_download.json")
    private = by_identity(read(SOURCE / "private_manifest.json")["items"], "id")
    decisions = by_identity(read(OCR / "review_receipt.json")["items"], "blind_id")
    registered = by_identity(official["items"], "question_id")
    preflight = by_identity(predictions["requests"], "id")
    rows = projected["rows"]
    if (Counter(row["height_band"] for row in rows) != BANDS
            or len({row["parent"] for row in rows}) != len(rows)
            or set(preflight) != set(by_identity(rows, "id"))
            or {row["blind_id"] for row in rows} != {key for key, row in decisions.items() if row["decision"] == "accept"}
            or projected["source_freeze_sha256"] != freeze["source_freeze"]
            or projected["review_receipt_sha256"] != freeze["review_receipt"]
            or predictions["projected_inputs_sha256"] != sha(OCR / "reviewed_crop_inputs.json")
            or any(predictions[key] is not False for key in ("reference_answers_accessed", "qwen_outcomes_accessed"))
            or predictions["gpu_requests"] != 0 or predictions["recognizer_requests"] != 2 * len(rows)
            or official["budget_requested_k"] != projected["requested_native_k"]
            or projected["requested_native_k"] != NATIVE_REQUEST):
        raise ValueError("The entire frozen, outcome-blind EST-VQA cohort must be used")
    for row in rows:
        uid = row["id"]
        label = private[uid]
        source = registered[label["question_id"]]
        forecast = preflight[uid]
        decision = decisions[label["blind_id"]]
        if (any(row[field] != forecast[field] for field in ("id", "parent", "blind_id", "height_band", "rank"))
                or any(row[field] != label[field] for field in ("id", "parent", "blind_id", "rank"))
                or forecast["ocr_disagreement_group"] is not False
                or any(label[field] != source[field] for field in ("image", "question", "gold", "evidence", "raw"))
                or any(forecast["views"][key]["raster_rgb_sha256"] != row["views"][key]["rgb_sha256"]
                       or forecast["views"][key]["png_sha256"] != row["views"][key]["sha256"]
                       for key in ("low_112", "src_112"))
                or not all(isinstance(source[field], str) and source[field].strip() for field in ("question", "gold"))):
            raise ValueError(f"The official question or frozen OCR group differs for {uid}")
        yield row, label, decision, official["official_annotation_sha256"]


def checked_copy(root, spec, stage, path):
    original = inside(root, spec["path"])
    if sha(original) != spec["sha256"]:
        raise ValueError(f"The pinned source asset changed: {original}")
    copyfile(original, stage / path)
    return {**spec, "path": str(path)}


def view(spec, grid, requested, role):
    if spec["wh"] != list(dimensions(grid)):
        raise ValueError("The raster differs from its registered visual grid")
    return {**spec, "grid": grid, "requested_pixels": requested, "role": role}


def assemble_arms(views):
    arms = {}
    for arm, rasters in zip(ARMS, views, strict=True):
        grids = [raster["grid"] for raster in rasters]
        packed = sum(prod(grid) for grid in grids)
        arms[arm] = {"views": rasters, "grid_thw": grids, "image_slots": len(rasters),
                     "actual_visual_k": packed // 4, "packed_vision_rows": packed}
    return arms


def build_item(stage, row, label, decision, fetch_image, smart_resize):
    uid, geometry = row["id"], row["geometry"]
    folder = Path("images") / uid
    (stage / folder).mkdir(parents=True)
    raw = checked_copy(SOURCE, label["raw"], stage, folder / "source.jpg")
    native_controls = []
    for name, requested in (("native", NATIVE_REQUEST), ("uniform118", UNIFORM_REQUEST)):
        pixels = requested * 784
        raster = fetch_image({"image": "file://" + str(stage / raw["path"]),
                              "min_pixels": pixels, "max_pixels": pixels})
        h, w = smart_resize(raw["wh"][1], raw["wh"][0], factor=28, min_pixels=pixels, max_pixels=pixels)
        path = folder / f"{name}.png"
        if raster.mode != "RGB" or raster.size != (w, h):
            raise ValueError(f"The stock whole-image raster changed for {uid}/{name}")
        raster.save(stage / path)
        spec = {"path": str(path), "wh": list(raster.size), "sha256": sha(stage / path),
                "rgb_sha256": sha256(raster.tobytes()).hexdigest()}
        native_controls.append(view(spec, [1, h // 14, w // 14], pixels, f"whole_{name}"))
    native, uniform = native_controls
    context_grid, crop_grid = geometry["context_grid_thw"], geometry["crop_grid_thw"]
    views = {name: checked_copy(OCR, spec, stage, folder / f"{name}.png")
             for name, spec in row["views"].items()}
    context = view(views["shared_context"], context_grid, prod(views["shared_context"]["wh"]), "whole_context")
    low = view(views["low_112"], crop_grid, 112 * 112, "roi_from_context")
    source = view(views["src_112"], crop_grid, 112 * 112, "roi_from_original")
    arms = assemble_arms(([native], [uniform], [context, low], [context, source]))
    for arm, key in zip(ARMS[2:], ("low_112", "src_112"), strict=True):
        receipt = row["stock_cpu"][key]
        if (receipt["grid_thw"] != arms[arm]["grid_thw"]
                or receipt["packed_rows"] != arms[arm]["packed_vision_rows"]):
            raise ValueError(f"The frozen OCR processor receipt differs for {uid}/{arm}")
    registered = label["geometry_k196"]
    if (native["grid"] != geometry["native_grid_thw"] or crop_grid != [1, 8, 8]
            or arms[ARMS[0]]["actual_visual_k"] != registered["native_actual_k"]
            or arms[ARMS[1]]["actual_visual_k"] != registered["uniform118_actual_k"]
            or arms[ARMS[2]]["actual_visual_k"] != geometry["matched_total_k"]
            or geometry["native_slack"] != registered["context_plus_roi_slack"]):
        raise ValueError(f"Budget or frozen OCR receiving lattice changed for {uid}")
    crop_status = {key: geometry[key] for key in ("context_fit_wh", "context_origin_xy", "crop_fit_wh", "crop_origin_xy")}
    crop_status.update(source_box=geometry["original_source_box_xyxy"], context_box=geometry["context_source_box_xyxy"])
    return {"id": uid, "parent": row["parent"], "blind_id": row["blind_id"], "source_image_id": label["image"],
            "question_id": label["question_id"], "question": label["question"], "prompt": label["question"] + PROMPT_SUFFIX,
            "answers": [label["gold"]], "gold": label["gold"], "evidence": label["evidence"],
            "height_band": row["height_band"], "glyph_height_native": geometry["native_glyph_height_px"],
            "bbox_normalized_xyxy": label["crop_bbox_normalized_xyxy"], "ocr_bbox_xywh": label["ocr_bbox_xywh"],
            "source_box_review": decision, "ocr_disagreement_group": False,
            "topic_upsampled": True, "uniform_baseline_unconditional": True,
            "raw": raw, "arms": arms, "crop_status": crop_status, "ocr_pregate_stock_cpu": row["stock_cpu"]}


def binding(path, destination=None):
    return {"path": str(destination or path), "size": path.stat().st_size, "sha256": sha(path)}


def prepare(output):
    if output.exists():
        raise FileExistsError(f"Preserving original preparation at {output}")
    rows = list(cohort())
    sys.path.insert(0, str((UPSTREAM / ".runtime/python").resolve(strict=True)))
    from qwen_vl_utils.vision_process import fetch_image, smart_resize

    with TemporaryDirectory(prefix=".estvqa-receiver-qa-", dir=output.parent) as scratch:
        stage = Path(scratch)
        items = [build_item(stage, row, labels, review, fetch_image, smart_resize) for row, labels, review, _ in rows]
        manifest = stage / "manifest.json"
        save(manifest, {
            "study_kind": STUDY, "source_kind": SOURCE_KIND, "outcome_exposure": "previously_unanswered_in_project",
            "training": False, "selection": "all 16 accepted high-headroom parents from the outcome-blind external OCR pregate",
            "oracle_crop_box_given": True, "uniform_baseline_unconditional": True, "requested_native_k": NATIVE_REQUEST,
            "target_by_band": BANDS, "flagged": 0, "unflagged": len(items), "original": ORIGINAL,
            "official_annotation_sha256": rows[0][3], "review_receipt_sha256": ORIGINAL["review_receipt"], "items": items,
        })
        gates, timing = panel_ids(items)
        save(stage / "panel.json", {"manifest_sha256": sha(manifest), "independent": True, "counts": COUNTS,
             "gate_ids": gates, "timing_ids": timing, "timing_repeats": 2, "whole_plus18_policy": "unconditional",
             "target_by_band": BANDS, "native_budget_counts": dict(Counter(str(item["arms"]["native"]["actual_visual_k"])
                                                                          for item in items))})
        paths = (SOURCE / "freeze.json", SOURCE / "private_manifest.json", SOURCE / "private_download.json",
                 OCR / "freeze.json", OCR / "review_receipt.json", OCR / "reviewed_crop_inputs.json",
                 OCR / "predictions.json", Path(__file__).resolve())
        records = [binding(path) for path in paths]
        records.extend(binding(path, output / path.relative_to(stage))
                       for path in sorted(stage.rglob("*")) if path.is_file())
        save(stage / "freeze.json", {"files": records, "selection": "all accepted and OCR-untriggered", "gpu_requests": 0})
        stage.rename(output)
    print(f"Frozen {len(items)} EST-VQA parent images {verify_freeze(output)}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.output.resolve())


if __name__ == "__main__":
    main()
