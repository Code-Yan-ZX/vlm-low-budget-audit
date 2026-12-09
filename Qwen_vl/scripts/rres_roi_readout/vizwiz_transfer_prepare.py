"""Stage outcome-blind VizWiz JPEGs, review stimuli, and four fixed-budget views."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import URLError

from scripts.rres_natural_readout import data as pilot
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import operational_confirm_candidates as known
from scripts.rres_roi_readout import operational_confirm_prepare as review_tools
from scripts.rres_roi_readout import vizwiz_transfer_pregate as checks


OUTPUT = checks.METADATA.parent / "cpu_vizwiz_transfer_20261202"
TARGET = 64
WORKERS = 8
SOURCE_KIND = "independent_VizWiz_VQA_Grounding_TRAIN"
SUFFIX = "\nAnswer the question using a single word or phrase."


def read_source(row, preflight):
    witness = preflight.get(row["id"])
    if witness:
        path = checks.OUTPUT / witness["raw"]["path"]
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != witness["http"]["encoded_sha256"]:
            raise ValueError(f"The four-member preflight image changed: {row['id']}")
        return payload, {**witness["http"], "source": "reused_CRC_checked_pregate"}
    for attempt in range(2):
        try:
            payload, receipt = checks.download(row)
            return payload, {**receipt, "source": "publisher_exact_ranges", "attempts": attempt + 1}
        except (TimeoutError, URLError, OSError) as error:
            if attempt:
                return None, {"error": f"{type(error).__name__}: {error}"}
    raise AssertionError("Unreachable bounded source read")


def history():
    original = known.metadata_paths

    def older_paths():
        return [path for path in original() if checks.OUTPUT not in path.parents and OUTPUT not in path.parents]

    # Four CPU preflight JPEGs belong to this cohort. They are independently pinned above.
    with patch.object(known, "metadata_paths", older_paths):
        return checks.historical_registry()


def field_group(height):
    if height < 12:
        return "h00_12"
    if height < 24:
        return "h12_24"
    return "h24_plus"


def view_record(view, geometry, role):
    return {**view, "role": role, "grid": geometry["grid_thw"], "requested_pixels": geometry["requested_pixels"]}


def full_row(stage, item, receipt, rendered, info, renderer, fetch_image):
    def stock_view(name, role, source):
        geometry = item[source]
        requested = geometry["requested_pixels"]
        path = Path(rendered["raw"]["path"]).with_name(f"{name}.png")
        raster = fetch_image({"image": str(stage / rendered["raw"]["path"]),
                             "min_pixels": requested, "max_pixels": requested})
        grid = [1, raster.height // 14, raster.width // 14]
        if grid != geometry["grid_thw"] or raster.mode != "RGB":
            raise ValueError(f"The stock image processor produced a different grid: {item['id']}")
        raster.save(stage / path)
        return view_record({"path": str(path), "wh": list(raster.size), "sha256": sha(stage / path),
                            "rgb_sha256": sha256(raster.tobytes()).hexdigest()}, geometry, role)

    native = stock_view("native", "whole_native", "native")
    uniform = stock_view("uniform118", "whole_uniform118", "uniform118")
    context, low, source = (rendered["mockups"][key] for key in ("whole_context", "crop_low", "crop_source"))
    context_grid = item["matched_pair"]["context_grid_thw"]
    context = view_record(context, {"grid_thw": context_grid, "requested_pixels": math.prod(context["wh"])}, "whole_context")
    layout = {"grid_thw": [1, 8, 8], "requested_pixels": 112 * 112}
    low, source = view_record(low, layout, "roi_from_context"), view_record(source, layout, "roi_from_original")
    arms = {"native": renderer.arm([native]), "question_uniform118": renderer.arm([uniform]),
            "context_lowcrop": renderer.arm([context, low]), "context_sourcecrop": renderer.arm([context, source])}
    if (arms["context_lowcrop"]["actual_visual_k"] != arms["context_sourcecrop"]["actual_visual_k"]
            or arms["context_lowcrop"]["actual_visual_k"] > arms["native"]["actual_visual_k"]
            or arms["question_uniform118"]["actual_visual_k"] <= arms["native"]["actual_visual_k"]):
        raise ValueError(f"Four-arm budget identity failed: {item['id']}")
    context_fit = renderer.fitted_size(*rendered["raw"]["wh"], tuple(context["wh"]))
    context_origin = tuple((full - fitted) // 2 for full, fitted in zip(context["wh"], context_fit, strict=True))
    x0, y0, x1, y1 = rendered["source_box_xyxy"]
    crop_fit = renderer.fitted_size(x1 - x0, y1 - y0, (112, 112))
    crop_origin = tuple((112 - side) // 2 for side in crop_fit)
    bx0, by0, bx1, by1 = item["polygon_bounds_xyxy"]
    return {**item, "prompt": item["question"] + SUFFIX, "raw": rendered["raw"], "arms": arms,
            "blind_id": "VW-" + review_tools.rank("vizwiz-opaque", item["parent"])[:10].upper(),
            "raw_rel": rendered["raw"]["path"], "ocr_bbox_xywh": [bx0, by0, bx1 - bx0, by1 - by0],
            "topic_upsampled": True, "uniform_baseline_unconditional": True, "source_original_mode": info["image_mode"],
            "source_raster_sha256": info["pixel_sha256"], "source_dhash64": info["dhash64"], "http": receipt,
            "crop_status": {"source_box": rendered["source_box_xyxy"], "context_box": rendered["low_box_xyxy"],
                 "crop_fit_wh": crop_fit, "crop_origin_xy": crop_origin,
                 "context_fit_wh": context_fit, "context_origin_xy": context_origin,
                 "grid_aspect_distortion": item["matched_pair"]["context_aspect_distortion"], "crop_rgb_differs": True},
            "glyph_height_native": item["native_grounding_height_px"], "height_band": field_group(item["native_grounding_height_px"])}


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    review = out / "review"
    if review.exists():
        raise FileExistsError(f"Preserving the original review stage: {review}")
    metadata_pin = verify_freeze(checks.METADATA)
    preflight_pin = verify_freeze(checks.OUTPUT)
    manifest = checks.METADATA / "candidates.json"
    source = read(manifest)
    candidates = source["items"]
    if len(candidates) != 89 or [row["selection_rank"] for row in candidates] != list(range(1, 90)):
        raise ValueError("The entire source sequence differs from the registered fixed-rank roster")
    pregate = {row["id"]: row for row in read(checks.OUTPUT / "manifest.json")["items"]}
    save(out / "stage.json", {"stage": "downloading_outcome_blind_public_members", "gpu_requests": 0})
    with ThreadPoolExecutor(max_workers=WORKERS) as pool, TemporaryDirectory(dir=out, prefix=".vizwiz-review-") as scratch:
        stage = Path(scratch) / "review"
        stage.mkdir()
        bodies = [pool.submit(read_source, item, pregate) for item in candidates]
        registry, inherited = history()
        before = registry.snapshot_counts()
        renderer, functions = review_tools.frozen_renderer(), checks.load_functions()
        sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
        from qwen_vl_utils import fetch_image

        rows, misses = [], []
        for item, future in zip(candidates, bodies, strict=True):
            payload, report = future.result()
            if payload is None:
                misses.append({"rank": item["selection_rank"], "id": item["id"], "reason": report["error"]})
                continue
            identity = pilot.visual_identity(payload)
            reason = registry.reason(item["parent"], identity)
            if reason or identity["image_format"] != "JPEG" or identity["image_size"] != item["image_wh"]:
                misses.append({"rank": item["selection_rank"], "id": item["id"], "reason": reason or "official_frame_mismatch"})
                continue
            rendered = checks.mockups(stage, item, payload, renderer, functions)
            rows.append(full_row(stage, item, report, rendered, identity, renderer, fetch_image))
            registry.add(item["parent"], identity, item["id"])
            if item["selection_rank"] % 16 == 0:
                print(f"Verified stock and matched crop inputs through rank {item['selection_rank']}", flush=True)
        review_tools.contact_sheets(stage, rows)
        save(stage / "private_index.json", {"items": rows})
        save(stage / "physical_audit.json", {"candidate_manifest_sha256": sha(manifest), "candidate_freeze_sha256": metadata_pin,
             "four_rank_pregate_freeze_sha256": preflight_pin, "all_ranked_parents": len(candidates),
             "physically_eligible": len(rows), "excluded": misses, "before": before, "after": registry.snapshot_counts(),
             "historical_registry": inherited, "qa_model_outcomes_accessed": False, "gpu_requests": 0})
        paths = [review_tools.entry(path, review / path.relative_to(stage)) for path in sorted(stage.rglob("*")) if path.is_file()]
        paths.extend(review_tools.entry(path) for path in (manifest, checks.METADATA / "freeze.json", checks.OUTPUT / "freeze.json",
                     Path(__file__).resolve(), Path(checks.__file__).resolve(), Path(review_tools.__file__).resolve()))
        save(stage / "freeze.json", {"files": paths})
        stage.rename(review)
    review_pin = verify_freeze(review)
    save(out / "stage.json", {"stage": "ready_for_blind_referent_review", "physical_eligible": len(rows),
                             "excluded": len(misses), "stimuli_sha256": sha(review / "stimuli.json"),
                             "review_freeze_sha256": review_pin, "gpu_requests": 0})
    return review / "stimuli.json"


def finalize(out, receipt):
    if any((out / name).exists() for name in ("manifest.json", "freeze.json", "images")):
        raise FileExistsError(f"Preserving existing experimental inputs: {out}")
    review = out / "review"
    review_pin = verify_freeze(review)
    assertions = review_tools.load_decisions(receipt, review)
    candidates = read(review / "private_index.json")["items"]
    rows = []
    for item in candidates:
        checked = assertions.get(item["blind_id"])
        if checked is None:
            raise ValueError(f"The fixed-priority visual review is incomplete at rank {item['selection_rank']}")
        if checked["decision"] == "accept":
            rows.append({**item, "source_box_review": checked})
        if len(rows) == TARGET:
            break
    if len(rows) != TARGET or len({row["parent"] for row in rows}) != TARGET:
        raise ValueError(f"The independent visual review supplied {len(rows)} accepted parents for the fixed {TARGET} target")
    with TemporaryDirectory(dir=out, prefix=".vizwiz-freeze-") as scratch:
        stage = Path(scratch)
        for row in rows:
            image_dir = Path(row["raw"]["path"]).parent
            shutil.copytree(review / image_dir, stage / image_dir)
        shutil.copyfile(receipt, stage / "review_receipt.json")
        seal = sha(stage / "review_receipt.json")
        metadata = read(review / "physical_audit.json")
        save(stage / "manifest.json", {"schema": 1, "source_kind": SOURCE_KIND, "cohort": SOURCE_KIND,
              "outcome_exposure": "previously_unanswered_in_project", "items": rows,
              "uniform_baseline_unconditional": True, "review_receipt_sha256": seal,
              "source_manifest_sha256": metadata["candidate_manifest_sha256"],
              "source_freeze_sha256": metadata["candidate_freeze_sha256"], "preparation_audit": "preparation_audit.json"})
        save(stage / "preparation_audit.json", {"candidate_freeze_sha256": metadata["candidate_freeze_sha256"],
             "review_freeze_sha256": review_pin, "review_receipt_sha256": seal,
             "selected_count": len(rows), "last_admitted_rank": rows[-1]["selection_rank"],
             "review_decisions": dict(Counter(x["decision"] for x in assertions.values())),
             "height_bands": dict(Counter(x["height_band"] for x in rows)),
             "previous_question_rule_triggers": sum(x["previous_question_rule_triggers"] for x in rows),
             "model_outcomes_used": False, "gpu_requests": 0})
        pins = [review_tools.entry(path, out / path.relative_to(stage)) for path in sorted(stage.rglob("*")) if path.is_file()]
        pins.extend(read(review / "freeze.json")["files"])
        pins.extend([review_tools.entry(receipt), review_tools.entry(review / "freeze.json")])
        save(stage / "freeze.json", {"files": pins, "source_review_verified": True})
        for name in ("images", "manifest.json", "review_receipt.json", "preparation_audit.json", "freeze.json"):
            (stage / name).rename(out / name)
    pin = verify_freeze(out)
    save(out / "stage.json", {"stage": "cpu_64_parent_external_input_frozen", "parents": TARGET,
                             "review_receipt_sha256": seal, "freeze_sha256": pin, "gpu_requests": 0})
    return out / "manifest.json"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    stage_cmd, final_cmd = modes.add_parser("prepare"), modes.add_parser("finalize")
    for command in (stage_cmd, final_cmd):
        command.add_argument("--output", type=Path, default=OUTPUT)
    final_cmd.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    print(prepare(out) if args.mode == "prepare" else finalize(out, args.receipt.resolve(strict=True)), flush=True)
