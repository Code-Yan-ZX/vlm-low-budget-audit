"""Stage the frozen ST-VQA low-crop failure cohort for blind referent review."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from math import ceil
from pathlib import Path
from shutil import copy2
import sys

import numpy as np
from PIL import Image

from scripts.rres_auto_roi import locator
from scripts.rres_repair.common import UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import stroke_ring_fresh as fresh
from scripts.rres_roi_readout import stroke_ring_fresh_intake as prior
from scripts.rres_roi_readout.stvqa_transfer_worker import has_reference_aliases


ROOT = fresh.ROOT
WINDOW = ROOT / "cpu_source_lowfail_window_20261202"
OUTPUT = ROOT / "cpu_source_lowfail_intake_repaired_20261202"
BATCH_SIZE = 24
BANDS = {"h06_09": 72, "h09_12": 106}
STAGE, TOOLS, GEOMETRY = prior.STAGE, prior.TOOLS, prior.GEOMETRY


def seal(out):
    window_pin = verify_freeze(WINDOW)
    prior_pin = verify_freeze(prior.OUTPUT)
    metadata_pin = verify_freeze(fresh.METADATA.parent)
    manifest = read(WINDOW / "window.json")
    prior_window = read(prior.OUTPUT / "intake.json")
    opened = {row["parent"] for rows in prior_window["windows"].values() for row in rows}
    if (manifest["queued_by_height_band"] != BANDS or manifest["training"] or manifest["vlm_requests"]
            or manifest["source_photo_accesses"] or len(opened) != 40
            or opened != set(manifest["exclude_prior_window_parents"])):
        raise ValueError("The frozen queue or pilot exclusion no longer matches the registered source window")
    exposed, history = fresh.physical_exposure()
    exposed.update(opened)
    audit_path = prior.OUTPUT / "physical_audit.json"
    history.update({audit_path, prior.OUTPUT / "freeze.json", prior.OUTPUT / "intake.json"})
    attempts = read(audit_path)["attempts"]
    if len(attempts) != len(opened) or {row["parent"] for row in attempts} != opened:
        raise ValueError("The previous first-window receipt omitted source attempts")
    ledgers = []
    for path in sorted(ROOT.rglob("requests.jsonl")):
        with path.open(encoding="utf-8") as payload:
            parents = {parent for row in payload if row.strip() and (parent := STAGE.parent_id(json.loads(row)))}
        if parents:
            ledgers.append(path)
            exposed.update(parents)
    metadata = {row["id"]: row for row in read(fresh.METADATA)["items"]}
    expected = sum(BANDS.values())
    plan = []
    for band, count in BANDS.items():
        rows = manifest["windows"][band]
        if len(rows) != count or rows != sorted(rows, key=lambda row: row["reserve_rank"]):
            raise ValueError(f"Frozen band count or rank order changed in {band}")
        for chosen in rows:
            item = metadata[chosen["id"]]
            keys = ("id", "parent", "source_file_name", "source_url", "source_wh", "ocr_annotation_id")
            if (any(chosen[key] != item[key] for key in keys) or item["height_band"] != band
                    or not has_reference_aliases(item) or item["answers"] != item["original_answer_aliases"]):
                raise ValueError(f"Publisher and frozen selection differ at {chosen['id']}")
            plan.append((chosen, item))
    parents = {item["parent"] for _, item in plan}
    if len(plan) != expected or len(parents) != expected or parents & exposed:
        raise ValueError(f"Frozen queue includes a reused parent: {sorted(parents & exposed)}")
    out.mkdir(exist_ok=False)
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    save(out / "intake.json", {"window_freeze_sha256": window_pin, "prior_pilot_freeze_sha256": prior_pin,
         "source_metadata_freeze_sha256": metadata_pin, "window_counts": BANDS, "excluded_parents": sorted(exposed),
         "window_sha256": sha(WINDOW / "window.json"), "new_parent_count": expected, "prior_attempted_parent_count": len(opened),
         "no_ocr_or_pixel_delta_enrollment_gate": True, "model_outcomes_used": False, "vlm_requests": 0, "training": False})
    pins = {snapshot, out / "intake.json", WINDOW / "window.json", WINDOW / "freeze.json", fresh.METADATA,
            fresh.METADATA.parent / "freeze.json", TOOLS.RENDERER, Path(locator.__file__),
            Path(fresh.__file__), Path(prior.__file__), Path(TOOLS.__file__), Path(STAGE.__file__),
            Path(STAGE.known.__file__), Path(GEOMETRY.__file__), Path(STAGE.shared.__file__),
            Path(STAGE.shared.geometry_tools.__file__), *history, *ledgers}
    save(out / "intake_freeze.json", {"files": [TOOLS.entry(path) for path in sorted(pins)]})
    return plan, exposed, attempts, STAGE.verify_intake(out)


def whole_arms(item, raw_path, destination, renderer, fetch_image):
    native = item["geometry"]
    triggered = bool(locator.question_hints(item["question"])["text_readout"])
    if (triggered != item["topic_upsampled"] or native["A_pixels"] % 784 != 0
            or native["C_pixels"] != 784 * ceil(1.18 * (native["A_pixels"] // 784))):
        raise ValueError(f"Stock R-res and topic request budgets changed at {item['id']}")
    views = {}
    suffixes = {"native": "A", "question_uniform118": "C"} if triggered else {"native": "A"}
    for arm, suffix in suffixes.items():
        pixels, grid = native[f"{suffix}_pixels"], native[f"{suffix}_grid"]
        stock = fetch_image({"image": str(raw_path), "min_pixels": pixels, "max_pixels": pixels})
        if list(stock.size) != [grid[2] * 14, grid[1] * 14] or grid[0] != 1:
            raise ValueError(f"Stock runtime raster shape changed at {item['id']}/{arm}")
        role = "whole_native" if arm == "native" else "whole_uniform118"
        views[arm] = {**prior.save_png(destination / f"{arm}.png", stock, grid, role), "requested_pixels": pixels}
    if not triggered:
        views["question_uniform118"] = views["native"]
    return {arm: renderer.arm([view]) for arm, view in views.items()}


def render_case(out, review, item, selection, payload, identity, renderer, fetch_image):
    layout = selection["layout"]
    with Image.open(BytesIO(payload)) as source:
        orientation = source.getexif().get(274, 1)
        original = source.convert("RGB")
    rows, cols = item["context_grid_hw"]
    allocation = renderer.context_grid(item["geometry"]["A_grid"])
    if (allocation is None or allocation[:2] != (item["context_slack"], item["context_aspect_distortion"])
            or allocation[3:] != (rows, cols)):
        raise ValueError(f"Stock context allocation changed for {item['id']}")
    context_wh = (cols * 28, rows * 28)
    fit = renderer.fitted_size(*original.size, context_wh)
    context, origin = renderer.canvas(original, context_wh, fit)
    low_box = [value * fit[index % 2] / original.size[index % 2] + origin[index % 2]
               for index, value in enumerate(layout["source_box"])]
    crop_origin = tuple(layout["origin_xy"])
    crops = {
        fresh.ARM_LOW: GEOMETRY.paste_crop(context, layout["fit_wh"], crop_origin, low_box),
        fresh.ARM_SOURCE: GEOMETRY.paste_crop(original, layout["fit_wh"], crop_origin, layout["source_box"]),
    }
    changed = np.any(np.asarray(crops[fresh.ARM_LOW]) != np.asarray(crops[fresh.ARM_SOURCE]), axis=2)
    core = int(GEOMETRY.raster_values(changed, layout["target_xyxy"]).sum())
    inside = int(GEOMETRY.raster_values(changed, layout["expanded_target_xyxy"]).sum())
    blind_id = "LF-" + TOOLS.rank("source-lowfail-original-photo", item["parent"])[:12].upper()
    # The original JPEG lives outside the public blind directory.
    raw_rel = Path("..") / ".." / "rasters" / blind_id / "original.jpg"
    destination = out / "rasters" / blind_id
    destination.mkdir()
    raw_path = destination / "original.jpg"
    raw_path.write_bytes(payload)
    common = prior.save_png(destination / "whole_context.png", context, [1, rows * 2, cols * 2], "whole_context")
    arms = whole_arms(item, raw_path, destination, renderer, fetch_image)
    for arm, crop in crops.items():
        role = "roi_from_context" if arm == fresh.ARM_LOW else "roi_from_original"
        view = prior.save_png(destination / f"{arm}.png", crop, [1, 8, 8], role)
        arms[arm] = renderer.arm([common, view])
    native_k = arms["native"]["actual_visual_k"]
    matched_k = rows * cols + 16
    if (native_k - matched_k != item["context_slack"] or not 0 <= native_k - matched_k <= 3
            or any(arms[arm]["actual_visual_k"] != matched_k for arm in crops)
            or (arms["question_uniform118"]["actual_visual_k"] > native_k) != item["topic_upsampled"]
            or (review / raw_rel).resolve() != raw_path):
        raise ValueError(f"The four-arm matched budget changed for {item['id']}")
    return {**item, **selection, "blind_id": blind_id, "raw_rel": str(raw_rel),
            "raw": {"path": str(raw_path), "sha256": sha(raw_path), "wh": list(original.size),
                    "rgb_sha256": GEOMETRY.rgb_sha(original), "exif_orientation": orientation},
            "source_dhash64": identity["dhash64"], "native_visual_k": native_k, "matched_visual_k": matched_k,
            "arms": arms, "context_fit_wh": fit, "context_origin_xy": origin, "low_context_crop_box": low_box,
            "changed_pixels": {"core": core, "annulus": inside - core, "far": int(changed.sum()) - inside}}


def stage_batch(out, label, plan, pool, registry, renderer, fetch_image):
    public, private = out / "review" / label, out / "batches" / label
    public.mkdir(parents=True)
    private.mkdir(parents=True)
    rows, attempts = [], []
    pending = [pool.submit(STAGE.shared.source_image, item) for _, item in plan]
    for (selection, item), request in zip(plan, pending, strict=True):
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
        if identity["image_sha256"] != receipt["encoded_sha256"]:
            raise ValueError(f"The official encoded identity changed at {item['id']}")
        row = render_case(out, public, item, selection, payload, identity, renderer, fetch_image)
        audit["blind_id"] = row["blind_id"]
        rows.append(row)
    TOOLS.contact_sheets(public, rows)
    save(public / "freeze.json", {"files": [TOOLS.entry(path) for path in sorted(public.rglob("*")) if path.is_file()]})
    review_pin = verify_freeze(public)
    save(private / "private_index.json", {"items": rows})
    save(private / "physical_audit.json", {"attempts": attempts, "public_freeze_sha256": review_pin, "vlm_requests": 0})
    pins = [public / "freeze.json", private / "private_index.json", private / "physical_audit.json"]
    save(private / "freeze.json", {"files": [TOOLS.entry(path) for path in pins]})
    print(f"{label}: prepared {len(rows)}/{len(attempts)} for blind referent review at {public / 'stimuli.json'}", flush=True)
    return rows, attempts


def materialize(out, workers):
    plan, excluded, earlier_attempts, intake_pin = seal(out)
    status(out, "historical_identity_check", attempted=0, prepared=0, review_batches=0, vlm_requests=0)
    registry, history, fingerprints = prior.historical_registry(excluded)
    required = {"image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256", "dhash64", "image_size"}
    for row in earlier_attempts:
        identity = row.get("identity")
        if isinstance(identity, dict) and required <= identity.keys():
            registry.add(row["parent"], identity, "previous ST-VQA ring pilot physical audit")
    before = registry.snapshot_counts()
    renderer = TOOLS.frozen_renderer()
    (out / "rasters").mkdir()
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import fetch_image

    rows, attempts = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(plan), BATCH_SIZE):
            index = offset // BATCH_SIZE + 1
            label = f"batch_{index:02d}"
            accepted, wave = stage_batch(out, label, plan[offset:offset + BATCH_SIZE], pool, registry, renderer, fetch_image)
            rows.extend(accepted)
            attempts.extend(wave)
            status(out, "staging_blind_review", attempted=len(attempts), prepared=len(rows), review_batches=index,
                   vlm_requests=0)
    attempted = [entry["id"] for entry in attempts]
    if attempted != [item["id"] for _, item in plan] or len(rows) != len({row["blind_id"] for row in rows}):
        raise ValueError("The frozen 178-parent window was not attempted exactly once")
    report = out / "physical_audit.json"
    index_path = out / "private_index.json"
    save(report, {"intake_freeze_sha256": intake_pin, "attempts": attempts, "registry_before": before,
                  "registry_after": registry.snapshot_counts(), "registry_history": history,
                  "supplemental_history_sha256": fingerprints, "vlm_requests": 0,
                  "rejections": Counter(row["rejected"] for row in attempts if "rejected" in row)})
    save(index_path, {"items": rows, "attempted": len(attempts), "prepared": len(rows),
                      "prepared_by_height_band": Counter(item["height_band"] for item in rows),
                      "outcome_exposure": "physically screened and not previously answered by a project VLM",
                      "blind_referent_review_status": "pending", "vlm_requests": 0, "training": False})
    pins = [path for path in sorted(out.rglob("*")) if path.is_file() and path.name != "status.json"]
    save(out / "freeze.json", {"files": [TOOLS.entry(path) for path in pins]})
    digest = verify_freeze(out)
    status(out, "complete", attempted=len(attempts), prepared=len(rows), freeze_sha256=digest, vlm_requests=0)
    print(f"Physical intake frozen {digest} with {len(rows)}/{len(attempts)} reviewable photos", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=STAGE.shared.PARALLEL)
    args = parser.parse_args()
    if not 1 <= args.workers <= STAGE.shared.PARALLEL:
        parser.error(f"--workers must be between 1 and {STAGE.shared.PARALLEL}")
    materialize(args.out_dir.resolve(), args.workers)


if __name__ == "__main__":
    main()
