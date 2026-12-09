"""Enroll and stage a fresh, outcome-blind ST-VQA source-detail panel."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
import sys
from zipfile import ZipFile

from PIL import Image

from scripts.rres_natural_readout import data as pilot
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import operational_confirm_candidates as known
from scripts.rres_roi_readout import stroke_stvqa_reserve as reserve
from scripts.rres_roi_readout import stvqa_transfer_prepare as shared


ROOT = shared.BUCKET
OUTPUT = ROOT / "cpu_stroke_stvqa_transfer_stage_20261202"
EXTENSION = ROOT / "cpu_stroke_stvqa_transfer_extension_20261202"
TARGETED = ROOT / "cpu_stroke_stvqa_transfer_targeted_20261202"
PREFILTER = ROOT / "cpu_stroke_stvqa_transfer_geometry_20261202"
SOURCE = shared.METADATA / "manifest.json"
BANDS = {"h06_09": (6, 9), "h09_12": (9, 12), "h12_24": (12, 24)}
WINDOW = 24
EXTENSION_WINDOW = dict(zip(BANDS, (36, 24, 24), strict=True))
MIN_REVIEWED, MAX_REVIEWED = 12, 16
ENROLLMENT = "stroke_source_band_stvqa_20261202"
REVIEW = shared.review_tools


def exposure_rows():
    seen = set()
    sources = set(reserve.identity_receipts())
    sources.update(ROOT.glob("cpu_stvqa_*/review/*/physical_audit.json"))
    sources.update(ROOT.glob("cpu_stvqa_*/strict/review/*/physical_audit.json"))
    for path in sorted(sources):
        digest = sha(path)
        if digest in seen:
            continue
        seen.add(digest)
        payload = read(path)
        rows = list(pilot.identity_rows(payload))
        if path.name.startswith("physical_audit"):
            # The source body may have been read even if this image was rejected.
            rows.extend(row for key in ("excluded", "misses", "attempts") for row in payload.get(key, [])
                        if isinstance(row, dict))
        yield path, rows


def parent_id(row):
    parent = row.get("parent")
    if isinstance(parent, str) and parent.startswith("COCO:train2014:"):
        return parent
    uid = row.get("id")
    if isinstance(uid, str) and uid.startswith("STVQA_COCO_TRAIN_") and uid.rsplit("_", 1)[-1].isdigit():
        return "COCO:train2014:" + str(int(uid.rsplit("_", 1)[-1]))
    return None


def choose(out, protocol):
    archive = verify_freeze(reserve.OUTPUT)
    census = reserve.OUTPUT / "report.json"
    data = read(census)
    source_pin = verify_freeze(SOURCE.parent)
    if source_pin != data["source_metadata_freeze_sha256"]:
        raise ValueError("The prospective reserve does not attest the current ST-VQA metadata")
    items = {row["id"]: row for row in read(SOURCE)["items"]}
    exposures = list(exposure_rows())
    exposed = {parent for _, rows in exposures for row in rows if (parent := parent_id(row))}
    # Earlier thread pools could fetch extra bodies before they were cancelled, so conservatively
    # exclude their entire bounded receiver-confirmation request prefix at all five heights.
    earlier_queue = ROOT / "cpu_stvqa_receiver_confirm_20261202/enrollment_queue.json"
    previous = read(earlier_queue)
    exposed.update(row["parent"] for band, rows in previous["fixed_order_per_band"].items()
                   for row in rows[:previous["review_caps"][band] + shared.PARALLEL])
    order = {}
    chosen = {}
    for band, (low, high) in BANDS.items():
        ranked = data["ordered_metadata_reserve"][band]
        if ranked != sorted(ranked, key=lambda row: (row["rank_sha256"], row["id"])):
            raise ValueError(f"Canonical reserve order changed in {band}")
        order[band], chosen[band] = [], []
        for rank, metadata in enumerate(ranked, 1):
            original = items[metadata["id"]]
            uid = sha256(f"{data['rank_salt']}/{band}/{metadata['parent']}".encode()).hexdigest()
            if (metadata["rank_sha256"] != uid or original["parent"] != metadata["parent"]
                    or original["height_band"] != band or not low <= original["glyph_height_native"] < high):
                raise ValueError(f"Reserve metadata differs from the official candidate record: {metadata['id']}")
            if metadata["parent"] in exposed:
                continue
            order[band].append({**metadata, "selection_rank": rank})
            chosen[band].append({**original, "selection_rank": rank, "intake_rank_sha256": uid})
            if len(order[band]) == WINDOW:
                break
    ids = [row["parent"] for rows in order.values() for row in rows]
    if len(ids) != len(set(ids)) or any(len(rows) != WINDOW for rows in order.values()):
        raise ValueError("The frozen intake needs three distinct full windows")
    snapshot = out / Path(__file__).name
    copy2(__file__, snapshot)
    pins = [snapshot, SOURCE, SOURCE.parent / "freeze.json", census, reserve.OUTPUT / "freeze.json", earlier_queue]
    if protocol is not None:
        protocol_copy = Path(copy2(protocol, out / protocol.name))
        pins.append(protocol_copy)
    plan = out / "intake.json"
    save(plan, {"enrollment": ENROLLMENT, "reserve_freeze_sha256": archive, "metadata_freeze_sha256": source_pin,
                "prior_excluded_parents": sorted(exposed), "intake": order, "window_per_band": WINDOW,
                "minimum_admitted_per_band": MIN_REVIEWED, "maximum_admitted_per_band": MAX_REVIEWED,
                "sealed_before_image_bodies": True, "model_outcomes_accessed": False, "gpu_requests": 0})
    paths = {*pins, plan, *(path for path, _ in exposures)}
    save(out / "intake_freeze.json", {"files": [REVIEW.entry(path) for path in sorted(paths)]})
    verify_intake(out)
    return chosen, exposed, exposures


def verify_intake(out):
    return verify_receipt(out / "intake_freeze.json")


def verify_receipt(freeze):
    for row in read(freeze)["files"]:
        if sha(Path(row["path"])) != row["sha256"]:
            raise ValueError(f"A frozen enrollment dependency changed: {row['path']}")
    return sha(freeze)


def restrict(rows, band, out, pending, registry, renderer, functions, fetch_image, *, dose_screen=None):
    folder = out / "review" / band
    folder.mkdir(parents=True)
    accepted, attempts = [], []
    for item in rows:
        payload, receipt = pending[item["id"]].result()
        attempt = {key: item[key] for key in ("id", "parent", "selection_rank", "height_band")}
        attempt["official_response"] = receipt
        attempts.append(attempt)
        if payload is None:
            attempt["rejected"] = "official_transport_failure"
            continue
        try:
            info = pilot.visual_identity(payload)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            attempt.update(rejected="image_decode_failed", detail=str(error))
            continue
        attempt["identity"] = info
        duplicate = registry.reason(item["parent"], info)
        if duplicate:
            attempt.update(rejected="prior_or_within_panel_" + duplicate)
            if duplicate == "dhash":
                attempt["near_duplicate_witness"] = registry.near.match(info["dhash64"], info["image_size"])
            continue
        registry.add(item["parent"], info, item["id"])
        if info["image_format"] != "JPEG" or info["image_size"] != item["source_wh"]:
            attempt["rejected"] = "official_annotation_frame_mismatch"
            continue
        adapted = shared.adapt_geometry(item)
        try:
            rendered = shared.geometry_tools.mockups(folder, adapted, payload, renderer, functions)
            output = shared.shared.full_row(folder, adapted, receipt, rendered, info, renderer, fetch_image)
        except (OSError, ValueError) as error:
            attempt.update(rejected="stock_geometry_or_crop_mismatch", detail=str(error))
            continue
        if output["prompt"] != item["prompt"] or not 220 <= output["arms"]["native"]["actual_visual_k"] <= 300:
            raise ValueError(f"Stock prompt or native budget changed at {item['id']}")
        attempt["physical_pass"] = True
        if dose_screen is not None:
            notes = dose_screen(output, folder)
            attempt["prescreen_actual_dose"] = notes
            if not notes["eligible"]:
                attempt["rejected"] = notes["failure"]
                continue
            output["prescreen_actual_dose"] = notes
        accepted.append({**output, "height_band": band,
                         "blind_id": "SB-" + REVIEW.rank(ENROLLMENT, item["parent"])[:10].upper()})
    REVIEW.contact_sheets(folder, accepted)
    save(folder / "private_index.json", {"items": accepted})
    save(folder / "physical_audit.json", {"band": band, "attempts": attempts, "physical_passes": len(accepted),
                                        "model_outcomes_accessed": False, "gpu_requests": 0})
    pins = [path for path in sorted(folder.rglob("*")) if path.is_file()]
    save(folder / "freeze.json", {"files": [REVIEW.entry(path) for path in pins]})
    print(band, f"{len(accepted)}/{len(rows)} passed", folder / "stimuli.json", flush=True)
    return {"passes": len(accepted), "freeze_sha256": verify_freeze(folder),
            "stimuli_sha256": sha(folder / "stimuli.json")}


def prepare(out, protocol):
    out.mkdir(exist_ok=False)
    chosen, exposed, exposures = choose(out, protocol)
    state = {"stage": "materializing", "intake_freeze_sha256": verify_intake(out), "bands": {}, "gpu_requests": 0}
    save(out / "stage.json", state)
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import fetch_image

    with ThreadPoolExecutor(max_workers=shared.PARALLEL) as pool:
        pending = {item["id"]: pool.submit(shared.source_image, item) for rows in chosen.values() for item in rows}
        registry, history = shared.geometry_tools.historical_registry()
        for source, rows in exposures:
            for row in rows:
                known.index_row(registry, row, {}, str(source))
                identity = row.get("identity")
                if isinstance(identity, dict) and parent_id(row) and all(key in identity for key in
                        ("image_sha256", "pixel_sha256", "dhash64", "image_size")):
                    registry.add(parent_id(row), identity, str(source))
        registry.parents.update(exposed)
        before = registry.snapshot_counts()
        renderer, functions = REVIEW.frozen_renderer(), shared.geometry_tools.load_functions()
        for band, rows in chosen.items():
            state["bands"][band] = restrict(rows, band, out, pending, registry, renderer, functions, fetch_image)
            save(out / "stage.json", state)
    physical = out / "physical_registry.json"
    save(physical, {"before": before, "after": registry.snapshot_counts(), "history": history,
                    "known_stvqa_parent_count": len(exposed), "gpu_requests": 0})
    stage_pins = [out / "intake_freeze.json", physical, *(out / "review" / band / "freeze.json" for band in BANDS)]
    save(out / "physical_freeze.json", {"files": [REVIEW.entry(path) for path in stage_pins]})
    state["stage"] = "awaiting_blind_referent_reviews"
    save(out / "stage.json", state)


def extension_plan(out, earlier, geometry, protocol, window, previous):
    earlier_pin = verify_freeze(earlier)
    geometry_pin = verify_freeze(geometry)
    upstream = read(geometry / "report.json")
    original_intake = read(earlier / "intake.json")
    original_digest = verify_intake(earlier)
    if (upstream["source_stage_freeze_sha256"] != earlier_pin
            or upstream["source_intake_freeze_sha256"] != original_digest
            or upstream["source_metadata_sha256"] != sha(SOURCE) or upstream["source_accesses"] != 0):
        raise ValueError("Expected the frozen metadata-only ranking after the complete first intake")
    prior = {record["parent"] for band in original_intake["intake"].values() for record in band}
    prior.update(original_intake["prior_excluded_parents"])
    previous_pins = {str(path): verify_intake(path) for path in previous}
    for path in previous:
        previous_intake = read(path / "intake.json")
        prior.update(row["parent"] for rows in previous_intake["intake"].values() for row in rows)
    indexed = {row["id"]: row for row in read(SOURCE)["items"]}
    shortlist = {band: [row for row in upstream["ordered_shortlist"][band] if row["parent"] not in prior][:limit]
                 for band, limit in window.items()}
    distinct = {row["parent"] for rows in shortlist.values() for row in rows}
    if len(distinct) != sum(window.values()) or distinct & prior:
        raise ValueError("Extension windows intersect physically attempted or historical source parents")
    chosen = {}
    for band, rows in shortlist.items():
        chosen[band] = [{**indexed[record["id"]], "selection_rank": record["selection_rank"],
                         "intake_rank_sha256": record["rank_sha256"]} for record in rows]
        ranks = [row["selection_rank"] for row in rows]
        if len(rows) != window[band] or ranks != sorted(set(ranks)):
            raise ValueError(f"Expected exactly the next fixed hash ranks in {band}")
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    metadata = out / "intake.json"
    save(metadata, {"enrollment": ENROLLMENT, "wave": 2 + len(previous), "sealed_before_image_bodies": True,
                    "prior_intake_freeze_sha256": original_digest, "geometry_freeze_sha256": geometry_pin,
                    "prior_source_freeze_sha256": earlier_pin, "intake": shortlist, "prior_excluded_parents": sorted(prior),
                    "previous_extension_intake_pins": previous_pins,
                    "historical_or_first_wave_intersection": 0, "gpu_requests": 0, "model_outcomes_accessed": False,
                    "maximum_geometry_passes_per_band_after_merge": MAX_REVIEWED})
    paths = [snapshot, metadata, SOURCE, SOURCE.parent / "freeze.json", geometry / "freeze.json", geometry / "report.json",
             earlier / "intake.json", earlier / "intake_freeze.json", earlier / "freeze.json"]
    paths.extend(path / name for path in previous for name in ("intake.json", "intake_freeze.json", "physical_freeze.json"))
    if protocol is not None:
        paths.append(Path(copy2(protocol, out / protocol.name)))
    save(out / "intake_freeze.json", {"files": [REVIEW.entry(path) for path in paths]})
    digest = verify_intake(out)
    print("Frozen prospective ST-VQA extension", digest, window, flush=True)
    return chosen, prior, digest


def cpu_dose_only(row, folder, coco, actual):
    raw = actual.previous.read_rgb({**row["raw"], "path": str(folder / row["raw"]["path"])})
    view = row["arms"]["context_sourcecrop"]["views"][0]
    context = actual.previous.read_rgb({**view, "path": str(folder / view["path"])})
    coco_id = str(row["coco_id"])
    target = coco["anns"][str(row["ocr_annotation_id"])]
    neighbors = [coco["anns"][str(key)] for key in coco["imgToAnns"][coco_id]]
    layouts = [actual.inspect_layout(row, raw, context, target, neighbors, offset, shape)
               for shape in actual.STRICT_SHAPES for offset in actual.LAYOUTS]
    viable = [notes for result, notes in layouts if result is not None]
    faults = Counter(notes["failure"] for result, notes in layouts if result is None)
    return {"eligible": bool(viable), "valid_layouts": len(viable), "failure": None if viable else faults.most_common(1)[0][0],
            "failed_layout_counts": dict(faults), "qualification": viable}


def extend(out, earlier, geometry, protocol, *, window=EXTENSION_WINDOW, previous=()):
    from scripts.rres_roi_readout import stroke_actual_transfer_prepare as actual

    out.mkdir(exist_ok=False)
    chosen, excluded, digest = extension_plan(out, earlier, geometry, protocol, window, previous)
    state = {"stage": "transport_and_cpu_dose_screen", "intake_freeze_sha256": digest, "bands": {}, "gpu_requests": 0}
    save(out / "stage.json", state)
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import fetch_image

    with ThreadPoolExecutor(max_workers=shared.PARALLEL) as pool:
        pending = {item["id"]: pool.submit(shared.source_image, item) for rows in chosen.values() for item in rows}
        registry, history = shared.geometry_tools.historical_registry()
        historical = list(exposure_rows())
        for stage in (earlier, *previous):
            for folder in sorted((stage / "review").iterdir()):
                verify_freeze(folder)
                audit = folder / "physical_audit.json"
                historical.append((audit, read(audit)["attempts"]))
        for source, rows in historical:
            for row in rows:
                known.index_row(registry, row, {}, str(source))
                identity = row.get("identity")
                if isinstance(identity, dict) and parent_id(row) and all(key in identity for key in
                        ("image_sha256", "pixel_sha256", "dhash64", "image_size")):
                    registry.add(parent_id(row), identity, str(source))
        registry.parents.update(excluded)
        before = registry.snapshot_counts()
        renderer, functions = REVIEW.frozen_renderer(), shared.geometry_tools.load_functions()
        if sha(actual.ANNOTATIONS) != actual.ANNOTATION_SHA:
            raise ValueError("Pinned COCO annotation archive changed")
        with ZipFile(actual.ANNOTATIONS) as archive_source:
            coco = json.loads(archive_source.read("cocotext.v2.json"))
        for band, rows in chosen.items():
            state["bands"][band] = restrict(rows, band, out, pending, registry, renderer, functions, fetch_image,
                dose_screen=lambda row, folder: cpu_dose_only(row, folder, coco, actual))
            audited = read(out / "review" / band / "physical_audit.json")["attempts"]
            state["bands"][band]["physical_before_dose"] = sum(row.get("physical_pass", False) for row in audited)
            save(out / "stage.json", state)
    physical = out / "physical_registry.json"
    save(physical, {"before": before, "after": registry.snapshot_counts(), "history": history,
                    "previous_attempted_parent_count": len(excluded), "gpu_requests": 0})
    layout = Path(copy2(actual.__file__, out / Path(actual.__file__).name))
    helpers = Path(copy2(actual.previous.__file__, out / Path(actual.previous.__file__).name))
    paths = {out / "intake_freeze.json", physical, layout, helpers, actual.ANNOTATIONS,
             *(out / "review" / band / "freeze.json" for band in chosen), *(path for path, _ in historical)}
    save(out / "physical_freeze.json", {"files": [REVIEW.entry(path) for path in sorted(paths)]})
    state["stage"] = "awaiting_dose_qualified_blind_reviews"
    state["physical_freeze_sha256"] = sha(out / "physical_freeze.json")
    save(out / "stage.json", state)


def finalize(out, decisions):
    planned = read(out / "intake.json")
    intake_pin = verify_intake(out)
    manifest = out / "manifest.json"
    finalizer = out / "blind_finalize.py"
    if any(path.exists() for path in (manifest, out / "freeze.json", finalizer)):
        raise FileExistsError(f"Preserving existing finalized enrollment at {out}")
    rows, by_band = [], {}
    pins = [out / "intake_freeze.json", out / "physical_freeze.json", out / "physical_registry.json"]
    for band in BANDS:
        folder = out / "review" / band
        band_pin = verify_freeze(folder)
        receipt = decisions / f"{band}.json"
        reviews = REVIEW.load_decisions(receipt, folder)
        selected = []
        for item in read(folder / "private_index.json")["items"]:
            verdict = reviews.get(item["blind_id"])
            if verdict is None:
                raise ValueError(f"Missing blind decision for a physically eligible candidate: {item['blind_id']}")
            if verdict["decision"] == "accept":
                selected.append({**item, "source_box_review": verdict})
        if len(selected) < MIN_REVIEWED:
            raise ValueError(f"{band} provided {len(selected)} of {MIN_REVIEWED} blind acceptances")
        for row in selected:
            for view in (row["raw"], *(view for arm in row["arms"].values() for view in arm["views"])):
                view["path"] = str((folder / view["path"]).relative_to(out))
                pins.append(out / view["path"])
            row["raw_rel"] = row["raw"]["path"]
        by_band[band] = {"n": len(selected), "last_admitted_rank": selected[-1]["selection_rank"],
                         "receipt_sha256": sha(receipt), "physical_band_freeze_sha256": band_pin}
        pins.extend((receipt, folder / "freeze.json"))
        rows.extend(selected)
    parents = {row["parent"] for row in rows}
    if len(parents) != len(rows) or parents.intersection(planned["prior_excluded_parents"]):
        raise ValueError("The locked blind selection must be physically independent")
    copy2(__file__, finalizer)
    save(manifest, {"schema": 1, "cohort": ENROLLMENT, "source_kind": shared.SOURCE_KIND,
                    "roster_enrollment": "stvqa_stroke_actual_transfer_20261202",
                    "enrollment_scope": "all_blind_accepted_candidates_before_reciprocal_raster_matching",
                    "maximum_geometry_passes_per_band": MAX_REVIEWED,
                    "outcome_exposure": "previously_unanswered_in_project",
                    "uniform_baseline_unconditional": True, "intake_freeze_sha256": intake_pin,
                    "source_candidate_manifest_sha256": sha(SOURCE), "review": by_band, "items": rows})
    save(out / "freeze.json", {"files": [REVIEW.entry(path) for path in sorted({manifest, finalizer, *pins})]})
    save(out / "stage.json", {"stage": "cpu_blind_inputs_frozen", "freeze_sha256": verify_freeze(out),
                              "counts": dict(Counter(row["height_band"] for row in rows)), "gpu_requests": 0})
    return manifest


def merge_sources(out, earlier, extension, first_rasters, decisions):
    earlier_pin = verify_freeze(earlier)
    original_raster_pin = verify_freeze(first_rasters)
    extension_intake_pin = verify_intake(extension)
    extension_physical_pin = verify_receipt(extension / "physical_freeze.json")
    extension_intake = read(extension / "intake.json")
    original_manifest = earlier / "manifest.json"
    original = read(original_manifest)
    first_passes = read(first_rasters / "manifest.json")["items"]
    first_ids = {row["id"] for row in first_passes}
    original_ids = {row["id"] for row in original["items"]}
    if len(first_ids) != len(first_passes) or not first_ids <= original_ids:
        raise ValueError("The first stage does not preserve all earlier accepted raster parents")
    additional, review_evidence = {}, {}
    pins = {original_manifest, earlier / "freeze.json", first_rasters / "freeze.json",
            extension / "intake_freeze.json", extension / "physical_freeze.json"}
    for band in BANDS:
        if band not in extension_intake["intake"]:
            additional[band] = []
            continue
        folder = extension / "review" / band
        accepted, receipt = [], decisions / f"{band}.json"
        physical = verify_freeze(folder)
        verdicts = REVIEW.load_decisions(receipt, folder)
        for row in read(folder / "private_index.json")["items"]:
            if (not row["prescreen_actual_dose"]["eligible"] or row["blind_id"] not in verdicts):
                raise ValueError(f"Missing valid-dose qualification or blind decision at {row['blind_id']}")
            if verdicts[row["blind_id"]]["decision"] == "accept":
                accepted.append({**row, "source_box_review": verdicts[row["blind_id"]]})
        review_evidence[band] = {"new_blind_accepts": len(accepted), "blind_receipt_sha256": sha(receipt),
                                 "cpu_dose_receipt_sha256": physical}
        additional[band] = accepted
        pins.update((folder / "freeze.json", receipt))

    def pin_assets(row, root):
        for asset in (row["raw"], *(view for arm in row["arms"].values() for view in arm["views"])):
            path = (root / asset["path"]).resolve(strict=True)
            if sha(path) != asset["sha256"]:
                raise ValueError(f"Source bytes changed between enrollments: {path}")
            asset["path"] = str(path)
            pins.add(path)
        row["raw_rel"] = row["raw"]["path"]
        return row

    rows = []
    for band in BANDS:
        first = [pin_assets(row, earlier) for row in original["items"] if row["height_band"] == band]
        second = [pin_assets(row, extension / "review" / band) for row in additional[band]]
        ranks = [row["selection_rank"] for row in (*first, *second)]
        parents = {row["parent"] for row in (*first, *second)}
        if ranks != sorted(set(ranks)) or len(parents) != len(ranks):
            raise ValueError(f"Merged {band} parents or ranks are not prospectively disjoint and ordered")
        rows.extend((*first, *second))
    if len(rows) != len({row["parent"] for row in rows}):
        raise ValueError("The combined bands overlap physically")
    out.mkdir(exist_ok=False)
    stage_code = Path(copy2(__file__, out / Path(__file__).name))
    manifest = out / "manifest.json"
    lineage = {"source_freeze_sha256": earlier_pin, "raster_freeze_sha256": original_raster_pin,
               "extension_intake_freeze_sha256": extension_intake_pin,
               "extension_physical_freeze_sha256": extension_physical_pin,
               "prior_raster_eligible_ids_preserved": sorted(first_ids), "new_blind_and_dose": review_evidence}
    wave = extension_intake["wave"]
    if wave == 2:
        lineage.update(original_raster_eligible_ids_preserved=sorted(first_ids))
    save(manifest, {**original, "cohort_basis": "initial_blind_accepted_then_prospective_raster_and_blind_qualified_waves",
                    f"source_join_wave_{wave}": lineage, "items": rows})
    save(out / "freeze.json", {"files": [REVIEW.entry(path) for path in sorted({stage_code, manifest, *pins})]})
    print("Frozen merged source pool", verify_freeze(out), dict(Counter(row["height_band"] for row in rows)),
          "extension", {key: len(value) for key, value in additional.items()}, flush=True)
    return manifest


def geometry_candidate(row, coco, actual):
    geometry = actual.previous
    frame = tuple(row["source_wh"])
    coco_id = str(row["coco_id"])
    metadata = coco["imgs"][coco_id]
    if frame != (metadata["width"], metadata["height"]):
        raise ValueError(f"COCO annotation frame changed at {row['id']}")
    annotation = coco["anns"][str(row["ocr_annotation_id"])]
    word = geometry.box_from_xywh(annotation["bbox"])
    others = [coco["anns"][str(key)] for key in coco["imgToAnns"][coco_id]]
    layouts = []
    for extent in actual.STRICT_SHAPES:
        for offset in actual.LAYOUTS:
            source = actual.physical_box(word, frame, offset, extent)
            size = (source[2] - source[0], source[3] - source[1])
            scale = geometry.SIDE / max(size)
            fit = tuple(max(1, round(side * scale)) for side in size)
            origin = tuple((geometry.SIDE - side) // 2 for side in fit)
            bounds = (*origin, origin[0] + fit[0], origin[1] + fit[1])
            projected = geometry.project_box(word, source, fit, origin)
            short_side = min(projected[2] - projected[0], projected[3] - projected[1])
            target = geometry.clip_box(geometry.integer_box(projected), bounds)
            layout = {"extent_word_wh": extent, "offset_word_wh": offset, "target_roi_xyxy": target,
                      "target_short_side_px": short_side, "content_bounds_xyxy": bounds}
            if short_side < actual.MIN_PROJECTED_SIDE:
                layout["failure"] = "target_projection_below_min"
            else:
                mask, protected = geometry.protected_mask(others, source, fit, origin, bounds)
                if any(ann["id"] != annotation["id"] and geometry.intersection_area(target, ann["protected_roi_xyxy"])
                       for ann in protected):
                    layout["failure"] = "target_touches_other_word"
                elif (sham := next(geometry.candidate_boxes(mask, target, bounds), None)) is None:
                    layout["failure"] = "no_footprint_clear_of_annotations"
                else:
                    layout["first_clear_sham_roi_xyxy"] = sham
            layouts.append(layout)
    faults = Counter(layout["failure"] for layout in layouts if "failure" in layout)
    return {"geometric_pass": sum(faults.values()) < len(layouts), "failed_layout_counts": dict(faults), "layouts": layouts}


def prefilter(out, earlier, actual_rasters):
    from scripts.rres_roi_readout import stroke_actual_transfer_prepare as actual

    archive = verify_freeze(reserve.OUTPUT)
    earlier_pin = verify_freeze(earlier)
    raster_pin = verify_freeze(actual_rasters)
    intake_pin = verify_intake(earlier)
    exposure_data = read(earlier / "intake.json")
    occupied = set(exposure_data["prior_excluded_parents"])
    occupied.update(row["parent"] for group in exposure_data["intake"].values() for row in group)
    census = reserve.OUTPUT / "report.json"
    rankings = read(census)
    if (verify_freeze(SOURCE.parent) != rankings["source_metadata_freeze_sha256"]
            or sha(actual.ANNOTATIONS) != actual.ANNOTATION_SHA):
        raise ValueError("Expected the canonical prospective reserve and COCO annotations")
    with ZipFile(actual.ANNOTATIONS) as archive_source:
        coco = json.loads(archive_source.read("cocotext.v2.json"))
    indexed = {row["id"]: row for row in read(SOURCE)["items"]}
    shortlist, records, counts = {}, {}, {}
    for band in BANDS:
        shortlist[band], records[band] = [], []
        for rank, row in enumerate(rankings["ordered_metadata_reserve"][band], 1):
            if row["parent"] in occupied:
                continue
            original = indexed[row["id"]]
            rank_digest = sha256(f"{rankings['rank_salt']}/{band}/{row['parent']}".encode()).hexdigest()
            if original["parent"] != row["parent"] or original["height_band"] != band or rank_digest != row["rank_sha256"]:
                raise ValueError(f"Frozen candidate order or identity changed at {row['id']}")
            registry = {**row, "selection_rank": rank}
            score = geometry_candidate(original, coco, actual)
            records[band].append({**registry, **score})
            if score["geometric_pass"]:
                shortlist[band].append(registry)
        counts[band] = {"remaining": len(records[band]), "geometry_pass": len(shortlist[band])}

    # Verify the metadata rule against already logged physical/raster decisions without looking at model outputs.
    earlier_rasters = read(actual_rasters / "report.json")
    realized = {row["id"]: row for row in earlier_rasters["candidates"]}
    backcheck = {}
    for band in BANDS:
        rows = read(earlier / "review" / band / "private_index.json")["items"]
        bands = {"materialized": len(rows), "geometry_pass": 0, "geometry_pass_blind_accept": 0,
                 "geometry_blind_actual_rms_pass": 0}
        for row in rows:
            expected = geometry_candidate(indexed[row["id"]], coco, actual)["geometric_pass"]
            logged = realized.get(row["id"])
            if logged is not None and logged["eligible"] and not expected:
                raise ValueError(f"The metadata stage incorrectly rejects an actual raster pass: {row['id']}")
            if expected:
                bands["geometry_pass"] += 1
                bands["geometry_pass_blind_accept"] += int(logged is not None)
                bands["geometry_blind_actual_rms_pass"] += int(logged is not None and logged["eligible"])
        backcheck[band] = bands
    out.mkdir(exist_ok=False)
    stage_code = Path(copy2(__file__, out / Path(__file__).name))
    bounds_code = Path(copy2(actual.previous.__file__, out / Path(actual.previous.__file__).name))
    layout_code = Path(copy2(actual.__file__, out / Path(actual.__file__).name))
    report = out / "report.json"
    save(report, {"scope": "Annotation-and-layout supply screen before any new photographs or QA outputs are opened",
                  "reserve_freeze_sha256": archive, "source_stage_freeze_sha256": earlier_pin,
                  "source_intake_freeze_sha256": intake_pin, "actual_raster_freeze_sha256": raster_pin,
                  "source_metadata_sha256": sha(SOURCE), "counts_by_band": counts, "earlier_physical_backcheck": backcheck,
                  "source_accesses": 0, "gpu_requests": 0, "excluded_parent_count": len(occupied),
                  "ordered_shortlist": shortlist, "checked_candidates": records})
    pins = [stage_code, bounds_code, layout_code, report, census, SOURCE, actual.ANNOTATIONS,
            earlier / "intake.json", earlier / "intake_freeze.json", earlier / "freeze.json",
            actual_rasters / "report.json", actual_rasters / "freeze.json", reserve.OUTPUT / "freeze.json"]
    for band in BANDS:
        folder = earlier / "review" / band
        verify_freeze(folder)
        pins.extend((folder / "private_index.json", folder / "freeze.json"))
    save(out / "freeze.json", {"files": [REVIEW.entry(path) for path in pins]})
    print(counts, backcheck, verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("--protocol", type=Path)
    finish = modes.add_parser("finalize")
    finish.add_argument("--decisions", type=Path, required=True)
    screen = modes.add_parser("prefilter")
    screen.add_argument("--source-stage", type=Path, default=OUTPUT)
    screen.add_argument("--earlier-rasters", type=Path, default=ROOT / "cpu_stroke_actual_transfer_fresh_20261202")
    extension = modes.add_parser("extend")
    extension.add_argument("--source-stage", type=Path, default=OUTPUT)
    extension.add_argument("--geometry", type=Path, default=PREFILTER)
    extension.add_argument("--protocol", type=Path)
    extension.add_argument("--output", type=Path, default=EXTENSION)
    targeted = modes.add_parser("targeted")
    targeted.add_argument("--source-stage", type=Path, default=OUTPUT)
    targeted.add_argument("--geometry", type=Path, default=PREFILTER)
    targeted.add_argument("--prior-extension", type=Path, default=EXTENSION)
    targeted.add_argument("--protocol", type=Path)
    targeted.add_argument("--output", type=Path, default=TARGETED)
    merge = modes.add_parser("merge")
    merge.add_argument("--source-stage", type=Path, default=OUTPUT)
    merge.add_argument("--first-rasters", type=Path, default=ROOT / "cpu_stroke_actual_transfer_fresh_20261202")
    merge.add_argument("--extension-stage", type=Path, default=EXTENSION)
    merge.add_argument("--decisions", type=Path, required=True)
    merge.add_argument("--output", type=Path, default=ROOT / "cpu_stroke_stvqa_transfer_merged_20261202")
    for command in (prep, finish, screen):
        command.add_argument("--output", type=Path, default=OUTPUT)
    args = cli.parse_args()
    output = args.output.resolve()
    if output.parent != ROOT or not output.name.startswith("cpu_stroke_stvqa_transfer_"):
        cli.error("Use a fresh ST-VQA transfer staging directory")
    if args.mode == "prepare":
        prepare(output, args.protocol.resolve(strict=True) if args.protocol else None)
    elif args.mode == "finalize":
        print(finalize(output, args.decisions.resolve(strict=True)))
    elif args.mode == "prefilter":
        prefilter(output, args.source_stage.resolve(strict=True), args.earlier_rasters.resolve(strict=True))
    elif args.mode == "extend":
        extend(output, args.source_stage.resolve(strict=True), args.geometry.resolve(strict=True),
               args.protocol.resolve(strict=True) if args.protocol else None)
    elif args.mode == "targeted":
        extend(output, args.source_stage.resolve(strict=True), args.geometry.resolve(strict=True),
               args.protocol.resolve(strict=True) if args.protocol else None,
               window={"h09_12": 16}, previous=(args.prior_extension.resolve(strict=True),))
    else:
        merge_sources(output, args.source_stage.resolve(strict=True), args.extension_stage.resolve(strict=True),
                      args.first_rasters.resolve(strict=True), args.decisions.resolve(strict=True))
