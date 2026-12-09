"""Freeze and materialize the independent budget-96 ST-VQA source window."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from math import ceil
from pathlib import Path
from shutil import copy2
import sys

from scripts.rres_repair.common import UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import source_lowfail_intake as intake
from scripts.rres_roi_readout.stroke_filter_prepare import clip_box, intersection_area
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure


ROOT, STAGE, TOOLS = intake.ROOT, intake.STAGE, intake.TOOLS
WINDOW = ROOT / "cpu_source_lowfail_budget96_window_20261202"
OUTPUT = ROOT / "cpu_source_lowfail_budget96_intake_20261202"
PROTOCOL = ROOT.parents[2] / "docs/rres_roi_source_lowfail_budget96_20261202.md"
SOURCE = intake.fresh.METADATA
RESERVE = intake.fresh.OUTPUT / "unopened_reserve.json"
HISTORICAL = (intake.prior.OUTPUT, intake.OUTPUT)
PRIOR_WINDOW = intake.WINDOW
REQUEST_K = 96
BANDS = {"h12_15": 56, "h15_18": 56}
RESERVE_COUNTS = {"h12_15": 121, "h15_18": 83}
IDENTITY_FIELDS = {"image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256", "dhash64", "image_size"}


def exposure():
    exposed, pins = intake.fresh.physical_exposure()
    for path, key in ((HISTORICAL[0] / "intake.json", "windows"), (PRIOR_WINDOW / "window.json", "windows")):
        verify_freeze(path.parent)
        pins.update({path, path.parent / "freeze.json"})
        exposed.update(row["parent"] for rows in read(path)[key].values() for row in rows)
    earlier = {}
    for folder in HISTORICAL:
        verify_freeze(folder)
        path = folder / "physical_audit.json"
        attempts = read(path)["attempts"]
        pins.update({path, folder / "freeze.json"})
        exposed.update(row["parent"] for row in attempts)
        earlier[path] = attempts
    ledger_parents = {}
    for path in sorted(ROOT.rglob("requests.jsonl")):
        parents = set()
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip() and (parent := STAGE.parent_id(json.loads(line))):
                    parents.add(parent)
        if parents:
            ledger_parents[str(path)] = sorted(parents)
            exposed.update(parents)
    return exposed, pins, earlier, ledger_parents


def budgeted(item, smart_resize, renderer):
    w, h = item["source_wh"]
    request = {"A": REQUEST_K, "C": ceil(1.18 * REQUEST_K)}
    geometry, arms = {}, {}
    for arm, tokens in request.items():
        pixels = 784 * tokens
        height, width = smart_resize(h, w, factor=28, min_pixels=pixels, max_pixels=pixels)
        grid = [1, height // 14, width // 14]
        geometry.update({f"{arm}_grid": grid, f"{arm}_pixels": pixels})
        arms[arm] = {"grid_thw": grid, "requested_pixels": pixels, "actual_visual_k": height * width // 784}
    allocation = renderer.context_grid(geometry["A_grid"])
    if allocation is None or arms["C"]["actual_visual_k"] <= arms["A"]["actual_visual_k"]:
        return None
    slack, distortion, _, rows, cols = allocation
    if not 0 <= slack <= 3 or not 80 <= arms["A"]["actual_visual_k"] <= 90:
        raise ValueError(f"Unexpected registered budget at {item['id']}")
    fitted_w, fitted_h = renderer.fitted_size(w, h, (cols * 28, rows * 28))
    glyph = item["ocr_bbox_xywh"][3]
    scale = [w / fitted_w, h / fitted_h]
    return {"geometry": geometry, "native": arms["A"], "uniform118": arms["C"], "context_grid_hw": [rows, cols],
            "context_slack": slack, "context_aspect_distortion": distortion,
            "budget96_glyph_height_native": glyph * geometry["A_grid"][1] * 14 / h,
            "budget96_glyph_height_context": glyph * fitted_h / h, "budget96_raw_to_context_scale_xy": scale,
            "budget96_raw_to_context_anisotropy": max(scale) / min(scale)}


def candidate_window(out, history, smart_resize, renderer):
    reserve_pin, source_pin = verify_freeze(RESERVE.parent), verify_freeze(SOURCE.parent)
    exposed, pins, _, ledgers = history
    original = {item["id"]: item for item in read(SOURCE)["items"]}
    reserve_rows = read(RESERVE)["ordered_candidates"]["h12_24"]
    eligible = {band: [] for band in BANDS}
    for row in sorted(reserve_rows, key=lambda row: row["reserve_rank"]):
        item = original[row["id"]]
        height = item["glyph_height_native"]
        if row["parent"] in exposed or not 12 <= height < 18:
            continue
        layout = row["layout"]
        bounds = layout["content_bounds_xyxy"]
        closure = clip_box(lattice_closure(layout["expanded_target_xyxy"], 28), bounds)
        if tuple(closure) == tuple(bounds) or any(
                intersection_area(closure, neighbor["protected_roi_xyxy"]) for neighbor in layout["projected_neighbors"]):
            continue
        new = budgeted(item, smart_resize, renderer)
        if new is None:
            continue
        band = "h12_15" if height < 15 else "h15_18"
        eligible[band].append({**row, **new, "original_height_band": item["height_band"], "height_band": band,
                               "glyph_height_native": height, "budget96_target_closure_xyxy": closure})
    counts = {band: len(rows) for band, rows in eligible.items()}
    if counts != RESERVE_COUNTS:
        raise ValueError(f"The audited 204-parent clean reserve changed: {counts}")
    windows = {band: eligible[band][:count] for band, count in BANDS.items()}
    if len({row["parent"] for rows in windows.values() for row in rows}) != sum(BANDS.values()):
        raise ValueError("The locked cohort does not contain 112 independent metadata parents")
    out.mkdir(exist_ok=False)
    manifest, ledger_index, protocol = (out / name for name in ("window.json", "ledger_identity_index.json", PROTOCOL.name))
    copy2(PROTOCOL, protocol)
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    save(ledger_index, {"parents_by_ledger": ledgers, "fields": ["parent"], "model_outcomes_used": False})
    save(manifest, {"scope": "independent ST-VQA and COCO-Text originals in original native glyph heights [12,18)",
                    "eligibility": "first previously ordered 28-pixel clean closures with legal budget-96 allocation",
                    "nominal_whole_k": REQUEST_K, "nominal_topic_whole_k": ceil(REQUEST_K * 1.18),
                    "outcome_exposure": "unopened and excluded from inventoried project QA parent IDs",
                    "source_photo_accesses": 0, "vlm_requests": 0, "training": False,
                    "reserve_freeze_sha256": reserve_pin, "source_metadata_freeze_sha256": source_pin,
                    "protocol_sha256": sha(protocol), "excluded_parents": sorted(exposed),
                    "eligible_by_height_band": counts, "queued_by_height_band": BANDS, "windows": windows})
    resize_source = Path(sys.modules[smart_resize.__module__].__file__)
    dependencies = {snapshot, protocol, RESERVE, RESERVE.parent / "freeze.json", SOURCE, SOURCE.parent / "freeze.json",
                    manifest, ledger_index, TOOLS.RENDERER, resize_source, *pins}
    save(out / "freeze.json", {"files": [TOOLS.entry(path) for path in sorted(dependencies)]})
    print("Metadata window frozen", verify_freeze(out), BANDS, flush=True)


def materialize(window, out, history, renderer, fetch_image, workers):
    window_pin = verify_freeze(window)
    locked = read(window / "window.json")
    exposed, history_paths, earlier, _ = history
    excluded = set(locked["excluded_parents"])
    metadata = {row["id"]: row for row in read(SOURCE)["items"]}
    plan = []
    for band, count in BANDS.items():
        rows = locked["windows"][band]
        if len(rows) != count or rows != sorted(rows, key=lambda row: row["reserve_rank"]):
            raise ValueError(f"Incorrect registered count or rank order in {band}")
        for selection in rows:
            item = metadata[selection["id"]]
            identity = ("id", "parent", "source_file_name", "source_url", "source_wh", "ocr_annotation_id")
            if (any(selection[key] != item[key] for key in identity)
                    or selection["original_height_band"] != item["height_band"]
                    or selection["glyph_height_native"] != item["glyph_height_native"]
                    or not intake.has_reference_aliases(item) or item["answers"] != item["original_answer_aliases"]):
                raise ValueError(f"Candidate does not bind the original question and annotation at {item['id']}")
            plan.append((selection, {**item, **selection, "reference_geometry": item["geometry"]}))
    parents = {item["parent"] for _, item in plan}
    if len(parents) != sum(BANDS.values()) or parents & (exposed | excluded):
        raise ValueError("An earlier physical or QA record overlaps the locked window")
    out.mkdir(exist_ok=False)
    (out / "rasters").mkdir()
    status(out, "historical_identity_check", attempted=0, prepared=0, review_batches=0, vlm_requests=0)
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    helper = Path(copy2(intake.__file__, out / Path(intake.__file__).name))
    registry, receipts, fingerprints = intake.prior.historical_registry(exposed | excluded)
    for path, attempts in earlier.items():
        for row in attempts:
            identity = row.get("identity")
            if isinstance(identity, dict) and IDENTITY_FIELDS <= identity.keys():
                registry.add(row["parent"], identity, str(path))
        fingerprints[str(path)] = sha(path)
    before = registry.snapshot_counts()
    manifest = out / "intake.json"
    save(manifest, {"window_freeze_sha256": window_pin, "window_sha256": sha(window / "window.json"),
                    "source_metadata_freeze_sha256": verify_freeze(SOURCE.parent), "window_counts": BANDS,
                    "new_parent_count": len(plan), "excluded_parents": sorted(exposed | excluded),
                    "no_ocr_or_pixel_delta_enrollment_gate": True, "model_outcomes_used": False,
                    "vlm_requests": 0, "training": False})
    pins = {snapshot, helper, manifest, window / "freeze.json", window / "window.json", SOURCE, TOOLS.RENDERER,
            Path(STAGE.__file__), Path(STAGE.shared.__file__), Path(STAGE.known.__file__),
            Path(intake.prior.__file__), Path(intake.fresh.__file__), Path(intake.GEOMETRY.__file__),
            Path(TOOLS.__file__), Path(intake.locator.__file__), *history_paths}
    save(out / "intake_freeze.json", {"files": [TOOLS.entry(path) for path in sorted(pins)]})
    intake_pin = STAGE.verify_intake(out)

    rows, attempts = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(plan), intake.BATCH_SIZE):
            index = offset // intake.BATCH_SIZE + 1
            label = f"batch_{index:02d}"
            accepted, wave = intake.stage_batch(out, label, plan[offset:offset + intake.BATCH_SIZE], pool,
                                                registry, renderer, fetch_image)
            rows.extend(accepted)
            attempts.extend(wave)
            status(out, "staging_blind_review", attempted=len(attempts), prepared=len(rows), review_batches=index,
                   vlm_requests=0)
    if ([row["id"] for row in attempts] != [item["id"] for _, item in plan]
            or len(rows) != len({row["blind_id"] for row in rows})):
        raise ValueError("The locked window was not attempted exactly once")
    save(out / "physical_audit.json", {"intake_freeze_sha256": intake_pin, "attempts": attempts,
         "registry_before": before, "registry_after": registry.snapshot_counts(), "registry_history": receipts,
         "supplemental_history_sha256": fingerprints, "vlm_requests": 0,
         "rejections": Counter(row["rejected"] for row in attempts if "rejected" in row)})
    save(out / "private_index.json", {"items": rows, "attempted": len(attempts), "prepared": len(rows),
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
    parser.add_argument("--window", type=Path, default=WINDOW)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=STAGE.shared.PARALLEL)
    args = parser.parse_args()
    if not 1 <= args.workers <= STAGE.shared.PARALLEL:
        parser.error(f"--workers must be between 1 and {STAGE.shared.PARALLEL}")
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import fetch_image, smart_resize

    window = args.window.resolve()
    renderer = TOOLS.frozen_renderer()
    history = exposure()
    if not window.exists():
        candidate_window(window, history, smart_resize, renderer)
    materialize(window, args.out_dir.resolve(), history, renderer, fetch_image, args.workers)


if __name__ == "__main__":
    main()
