"""Freeze nested low-pixel HierText views for the causal receiver-grid study."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, __version__ as pillow_version

from scripts.rres_natural_roi.report import audit
from scripts.rres_repair.common import read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2]
NATURAL = ROOT / "outputs/rres_natural_roi"
DEFAULT_MANIFEST = NATURAL / "cpu_matched_crops_20261202/manifest.json"
DEFAULT_REFERENCE = NATURAL / "natural_roi_20261202"
DEFAULT_MAP = NATURAL / "cpu_receiver_map_20261202.json"
DEFAULT_OUTPUT = ROOT / "outputs/rres_roi_readout/cpu_nested_crops_20261202"
PROMPT = "Transcribe the word in the image. Return only the word."
OLD = {"native16": "low16", "native64": "low64"}
HISTORICAL_FILES = ("requests.jsonl", "status.json", "runtime.json", "gpu_gates.json", "worker_preflight.json",
                    "analysis/report.json", "freeze.json")
SHAPES = {16: (112, [1, 8, 8]), 64: (224, [1, 16, 16])}
BICUBIC = Image.Resampling.BICUBIC


def rgb_sha(image):
    return sha256(image.tobytes()).hexdigest()


def frozen_rgb(path, expected_sha, expected_rgb=None):
    if sha(path) != expected_sha:
        raise ValueError(f"Archived source bytes changed: {path}")
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    if expected_rgb is not None and rgb_sha(rgb) != expected_rgb:
        raise ValueError(f"Archived RGB changed: {path}")
    return rgb


def checked_map(path, manifest, input_freeze):
    record = read(path)
    small_at_large = [4 * (y // 2) + x // 2 for y in range(8) for x in range(8)]
    members = [[8 * (2 * y + dy) + (2 * x + dx) for dy in (0, 1) for dx in (0, 1)]
               for y in range(4) for x in range(4)]
    nearest = [group[-1] for group in members]
    required = {"manifest_sha256": sha(manifest), "preparation_freeze_sha256": input_freeze, "parents": 64,
                "view_arms": ["low16", "low64"], "merged_small_grid": [4, 4], "merged_large_grid": [8, 8],
                "small_donors_at_large_slots": small_at_large, "large_nearest_donors_at_small_slots": nearest,
                "large_members_per_small_cell": members, "bf16_nearest_roundtrip_exact": True,
                "bf16_mean_roundtrip_exact": True, "gpu_requests": 0}
    differences = [key for key, value in required.items() if record[key] != value]
    if (differences or [small_at_large[j] for j in nearest] != list(range(16))
            or sorted(j for group in members for j in group) != list(range(64))):
        raise ValueError(f"Receiver map does not match the exact nested physical lattice: {differences}")
    return record


def copy_receipts(reference, stage):
    entries = {}
    for name in HISTORICAL_FILES:
        source = reference / name
        target = stage / "reference" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        digest = sha(source)
        if sha(target) != digest:
            raise ValueError(f"Historical runtime or result copy changed: {name}")
        entries[name] = {"path": str(target.relative_to(stage)), "sha256": digest, "source_path": str(source)}
    return entries


def verify_canvas(image, view, layout, k, expected_gray):
    side, grid = SHAPES[k]
    x, y = layout["offset_xy"]
    w, h = layout["content_wh"]
    if (list(image.size) != [side, side] or view["wh"] != [side, side] or view["grid"] != grid
            or layout["canvas"] != side or view["requested_pixels"] != side**2
            or not (0 <= x < x + w <= side and 0 <= y < y + h <= side)):
        raise ValueError(f"Unexpected archive crop geometry: {view['path']}")
    outside = np.ones((side, side), dtype=bool)
    outside[y:y+h, x:x+w] = False
    if not np.all(np.asarray(image)[outside] == expected_gray):
        raise ValueError(f"Archived gray letterbox does not match the fixed crop: {view['path']}")


def build_item(row, manifest, stage, gray, inspected):
    uid = row["id"]
    if row["prompt"] != PROMPT or not row["word"].strip():
        raise ValueError(f"The original transcription task differs for {uid}")
    src_file, whole_file = (Path(row[name]).resolve(strict=True) for name in ("source_path", "whole_low_path"))
    raw = frozen_rgb(src_file, row["source_sha256"])
    whole = frozen_rgb(whole_file, row["whole_low_sha256"])
    if (list(raw.size) != row["original_source_wh"] or whole.width * whole.height != 247 * 784
            or row["whole_low_grid"] != [1, whole.height // 14, whole.width // 14]
            or raw.resize(whole.size, BICUBIC).tobytes() != whole.tobytes()):
        raise ValueError(f"Frozen whole-image low RGB does not replay from the same source for {uid}")
    roi = row["roi_normalized_xyxy"]
    box = [coord * whole.size[i % 2] for i, coord in enumerate(roi)]
    if (len(roi) != 4 or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)
            or any(row["views"][name]["source_box_xyxy"] != box for name in OLD.values())):
        raise ValueError(f"The two native crops no longer share the same source ROI for {uid}")
    layout = row["letterbox"]
    if any(layout["64"][name] != [2 * v for v in layout["16"][name]] for name in ("content_wh", "offset_xy")):
        raise ValueError(f"Native crop letterbox grids do not nest exactly for {uid}")

    folder = stage / "images" / uid
    folder.mkdir(parents=True)
    views, images = {}, {}
    for new, old in OLD.items():
        view = row["views"][old]
        origin = (manifest.parent / view["path"]).resolve(strict=True)
        if not origin.is_relative_to(manifest.parent):
            raise ValueError(f"Archived crop escapes its dataset: {uid}/{old}")
        image = frozen_rgb(origin, view["sha256"], view["rgb_sha256"])
        k = int(new.removeprefix("native"))
        bounds = layout[str(k)]
        verify_canvas(image, view, bounds, k, gray)
        content = whole.resize(tuple(bounds["content_wh"]), BICUBIC, box=tuple(box))
        replay = Image.new("RGB", image.size, gray)
        replay.paste(content, tuple(bounds["offset_xy"]))
        if replay.tobytes() != image.tobytes():
            raise ValueError(f"Archived crop did not replay from the shared physical low source for {uid}/{old}")
        path = folder / f"{new}.png"
        shutil.copyfile(origin, path)
        if sha(path) != view["sha256"]:
            raise ValueError(f"Native crop bytes changed in the runtime copy: {uid}/{new}")
        views[new] = {**view, "path": str(path.relative_to(stage))}
        images[new] = image
        inspected.add(origin)
    inspected.update((src_file, whole_file))

    originally = np.asarray(images["native16"])
    tiled = np.repeat(np.repeat(originally, 2, axis=0), 2, axis=1)
    if (tiled.shape != np.asarray(images["native64"]).shape
            or not all(np.array_equal(tiled[y::2, x::2], originally) for y in (0, 1) for x in (0, 1))):
        raise ValueError(f"Not an exact parity-preserving pixel expansion for {uid}")
    path = folder / "pixel64.png"
    png = Image.fromarray(tiled)
    png.save(path)
    view = {**views["native64"], "path": str(path.relative_to(stage)), "sha256": sha(path), "rgb_sha256": rgb_sha(png)}
    verify_canvas(png, view, layout["64"], 64, gray)
    with Image.open(path) as replay:
        if replay.mode != "RGB" or replay.tobytes() != png.tobytes():
            raise ValueError(f"Materialized pixel-repeat PNG did not replay: {uid}")
    views["pixel64"] = view
    pixel_changed = int(np.count_nonzero(np.any(tiled != np.asarray(images["native64"]), axis=2)))
    receipt = {"native_bytes_copied": True, "same_whole_247_source": True, "same_normalized_roi": True,
               "all_four_parity_slices_equal_native16": True, "pixel64_and_native64_differing_pixels": pixel_changed,
               "inherited_whole_low_sha256": row["whole_low_sha256"], "inherited_photograph_sha256": row["source_sha256"]}
    return {**row, "views": views, "preparation": receipt}


def verify_historical(reference, source, manifest):
    ledger, checks = audit(reference, manifest, source)
    published = read(reference / "analysis/report.json")
    fields = ("manifest_sha256", "ledger_sha256", "freeze_sha256", "counts", "complete_fixture_replays")
    if any(checks[key] != published["audit"][key] for key in fields):
        raise ValueError("Original runtime and published audit refer to different results")
    scores = {arm: sum(ledger[row["id"], arm]["answer"].strip().casefold() == row["word"].strip().casefold()
                       for row in source["items"]) for arm in OLD.values()}
    if scores != {arm: published["outcomes"]["casefold_exact"]["correct"][arm] for arm in OLD.values()}:
        raise ValueError("Recomputed original reference scores differ from the publication")
    return {"original_run_directory": str(reference), **checks,
            "casefold_exact_on_historical_low_inputs": scores,
            "historical_reserve_gate_views": read(reference / "status.json")["gate_views"]}


def build(manifest, reference, mapping, output):
    if output.exists():
        raise FileExistsError(f"Preserving the existing prepared dataset: {output}")
    data = read(manifest)
    items, fixtures = data["items"], data["fixtures"][:2]
    expected_fixtures = [row["id"] for row in fixtures]
    if (data["schema"] != 1 or data["dataset"] != "HierText validation" or len(items) != 64 or len(fixtures) != 2
            or not data["selection_frozen_before_model"] or len({r["parent"] for r in (*items, *fixtures)}) != 66):
        raise ValueError("Expected the old 64-parent exposed roster and first two archived reserves")
    input_freeze = verify_freeze(manifest.parent)
    transport = checked_map(mapping, manifest, input_freeze)
    history = verify_historical(reference, data, manifest)
    if list(history["historical_reserve_gate_views"]) != expected_fixtures:
        raise ValueError("Fixture IDs differ from the first two recorded reserve parents")
    gray = tuple(data["geometry"]["letterbox_rgb"])
    if len(gray) != 3 or len(set(gray)) != 1:
        raise ValueError("Expected the unchanged fixed gray letterbox")
    output.parent.mkdir(parents=True, exist_ok=True)
    inspected = {manifest, manifest.parent / "freeze.json", mapping, Path(__file__).resolve()}
    with TemporaryDirectory(prefix=".nested-crops-", dir=output.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        shutil.copyfile(Path(__file__).resolve(), stage / "prepare.py")
        shutil.copyfile(mapping, stage / "receiver_map.json")
        map_digest = sha(mapping)
        if sha(stage / "receiver_map.json") != map_digest:
            raise ValueError("Receiver-map snapshot bytes changed")
        history["files"] = copy_receipts(reference, stage)
        inspected.update(Path(rec["source_path"]) for rec in history["files"].values())
        prepared = {"items": [build_item(row, manifest, stage, gray, inspected) for row in items],
                    "fixtures": [build_item(row, manifest, stage, gray, inspected) for row in fixtures]}
        actual = prepared["items"] + prepared["fixtures"]
        stats = {"formal_parents": len(items), "reserve_parents": len(fixtures), "total_native_byte_copies": 2 * len(actual),
                 "whole_247_source_replays": len(actual), "pixel_repeat_parity_verified": len(actual),
                 "pixel64_differs_from_native64": sum(item["preparation"]["pixel64_and_native64_differing_pixels"] > 0 for item in actual),
                 "formal_strata": Counter(item["stratum"] for item in prepared["items"]), "gpu_requests": 0}
        geometry = {**data["geometry"], "pixel64_rule": "Repeat every RGB pixel of the complete native16 canvas on a 2×2 block.",
                    "small_large_canvas_wh": [[112, 112], [224, 224]], "same_source_roi_all_views": True}
        save(stage / "manifest.json", {"schema": 1, "dataset": "HierText validation", "kind": "nested_low_source_roi",
              "scope": "64 previously QA-exposed natural HierText parents and two prior reserve fixtures.",
              "source_manifest_sha256": sha(manifest), "source_preparation_freeze_sha256": input_freeze,
              "receiver_map_path": "receiver_map.json", "receiver_map_sha256": map_digest, "receiver_map": transport,
              "geometry": geometry, "historical": history, **prepared})
        save(stage / "preparation_audit.json", {"manifest_sha256": sha(stage / "manifest.json"), "pillow_version": pillow_version,
              "source_manifest": str(manifest), "source_preparation_freeze_sha256": input_freeze,
              "receiver_map_sha256": map_digest, "history": history, "stats": stats})
        files = [{"path": str(output / path.relative_to(stage)), "sha256": sha(path), "size": path.stat().st_size}
                 for path in sorted(stage.rglob("*")) if path.is_file()]
        files.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in sorted(inspected))
        save(stage / "freeze.json", {"files": files})
        stage.rename(output)
    print(output / "manifest.json", sha(output / "manifest.json"), verify_freeze(output), stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--receiver-map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.manifest.resolve(strict=True), args.reference.resolve(strict=True), args.receiver_map.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
