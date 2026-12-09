"""Freeze nested HierText confirmation inputs using only data and geometry receipts."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from PIL import __version__ as pillow_version

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import prepare as prior


DEFAULT_MANIFEST = prior.ROOT / "outputs/rres_roi_readout/cpu_confirm_matched_20261202/manifest.json"
FORMAL_COUNT = 64
FIXTURE_COUNT = 2


def data_freeze(manifest):
    freeze = read(manifest.parent / "freeze.json")
    if any(Path(entry["path"]).name == "requests.jsonl" or "analysis" in Path(entry["path"]).parts
           for entry in freeze["files"]):
        raise ValueError("Confirmation preparation must use a data-only upstream freeze")
    files = {Path(row["path"]): row["sha256"] for row in freeze["files"]}
    if files.get(manifest) != sha(manifest):
        raise ValueError("Confirmation manifest is not covered by its data freeze")
    return verify_freeze(manifest.parent), files


def check_fresh_roster(path, items):
    freeze_digest, files = data_freeze(path)
    panel = read(path)
    audit_path = path.parent / "preparation_audit.json"
    if files.get(audit_path) != sha(audit_path):
        raise ValueError("Confirmation selection audit is not covered by its data freeze")
    audit = read(audit_path)
    if (panel["dataset"] != "HierText" or panel["split"] != "validation"
            or panel["stage"] != "raster_audit_complete" or audit["stage"] != panel["stage"]
            or any(audit[key] != 0 for key in ("gpu_requests", "ocr_calls", "qa_calls"))
            or len(panel["items"]) != len(items)):
        raise ValueError("Expected a completed outcome-blind HierText selection receipt")
    for fresh, item in zip(panel["items"], items, strict=True):
        if (any(fresh[key] != item[key] for key in ("id", "parent", "stratum", "word", "indices_zero_based"))
                or fresh["raw"]["sha256"] != item["source_sha256"]
                or fresh["views"]["native"]["sha256"] != item["whole_low_sha256"]):
            raise ValueError(f"Matched crop does not descend from the fresh roster: {item['id']}")
    return freeze_digest, files[audit_path]


def build(manifest, receiver_map, output):
    if output.exists():
        raise FileExistsError(f"Preserving the existing prepared dataset: {output}")
    input_freeze_path = manifest.parent / "freeze.json"
    input_freeze, input_files = data_freeze(manifest)
    input_sha = input_files[manifest]
    data = read(manifest)
    items, fixtures = data["items"], data["fixtures"][:FIXTURE_COUNT]
    roster = [*items, *fixtures]
    if (data["schema"] != 1 or data["dataset"] != "HierText validation"
            or data["selection_frozen_before_model"] is not True or not data.get("source_panel")
            or len(items) != FORMAL_COUNT or len(fixtures) != FIXTURE_COUNT
            or any(len({row[key] for row in roster}) != len(roster) for key in ("parent", "id"))
            or any(not row["id"] or Path(row["id"]).name != row["id"] or row["id"] in {".", ".."}
                   for row in roster)):
        raise ValueError("Expected 64 preregistered confirmation photos and two disjoint reserve fixtures")
    fresh_panel = Path(data["source_panel"]).resolve(strict=True)
    if input_files.get(fresh_panel) != sha(fresh_panel):
        raise ValueError("Fresh roster is not covered by the matched-crop freeze")
    fresh_freeze, fresh_audit = check_fresh_roster(fresh_panel, items)
    transport = prior.checked_map(receiver_map, manifest, input_freeze)
    map_sha = sha(receiver_map)
    gray = tuple(data["geometry"]["letterbox_rgb"])
    if len(gray) != 3 or len(set(gray)) != 1 or any(type(value) is not int or not 0 <= value <= 255 for value in gray):
        raise ValueError("Expected the fixed RGB gray letterbox")

    output.parent.mkdir(parents=True, exist_ok=True)
    inspected = {manifest, input_freeze_path, receiver_map}
    sources = {"independent_prepare.py": Path(__file__).resolve(), "prepare.py": Path(prior.__file__).resolve()}
    with TemporaryDirectory(prefix=".independent-nested-", dir=output.parent) as temporary:
        stage = Path(temporary) / "prepared"
        (stage / "source").mkdir(parents=True)
        for name, source in sources.items():
            copyfile(source, stage / "source" / name)
        copyfile(receiver_map, stage / "receiver_map.json")
        if sha(stage / "receiver_map.json") != map_sha:
            raise ValueError("Receiver-map snapshot bytes changed")
        prepared = {key: [prior.build_item(row, manifest, stage, gray, inspected) for row in rows]
                    for key, rows in (("items", items), ("fixtures", fixtures))}
        actual = prepared["items"] + prepared["fixtures"]
        stats = {"formal_parents": len(items), "reserve_parents": len(fixtures),
                 "total_native_byte_copies": 2 * len(actual), "whole_247_source_replays": len(actual),
                 "pixel_repeat_parity_verified": len(actual),
                 "pixel64_differs_from_native64": sum(
                     item["preparation"]["pixel64_and_native64_differing_pixels"] > 0 for item in actual),
                 "formal_strata": Counter(item["stratum"] for item in prepared["items"]), "gpu_requests": 0}
        geometry = {**data["geometry"], "pixel64_rule": "Repeat every RGB pixel of the complete native16 canvas on a 2×2 block.",
                    "small_large_canvas_wh": [[112, 112], [224, 224]], "same_source_roi_all_views": True}
        save(stage / "manifest.json", {"schema": 1, "dataset": data["dataset"], "kind": "nested_low_source_roi",
             "independent": True, "previously_answered_formal_parents": False,
             "scope": "64 previously unanswered formal HierText parents and two prior reserve fixtures.",
             "source_manifest_sha256": input_sha, "source_preparation_freeze_sha256": input_freeze,
             "receiver_map_path": "receiver_map.json", "receiver_map_sha256": map_sha, "receiver_map": transport,
             "geometry": geometry, **prepared})
        save(stage / "preparation_audit.json", {"manifest_sha256": sha(stage / "manifest.json"), "pillow_version": pillow_version,
             "source_manifest": str(manifest), "source_preparation_freeze_sha256": input_freeze,
             "fresh_selection_manifest_sha256": input_files[fresh_panel], "fresh_selection_freeze_sha256": fresh_freeze,
             "fresh_selection_audit_sha256": fresh_audit,
             "receiver_map_sha256": map_sha, "historical_qa_outcomes_loaded": False, "stats": stats})
        files = [{"path": str(output / path.relative_to(stage)), "sha256": sha(path), "size": path.stat().st_size}
                 for path in sorted(stage.rglob("*")) if path.is_file()]
        files.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in sorted(inspected))
        inputs = {row["path"]: row["sha256"] for row in files}
        if (inputs[str(manifest)] != input_sha or inputs[str(input_freeze_path)] != input_freeze
                or inputs[str(receiver_map)] != map_sha):
            raise ValueError("Confirmation data or map changed during preparation")
        save(stage / "freeze.json", {"files": files})
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print(output / "manifest.json", sha(output / "manifest.json"), verify_freeze(output), stats, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--receiver-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.manifest.resolve(strict=True), args.receiver_map.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
