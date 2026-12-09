"""Stage the predeclared [24, 64) review capsule without changing broad receipts."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import operational_confirm_candidates as known
from scripts.rres_roi_readout import stvqa_transfer_prepare as source


BAND = "h24_64"
QUEUE = source.METADATA / "review_queue.json"


def strict_dir(out):
    return out / "strict" / "review" / BAND


def prepare(out):
    queue, manifest = read(QUEUE), source.METADATA / "manifest.json"
    pin = verify_freeze(source.METADATA)
    if queue["candidate_freeze_sha256"] != pin or queue["candidate_manifest_sha256"] != sha(manifest):
        raise ValueError("The strict height-band queue does not identify the frozen ordered candidates")
    review = out / "review"
    broad = review / BAND
    if sha(broad / "freeze.json") != verify_freeze(broad):
        raise ValueError("The previous same-cohort source JPEGs do not verify")
    downloaded = {row["id"]: row for row in read(broad / "private_index.json")["items"]}
    by_id = {row["id"]: row for row in read(manifest)["items"]}
    pref = queue["review_ids_by_band"][BAND]
    reserve = queue["all_ordered_eligible_ids_by_band"][BAND]
    if len(pref) != 36 or pref != reserve[:36]:
        raise ValueError("The frozen first 36 strict guard positions changed")
    items = [by_id[key] for key in reserve[:48]]
    if any(not 24 <= row["glyph_height_native"] < 64 for row in items):
        raise ValueError("The predeclared [24, 64) height boundary is violated")

    def retrieve(row):
        previous = downloaded.get(row["id"])
        if previous is None:
            return source.source_image(row)
        path = broad / previous["raw"]["path"]
        if sha(path) != previous["raw"]["sha256"]:
            raise ValueError("A frozen same-cohort broad JPEG changed")
        return path.read_bytes(), dict(previous["http"], reused_same_cohort=True)

    new_root = out / "strict"
    (new_root / "review").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=source.PARALLEL) as pool:
        pending = {row["id"]: pool.submit(retrieve, row) for row in items}
        registry, _ = source.geometry_tools.historical_registry()
        for band in source.BANDS:
            if band == BAND:
                continue
            folder = review / band
            verify_freeze(folder)
            for row in read(folder / "private_index.json")["items"]:
                known.index_row(registry, row, {}, f"{folder}#{row['id']}")
        renderer, functions = source.review_tools.frozen_renderer(), source.geometry_tools.load_functions()
        sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
        from qwen_vl_utils import fetch_image

        stats = source.stage_band(new_root, BAND, items, pending, 36, registry, renderer, functions, fetch_image, pin)
        for future in pending.values():
            future.cancel()
    save(new_root / "stage.json", {"stage": "strict_guard_ready", "queue_sha256": sha(QUEUE), **stats,
                                   "first_broad_freeze_sha256": sha(broad / "freeze.json"), "gpu_requests": 0})
    return strict_dir(out) / "stimuli.json"


def finalize(out, reviews):
    if any((out / name).exists() for name in ("images", "manifest.json", "freeze.json")):
        raise FileExistsError(f"Preserving the existing final package: {out}")
    guard = strict_dir(out)
    if not all(24 <= item["glyph_height_native"] < 64 for item in read(guard / "private_index.json")["items"]):
        raise ValueError("Strict guard review contains a non-guard parent")
    verify_freeze(guard)
    with TemporaryDirectory(dir=out, prefix=".stvqa-strict-final-") as scratch:
        work = Path(scratch)
        (work / "review").mkdir()
        (work / "physical_registry.json").symlink_to(out / "physical_registry.json")
        for band in source.BANDS:
            folder = guard if band == BAND else out / "review" / band
            (work / "review" / band).symlink_to(folder, target_is_directory=True)
        source.finalize(work, reviews)
        frozen = read(work / "freeze.json")
        for entry in frozen["files"]:
            physical = Path(entry["path"])
            if physical.is_relative_to(work):
                relative = physical.relative_to(work)
                entry["path"] = str(physical.resolve() if relative.parts[0] == "review" else out / relative)
        frozen["files"].extend(source.review_tools.entry(path) for path in
                              (QUEUE, Path(__file__).resolve(), out / "strict" / "stage.json"))
        save(work / "freeze.json", frozen)
        output = read(work / "stage.json")
        output.update(strict_guard_review=True, strict_queue_sha256=sha(QUEUE), freeze_sha256=sha(work / "freeze.json"))
        for name in ("images", "manifest.json", "review_receipt.json", "preparation_audit.json", "freeze.json"):
            (work / name).rename(out / name)
        if verify_freeze(out) != output["freeze_sha256"]:
            raise ValueError("The final strict-input freeze did not survive its move")
        save(out / "stage.json", output)
    return out / "manifest.json"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    staging, ending = stages.add_parser("prepare"), stages.add_parser("finalize")
    for mode in (staging, ending):
        mode.add_argument("--output", type=Path, default=source.OUTPUT)
    ending.add_argument("--reviews", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.output.resolve()) if args.stage == "prepare" else
          finalize(args.output.resolve(), args.reviews.resolve(strict=True)), flush=True)
