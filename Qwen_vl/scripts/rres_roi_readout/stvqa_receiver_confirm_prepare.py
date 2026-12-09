"""Freeze a new outcome-blind ST-VQA receiver-confirmation roster."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import operational_confirm_candidates as known
from scripts.rres_roi_readout import stvqa_transfer_prepare as shared


OUTPUT = shared.BUCKET / "cpu_stvqa_receiver_confirm_20261202"
OLD = shared.OUTPUT
QUEUE = shared.METADATA / "review_queue.json"
SALT = "rres-independent-stvqa-receiver-confirm-20261202"
ENROLLMENT = "stvqa_receiver_confirm_20261202"
CAPS = {"h00_06": 24, "h06_09": 24, "h09_12": 24, "h12_24": 24, "h24_64": 28}
EDGES = (0, 6, 9, 12, 24, 64)


def registered_previous_sources():
    primary = OLD / "review"
    strict = OLD / "strict/review"
    bundles = sorted(path.parent for folder in (primary, strict) for path in folder.glob("*/private_index.json"))
    if len(bundles) != 6:
        raise ValueError("Expected all five broad and one strict previous review capsules")
    registry, panels = {}, {}
    for folder in bundles:
        panel = verify_freeze(folder)
        path = folder / "private_index.json"
        data = read(path)["items"]
        panels[str(path)] = {"sha256": sha(path), "panel_freeze_sha256": panel, "parents": len(data)}
        for row in data:
            old = registry.setdefault(row["parent"], row)
            if row["raw"]["sha256"] != old["raw"]["sha256"] or row["source_dhash64"] != old["source_dhash64"]:
                raise ValueError(f"Conflicting decoded fingerprints for prior parent {row['parent']}")
    if len(registry) != 186:
        raise ValueError("The previous reviewed and materialized parent union changed")
    return registry, panels


def digest(row):
    message = f"{SALT}/{row['height_band']}/{row['parent']}".encode("utf-8")
    return sha256(message).hexdigest()


def choose_queue(out, prior, panels):
    metadata_pin = verify_freeze(shared.METADATA)
    path = shared.METADATA / "manifest.json"
    manifest = read(path)
    queue = read(QUEUE)
    if queue["candidate_manifest_sha256"] != sha(path) or queue["candidate_freeze_sha256"] != metadata_pin:
        raise ValueError("The strict candidate queue no longer attests its canonical metadata")
    strict_ids = {key for group in queue["all_ordered_eligible_ids_by_band"].values() for key in group}
    by_band = {name: [] for name in CAPS}
    for row in manifest["items"]:
        if row["id"] in strict_ids and row["parent"] not in prior:
            by_band[row["height_band"]].append(row)
    for index, (name, rows) in enumerate(by_band.items()):
        rows.sort(key=lambda row: (digest(row), row["id"]))
        if not all(EDGES[index] <= row["glyph_height_native"] < EDGES[index + 1]
                   and 220 <= row["native"]["actual_visual_k"] <= 300 for row in rows):
            raise ValueError(f"Native stock budgets or projected size bounds changed for {name}")
        by_band[name] = [{**row, "previous_selection_rank": row["selection_rank"], "selection_rank": rank,
                          "receiver_enrollment_rank_sha256": digest(row)} for rank, row in enumerate(rows, 1)]
    if len({row["parent"] for items in by_band.values() for row in items}) != 2110:
        raise ValueError("The known disjoint prospective metadata reserve of 2110 parents changed")
    summary = {"source_candidate_freeze_sha256": metadata_pin, "source_candidate_manifest_sha256": sha(path),
               "source_strict_queue_sha256": sha(QUEUE), "previous_blind_stage_provenance": panels,
               "excluded_prior_stage_parents": sorted(prior), "targets": shared.BANDS, "review_caps": CAPS,
               "source_band_population": {name: len(rows) for name, rows in by_band.items()},
               "fixed_order_per_band": {name: [{"id": row["id"], "parent": row["parent"], "rank": row["selection_rank"],
                 "priority_sha256": row["receiver_enrollment_rank_sha256"]} for row in rows] for name, rows in by_band.items()},
               "rank_salt": SALT, "frozen_before_image_bodies_read": True, "source_model_outcomes_accessed": False}
    save(out / "enrollment_queue.json", summary)
    proofs = [out / "enrollment_queue.json", path, QUEUE, shared.METADATA / "freeze.json", Path(__file__).resolve(),
              *(Path(path) for path in panels)]
    save(out / "enrollment_freeze.json", {"files": [shared.review_tools.entry(file) for file in proofs]})
    return by_band, summary


def prepare(out):
    if out.exists():
        raise FileExistsError(f"Preserving the existing receiver-confirmation staging: {out}")
    out.mkdir(parents=True)
    (out / "review").mkdir()
    prior, panels = registered_previous_sources()
    by_band, queue = choose_queue(out, prior, panels)
    status = {"stage": "raster_screening", "enrollment_queue_sha256": sha(out / "enrollment_queue.json"),
              "bands": {}, "gpu_requests": 0}
    save(out / "stage.json", status)
    registry, historical = shared.geometry_tools.historical_registry()
    for parent, row in prior.items():
        known.index_row(registry, row, {}, f"prior_materialized_review:{parent}")
    registry.parents.update(prior)
    before = registry.snapshot_counts()
    renderer = shared.review_tools.frozen_renderer()
    functions = shared.geometry_tools.load_functions()
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import fetch_image

    with ThreadPoolExecutor(max_workers=shared.PARALLEL) as pool:
        for name, rows in by_band.items():
            window = rows[:CAPS[name] + shared.PARALLEL]
            pending = {row["id"]: pool.submit(shared.source_image, row) for row in window}
            status["bands"][name] = shared.stage_band(out, name, window, pending, CAPS[name], registry, renderer,
                                                       functions, fetch_image, queue["source_candidate_freeze_sha256"])
            for future in pending.values():
                future.cancel()
            save(out / "stage.json", status)
    save(out / "physical_registry.json", {"previous_stage_review_parents": len(prior), "before": before,
         "after": registry.snapshot_counts(), "historical": historical, "strict_queue_sha256": sha(QUEUE),
         "candidate_manifest_sha256": queue["source_candidate_manifest_sha256"],
         "candidate_freeze_sha256": queue["source_candidate_freeze_sha256"], "gpu_requests": 0})
    status["stage"] = "awaiting_blind_referent_review"
    save(out / "stage.json", status)


def finalize(out, reviews):
    names = ("images", "manifest.json", "review_receipt.json", "preparation_audit.json", "freeze.json")
    if any((out / name).exists() for name in names):
        raise FileExistsError(f"Preserving the existing receiver-confirmation package: {out}")
    enrollment_freeze = read(out / "enrollment_freeze.json")
    for entry in enrollment_freeze["files"]:
        if sha(Path(entry["path"])) != entry["sha256"]:
            raise ValueError("The preregistered new enrollment queue changed")
    queue = read(out / "enrollment_queue.json")
    previous = set(queue["excluded_prior_stage_parents"])
    with TemporaryDirectory(dir=out, prefix=".receiver-confirm-final-") as scratch:
        work = Path(scratch)
        (work / "review").symlink_to(out / "review", target_is_directory=True)
        (work / "physical_registry.json").symlink_to(out / "physical_registry.json")
        shared.finalize(work, reviews)
        frozen = read(work / "freeze.json")
        manifest = read(work / "manifest.json")
        rows = manifest["items"]
        counts = Counter(row["height_band"] for row in rows)
        final_ids = {row["parent"] for row in rows}
        if counts != shared.BANDS or len(final_ids) != 64 or final_ids & previous:
            raise ValueError("Receiver confirmation readiness is not parent-independent")
        enrollment_sha = sha(out / "enrollment_queue.json")
        manifest.update(roster_enrollment=ENROLLMENT, roster_exposure="independent_of_prior_stvqa_broad_and_strict_review",
                        enrollment_queue_sha256=enrollment_sha, previous_blind_stage_excluded_parents=len(previous))
        save(work / "manifest.json", manifest)
        audit = read(work / "preparation_audit.json")
        audit.update(roster_enrollment=ENROLLMENT, enrollment_queue_sha256=enrollment_sha,
                     previous_blind_stage_excluded_parents=len(previous), excluded_parent_intersection=0)
        save(work / "preparation_audit.json", audit)
        for entry in frozen["files"]:
            physical = Path(entry["path"])
            if physical.is_relative_to(work):
                relative = physical.relative_to(work)
                relocated = physical.resolve() if relative.parts[0] == "review" else out / relative
                entry.update(path=str(relocated), sha256=sha(physical), size=physical.stat().st_size)
        new_entries = [*enrollment_freeze["files"], shared.review_tools.entry(out / "enrollment_freeze.json")]
        frozen["files"] = list({row["path"]: row for row in (*frozen["files"], *new_entries)}.values())
        save(work / "freeze.json", frozen)
        stage = read(work / "stage.json")
        stage.update(freeze_sha256=sha(work / "freeze.json"), enrollment_queue_sha256=enrollment_sha,
                     roster_enrollment=ENROLLMENT, previous_blind_stage_excluded_parents=len(previous))
        for name in names:
            (work / name).rename(out / name)
        if verify_freeze(out) != stage["freeze_sha256"]:
            raise ValueError("The final new enrollment freeze did not survive its move")
        save(out / "stage.json", stage)
    return out / "manifest.json"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    staging, ending = stages.add_parser("prepare"), stages.add_parser("finalize")
    for mode in (staging, ending):
        mode.add_argument("--output", type=Path, default=OUTPUT)
    ending.add_argument("--reviews", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.output.resolve())
    else:
        print(finalize(args.output.resolve(), args.reviews.resolve(strict=True)), flush=True)
