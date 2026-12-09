"""Bind outcome-blind original-question referent reviews for ST-VQA."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2

from PIL import Image

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.stroke_filter_prepare import paste_crop, rgb_sha
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind
from scripts.rres_roi_readout.stvqa_transfer_worker import has_reference_aliases


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
METADATA = ROOT / "cpu_stvqa_transfer_candidates_20261202/manifest.json"
WINDOW = ROOT / "cpu_source_lowfail_window_20261202"
INTAKE = ROOT / "cpu_source_lowfail_intake_repaired_20261202"
OUTPUT = ROOT / "cpu_source_lowfail_blind_20261202"
STUDY = "stvqa_source_lowfail_20261202"
METHOD = ("Review only the original question, original source photo and outlined field. "
          "Accept readable, unambiguous fields that directly answer the question. "
          "Reject a different field or an answer requiring additional information. "
          "Record ambiguous or insufficiently readable fields as uncertain.")


def bound_files(folder):
    return {Path(stamp["path"]).resolve(): stamp for stamp in read(folder / "freeze.json")["files"]}


def public_reviews(intake, output):
    """Check decisions against public contact sheets without opening private identities."""
    batches = {}
    stimuli = {}
    for directory in sorted((intake / "review").glob("batch_*")):
        if not (directory / "freeze.json").is_file():
            continue
        review_pin = verify_freeze(directory)
        public = bound_files(directory)
        stimulus_file = directory / "stimuli.json"
        if stimulus_file not in public:
            raise ValueError(f"The review did not freeze the public stimuli within {directory}")
        cases = read(stimulus_file)
        if cases["schema"] != 1:
            raise ValueError(f"Unexpected blind-review schema at {stimulus_file}")
        batch_ids = []
        for row in cases["items"]:
            uid = row["blind_id"]
            sheet = (directory / row["sheet"]).resolve()
            if (set(row) != {"blind_id", "question", "sheet", "row"} or uid in stimuli or sheet not in public
                    or not sheet.is_relative_to(directory / "sheets") or row["row"] not in (1, 2, 3)):
                raise ValueError(f"Unknown, duplicate or misbound contact-sheet case {uid}")
            stimuli[uid] = {**row, "batch": directory.name}
            batch_ids.append(uid)
        batches[directory.name] = (directory, review_pin, batch_ids)
    decisions, receipts = {}, []
    for receipt in sorted((output / "decisions").glob("*.json")):
        claimed = read(receipt)
        directory, review_pin, batch_ids = batches[claimed["batch"]]
        if (claimed["review_freeze_sha256"] != review_pin or claimed["stimuli_sha256"] != sha(directory / "stimuli.json")
                or not claimed["review_method"].strip() or not claimed["items"]):
            raise ValueError(f"Reviewer did not bind the correct visual materials in {receipt}")
        for verdict in claimed["items"]:
            opaque_id = verdict["blind_id"]
            if (set(verdict) != {"blind_id", "reviewer", "decision", "reason"}
                    or opaque_id not in batch_ids or opaque_id in decisions
                    or verdict["decision"] not in ("accept", "reject", "uncertain")
                    or not verdict["reviewer"].strip() or not verdict["reason"].strip()):
                raise ValueError(f"Incomplete, unknown or duplicate blind verdict in {receipt}: {opaque_id}")
            decisions[opaque_id] = verdict
        receipts.append(receipt)
    return batches, stimuli, decisions, receipts


def registered_rows(window, intake, stimuli):
    """Reconcile the entire candidate window, including physical rejections."""
    window_pin, intake_pin = (verify_freeze(directory) for directory in (window, intake))
    window_path = window / "window.json"
    physical_path, index_path = (intake / name for name in ("physical_audit.json", "private_index.json"))
    intake_files = bound_files(intake)
    protocol, physical, private = map(read, (window_path, physical_path, index_path))
    planned = [(band, row) for band, rows in protocol["windows"].items() for row in rows]
    order = {row["id"]: (band, row) for band, row in planned}
    attempts = physical["attempts"]
    if (len(planned) != len(order) or len({row["parent"] for _, row in planned}) != len(planned)
            or {band: len(rows) for band, rows in protocol["windows"].items()} != protocol["queued_by_height_band"]
            or [row["id"] for row in attempts] != list(order)
            or any(doc.get("vlm_requests") != 0 for doc in (protocol, physical, private))
            or physical_path not in intake_files or index_path not in intake_files):
        raise ValueError("Physical intake differs from the fixed candidate window")
    materialized = {}
    for attempt in attempts:
        band, candidate = order[attempt["id"]]
        blind_id = attempt.get("blind_id")
        if (attempt["parent"] != candidate["parent"] or attempt["height_band"] != band
                or attempt["reserve_rank"] != candidate["reserve_rank"]
                or bool(blind_id) == bool(attempt.get("rejected"))):
            raise ValueError(f"No unique physical disposition at {attempt['id']}")
        if blind_id:
            if blind_id in materialized:
                raise ValueError(f"A blind ID appears twice at {attempt['id']}")
            materialized[blind_id] = candidate
    if ([row["blind_id"] for row in private["items"]] != list(materialized)
            or set(stimuli) != set(materialized)):
        raise ValueError("Public, private and physically materialized image identities differ")
    return window_pin, intake_pin, private["items"], materialized, attempts, intake_files


def check_layout(row, registered):
    """Check the frozen coordinates, including older Pillow in-place rectangle expansion."""
    actual = row["layout"]
    if actual == registered:
        return False
    origin = tuple(registered["origin_xy"])
    fit = registered["fit_wh"]
    rectangle = [*origin, origin[0] + fit[0], origin[1] + fit[1]]
    if actual != {**registered, "origin_xy": rectangle}:
        raise ValueError(f"Frozen layout changed at {row['id']}")
    common, low = row["arms"]["context_lowcrop"]["views"]
    high = row["arms"]["context_sourcecrop"]["views"][1]
    for image_path, box, view in ((common["path"], row["low_context_crop_box"], low),
                                  (row["raw"]["path"], registered["source_box"], high)):
        with Image.open(image_path) as before:
            replay = paste_crop(before.convert("RGB"), fit, origin, box)
        if rgb_sha(replay) != view["rgb_sha256"]:
            raise ValueError(f"Corrected coordinate representation changes prepared RGB at {row['id']}")
    return True


def merge(window, intake, output, metadata, *, study=STUDY):
    batches, stimuli, decisions, receipts = public_reviews(intake, output)
    if not stimuli or decisions.keys() != stimuli.keys():
        raise ValueError(f"Missing {len(stimuli.keys() - decisions.keys())} blind verdicts in finalized contact sheets")
    window_pin, intake_pin, rows, materialized, attempts, intake_files = registered_rows(window, intake, stimuli)
    if any(directory / "freeze.json" not in intake_files for directory, _, _ in batches.values()):
        raise ValueError("The whole intake freeze omitted a public batch")
    if metadata not in bound_files(metadata.parent):
        raise ValueError("The metadata freeze omitted the publisher answer manifest")
    metadata_pin = verify_freeze(metadata.parent)
    publisher = {row["id"]: row for row in read(metadata)["items"]}
    accepted, merged, replayed_layouts = [], [], []
    asset_pins = {}
    counts = {band: Counter() for band in read(window / "window.json")["windows"]}
    for attempt in attempts:
        counts[attempt["height_band"]]["attempted"] += 1
        if not attempt.get("blind_id"):
            counts[attempt["height_band"]]["physical_rejected"] += 1
    for row in rows:
        uid, blind_id = row["id"], row["blind_id"]
        source = publisher[uid]
        stimulus, decision = stimuli[blind_id], decisions[blind_id]
        candidate = materialized[blind_id]
        if (any(row[key] != source[key] for key in ("parent", "question", "prompt", "gold"))
                or row.get("original_height_band", row["height_band"]) != source["height_band"]
                or any(row[key] != candidate[key] for key in ("id", "parent", "reserve_rank"))
                or row["question"] != stimulus["question"] or not has_reference_aliases(source)
                or source["answers"] != source["original_answer_aliases"]
                or normalized_vote(row["gold"]) not in map(normalized_vote, source["answers"])):
            raise ValueError(f"Registered source, question, or alias identity changed at {uid}")
        if check_layout(row, candidate["layout"]):
            replayed_layouts.append(uid)
        verdict = decision["decision"]
        counts[row["height_band"]][verdict] += 1
        merged.append({"id": uid, "height_band": row["height_band"], "batch": stimulus["batch"], **decision})
        if verdict != "accept":
            continue
        for asset in (row["raw"], *(view for arm in row["arms"].values() for view in arm["views"])):
            path = Path(asset["path"])
            stamp = intake_files.get(path)
            if not path.is_absolute() or stamp is None or stamp["sha256"] != asset["sha256"]:
                raise ValueError(f"The intake did not bind an admitted asset at {uid}: {path}")
            asset_pins[path] = stamp
        accepted.append({**row, "layout": candidate["layout"], "answers": source["answers"],
                         "original_answer_aliases": source["original_answer_aliases"],
                         "blind_referent": decision})

    receipt, manifest, freeze = (output / name for name in ("merged_review.json", "manifest.json", "freeze.json"))
    snapshot = output / Path(__file__).name
    if any(path.exists() for path in (receipt, manifest, freeze, snapshot)):
        raise FileExistsError(f"Preserving the original blind review freeze at {output}")
    documents = {metadata, metadata.parent / "freeze.json", window / "window.json", window / "freeze.json",
                 intake / "physical_audit.json", intake / "private_index.json", intake / "freeze.json", *receipts}
    for directory, _, _ in batches.values():
        documents.update({directory / "stimuli.json", directory / "freeze.json"})
    lineage = {"window_freeze_sha256": window_pin, "intake_freeze_sha256": intake_pin, "metadata_freeze_sha256": metadata_pin}
    save(receipt, {"review_method": METHOD, **lineage, "counts_by_band": counts, "items": merged,
                   "public_review_freeze_sha256": {batch: pin for batch, (_, pin, _) in batches.items()},
                   "decision_receipts": {str(path): sha(path) for path in receipts},
                   "pillow_mutated_paste_boxes_replayed_raster_exact": replayed_layouts, "vlm_requests": 0})
    save(manifest, {"schema": 1, "study_kind": study, "source_kind": "independent_STVQA_COCO_Text_TRAIN",
                    "outcome_exposure": "previously_unanswered_in_project", "review_receipt_sha256": sha(receipt),
                    **lineage, "counts_by_band": counts, "items": accepted, "vlm_requests": 0, "training": False})
    copy2(__file__, snapshot)
    documents.update({receipt, manifest, snapshot})
    save(freeze, {"files": [asset_pins[path] if path in asset_pins else bind(path)
                             for path in sorted(asset_pins.keys() | documents)]})
    print("Blind intake frozen", verify_freeze(output), "accepted", len(accepted), "reviewed", len(merged), counts, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=Path, default=WINDOW)
    parser.add_argument("--intake", type=Path, default=INTAKE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--progress", action="store_true", help="Check sealed public sheets and verdicts without opening the private intake")
    args = parser.parse_args()
    intake, output = args.intake.resolve(), args.out.resolve()
    if args.progress:
        batches, _, decisions, _ = public_reviews(intake, output)
        for batch, (_, pin, ids) in batches.items():
            reviewed = sum(uid in decisions for uid in ids)
            print(batch, f"{reviewed}/{len(ids)} reviewed", pin)
    else:
        merge(args.window.resolve(), intake, output, METADATA.resolve())


if __name__ == "__main__":
    main()
