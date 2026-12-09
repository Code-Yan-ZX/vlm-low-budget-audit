"""Adapt the frozen reserve review and intake to the native two-ROI input schema."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_reserve_intake as reserve
from scripts.rres_roi_readout.stroke_filter_prepare import pin


INTAKE = reserve.OUTPUT
BLIND = reserve.SUPPLY.ROOT / "cpu_infovqa_field_natural_holdout_reserve_blind_20261203"
OUTPUT = reserve.SUPPLY.ROOT / "cpu_infovqa_field_natural_holdout_reserve_schema_20261203"
INTAKE_SHA = "c5048dd6a079f10788e2825c15123ac2670eb52f78dce709e156521239fbf4a3"
BLIND_SHA = "cea8056519e7ae381925c93fc47118f8af4c4e5730c3c0e273ea0a044852f26e"
PAIR_KEYS = ("blind_pair_id", "blind_parent_id", "blind_ids")


def public_pairs(rows):
    return [{key: row[key] for key in PAIR_KEYS} for row in rows]


def verify_original(intake, review):
    original_pin, review_pin = verify_freeze(intake), verify_freeze(review)
    intake_path, review_path = intake / "manifest.json", review / "merged_review.json"
    manifest, human = read(intake_path), read(review_path)
    report = read(intake / "report.json")
    source = read(reserve.INPUT / "report.json")
    if (original_pin != INTAKE_SHA or review_pin != BLIND_SHA or verify_freeze(reserve.INPUT) != reserve.INPUT_FREEZE
            or report["source_intake_freeze_sha256"] != reserve.INPUT_FREEZE
            or manifest["source_intake_freeze_sha256"] != reserve.INPUT_FREEZE
            or human["intake_freeze_sha256"] != original_pin or human["vlm_requests"] or manifest["vlm_requests"]
            or manifest["training"] or manifest["model_outcomes_used"] or report["recent_input_identity_matches"]
            or manifest["source_model_exposure"] != "clear_in_checked_project_catalogs"
            or manifest["source_split"] != "TRAIN" or human["source_split"].casefold() != "train"
            or "independent_confirmation" in manifest or len(manifest["pairs"]) != 7 or len(manifest["items"]) != 14
            or [pair["source_image_id"] for pair in manifest["pairs"]] != source["withheld_by_limit"]):
        raise ValueError("Expected exactly the outcome-free reserved source and its authoritative blind adjudication")
    index = Path(manifest["review_pair_index"])
    pairs = read(index)["pairs"]
    if (sha(index) != human["pair_index_sha256"] or public_pairs(manifest["pairs"]) != pairs
            or public_pairs(human["pairs"]) != pairs
            or {row["blind_id"] for row in manifest["items"]} != {row["blind_id"] for row in human["decisions"]}
            or human["accepted_pair_parents"] != sum(row["status"] == "accept" for row in human["pairs"])):
        raise ValueError("Original blind pair order, decisions, or source membership differs")
    return manifest, human, intake_path, review_path


def adapt(intake, review, out):
    manifest, human, original_manifest, original_review = verify_original(intake, review)
    new_intake, new_review = out / "intake", out / "blind"
    out.mkdir(exist_ok=False)
    new_intake.mkdir()
    new_review.mkdir()
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    proof = out / "lineage.json"
    save(proof, {"original_intake_freeze_sha256": INTAKE_SHA, "original_blind_freeze_sha256": BLIND_SHA,
                 "original_intake_manifest": pin(original_manifest), "authoritative_adjudication": pin(original_review),
                 "primary_outcome_free_intake_sha256": reserve.INPUT_FREEZE,
                 "independence_scope": "Materialized remainder disjoint from staged parents and audited project inputs",
                 "intake_schema_change": "Added independent_confirmation=true only",
                 "blind_schema_change": "Rebound intake_freeze_sha256 only. Original decisions and scope are authoritative.",
                 "model_outcomes_used": False, "gpu_requests": 0})
    evidence = [proof, snapshot, intake / "freeze.json", review / "freeze.json", reserve.INPUT / "freeze.json",
                original_manifest, original_review, intake / "report.json"]
    corrected = new_intake / "manifest.json"
    save(corrected, {**manifest, "independent_confirmation": True})
    save(new_intake / "freeze.json", {"files": [pin(path) for path in [corrected, *evidence]]})
    adapter_intake_sha = verify_freeze(new_intake)
    rebound = new_review / "merged_review.json"
    save(rebound, {**human, "intake_freeze_sha256": adapter_intake_sha})
    save(new_review / "freeze.json", {"files": [pin(path) for path in [rebound, new_intake / "freeze.json", *evidence]]})
    assert {k: v for k, v in read(corrected).items() if k != "independent_confirmation"} == manifest
    assert {k: v for k, v in read(rebound).items() if k != "intake_freeze_sha256"} == {
        k: v for k, v in human.items() if k != "intake_freeze_sha256"
    }
    print(f"Adapted {len(manifest['pairs'])} pairs, {human['accepted_pair_parents']} accepted: "
          f"intake {adapter_intake_sha}, blind {verify_freeze(new_review)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--intake", type=Path, default=INTAKE)
    parser.add_argument("--blind", type=Path, default=BLIND)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    adapt(args.intake.resolve(strict=True), args.blind.resolve(strict=True), args.out.resolve())
