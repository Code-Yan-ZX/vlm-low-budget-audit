"""Bind author references after freezing the SlideVQA digit and question selection."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import slidevqa_numeric_adapter as blind_source
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = blind_source.INTAKE.parent
AUTHORS = ROOT / "cpu_slidevqa_original_gold_audit_20261203"
AUTHORS_SHA = "50a43ebcbd4ab653b16e2952e6246f574401cd20f30ec37f779a28b128520530"
INTAKE = ROOT / "cpu_slidevqa_numeric_only_intake_20261203_v2"
BLIND = ROOT / "cpu_slidevqa_numeric_only_blind_20261203_v2"


def run(intake, blind):
    prev_intake, prev_review = blind_source.INTAKE, blind_source.BLIND
    if verify_freeze(AUTHORS) != AUTHORS_SHA or any(path.exists() for path in (intake, blind)):
        raise ValueError("Use the frozen author-answer verification and independent new output paths")
    prev_pin, prev_blind_pin = verify_freeze(prev_intake), verify_freeze(prev_review)
    manifest, review, audit = (read(path) for path in
                               (prev_intake / "manifest.json", prev_review / "merged_review.json", AUTHORS / "report.json"))
    gold = {row["id"]: row for row in audit["records"]}
    if (review["intake_freeze_sha256"] != prev_pin or not audit["source_read_after_blind_set_frozen"]
            or audit["inference_requests"] or audit["adjudication_freeze_sha256"] != blind_source.FIELD_SHA
            or len(manifest["items"]) != len(gold) or manifest["vlm_requests"] or review["vlm_requests"]):
        raise ValueError("Source and blind manifest no longer match the independent author-answer audit")
    for item in manifest["items"]:
        author = gold[item["id"]]
        if (not author["question_exact"] or not author["equal_numeric_component"]
                or author["printed"] != item["value"]["text"]):
            raise ValueError(f"Author reference diverges from image-only adjudication at {item['id']}")
        item["answers"] = list(dict.fromkeys([author["author_answer"], *item["answers"]]))
        item["reference_scope"] = "Author reference plus exact independently OCR-verified printed numeral. " \
                                  "Author comparison was completed after the selection was frozen."
    common = {Path(__file__), AUTHORS / "report.json", AUTHORS / "freeze.json",
              prev_intake / "manifest.json", prev_intake / "freeze.json", prev_review / "merged_review.json",
              prev_review / "freeze.json", *(Path(item["raw"]["path"]) for item in manifest["items"])}
    intake.mkdir(exist_ok=False)
    mp = intake / "manifest.json"
    save(mp, {**manifest, "author_audit_sha256": AUTHORS_SHA, "previous_intake_sha256": prev_pin})
    snap = Path(copy2(__file__, intake / Path(__file__).name))
    save(intake / "freeze.json", {"files": [pin(path) for path in sorted(common | {mp, snap})]})
    digest = verify_freeze(intake)
    blind.mkdir(exist_ok=False)
    rp = blind / "merged_review.json"
    save(rp, {**review, "intake_freeze_sha256": digest, "prior_blind_sha256": prev_blind_pin,
              "author_answers_bound_after_original_blind_review": True})
    save(blind / "freeze.json", {"files": [pin(path) for path in sorted(
        common | {rp, mp, snap, intake / "freeze.json"})]})
    print("Verified author-reference adapter", digest, verify_freeze(blind))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--intake", type=Path, default=INTAKE)
    cli.add_argument("--blind", type=Path, default=BLIND)
    args = cli.parse_args()
    run(args.intake.resolve(), args.blind.resolve())


if __name__ == "__main__":
    main()
