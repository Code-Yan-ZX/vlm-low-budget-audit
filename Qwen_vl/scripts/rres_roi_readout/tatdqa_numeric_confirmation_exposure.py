"""Audit the new TAT-DQA TRAIN physical roster against recently staged source inputs."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2

from scripts.rres_keep_where.data import NearIndex
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import pin
from scripts.rres_roi_readout.tatdqa_numeric_confirmation_intake import OUT


EXPOSURE = OUT.with_name("cpu_tatdqa_numeric_confirmation_exposure_20261203")
NEWER_RECEIPTS = (
    ("cpu_infovqa_field_train_00_07_unasked_crossed_20261203", "report.json", "identity_audit", "parent"),
    ("cpu_dude_sample_field_intake_20261203", "report.json", "audit", "document_id"),
    ("cpu_dude_mirror_field_intake_20261203", "report.json", "pages", "mirror_page_id"),
    ("cpu_chartqa_field_ocr_reserve_20261203", "report.json", "physical_identity_checks", "parent"),
    ("cpu_slidevqa_field_intake_20261203", "intake.json", "rows", "doc_id"),
)
HASHES = ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")


def audit(intake, out):
    source = verify_freeze(intake)
    rows = read(intake / "manifest.json")["items"]
    parents = {row["parent"]: row["source_identity"] for row in rows}
    exact, near, sources = {}, NearIndex(), []
    paths = {intake / "freeze.json", intake / "manifest.json"}
    for dirname, filename, group, identifier in NEWER_RECEIPTS:
        root = intake.parent / dirname
        digest = verify_freeze(root)
        path = root / filename
        entries = read(path)[group]
        sources.append({"directory": dirname, "frozen_input_sha256": digest, "identity_rows": len(entries)})
        paths.update((path, root / "freeze.json"))
        for entry in entries:
            ident = entry["identity"]
            parent_id = str(entry[identifier])
            exact.update({ident[key]: parent_id for key in HASHES})
            near.add(ident["dhash64"], ident["image_size"], parent_id)
    receipts = []
    for parent, ident in parents.items():
        matches = sorted({exact[ident[key]] for key in HASHES if ident[key] in exact})
        radius_hit = near.match(ident["dhash64"], ident["image_size"])
        receipts.append({"parent": parent, "exact_matches": matches, "near_match": radius_hit})
    out.mkdir(exist_ok=False)
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    report = out / "report.json"
    bad = sum(bool(row["exact_matches"] or row["near_match"]) for row in receipts)
    save(report, {"intake_freeze_sha256": source, "source_inventories": sources, "parents": len(receipts),
                  "duplicate_parents": bad, "matches": receipts, "model_outcomes_read": False,
                  "prior_catalog_coverage": "Supplemental recently staged source rasters; canonical earlier history bound by intake."})
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths | {snapshot, report})]})
    print(f"Additional checked inventories: {len(sources)}, parents: {len(receipts)}, matches: {bad}; {verify_freeze(out)}", flush=True)


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("--intake", type=Path, default=OUT)
    args.add_argument("--out", type=Path, default=EXPOSURE)
    opts = args.parse_args()
    audit(opts.intake.resolve(strict=True), opts.out.resolve())
