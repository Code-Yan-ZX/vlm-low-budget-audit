"""Apply the frozen two-tile CORD intervention to the rank-7–24 development tranche."""

from argparse import ArgumentParser
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import cord_digit_swap_prepare as first


STAGE = first.BASE / "cpu_cord_paired_price_expansion_20261202"
INTAKE = first.BASE / "cpu_cord_ranged_archive_expansion_20261202"
OUTPUT = first.BASE / "cpu_cord_digit_swap_expansion_panel_20261202"
SCOPE = "CORD TRAIN development digit transpositions, ranks 7–24"
FIRST_PANEL_PIN = "64dadf6202cdc0f302861ff9ce5b48e0b4990407cf740368100833fd40994a54"

# Candidate coordinates localized on grayscale views of just the designated
# original price. The prior original-source and low OCR were already frozen.
# No original review sheet, edited OCR or VLM result was inspected for this plan.
TILE_CELLS = {
    "train/744": ((163, 6, 170, 19), (170, 6, 177, 19)),
    "train/232": ((185, 28, 192, 41), (192, 28, 199, 41)),
    "train/140": ((176, 33, 184, 45), (184, 33, 192, 45)),
    "train/83": ((175, 11, 182, 24), (182, 11, 189, 24)),
    "train/735": ((178, 12, 186, 24), (186, 12, 194, 24)),
    "train/794": ((199, 14, 205, 24), (205, 14, 211, 24)),
    "train/337": ((174, 11, 181, 24), (181, 11, 188, 24)),
    "train/124": ((163, 4, 171, 17), (171, 4, 179, 17)),
}


def load_renderer():
    """Bind the initial renderer code in an adapter with expansion-local paths."""
    path = Path(first.__file__).resolve()
    spec = spec_from_file_location("_cord_digit_swap_renderer_expansion", path)
    renderer = module_from_spec(spec)
    spec.loader.exec_module(renderer)
    renderer.STAGE = STAGE
    renderer.TILE_CELLS = TILE_CELLS
    return renderer


def prepare(out):
    if out.exists():
        raise FileExistsError(f"Preserving {out}")
    origins = {
        "first_panel": first.OUTPUT, "stage": STAGE, "adjudication": STAGE / "adjudication",
        "intake": INTAKE, "independent_ocr": STAGE / "independent_ocr",
    }
    pins = {key: verify_freeze(path) for key, path in origins.items()}
    if pins["first_panel"] != FIRST_PANEL_PIN:
        raise ValueError("The initial six-receipt development renderer and manifest must stay unchanged")

    staged = read(STAGE / "private_index.json")["items"]
    physical = read(STAGE / "physical_audit.json")
    verdicts = {row["id"]: row for row in read(STAGE / "adjudication/report.json")["items"]}
    intake = {row["id"]: row for row in read(INTAKE / "manifest.json")["items"]}
    screened = {row["id"] for row in staged}
    excluded = {row["id"] for row in physical["excluded"]}
    ranks = {row["rank_in_screen"] for row in staged}
    if (physical["candidate_photos"] != 18 or physical["first_rank"] != 7 or physical["last_rank"] != 24
            or len(staged) != len(ranks) or len(intake) != 18 or len(staged) != len(screened)
            or not ranks <= set(range(7, 25)) or screened != verdicts.keys() or screened & excluded
            or screened | excluded != intake.keys() or any(row["split"] != "train" for row in staged)):
        raise ValueError("Variant inputs differ from the registered rank-7–24 TRAIN tranche")
    selections = {row["id"]: first.select_swap(row["fields"]) for row in staged}
    source_rows = {row["id"]: row for row in read(STAGE / "independent_ocr/report.json")["items"]}
    localized = {
        uid for uid, assignment in selections.items() if assignment is not None
        and all(readback["exact"] for fields in source_rows[uid]["arms"].values()
                for field in fields for readback in field.values())
    }
    if localized != TILE_CELLS.keys():
        raise ValueError("The frozen original OCR-screened universe differs from the manually localized digit supports")
    renderer = load_renderer()
    ocr = renderer.reader()
    qualified = []
    attempts = [{"id": row["id"], "status": "excluded", "reason": row["reason"]} for row in physical["excluded"]]
    direct_pins = {
        Path(__file__).resolve(), Path(first.__file__).resolve(), first.OCR_MODEL,
        STAGE / "private_index.json", STAGE / "physical_audit.json", STAGE / "adjudication/report.json",
        INTAKE / "manifest.json", STAGE / "independent_ocr/report.json",
        *(path / "freeze.json" for path in origins.values()),
    }
    with TemporaryDirectory(dir=out.parent, prefix=".cord-digit-swap-expansion-") as scratch:
        build = Path(scratch) / "panel"
        build.mkdir()
        copy2(STAGE / "protocol.md", build / "protocol.md")
        save(build / "plan.json", {
            "scope": SCOPE, "source_freezes": pins, "gpu_requests": 0, "manual_digit_cells": TILE_CELLS,
            "selection_rule": "first item in question order with distinct adjacent digits and no new leading zero",
            "raw_assignments_before_edited_ocr": selections,
        })
        for row in staged:
            uid = row["id"]
            verdict = verdicts[uid]
            status = {"id": uid, "blind_id": row["blind_id"], "status": "excluded"}
            four_prior = all(crop["both_name_exact"] and crop["both_price_exact"] for crop in verdict["ocr"].values())
            if (verdict["blind_verdict"]["decision"] != "accept" or not four_prior
                    or not verdict["manual_source_both_exact"] or not verdict["manual_low_both_exact"]):
                attempts.append({**status, "reason": "staged_blind_or_dual_name_price_ocr_gate"})
                continue
            if selections[uid] is None:
                attempts.append({**status, "reason": "no_adjacent_digit_swap_without_leading_zero"})
                continue
            if uid not in TILE_CELLS:
                raise ValueError(f"Original-page gate passed without a preregistered digit support: {uid}")
            source = INTAKE / "provenance" / (Path(intake[uid]["raw_file"]).stem + ".json")
            if sha(source) != intake[uid]["annotation_sha256"]:
                raise ValueError(f"Author annotation changed: {uid}")
            direct_pins.add(source)
            try:
                photo, audit = renderer.render_item(build, row, read(source), selections[uid], ocr)
            except ValueError as error:
                attempts.append({**status, "reason": str(error)})
                continue
            attempts.append(audit)
            if photo is not None:
                qualified.append(photo)
                direct_pins.add(Path(photo["raw"]["path"]))
                direct_pins.update(Path(view["path"]) for spec in photo["arms"].values()
                                   for view in spec["views"] if Path(view["path"]).is_absolute())
        manifest = {"scope": SCOPE, "source_freezes": pins, "count_staged": len(staged), "gpu_requests": 0,
                    "items": qualified}
        save(build / "manifest.json", manifest)
        save(build / "report.json", {
            **{key: value for key, value in manifest.items() if key != "items"},
            "candidate_receipts": len(intake), "qualified_count": len(qualified), "attempts": attempts,
            "exclusions": Counter(row["reason"] for row in attempts if row["status"] == "excluded"),
            "manifest_sha256": sha(build / "manifest.json"), "plan_sha256": sha(build / "plan.json"),
        })
        files = [{"path": str(out / path.relative_to(build)), "size": path.stat().st_size, "sha256": sha(path)}
                 for path in sorted(build.rglob("*")) if path.is_file()]
        files.extend({"path": str(path), "size": path.stat().st_size, "sha256": sha(path)} for path in sorted(direct_pins))
        save(build / "freeze.json", {"files": files})
        build.rename(out)
    print(f"{len(qualified)}/{len(intake)} expansion CORD transpositions qualified. Freeze {verify_freeze(out)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    prepare(parser.parse_args().out.resolve())
