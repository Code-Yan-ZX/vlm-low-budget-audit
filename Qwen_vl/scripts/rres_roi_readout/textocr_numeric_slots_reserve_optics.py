"""Apply the locked TextOCR primary geometry and OCR screen to ranks 17–24."""

from collections import Counter
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import textocr_numeric_slots_optics as original
from scripts.rres_roi_readout import textocr_numeric_slots_qwen3_run as optics_probe
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


OUT = original.OUT.with_name("cpu_textocr_numeric_slots_reserve_optics_20261203")
PRIMARY_PIN = "21b26a27d9873e11a200f54a18db972c64f10e936cdf7a6149e17ab683d6f6b4"
METADATA = original.metadata


def frozen_inputs():
    if (
        verify_freeze(METADATA.OUT) != original.INPUT_PIN
        or verify_freeze(original.OUT) != PRIMARY_PIN
    ):
        raise ValueError("The original roster or optical run identity changed")
    if sha(Path(original.__file__)) != sha(original.OUT / Path(original.__file__).name):
        raise ValueError("Active primary optical stage differs from its frozen source")
    manifest = read(METADATA.OUT / "manifest.json")
    roster = [row for row in manifest["items"] if row["metadata_panel"] == "reserve"]
    if [row["rank"] for row in roster] != list(range(17, 25)):
        raise ValueError(
            "Expected the complete preregistered TextOCR reserve, ranks 17–24"
        )
    pins = read(METADATA.OUT / "report.json")[
        "metadata_shard_sha256_from_prior_source_contract"
    ]
    pointers = [row["source_locator_only"] for row in roster]
    if any(
        Path(pointer["source_parquet"]).resolve().name
        != pins[pointer["source_parquet"]]
        for pointer in pointers
    ):
        raise ValueError("A reserve source blob locator changed")
    return roster, pointers


def historical_registry():
    operational = METADATA.operational
    helpers = operational.pilot
    questions = helpers.text_candidates(sorted(helpers.TEXT.glob("train-*.parquet")))
    metadata_paths = operational.metadata_paths
    with patch.object(
        operational,
        "metadata_paths",
        lambda: [p for p in metadata_paths() if not p.is_relative_to(METADATA.OUT)],
    ):
        registry, details = METADATA.history.historical_registry(questions)
    for row in read(original.OUT / "report.json")["rows"]:
        if row.get("raw"):
            uid = row["source_image_id"]
            registry.add(uid, row["source_identity"], f"TextOCR:TRAIN:{uid}")
    return registry, details


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    roster, pointers = frozen_inputs()
    registry, historic = historical_registry()
    helpers = METADATA.operational.pilot
    source = dict(
        helpers.source_values(
            pointers, ["image_id", "image_width", "image_height", "image"]
        )
    )
    if len(source) != len(roster):
        raise ValueError("Preregistered reserve source pointers are not all available")
    model, dependencies = original.optics.model_files()
    reader = original.optics.recognizer(model)
    renderer = METADATA.frozen_renderer()
    review = OUT / "review"
    review.mkdir(parents=True, exist_ok=False)
    paths, rows, strata = [], [], []
    for row, pointer in zip(roster, pointers, strict=True):
        receipt, files = original.stage_photo(
            OUT,
            row,
            source[pointer["source_parquet"], pointer["source_row"]],
            renderer,
            reader,
            registry,
        )
        rows.append(receipt)
        paths.extend(files)
        if receipt["accepted"]:
            raw = read_rgb(receipt["raw"])
            whole = read_rgb(receipt["context70"])
            words = optics_probe.read_author_words(raw, whole, reader, receipt)
            strata.append(
                {
                    "blind_id": receipt["id"],
                    "metadata_rank": row["rank"],
                    "strong_untreated_source_values": sum(
                        word["both_untreated_local_and_context_exact_confident"]
                        for word in words
                    ),
                    "low_local_source_values": sum(
                        word["local_ocr_exact_confident"]["anchor_low"]
                        for word in words
                    ),
                    "low_context_source_values": sum(
                        word["context70_ocr_exact_confident"] for word in words
                    ),
                    "high_raw_source_values": sum(
                        word["scene_raw_ocr_exact_confident"] for word in words
                    ),
                    "words": words,
                }
            )
    tally = Counter(row["reason"] for row in rows)
    report, stimuli, optical = (
        OUT / "report.json",
        review / "stimuli.json",
        OUT / "optical_strata.json",
    )
    save(
        stimuli,
        {
            "method": "Confirm each marked number is genuinely printed and appears once in the full image. "
            "Reject if either mark is a separate year, synthetic overlay or a substring of another token. "
            "Positions are physical and have no original QA.",
            "items": [
                {
                    "blind_id": row["id"],
                    "image": row["review_file"],
                    "marks": row["marked_boxes"],
                }
                for row in rows
                if row["accepted"]
            ],
        },
    )
    save(
        optical,
        {
            "scope": "Report original, context and local source readability separately under the primary protocol. "
            "These descriptive strata do not change optical admission.",
            "rows": strata,
        },
    )
    save(
        report,
        {
            "scope": "Apply frozen primary 70+8+8 CPU optics unchanged to the eight held-out reserve photographs. "
            "Optical passes still require blind whole-photo physical source verification.",
            "intake_freeze_sha256": original.INPUT_PIN,
            "primary_optics_freeze_sha256": PRIMARY_PIN,
            "original_image_reads": len(roster),
            "outcome_reads": 0,
            "vlm_requests": 0,
            "training": False,
            "stage_counts": tally,
            "historical_registry": historic,
            "rows": rows,
        },
    )
    code = Path(copy2(__file__, OUT / Path(__file__).name))
    files = (
        report,
        stimuli,
        optical,
        code,
        METADATA.OUT / "freeze.json",
        original.OUT / "freeze.json",
        Path(original.__file__),
        Path(optics_probe.__file__),
        *dependencies,
        *paths,
    )
    save(OUT / "freeze.json", {"files": [pin(path) for path in files]})
    print(verify_freeze(OUT), dict(tally), flush=True)


if __name__ == "__main__":
    main()
