"""Freeze native 25%-target rasters for the same 86-token optical panel."""

from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import external_target_digit_dose_qwen3_run as dose
from scripts.rres_roi_readout import (
    infovqa_unasked_percentage_distractor_optics as source,
)
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = source.OUT.with_name(
    "cpu_infovqa_unasked_percentage_distractor_target_dose86_20261203"
)
SOURCE_PIN = "3612fb3b7a7fddc2cf798437181a2769197da56f44216e67fe3186a275acff21"


def main():
    if verify_freeze(source.OUT) != SOURCE_PIN:
        raise ValueError(
            "Use the exact registered source optics with two matched signed dose controls"
        )
    qual = read(source.OUT / "report.json")
    cases = [case for case in qual["cases"] if case["both_gates_passed"]]
    OUT.mkdir(exist_ok=False)
    model, dependencies = source.OCR.model_files()
    reader = source.OCR.recognizer(model)
    findings = []
    for case in cases:
        target = case["fields"]["target"]
        low, high = (target["variants"][arm] for arm in (dose.LOW, dose.TRUE))
        grid = [1, low["wh"][1] // 16, low["wh"][0] // 16]
        if grid[1] * grid[2] // 4 != 8 or low["wh"] != high["wh"]:
            raise ValueError("Target dose uses the original eight merged visual tokens")
        variants, report = dose.render_target(
            OUT,
            {**low, "grid": grid},
            {**high, "grid": grid},
            target["optics"],
            target["printed"],
            reader,
        )
        findings.append(
            {
                "parent": case["parent"],
                "uid": case["uid"],
                "original_question": case["original_question"],
                "target_25": variants[2],
                "target_100": variants[8],
                "target_0_optional_context": low,
                "rival_variants": case["fields"]["competitor"]["variants"],
                "optics": report,
            }
        )
    out = OUT / "report.json"
    save(
        out,
        {
            "source_freeze_sha256": SOURCE_PIN,
            "scope": "Ten optically qualified cases from the same preoutcome twelve. Semantic eligibility remains separate.",
            "levels_eighths": [2, 8],
            "optional_context_level_eighths": 0,
            "all_arms_share_target_pixels_within_dose": True,
            "gpu_requests": 0,
            "items": findings,
        },
    )
    code = Path(copy2(__file__, OUT / Path(__file__).name))
    deps = (
        code,
        out,
        Path(dose.__file__),
        source.OUT / "freeze.json",
        *dependencies,
        *OUT.glob("*-dose25.png"),
    )
    save(OUT / "freeze.json", {"files": [pin(path) for path in deps]})
    print(
        verify_freeze(OUT),
        sum(row["optics"]["readings"]["2"]["exact_confident"] for row in findings),
        len(findings),
        flush=True,
    )


if __name__ == "__main__":
    main()
