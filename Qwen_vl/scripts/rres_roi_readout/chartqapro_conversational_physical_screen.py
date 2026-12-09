"""Review the 12 registered ChartQAPro pairs before any fixed-budget raster intake."""

from collections import Counter
from pathlib import Path
from shutil import copy2

import pyarrow.parquet as pq

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import chartqapro_original_pair_supply as source
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = source.OUT.with_name("cpu_chartqapro_conversational_physical_screen86_20261203")
SOURCE_PIN = "7c24166b1de3daa84260b212d3f68d24943e478dd2cd7647a8c9295b6d355603"
SCOPE = "standalone_worded_conversational_sensitivity"
DECISIONS = {
    (1059, 0): ("derived", "Asks for a quotient of two separately named chart series."),
    (1059, 6): (
        "prior_turn",
        "The states referred to by “these” come from earlier turns.",
    ),
    (1181, 4): (
        "derived",
        "Asks for a difference between the preceding share and the Gujarati share.",
    ),
    (1347, 1): (
        "derived",
        "Asks how much less the scenario total is than the previous answer.",
    ),
    (1254, 2): (
        "prior_turn",
        "The quantity denoted by “this” has no independent referent.",
    ),
    (1254, 3): ("derived", "Asks for a difference from the previous percentage."),
    (1092, 2): (
        "derived",
        "Requires finding a minimum and subtracting it from the earlier answer.",
    ),
    (1311, 0): ("count_or_compare", "Asks to count buildings visible in the chart."),
    (1311, 3): ("derived", "“How much taller” requires a height difference."),
    (709, 0): (
        "count_or_compare",
        "The Factoid asks to count schools below a salary threshold.",
    ),
    (1065, 1): (
        "derived",
        "Requires ranking provinces, adding two counts and dividing by an overall count.",
    ),
    (1120, 0): (
        "derived",
        "Requires finding two ranked genres and taking their ratio.",
    ),
    (1120, 4): (
        "prior_turn",
        "Asks for a ratio involving “that value” from the conversation.",
    ),
    (1111, 4): ("derived", "Asks for a quotient of two country-series values."),
    (1112, 0): ("count_or_compare", "Asks for the maximum across the time series."),
    (1101, 0): ("derived", "Asks for percentage growth between two dated prices."),
    (1113, 3): ("derived", "Asks for a quotient of two environmental cleanup counts."),
}


def register():
    if verify_freeze(source.OUT) != SOURCE_PIN:
        raise ValueError("Use the exact frozen ChartQAPro TEST shortlist")
    metadata = read(source.OUT / "report.json")
    roster = metadata["roster"]
    if (
        len(roster) != 12
        or len({row["parent"] for row in roster}) != 12
        or any(row["scope"] != SCOPE for row in roster)
        or metadata["pixel_decodes"]
        or metadata["counts"].get("encoded_pair_parents/standalone_author_factoids", 0)
    ):
        raise ValueError(
            "The preselected conversational cohort or Factoid count changed"
        )
    out = OUT / "preparation"
    out.mkdir(parents=True, exist_ok=False)
    script = Path(copy2(__file__, out / Path(__file__).name))
    path = out / "protocol_and_roster.json"
    save(
        path,
        {
            "source_freeze_sha256": SOURCE_PIN,
            "fixed_visual_k": [70, 8, 8],
            "actual_total_visual_k": 86,
            "geometry": "If a pair passes text review, use a fixed whole-chart 70-token view and two clean disjoint native "
            "8-token crops. Preserve actual pixels and positions outside the named support; compare low, real "
            "and equal-dose shuffle. Require two original referents, exact independent OCR and visual review.",
            "metadata_filter": "Each original question must target one directly printed numeral without preceding turns, "
            "arithmetic, estimated graph positions, rankings or counting chart marks. Two distinct "
            "numbers must share numeric type and be uniquely attached to their respective referents.",
            "cohort": SCOPE,
            "primary_standalone_factoid_parents": 0,
            "roster": roster,
            "raster_decodes": 0,
            "inference_calls": 0,
        },
    )
    deps = (
        path,
        script,
        source.OUT / "freeze.json",
        source.OUT / "report.json",
        source.CONTRACT,
    )
    save(out / "freeze.json", {"files": [pin(dep) for dep in deps]})
    return roster, verify_freeze(out)


def terminal(roster, preparation):
    columns = ["Question", "Answer", "Question Type"]
    authored = pq.ParquetFile(source.SOURCE).read(columns=columns).to_pylist()
    reviewed, examined = [], set()
    for parent in roster:
        questions, blockers = parent["questions"], []
        for field in questions:
            row, turn = field["publisher_row"], field["turn"]
            actual = authored[row]
            if (
                actual["Question"][turn],
                actual["Answer"][turn],
                actual["Question Type"],
            ) != (field["question"], field["answer"], field["mode"]):
                raise ValueError(f"Author field differs from the roster: {row}/{turn}")
            key = row, turn
            if key in DECISIONS:
                category, reason = DECISIONS[key]
                blockers.append(
                    {
                        "publisher_row": row,
                        "turn": turn,
                        "author_question": field["question"],
                        "category": category,
                        "reason": reason,
                    }
                )
                examined.add(key)
        if not blockers:
            raise ValueError(
                f"A question pair needs physical review: {parent['parent']}"
            )
        reviewed.append(
            {
                "parent": parent["parent"],
                "original_questions": questions,
                "blockers": blockers,
                "status": "excluded_in_author_text_review",
            }
        )
    if examined != set(DECISIONS):
        raise ValueError(
            "Some author-text exclusions were not bound to a registered question"
        )
    report = OUT / "report.json"
    save(
        report,
        {
            "scope": SCOPE,
            "prep_freeze_sha256": preparation,
            "registered_conversational_parents": len(roster),
            "primary_author_factoid_parents": 0,
            "metadata_verified_original_turns": 2 * len(roster),
            "exclusion_turn_counts": dict(
                Counter(category for category, _ in DECISIONS.values())
            ),
            "excluded_parents": len(reviewed),
            "eligible_for_fixed_86_token_raster_stage": 0,
            "completed_optical_assays": 0,
            "decoded_rasters": 0,
            "gpu_requests": 0,
            "parents": reviewed,
        },
    )
    outputs = (
        report,
        OUT / "preparation/freeze.json",
        source.OUT / "freeze.json",
        source.SOURCE,
    )
    save(OUT / "freeze.json", {"files": [pin(path) for path in outputs]})
    print(
        f"{verify_freeze(OUT)}: {len(reviewed)}/{len(roster)} excluded before optical intake",
        flush=True,
    )


if __name__ == "__main__":
    terminal(*register())
