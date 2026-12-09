"""Apply the existing dollar-prefix sensitivity to the author question dose report."""

from collections import Counter
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import (
    tatdqa_target_dose_original_question_qwen3_run as author,
)
from scripts.rres_roi_readout.stroke_filter_prepare import pin
from scripts.rres_roi_readout.tatdqa_fresh_connected_reserve_pair_score import (
    numeric_currency_sensitivity,
)


OUT = author.RUN.with_name("cpu_tatdqa_original_dose_currency_score_20261203")


def rescore(row, changed):
    original = row["by_prompt"]["author"]
    classes = original["classification"].copy()
    expected, rival = (
        author.ORDINAL.original.score.numeric(row[name], "")
        for name in ("expected", "rival")
    )
    if None in (expected, rival) or expected == rival:
        raise ValueError("Original numeric identities must be distinct and exact")
    for arm, label in classes.items():
        if label != "unparsed":
            continue
        text = original["answers"][arm]
        normalized = numeric_currency_sensitivity(text)
        if normalized == text:
            continue
        adjusted = author.ORDINAL.classify(
            {"answer": normalized, "truncated": False}, expected, rival
        )
        if adjusted != "unparsed":
            changed[arm, adjusted] += 1
            classes[arm] = adjusted
    return {
        **row,
        "by_prompt": {
            **row["by_prompt"],
            "author": {**original, "classification": classes},
        },
    }


def main():
    run = author.RUN
    source = run / "analysis/report.json"
    report = read(source)
    digest = verify_freeze(run)
    terminal = read(run / "status.json")
    if (
        terminal["stage"] != "complete"
        or terminal["freeze_sha256"] != digest
        or report["audit"]["run_freeze_sha256"] != digest
        or report["audit"]["ledger_sha256"] != sha(run / "requests.jsonl")
        or report["count_exact_gpu_visual_mode_matches"] != 396
    ):
        raise ValueError("Expected the terminal frozen author report and matches")
    levels = {}
    for level, rows in report["rows"].items():
        if len(rows) != 44:
            raise ValueError("Expected 44 role/order conditions at each target dose")
        changed = Counter()
        corrected = [rescore(row, changed) for row in rows]
        levels[level] = {
            "summary": author.rollup(corrected)["author"],
            "changed_unparsed_to_numeric": {
                f"{arm}/{result}": count for (arm, result), count in changed.items()
            },
            "rows": corrected,
        }
    OUT.mkdir(exist_ok=False)
    output = OUT / "report.json"
    save(
        output,
        {
            "scope": "Post-result sensitivity. Ignore one leading dollar sign on a standalone number only. Unitless primary retained.",
            "source": pin(source),
            "levels": levels,
            "gpu_requests": 0,
        },
    )
    script = Path(copy2(__file__, OUT / Path(__file__).name))
    save(
        OUT / "freeze.json",
        {
            "files": [
                pin(path)
                for path in (
                    output,
                    script,
                    source,
                    run / "requests.jsonl",
                    run / "freeze.json",
                )
            ]
        },
    )
    print(verify_freeze(OUT), flush=True)


if __name__ == "__main__":
    main()
