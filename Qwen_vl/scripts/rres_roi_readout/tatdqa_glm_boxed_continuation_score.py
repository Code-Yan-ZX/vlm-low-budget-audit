"""Rescore completed GLM continuations with the registered answer box removed."""

import json
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import tatdqa_glm_capped_continuation as continuation
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = continuation.ROOT / "cpu_tatdqa_glm_boxed_continuation_score_20261203"
BEGIN_BOX = "<|begin_of_box|>"
END_BOX = "<|end_of_box|>"


def unbox(answer):
    if (
        answer.startswith(BEGIN_BOX)
        and answer.endswith(END_BOX)
        and answer.count(BEGIN_BOX) == answer.count(END_BOX) == 1
    ):
        return answer[len(BEGIN_BOX) : -len(END_BOX)].strip()
    return answer


def main():
    run = continuation.RUN
    ledger = run / "requests.jsonl"
    initial_report = run / "analysis/report.json"
    manifest = read(run / "manifest.json")
    runtime_processor = Path(manifest["runtime_processor"]).parent
    processor, _, torch, _ = continuation.runtime_config(runtime_processor)
    marker_ids = [
        processor.tokenizer.convert_tokens_to_ids(marker)
        for marker in (BEGIN_BOX, END_BOX)
    ]
    if None in marker_ids or processor.tokenizer.convert_ids_to_tokens(marker_ids) != [
        BEGIN_BOX,
        END_BOX,
    ]:
        raise ValueError("Box markers must match the frozen GLM vocabulary")

    originals = [json.loads(line) for line in ledger.read_text().splitlines()]
    boxed = [row for row in originals if unbox(row["answer"]) != row["answer"]]
    prefixes = {item["id"]: item["answer_prefix"] for item in manifest["items"]}
    if len(boxed) != 228 or any(
        row["outcome"] != "closed_answer"
        or not all(
            token in prefixes[row["id"]] or token in row["generated_token_ids"]
            for token in marker_ids
        )
        for row in boxed
    ):
        raise ValueError(
            "Expected one complete native box in each final answer, including the four replay rows"
        )
    if torch.cuda.is_initialized():
        raise RuntimeError("This scoring correction must run on CPU")

    classify = continuation.native.classify

    def classify_generated_answer(item, row):
        return classify(item, {**row, "answer": unbox(row["answer"])})

    OUT.mkdir(exist_ok=False)
    scored = OUT / "report.json"

    def save_corrected(path, report):
        if path != initial_report:
            raise ValueError("Unexpected report destination")
        save(
            scored,
            {
                **report,
                "scoring_correction": {
                    "registered_box_marker_ids": marker_ids,
                    "only_single_complete_outer_box_removed": True,
                    "boxed_primary_continuations": len(boxed) - 4,
                    "boxed_replays": 4,
                    "source_report_left_intact": pin(initial_report),
                    "gpu_requests": 0,
                },
            },
        )

    with (
        patch.object(continuation.native, "classify", classify_generated_answer),
        patch.object(continuation, "save", save_corrected),
    ):
        continuation.report(run)
    script = Path(copy2(__file__, OUT / Path(__file__).name))
    save(
        OUT / "freeze.json",
        {
            "files": [
                pin(path)
                for path in (
                    scored,
                    script,
                    initial_report,
                    ledger,
                    run / "freeze.json",
                )
            ]
        },
    )
    print(verify_freeze(OUT), flush=True)


if __name__ == "__main__":
    main()
