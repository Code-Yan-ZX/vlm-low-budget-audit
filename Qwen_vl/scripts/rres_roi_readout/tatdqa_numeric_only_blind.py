"""Bind an independent reader's TAT-DQA verdicts to the numeral-only public stimuli."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_val_blind_review as common
from scripts.rres_roi_readout.tatdqa_numeric_only_intake import BLIND_METHOD, OUTPUT
from scripts.rres_roi_readout.stroke_filter_prepare import pin


PAIR_KEYS = ("blind_pair_id", "blind_parent_id", "blind_ids")
ADJUDICATION = OUTPUT.with_name("cpu_tatdqa_numeric_only_blind_20261203")


def freeze(public, decisions_file, out):
    intake = public.parent
    verified = verify_freeze(intake)
    receipt = intake / "freeze.json"
    pinned = {Path(row["path"]).resolve(): row["sha256"] for row in read(receipt)["files"]}
    index, method = public / "pair_index.json", public / "method.json"
    review_method = read(method)
    if (any(pinned[path] != sha(path) for path in (index, method)) or review_method["instructions"] != BLIND_METHOD):
        raise ValueError("TAT-DQA public roster or its numeral-only review criterion changed")
    packets, roster, order, assets = common.collect(public, receipt, pinned)
    decisions = read(decisions_file)
    questions, pairs = decisions["decisions"], decisions["pairs"]
    if [row["blind_id"] for row in questions] != order:
        raise ValueError("The reader's decisions must cover the frozen question sequence")
    semantics = [{key: pair[key] for key in PAIR_KEYS} for pair in pairs]
    if semantics != read(index)["pairs"]:
        raise ValueError("Reader pair decisions changed membership or order")
    for question in questions:
        common.check_row(question, {"blind_id", "status", "reason"})
    by_question = {row["blind_id"]: row["status"] for row in questions}
    for pair in pairs:
        common.check_row(pair, {*PAIR_KEYS, "status", "reason"})
        first, second = pair["blind_ids"]
        if first == second or any(roster[uid] != pair["blind_parent_id"] for uid in (first, second)):
            raise ValueError("Both questions must belong to the distinct same-page pair")
        if pair["status"] == "accept" and any(by_question[uid] != "accept" for uid in (first, second)):
            raise ValueError("Accepting a pair requires two individually accepted direct referents")
    out.mkdir(exist_ok=False)
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    review = out / "merged_review.json"
    save(review, {"source_split": review_method.get("source_split", "author development split"), "review_method": BLIND_METHOD,
                  "intake_freeze_sha256": verified, "pair_index_sha256": sha(index), "packets": packets,
                  "counts": common.count(questions), "pair_counts": common.count(pairs),
                  "accepted_pair_parents": sum(pair["status"] == "accept" for pair in pairs),
                  "decisions": questions, "pairs": pairs, "vlm_requests": 0})
    paths = (snapshot, review, receipt, index, method, decisions_file, *sorted(assets))
    save(out / "freeze.json", {"files": [pin(path) for path in paths]})
    print(common.count(questions), common.count(pairs), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=OUTPUT / "review")
    parser.add_argument("--raw-decisions", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ADJUDICATION)
    opts = parser.parse_args()
    freeze(opts.review.resolve(strict=True), opts.raw_decisions.resolve(strict=True), opts.out.resolve())
