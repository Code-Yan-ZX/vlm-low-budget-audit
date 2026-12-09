"""Bind the independent DUDE review and original author aliases to the stock digit study."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import selective_digit_context_run as stock
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = stock.native.ROOT
INTAKE = ROOT / "cpu_dude_numeric_only_intake_20261203"
BLIND = ROOT / "cpu_dude_numeric_only_blind_20261203"
ADMITTED = ROOT / "cpu_dude_numeric_only_admitted_20261203"
INTAKE_SHA = "18c09d09d2b284a22904fc750bcf74c3ac8f3538ab2a972f534643ffeaca24d5"
BLIND_SHA = "74287bbcabe9b75a87683b7874d9ba864aecca4b7aeb525e156cdbbda8fabb16"


def reference_audit(item, rival):
    question, printed, aliases = item["question"], item["value"]["text"], item["answers"]
    numeric = stock.old.factorial.numeric
    expected = numeric(printed, question)
    all_aliases = [numeric(alias, question) for alias in aliases]
    competitor = numeric(rival["value"]["text"], question)
    reason = None
    if expected is None:
        reason = "printed_value_unparsed_by_frozen_numeric_scorer"
    elif expected not in all_aliases:
        reason = "no_official_alias_matches_the_printed_value_under_frozen_numeric_scorer"
    elif competitor is None:
        reason = "competing_printed_value_unparsed_by_frozen_numeric_scorer"
    elif competitor in all_aliases:
        reason = "official_alias_also_matches_the_competing_printed_value"
    return {"original_id": item["id"], "blind_id": item["blind_id"], "official_aliases": aliases,
            "printed": printed, "other_printed": rival["value"]["text"], "excluded_reason": reason,
            "unparsed_aliases": [alias for alias, parsed in zip(aliases, all_aliases, strict=True) if parsed is None],
            "numeric_equivalent_aliases": [alias for alias, parsed in zip(aliases, all_aliases, strict=True)
                                           if parsed is not None and parsed == expected]}


def stage(out):
    if (verify_freeze(INTAKE), verify_freeze(BLIND)) != (INTAKE_SHA, BLIND_SHA):
        raise ValueError("Original candidate or independent review freeze changed")
    source_path, review_path = INTAKE / "manifest.json", BLIND / "merged_review.json"
    public_index = INTAKE / "review/pair_index.json"
    public_stimuli = INTAKE / "review/batch_01/stimuli.json"
    source, review, public = read(source_path), read(review_path), read(public_stimuli)
    by_id = {row["blind_id"]: row for row in source["items"]}
    seen = {row["blind_id"]: row for row in review["decisions"]}
    public_by_id = {row["blind_id"]: row for row in public["items"]}
    source_pairs = read(public_index)["pairs"]
    if (source["vlm_requests"] != 0 or review["vlm_requests"] != 0 or review["stimuli_sha256"] != sha(public_stimuli)
            or source["pairs"] != source_pairs or by_id.keys() != seen.keys() or by_id.keys() != public_by_id.keys()
            or not all(by_id[uid]["question"] == public_by_id[uid]["question"] for uid in by_id)
            or review["accepted_question_count"] != 6 or len(source_pairs) != 3):
        raise ValueError("DUDE review does not match the complete frozen original stimulus roster")
    decisions, pairs, receipt = [], [], []
    for pair in source_pairs:
        uids = pair["blind_ids"]
        left, right = (by_id[uid] for uid in uids)
        reviewed = [seen[uid] for uid in uids]
        if (pair["blind_parent_id"] not in review["accepted_pairs"]
                or len({left["parent"], right["parent"]}) != 1 or left["raw"] != right["raw"]
                or any(row["blind_parent_id"] != pair["blind_parent_id"] or not row["accepted"]
                       or row["observed_printed_number"] != by_id[row["blind_id"]]["value"]["text"] for row in reviewed)):
            raise ValueError("An independent review entry diverged from the same-page printed fields")
        checks = [reference_audit(left, right), reference_audit(right, left)]
        excluded = [row["excluded_reason"] for row in checks if row["excluded_reason"]]
        pairs.append({**pair, "status": "reject" if excluded else "accept"})
        decisions.extend({**row, "status": "reject" if excluded else "accept"} for row in reviewed)
        receipt.append({"parent": left["parent"], "blind_pair_id": pair["blind_pair_id"], "fields": checks,
                        "eligible_reference_format": not excluded, "format_exclusion_reasons": excluded})
    out.mkdir(exist_ok=False)
    result = out / "merged_review.json"
    audit = out / "reference_format_audit.json"
    snap = Path(copy2(__file__, out / Path(__file__).name))
    save(result, {"intake_freeze_sha256": INTAKE_SHA, "origin_blind_review_sha256": BLIND_SHA, "pairs": pairs,
                  "decisions": decisions, "reference_format_audit": str(audit), "vlm_requests": 0})
    save(audit, {"source": "Official DUDE TRAIN v1.0.4 original questions and unchanged answer aliases.",
                 "source_intake_sha256": INTAKE_SHA, "independent_blind_review_sha256": BLIND_SHA,
                 "pair_roster": receipt, "independently_accepted_parents": len(pairs),
                 "reference_format_excluded_parents": sum(not row["eligible_reference_format"] for row in receipt),
                 "scoring": "Stock TAT-DQA decimal exact scoring, including normal grouping and insignificant trailing precision.",
                 "model_requests": 0})
    paths = {snap, result, audit, source_path, review_path, public_index, public_stimuli,
             INTAKE / "freeze.json", BLIND / "freeze.json", Path(stock.old.factorial.__file__)}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths)]})
    print("DUDE three-page stocks; reference excluded",
          sum(not row["eligible_reference_format"] for row in receipt), "adapter freeze", verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ADMITTED)
    stage(cli.parse_args().out.resolve())
