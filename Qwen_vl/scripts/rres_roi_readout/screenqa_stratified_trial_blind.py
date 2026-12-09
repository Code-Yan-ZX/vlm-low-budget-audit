"""Freeze a public-only ScreenQA direct-role and repeated-number review."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_val_blind_review as common
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
PUBLIC = ROOT / "cpu_screenqa_validation32_digit_optics_20261203/review"
OUT = ROOT / "cpu_screenqa_validation32_digit_blind_20261203"
RESPONSES = {"yes", "no", "uncertain"}


def bind(public, reviewed, out):
    source = public.parent
    intake_freeze = source / "freeze.json"
    intake_sha = verify_freeze(source)
    registry = {Path(row["path"]).resolve(): row["sha256"] for row in read(intake_freeze)["files"]}
    pair_index, method = public / "pair_index.json", public / "method.json"
    if any(registry.get(path) != sha(path) for path in (pair_index, method)):
        raise ValueError("The public pair index and repeat-review method were not bound to the input")
    packets, roster, order, public_assets = common.collect(public, intake_freeze, registry)
    data = read(reviewed)
    if (not isinstance(data["reviewer"], str) or not data["reviewer"].strip()
            or data["model_outcomes_consulted"] is not False or data["private_answer_or_optical_arms_consulted"] is not False):
        raise ValueError("A named review of only original public inputs is required")
    raw = {row["blind_id"]: row for row in data["decisions"]}
    if len(raw) != len(data["decisions"]) or set(raw) != set(order):
        raise ValueError("Every published original question requires exactly one decision")
    decisions = []
    for uid in order:
        row = raw[uid]
        role, duplicate = row["direct_unique_role"], row["repeated_printed_location"]
        if role not in RESPONSES or duplicate not in RESPONSES or not row["reason"].strip():
            raise ValueError(f"Review {uid} needs explicit role and repeat verdicts with evidence")
        if role == "yes" and not row["role_visible_text"].strip():
            raise ValueError(f"Review {uid} should state the visually observed role")
        verdict = "reject" if role == "no" or duplicate == "yes" else "uncertain" if "uncertain" in (role, duplicate) else "accept"
        decisions.append({**row, "status": verdict})
    by_id = {row["blind_id"]: row for row in decisions}
    pairs = []
    for pair in read(pair_index)["pairs"]:
        if len(set(pair["blind_ids"])) != 2 or any(roster[uid] != pair["blind_parent_id"] for uid in pair["blind_ids"]):
            raise ValueError("The referenced pair does not consist of two distinct same-screen questions")
        values = [by_id[uid]["status"] for uid in pair["blind_ids"]]
        verdict = "reject" if "reject" in values else "uncertain" if "uncertain" in values else "accept"
        pairs.append({**pair, "status": verdict})
    out.mkdir(exist_ok=False)
    receipt = out / "merged_review.json"
    save(receipt, {"reviewer": data["reviewer"], "intake_freeze_sha256": intake_sha, "pair_index_sha256": sha(pair_index),
                   "packets": packets, "counts": common.count(decisions), "pair_counts": common.count(pairs),
                   "decisions": decisions, "pairs": pairs, "accepted_pairs": [r["blind_parent_id"] for r in pairs if r["status"] == "accept"],
                   "accepted_pair_parents": sum(r["status"] == "accept" for r in pairs),
                   "review_method": read(method)["instructions"], "repeat_review_performed": True,
                   "model_outcomes_consulted": False, "private_answer_or_optical_arms_consulted": False, "vlm_requests": 0})
    deps = {receipt, reviewed, intake_freeze, pair_index, method, *public_assets,
            Path(copy2(__file__, out / Path(__file__).name))}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(deps)]})
    print("ScreenQA independent source review", common.count(decisions), common.count(pairs), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw-decisions", type=Path, required=True)
    parser.add_argument("--review", type=Path, default=PUBLIC)
    parser.add_argument("--out", type=Path, default=OUT)
    opts = parser.parse_args()
    bind(opts.review.resolve(strict=True), opts.raw_decisions.resolve(strict=True), opts.out.resolve())
