"""Freeze answer-blind adjudication for chart label and value questions."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze


METHOD = (
    "Inspect the original question and chart with the blue label and orange value outlines. "
    "Accept when the printed label names the uniquely queried field and directly identifies the "
    "marked printed number in its row, column, cell, or panel. Reject unrelated values, inferred "
    "ranks, arithmetic, or composite answers. Mark unresolved referents or legibility uncertain. "
    "A paired contrast requires two accepted and visibly distinct fields on the same chart. "
    "The reviewer did not read answer annotations, experimental interventions, or model outputs."
)
VERDICTS = ("accept", "uncertain", "reject")


def check_row(row, schema):
    if (set(row) != schema or row["status"] not in VERDICTS or not row["reason"].strip()):
        raise ValueError(f"Invalid blind decision {row!r}")


def collect(review, intake_freeze, registry):
    packets, questions, order, public_assets = [], {}, [], set()
    for path in sorted(review.glob("batch_*/stimuli.json")):
        directory = path.parent
        freeze = directory / "freeze.json"
        rows = read(path)["items"]
        if freeze.exists():
            pin = verify_freeze(directory)
            files = {Path(row["path"]).resolve() for row in read(freeze)["files"]}
            if path not in files:
                raise ValueError(f"Stimulus manifest is not bound in {freeze}")
            public_assets.add(freeze)
        else:
            pin = sha(intake_freeze)
            assets = {(directory / row[key]).resolve() for row in rows
                      for key in ("full_image", "detail_image", "unmarked_image")}
            if any(not item.is_relative_to(directory) or registry.get(item) != sha(item)
                   for item in {path, *assets}):
                raise ValueError(f"Public stimuli are not bound in {intake_freeze}")
            public_assets.update(assets)
        public_assets.add(path)
        for row in rows:
            uid, parent = row["blind_id"], row["blind_parent_id"]
            if not uid or not parent or uid in questions:
                raise ValueError(f"Missing or duplicate blinded question ID in {path}: {uid}")
            order.append(uid)
            questions[uid] = parent
        packets.append({"batch": directory.name, "row_count": len(rows),
                        "freeze_sha256": pin, "stimuli_sha256": sha(path)})
    if not questions:
        raise ValueError("No answer-blind questions found")
    return packets, questions, order, public_assets


def count(rows):
    counts = Counter(row["status"] for row in rows)
    return {status: counts[status] for status in VERDICTS}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--raw-decisions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "train"), default="val")
    args = parser.parse_args()
    review, raw, output = (path.resolve() for path in (args.review, args.raw_decisions, args.out))
    pair_index = review / "pair_index.json"
    published_pairs = read(pair_index)["pairs"]
    intake_freeze = review.parent / "freeze.json"
    registry = {Path(row["path"]).resolve(): row["sha256"] for row in read(intake_freeze)["files"]}
    if registry.get(pair_index) != sha(pair_index):
        raise ValueError("Published pair index is not bound in the history-checked intake")
    packets, known, order, public_assets = collect(review, intake_freeze, registry)
    data = read(raw)
    decisions, pairs = data["decisions"], data["pairs"]
    if [row["blind_id"] for row in decisions] != order:
        raise ValueError("Review decisions must cover the frozen question order")
    for row in decisions:
        check_row(row, {"blind_id", "status", "reason"})
    by_question = {row["blind_id"]: row["status"] for row in decisions}
    pair_keys = ("blind_pair_id", "blind_parent_id", "blind_ids")
    if [[row[key] for key in pair_keys] for row in pairs] != [
            [row[key] for key in pair_keys] for row in published_pairs
    ]:
        raise ValueError("Pair decisions must cover the frozen blind pair index order")
    if len({row["blind_pair_id"] for row in published_pairs}) != len(published_pairs):
        raise ValueError("Published pair IDs must be unique")
    for row in pairs:
        check_row(row, {*pair_keys, "status", "reason"})
        first, second = row["blind_ids"]
        if first == second or known[first] != row["blind_parent_id"] or known[second] != row["blind_parent_id"]:
            raise ValueError("Pairs must contain distinct questions on the same blind parent")
        if row["status"] == "accept" and (by_question[first], by_question[second]) != ("accept", "accept"):
            raise ValueError("An accepted pair contains a question that did not pass blind review")
    output.mkdir(parents=True, exist_ok=True)
    receipt, freeze = output / "merged_review.json", output / "freeze.json"
    snapshot = output / Path(__file__).name
    if any(path.exists() for path in (receipt, snapshot, freeze)):
        raise FileExistsError(f"Preserving the existing blind adjudication at {output}")
    save(receipt, {"schema": 1, "source_split": args.split, "review_method": METHOD,
                   "reviewer": f"infovqa_{args.split}_field_blind",
                   "packets": packets, "pair_index_sha256": sha(pair_index), "intake_freeze_sha256": sha(intake_freeze),
                   "counts": count(decisions), "pair_counts": count(pairs),
                   "accepted_pair_parents": len({row["blind_parent_id"] for row in pairs if row["status"] == "accept"}),
                   "decisions": decisions, "pairs": pairs, "vlm_requests": 0})
    copy2(__file__, snapshot)
    documents = {receipt, snapshot, raw, pair_index, intake_freeze, *public_assets}
    save(freeze, {"files": [{"path": str(path), "sha256": sha(path)} for path in sorted(documents)]})
    print(f"Reviewed {len(order)} questions and {len(pairs)} pairs: {count(decisions)}, {count(pairs)}, "
          f"freeze {verify_freeze(output)}")


if __name__ == "__main__":
    main()
