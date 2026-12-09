"""Freeze answer-blind referent decisions against the exact InfographicVQA stimuli."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze


METHOD = (
    "Inspect the original question, outlined field, and infographic only. Accept a legible single "
    "field that directly supplies the uniquely requested value. Reject another referent, arithmetic, "
    "or an answer requiring multiple fields. Mark unresolved reading or identification as uncertain."
)
VERDICTS = ("accept", "uncertain", "reject")


def collect(review, decisions):
    packets, order = [], []
    for stimuli in sorted(review.glob("batch_*/stimuli.json")):
        directory = stimuli.parent
        pin = verify_freeze(directory)
        files = {Path(row["path"]).resolve() for row in read(directory / "freeze.json")["files"]}
        if stimuli not in files:
            raise ValueError(f"Manifest is not bound to its review freeze: {stimuli}")
        rows = read(stimuli)["items"]
        packet_ids = [str(row.get("candidate_id", row.get("blind_id"))) for row in rows]
        if not packet_ids or "None" in packet_ids:
            raise ValueError(f"Missing candidate identifier in {stimuli}")
        order.extend(packet_ids)
        packets.append({"batch": directory.name, "row_count": len(rows),
                        "freeze_sha256": pin, "stimuli_sha256": sha(stimuli)})
    if not order or len(set(order)) != len(order):
        raise ValueError("Missing stimuli or duplicate candidate identifiers")
    if len(order) != len(decisions) or order != [str(row["candidate_id"]) for row in decisions]:
        raise ValueError("Decisions differ from the frozen stimulus order or omit a stimulus")
    for row in decisions:
        if (set(row) != {"candidate_id", "status", "reason"} or row["status"] not in VERDICTS
                or not row["reason"].strip()):
            raise ValueError(f"Invalid decision for {row['candidate_id']}")
    return packets, order


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--raw-decisions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review, raw, output = (path.resolve() for path in (args.review, args.raw_decisions, args.out))
    decisions = read(raw)["decisions"]
    packets, order = collect(review, decisions)
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "merged_review.json"
    snapshot = output / Path(__file__).name
    freeze = output / "freeze.json"
    if any(path.exists() for path in (receipt, snapshot, freeze)):
        raise FileExistsError(f"Preserving the original blind-review freeze in {output}")
    counts = Counter(row["status"] for row in decisions)
    save(receipt, {"schema": 1, "review_method": METHOD, "reviewer": "infovqa_blind",
                   "packets": packets, "counts": {verdict: counts[verdict] for verdict in VERDICTS},
                   "decisions": decisions, "vlm_requests": 0})
    copy2(__file__, snapshot)
    documents = {receipt, snapshot, raw}
    for packet in packets:
        directory = review / packet["batch"]
        documents.update({directory / "stimuli.json", directory / "freeze.json"})
    save(freeze, {"files": [{"path": str(path), "sha256": sha(path)} for path in sorted(documents)]})
    print(f"Reviewed {len(order)} candidates: {dict(counts)}, freeze {verify_freeze(output)}")


if __name__ == "__main__":
    main()
