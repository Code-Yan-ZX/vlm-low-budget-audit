"""Post hoc overlap of directional transfer and loss under wider exclusion."""

from collections import Counter
import csv
from pathlib import Path

from verify_stage import ROOT, read, sha


def overlap(out: Path):
    summary = read(out / "summary.json")
    assert sha(out / "answers.csv") == summary["sha256"]["answers.csv"]
    with (out / "answers.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    idx = {(int(r["page"]), int(r["target"]), r["arm"]): r for r in rows}
    assert len(idx) == len(rows) == 1408
    counts = Counter()
    for parent in range(32):
        for target in (0, 1):
            pair = [(2 * parent + v, target) for v in (0, 1)]
            if not all(int(idx[k + ("near",)]["hit"]) for k in pair):
                continue
            strict = all(int(idx[k + ("near_swap",)]["follow"]) for k in pair)
            lost = sum(1 - int(idx[k + ("ring",)]["hit"]) for k in pair)
            if strict:
                assert all(
                    idx[k + ("near_swap",)]["answer"] == idx[k + ("near",)]["donor"]
                    for k in pair
                )
                print(parent, target, "losses", lost)
            counts[strict, lost] += 1
    assert sum(counts.values()) == summary["detail"]["near"]["opportunities"]
    for strict in (True, False):
        print("strict", strict, "lost 0 / 1 / 2", [counts[strict, i] for i in range(3)])


if __name__ == "__main__":
    overlap(ROOT / "symmetry_study" / "payload_v1")
