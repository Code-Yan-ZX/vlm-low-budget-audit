"""Exploratory comparisons of disagreements and unmodified accuracy, no GPU."""

from pathlib import Path
import sys
import csv
import numpy as np
from verify_stage import read, sha


def analyze(out):
    results = read(out / "summary.json")
    for f in ("cases.json", "answers.csv"):
        assert sha(out / f) == results["sha256"][f]
    with (out / "answers.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            assert int(r["hit"]) == (r["answer"] == r["gold"])
            assert int(r["follow"]) == bool(r["donor"] and r["answer"] == r["donor"])
    rows = read(out / "cases.json")
    rng = np.random.default_rng(2026121717)
    blocks = np.array([p["block"] for p in read(out / "panel.json")])
    draws = np.hstack(
        [rng.choice(np.flatnonzero(blocks == j), (10000, 16)) for j in range(16)]
    )

    def col(h, p, k):
        return np.asarray([x["pairs"][p][k] for x in rows[2 * h :: 10]])

    def compare(a, b, mask=None):
        x = (a - b).reshape(256, -1).mean(1)
        valid = np.ones(256, bool) if mask is None else mask.astype(bool)
        mean = (x * valid)[draws].sum(1) / valid[draws].sum(1)
        print(
            "n",
            valid.sum(),
            "sums",
            a[valid].sum(),
            b[valid].sum(),
            "wins/losses",
            ((a - b)[valid] > 0).sum(),
            ((a - b)[valid] < 0).sum(),
            "pp",
            np.round(np.r_[x[valid].mean(), np.percentile(mean, [2.5, 97.5])] * 100, 2),
        )

    native = col(1, "BC", "one") ^ col(2, "BC", "one")
    fixed = col(3, "BC", "one") ^ col(4, "BC", "one")
    print("N-W disagreement minus N*-W* disagreement")
    compare(native, fixed)
    compare(native, fixed, np.all([col(h, "BC", "both") for h in (1, 2, 3, 4)], axis=0))
    for h, name in enumerate(("O", "N", "W", "N*", "W*")):
        for p in ("AC", "BC"):
            print(name, p, "vs AB raw")
            compare(col(h, p, "correct"), col(h, "AB", "correct"))
        if h in (1, 2):
            for pair, base in (("AD", "one"), ("BD", "two")):
                print(name, pair, "vs AB solo")
                compare(col(h, pair, "one"), col(h, "AB", base))
    for k in ("strict", "one"):
        print("BC first", k, "common across all five")
        ok = np.all([col(h, "BC", "both") for h in range(5)], axis=0)
        print(ok.sum(), [col(h, "BC", k)[ok].sum() for h in range(5)])
    for h in (1, 2):
        print("AB vs BC joint", h)
        compare(col(h, "AB", "strict"), col(h, "BC", "strict"))


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
