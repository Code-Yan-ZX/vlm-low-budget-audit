"""Descriptive breakdowns after the primary six-way analysis."""

from collections import Counter
from pathlib import Path
import csv
import json
import sys
import numpy as np
from verify_stage import read, sha


def diagnose(out):
    s = read(out / "regrade_v2/summary.json")
    for k in ("cases.json", "choices.jsonl", "answers.csv"):
        assert sha(out / k) == s["sha256"][k]
    cases = read(out / "cases.json")
    cs = list(map(json.loads, (out / "choices.jsonl").read_text().splitlines()))

    def any_pair(x):
        return any(z["strict"] for z in x["pairs"].values())

    def swap(x, c):
        return [
            z["one" if code[0] == c else "two"]
            for code, z in x["pairs"].items()
            if c in code
        ]

    for e in ("f", "l"):
        groups = [
            [x for x in cases if x["phase"] == h and x["edit"] == e] for h in (0, 1)
        ]
        for h, g in enumerate(groups):
            print(
                e,
                h,
                "any",
                sum(map(any_pair, g)),
                "match",
                sum(x["own"] == x["other"] for x in g),
                "own",
                Counter(x["own"] for x in g),
            )
            print(
                "single, count and unique",
                [
                    (
                        c,
                        sum(sum(swap(x, c)) for x in g),
                        sum(any(swap(x, c)) for x in g),
                    )
                    for c in "ABCD"
                ],
            )
            for n in (2, 3, 4):
                sub = [x for x in g if cases[4 * x["page"] + 3]["changes"] == n]
                print(
                    "by count of changed cells in shifted last",
                    n,
                    len(sub),
                    sum(map(any_pair, sub)),
                    sum(x["pairs"]["BC"]["strict"] for x in sub),
                )
        assert all([x["page"] for x in g] == list(range(256)) for g in groups)
        common = [
            (a["pairs"]["BC"], b["pairs"]["BC"])
            for a, b in zip(*groups)
            if a["pairs"]["BC"]["both"] and b["pairs"]["BC"]["both"]
        ]
        print(
            "BC both original answers correct at both phases",
            e,
            len(common),
            [
                {k: sum(z[k] for z in g) for k in ("strict", "one", "two", "stay")}
                for g in zip(*common)
            ],
        )
        print("same page", Counter((any_pair(a), any_pair(b)) for a, b in zip(*groups)))
        print(
            "median shared core",
            np.median(
                [
                    len(set(a["plan"][e]["core"]) & set(b["plan"][e]["core"]))
                    for a, b in zip(cs[::2], cs[1::2])
                ]
            ),
        )
    # Does a solo swap depend on the other retained neighbour?
    with (out / "answers.csv").open(newline="") as stream:
        hits = {
            (int(r["page"]), r["arm"], int(r["dy"])): int(r["hit"])
            for r in csv.DictReader(stream)
            if r["target"] == "1" and r["arm"] in ("f_AB_A", "f_AB_B")
        }
    joint = [
        x
        for x in cases[2::4]
        if x["pairs"]["AB"]["strict"]
        and not x["pairs"]["AB"]["one"]
        and not x["pairs"]["AB"]["two"]
    ]
    unchanged = [
        x
        for x in joint
        if all(hits[x["page"], "f_AB_" + c, j] for c in "AB" for j in (0, 1))
    ]
    for name, subset in (("joint only", joint), ("both solos stayed", unchanged)):
        print(
            name,
            len(subset),
            "both solos transfer with C instead",
            [
                x["page"]
                for x in subset
                if x["pairs"]["AC"]["one"] and x["pairs"]["BC"]["one"]
            ],
        )
    examples = [
        b["page"]
        for b, x in zip(cases[1::4], cases[2::4])
        if b["pairs"]["BC"]["two"]
        and x["pairs"]["BC"]["one"]
        and b["pairs"]["BC"]["strict"]
        and x["pairs"]["BC"]["strict"]
    ]
    print(
        "BC transfer of original last via C and shifted first via B",
        len(examples),
        examples,
    )


if __name__ == "__main__":
    diagnose(Path(sys.argv[1]).resolve())
