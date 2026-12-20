"""Exploratory within-page sufficiency and transition counts, independent of score flags."""

from pathlib import Path
from collections import Counter
import sys
import csv
import numpy as np
from verify_stage import read, sha, key


def run(out):
    s = read(out / "summary.json")
    assert sha(out / "answers.csv") == s["sha256"]["answers.csv"]
    panel = read(out / "panel.json")
    with (out / "answers.csv").open(newline="") as f:
        idx = {key(r): r["answer"] for r in csv.DictReader(f)}
    pages = {}
    for h, name in enumerate(("O", "N", "W", "Nstar", "Wstar")):
        totals = Counter()
        subset = []
        transition = Counter()
        erasure = Counter()
        for i, p in enumerate(panel):
            x, y, u, v = p["values"]

            def pair(k):
                return [idx[i, h, j, "a" + k[0] + "_b" + k[1]] for j in (0, 1)]

            r, d = [x, y], [y, x]
            base = pair("RR") == r
            a = base and pair("RM") == r and pair("DM") == d
            b = base and pair("MR") == r and pair("MD") == d
            protect = pair("RD") == r
            protect_b = pair("DR") == r
            joint = pair("DD") == d
            new = pair("UM") == [u, u] and pair("VM") == [v, v]
            suffix = pair("MM") == [x[1:], x[1:]]
            common = base and all(pair(z + "R") == r for z in "MLH")
            for j, pred in enumerate(pair("MM")):
                erasure[
                    "suffix"
                    if pred == x[1:]
                    else "recipient"
                    if pred == r[j]
                    else "other"
                ] += 1

            def label(k, j):
                answer = pair(k)[j]
                return "R" if answer == r[j] else "D" if answer == d[j] else "other"

            transition.update((label("RD", j), label("MD", j)) for j in (0, 1))
            for k, val in dict(
                A=a,
                B=b,
                either_alone=a and b,
                not_both_clean=a and b and pair("MM") != r,
                suffix_and_both=a and b and suffix,
                suffix=suffix,
                both_and_new=a and b and new,
                protect_with_both=a and b and protect,
                common=common,
                reciprocal=a and b and protect and protect_b and joint,
                reciprocal_new=a and b and protect and protect_b and joint and new,
                reciprocal_suffix=a
                and b
                and protect
                and protect_b
                and joint
                and suffix,
            ).items():
                totals[k] += int(val)
            if common:
                for ac in "RMLH":
                    totals["common_" + ac] += int(pair(ac + "D") == d)
            if a and b and protect and protect_b and joint:
                subset.append(i)
        pages[name] = subset
        print(name, dict(totals), "reciprocal pages", subset)
        print("MM", dict(erasure), "RD -> MD", dict(transition))
    print("N and W reciprocal intersection", sorted(set(pages["N"]) & set(pages["W"])))
    # Reproduce primary contrasts directly from raw answers and paired page bootstrap.
    rng = np.random.default_rng(2026121719)
    draws = np.hstack(
        [rng.choice(np.arange(k, 256, 16), (10000, 16)) for k in range(16)]
    )
    for name, (a, b) in {
        "T_M_R": "MR",
        "T_M_L": "ML",
        "T_M_H": "MH",
        "keep_R_M": "RM",
        "follow_D_R": "DR",
        "follow_D_S": "DS",
    }.items():

        def success(i, state):
            x, y = panel[i]["values"][:2]

            def answers(k):
                return [idx[i, 2, j, "a" + k[0] + "_b" + k[1]] for j in range(2)]

            return int(
                answers("RR") == [x, y]
                and (not name.startswith("T_") or answers(state + "R") == [x, y])
                and answers(state + "D")
                == ([x, y] if name.startswith("keep") else [y, x])
            )

        diff = np.array([success(i, a) - success(i, b) for i in range(256)])
        ci = np.r_[diff.mean(), np.percentile(diff[draws].mean(1), [2.5, 97.5])]
        assert np.allclose(ci, s["contrasts"][name])
    print("verified paired intervals")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
