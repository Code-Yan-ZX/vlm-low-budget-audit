"""Exploratory checks of directly covered changes, single-grid recovery and errors."""

from collections import Counter
from pathlib import Path
import sys
import csv
import numpy as np
from verify_stage import read, sha, key


def report(out):
    s = read(out / "summary.json")
    for f in ("cases.json", "answers.csv"):
        assert sha(out / f) == s["sha256"][f]
    with (out / "answers.csv").open(newline="") as stream:
        table = {key(r): r for r in csv.DictReader(stream)}
    cases = read(out / "cases.json")
    pages = read(out / "panel.json")
    rng = np.random.default_rng(2026121820)
    draws = np.hstack(
        [
            rng.choice([p["page"] for p in pages if p["block"] == i], (10000, 16))
            for i in range(16)
        ]
    )

    def effect(a, b, mask):
        val = (a - b) * mask
        d = mask.sum(1)[draws].sum(1)
        samples = val.sum(1)[draws].sum(1)[d > 0] / d[d > 0]
        counts = [
            mask.sum(),
            (a * mask).sum(),
            (b * mask).sum(),
            ((a > b) & mask).sum(),
            ((a < b) & mask).sum(),
        ]
        return list(map(int, counts)), np.round(
            100 * np.r_[val.sum() / mask.sum(), np.percentile(samples, [2.5, 97.5])], 2
        ).tolist()

    for h, name in enumerate(("O", "N", "W", "O_blur", "N_blur", "W_blur")):

        def hits(arm):
            return np.array(
                [
                    [int(table[i, h, j, arm]["hit"]) for j in range(2)]
                    for i in range(256)
                ]
            )

        clean = s["detail"]["phase"][name]
        print(
            name,
            "protected under both filler choices",
            *[
                len(
                    set(clean[ctx + "_rank"]["protected"])
                    & set(clean[ctx + "_alt"]["protected"])
                )
                for ctx in ("gap", "direct", "free")
            ],
        )
        uncovered = np.array(
            [c["covered"][h // 3] == 0 for c in cases if c["h"] == h % 3]
        ).reshape(256, 2)
        x = hits("top")
        add = hits("free_AB")
        print(
            name,
            "add AB vs ordinary top. n, hit A, hit B, wins, losses, CI",
            effect(add, x, np.ones_like(x, bool)),
            "uncovered",
            effect(add, x, uncovered),
        )
        if name != "W":
            continue
        for ctx in ("gap", "free"):
            both = hits(ctx + "_AB")
            absent = hits(ctx + "_rank_FG")
            single = np.array(
                [hits(ctx + "_rank_" + k) for k in ("AF", "AG", "BF", "BG")]
            )
            lost = both > absent
            print(
                ctx,
                "lost by both removals, number single settings recovered",
                Counter(single.sum(0)[lost].tolist()),
            )
            types = Counter()
            for i, j in zip(*np.where(lost)):
                r = table[i, h, j, ctx + "_rank_FG"]
                answer, gold = r["answer"], r["gold"]
                kind = (
                    "suffix"
                    if answer == gold[1:]
                    else "first_only"
                    if len(answer) == 5 and answer[1:] == gold[1:] and answer.isdigit()
                    else "other"
                )
                types[kind] += 1
            print(ctx, types)
            for k in ("rres", "question118"):
                print(ctx, "AB vs", k, effect(both, hits(k), np.ones_like(x, bool)))
        for arm in (
            "free_AB",
            "free_rank_AF",
            "free_rank_AG",
            "free_rank_BF",
            "free_rank_BG",
            "rres",
            "question118",
        ):
            print(
                arm,
                "vs top",
                effect(hits(arm), x, np.ones_like(x, bool)),
                "uncovered",
                effect(hits(arm), x, uncovered),
            )
        print(
            "repaired by AB and missed by R-res",
            int(((add > x) & (hits("rres") == 0)).sum()),
        )
        print(
            "repaired by AB and missed by question118",
            int(((add > x) & (hits("question118") == 0)).sum()),
        )
        for i in (1, 139):
            print("example", i, pages[i]["values"], pages[i]["questions"][0])
            for ctx in ("gap", "direct", "free"):
                print(
                    ctx,
                    [
                        (arm, [table[i, h, j, arm]["answer"] for j in range(2)])
                        for arm in [ctx + "_AB"]
                        + [
                            ctx + "_rank_" + code
                            for code in ("AF", "AG", "BF", "BG", "FG")
                        ]
                    ],
                )


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve())
