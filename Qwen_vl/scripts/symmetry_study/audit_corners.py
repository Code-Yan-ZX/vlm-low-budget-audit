"""Post hoc corner stratification inside a query-dependent partition. No new model calls."""

from pathlib import Path
from collections import Counter
import json
import sys
from verify_stage import read, sha


def audit(out):
    for f, h in read(out / "summary.json")["sha256"].items():
        assert sha(out / f) == h
    cases = read(out / "cases.json")[2:]
    cs = [json.loads(s) for s in (out / "choices.jsonl").read_text().splitlines()]
    for digit in (0, 4):
        group = [r for r in cases if r["digit"] == digit]
        assert len(group) == len(set(r["page"] for r in group)) == 32
        print("digit", digit)
        for corner in (
            "q",
            "r",
            "top_left",
            "bottom_left",
            "top_right",
            "bottom_right",
        ):
            tot = Counter()
            for d in group:
                g = d["groups"]
                z = cs[d["page"]]["plans"][str(d["target"])]
                cells = sorted(z["q"] + z["r"])
                if corner in ("q", "r"):
                    m = corner
                else:
                    k = cells[
                        ("top_left", "top_right", "bottom_left", "bottom_right").index(
                            corner
                        )
                    ]
                    m = "q" if k in z["q"] else "r"
                s = g["none_" + m]
                opp = g["none_" + ("r" if m == "q" else "q")]
                tot["q"] += m == "q"
                tot["hits"] += sum(s["hits"])
                for f in ("both", "strict", "stay", "move"):
                    tot[f] += s[f]
                tot["common"] += opp["both"] * s["both"]
                tot["common_strict"] += opp["both"] * s["strict"]
                tot["single"] += s["single"]
                tot["switch_off_lower"] += s["strict"] * g["lower_" + m]["stay"]
                tot["switch_off_upper"] += s["strict"] * g["upper_" + m]["stay"]
                tot["switch_off_both"] += s["strict"] * g["both_" + m]["stay"]
            tot["move"] /= len(group)
            print(corner, dict(tot))
    for a in ("none_q", "upper_q", "lower_q", "both_q"):
        print(
            a,
            "by layout",
            [
                (
                    sum(g["groups"][a]["strict"] for g in group),
                    sum(g["groups"][a]["both"] for g in group),
                )
                for group in (cases[:32], cases[32:])
            ],
        )
    print(
        "strict control failures",
        [
            (d["page"], d["target"])
            for d in cases
            if d["groups"]["none_q"]["strict"] and not d["groups"]["direct"]["strict"]
        ],
    )
    print(
        "strict Q with upper preserved",
        [d["page"] for d in cases if d["groups"]["upper_q"]["strict"]],
    )
    for d in cases:
        if d["groups"]["none_q"]["strict"] and not d["groups"]["upper_q"]["strict"]:
            print(
                "example",
                d["page"],
                d["target"],
                d["name"],
                [
                    d["groups"][a + "_q"]["responses"]
                    for a in ("none", "upper", "lower", "both")
                ],
            )
            break


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
