"""Reconstruct both directions from the frozen panel, including reverse controls."""

import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

from channels import SEED, LOC, VAL, REF, policy
from study import verify, correct, load, ledger, finish, save, digest, intervals


def sign(x):
    d = x.reshape(32, 2).sum(1)
    w, losses = int((d > 0).sum()), int((d < 0).sum())
    return dict(
        pages=[w, losses],
        two_sided=min(
            1.0,
            2
            * sum(math.comb(w + losses, i) for i in range(min(w, losses) + 1))
            / 2 ** (w + losses),
        ),
    )


def score(out):
    assert not (out / "summary.json").exists() and not (out / "answers.csv").exists()
    pages = verify(out)
    idx = ledger(out, 3200)
    choices = [json.loads(r) for r in (out / "choices.jsonl").read_text().splitlines()]
    assert len(choices) == 32
    rows = []
    picks = []
    detail = {}
    for i, p in enumerate(pages):
        c = choices[i]
        assert c["page"] == i
        for t in (0, 1):
            z = c["policies"][t]
            assert z == policy(p, t, c["scores"], c["imp"])
            picks.append([int(k == t ^ j) for j, k in enumerate(z["rows"])])
            for a in LOC + VAL + REF:
                for j in range(3 if a in REF else 2):
                    r = idx[i, t, j, a]
                    assert r["question"] == p["questions"][t]
                    if a in LOC:
                        gold, opp = [p["orig"][t ^ b] for b in (j, 1 - j)]
                    elif a in VAL:
                        gold, opp = [
                            p[k][t]
                            for k in (("orig", "alt") if j == 0 else ("alt", "orig"))
                        ]
                    else:
                        gold = [p["orig"][t], p["orig"][1 - t], p["alt"][t]][j]
                        opp = p["orig"][t] if j else p["orig"][1 - t]
                    pred = r["prediction"]
                    rows.append(
                        dict(
                            page=i,
                            target=t,
                            dy=j,
                            arm=a,
                            answer=pred,
                            gold=gold,
                            opposite=opp,
                            hit=int(correct(pred, [gold])),
                            reverse=int(correct(pred, [opp])),
                            literal=int(pred == gold),
                            decoy=int(correct(pred, p["decoy"])),
                            other_row=int(
                                correct(pred, [p["orig"][1 - t], p["alt"][1 - t]])
                            ),
                            truncated=int(r["truncated"]),
                        )
                    )
    assert len(rows) == 3200

    def field(a, k="hit"):
        return np.array([r[k] for r in rows if r["arm"] == a]).reshape(64, -1)

    ci = intervals(pages, SEED)
    both = {a: field(a).prod(1) for a in LOC + VAL}
    rev = {a: field(a, "reverse").prod(1) for a in both}
    picks = np.array(picks)
    both["choose"] = picks.prod(1)
    rev["choose"] = (1 - picks).prod(1)
    results = {}

    def cases(x):
        return [list(divmod(int(i), 2)) for i in np.flatnonzero(x)]

    for a in both:
        h = picks if a == "choose" else field(a)
        results[a] = dict(
            hits=int(h.sum()),
            both=int(both[a].sum()),
            reverse=int(rev[a].sum()),
            same=int((1 - both[a] - rev[a]).sum())
            if a == "choose"
            else sum(
                correct(r0, [r1])
                for r0, r1 in np.array(
                    [r["answer"] for r in rows if r["arm"] == a]
                ).reshape(64, 2)
            ),
            cases=cases(both[a]),
            reverse_cases=cases(rev[a]),
            literal=int(field(a, "literal").prod(1).sum()) if a != "choose" else None,
            decoy=int(field(a, "decoy").sum()) if a != "choose" else None,
        )
    detail["endpoints"] = results
    detail["references"] = {a: field(a).sum(0).tolist() for a in REF}
    detail["reference_differences"] = {
        a: [int((field("vz") > field(a)).sum()), int((field("vz") < field(a)).sum())]
        for a in PLAIN_REDUCED
    }
    detail["truncated"] = sum(r["truncated"] for r in rows)
    for a, b in (("rich", "swap"), ("rich", "roll"), ("thin", "thin_swap")):
        both[b + "_strict"] = both[a] * rev[b]
    contrasts = {}

    def compare(name, x, y):
        d = x - y
        detail.setdefault("paired", {})[name] = dict(
            wins=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            interval=ci(d),
            **sign(d),
        )
        if name in (
            "route_direction",
            "value_vs_sham",
            "choose_direction",
            "value_direction",
            "value_vs_coin",
            "value_vs_rich_swap",
        ):
            contrasts[name] = ci(d)

    for a in LOC + ("choose", "value", "sham", "direct", "edge", "vertical"):
        compare(a + "_direction", both[a], rev[a])
    for a in (
        "sham",
        "coin",
        "rest",
        "edge",
        "vertical",
        "direct",
        "swap_strict",
        "thin_swap_strict",
    ):
        compare(
            "value_vs_" + ("rich_swap" if a == "swap_strict" else a),
            both["value"],
            both[a],
        )
    compare("swap_vs_roll", both["swap_strict"], both["roll_strict"])
    detail["counts"] = {
        k: [int(v.sum()), int(v[:32].sum()), int(v[32:].sum())] for k, v in both.items()
    }
    detail["overlap"] = {
        a + "_" + b: cases(both[a] * both[b])
        for a, b in [
            ("choose", "route"),
            ("route", "value"),
            ("choose", "value"),
            ("identity_q", "value"),
            ("value", "swap_strict"),
            ("value", "thin_swap_strict"),
            ("value", "direct"),
        ]
    }
    detail["strict_swap_cases"] = {
        a: cases(both[a]) for a in both if a.endswith("_strict")
    }
    detail["choices_hash"] = digest(out / "choices.jsonl")
    source = Path(__file__).resolve()
    shutil.copyfile(source, out / source.name)
    finish(out, rows, contrasts, detail)
    summary = load(out / "summary.json")
    for f in ("choices.jsonl", source.name):
        summary["sha256"][f] = digest(out / f)
    save(out / "summary.json", summary)
    print(detail["counts"], contrasts)


PLAIN_REDUCED = ("rres", "question118")
if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
