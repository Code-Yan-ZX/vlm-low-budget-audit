"""Score at receipt level and check that the blind selections never follow the swapped values."""

import json
import sys
from pathlib import Path
import numpy as np
from study import load, save, verify, ledger, digest, finish
from receipt_pair import ARMS, BLIND, SEED, masked_plan, clean_plan
from score_realrem import money


def read(out):
    pages = verify(out)
    freeze = load(out / "freeze.json")
    idx = ledger(out, freeze["expected"])
    missing = {}
    with (out / "ungraded.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            k = (r["page"], r["target"], r["dy"], r["arm"])
            assert k not in idx and k not in missing and k[1:3] == (1, 0)
            assert (
                pages[k[0]]["values"][1] is None
                and r["question"] == pages[k[0]]["questions"][1]
            )
            n = {"full": 1024, "question118": 289}.get(k[3], 256)
            assert r["n_vis"] == n and r["ds_lengths"] == [n] * 3
            missing[k] = r
    assert len(missing) == freeze["ungraded"]
    choices = {}
    with (out / "choices.jsonl").open() as f:
        for line in f:
            x = json.loads(line)
            j, h = x["page"], x["phase"]
            pts = pages[j]["points"]
            masked = masked_plan(x["mask"], pts)
            clean = clean_plan(x["clean"], pts)
            assert (j, h) not in choices and x["plans"] == [
                a | b for a, b in zip(masked, clean)
            ]
            if h:
                for q in range(2):
                    assert all(x["plans"][q][a] == choices[j, 0][q][a] for a in BLIND)
            choices[j, h] = x["plans"]
    assert len(choices) * 2 * len(ARMS) == len(idx) + len(missing)
    return pages, idx, missing, choices


def group(pages, idx):
    n = len(pages)
    draws = np.random.default_rng(SEED).integers(n, size=(10000, n))

    def interval(vec):
        return [
            float(vec.mean()),
            *np.quantile(vec[draws].mean(1), [0.025, 0.975]).tolist(),
        ]

    def array(arm, key):
        return np.array(
            [
                [
                    [
                        key(
                            idx[p["page"], q, h, arm],
                            p["values"][q ^ h],
                            p["values"][1 - (q ^ h)],
                        )
                        for q in range(2)
                    ]
                    for h in range(2)
                ]
                for p in pages
            ]
        )

    def correct(r, g, o):
        return money(r["prediction"]) == money(g)

    hits = {a: array(a, correct) for a in ARMS}
    for a, b, name in [
        ("ask", "reverse", "fixed"),
        ("locked", "locked_reverse", "locked_fixed"),
        ("top_ask", "top_reverse", "top_fixed"),
    ]:
        hits[name + "_total"] = np.stack([hits[a][:, :, 0], hits[b][:, :, 1]], axis=2)
        hits[name + "_sub"] = np.stack([hits[b][:, :, 0], hits[a][:, :, 1]], axis=2)
    strict = {a: x.all((1, 2)).astype(int) for a, x in hits.items()}
    counts = {}
    for a, x in hits.items():
        counts[a] = dict(
            hits=int(x.sum()),
            by_phase_question=x.sum(0).tolist(),
            paired=x.all(2).sum(0).tolist(),
            follow=x.all(1).sum(0).tolist(),
            strict=int(strict[a].sum()),
            strict_id=[p["source"] for p, h in zip(pages, strict[a]) if h],
        )
        if a in ARMS:
            counts[a]["cross"] = int(
                array(a, lambda r, g, o: money(r["prediction"]) == money(o)).sum()
            )
    contrasts = {}
    for a, bs in {
        "ask": [
            "reverse",
            "split",
            "both",
            "fixed_total",
            "fixed_sub",
            "blind",
            "top",
            "rres",
            "question118",
            "joint",
            "label",
        ],
        "locked": [
            "locked_reverse",
            "locked_split",
            "locked_fixed_total",
            "locked_fixed_sub",
        ],
        "top_ask": [
            "top_reverse",
            "top_split",
            "top",
            "rres",
            "question118",
            "top_fixed_total",
            "top_fixed_sub",
        ],
    }.items():
        for b in bs:
            delta = strict[a] - strict[b]
            item = hits[a].astype(int) - hits[b]
            contrasts[a + "-" + b] = dict(
                strict=interval(delta),
                item=interval(item.mean((1, 2))),
                wins=int((delta > 0).sum()),
                losses=int((delta < 0).sum()),
                item_wins=int((item > 0).sum()),
                item_losses=int((item < 0).sum()),
            )
    return dict(n=n, counts=counts, contrasts=contrasts)


def main(out):
    pages, idx, missing, choices = read(out)
    rows = []
    for p in pages:
        j = p["page"]
        for h in range(len(p["images"]) - 1):
            for q in range(2):
                ref = p["values"][q ^ h]
                for a in ARMS:
                    k = (j, q, h, a)
                    if ref is None:
                        assert k in missing
                        continue
                    r = idx[k]
                    assert r["question"] == p["questions"][q] and money(ref) is not None
                    rows.append(
                        dict(
                            page=j,
                            source=p["source"],
                            kind=p["kind"],
                            target=q,
                            dy=h,
                            arm=a,
                            answer=r["prediction"],
                            gold=ref,
                            hit=int(money(r["prediction"]) == money(ref)),
                            truncated=int(r["truncated"]),
                        )
                    )
    assert len(rows) == len(idx)
    summary = {}
    compact = {}
    for kind, name in enumerate(("real", "semi")):
        g = [p for p in pages if p["kind"] == kind and "1" in p["images"]]
        summary[name] = group(g, idx)
        for k in (
            "ask-reverse",
            "ask-split",
            "ask-both",
            "ask-rres",
            "ask-question118",
            "locked-locked_reverse",
            "top_ask-top_split",
        ):
            compact[name + "_" + k.replace("-", "_minus_")] = summary[name][
                "contrasts"
            ][k]["strict"]
        unique = {}
        for p in g:
            unique.setdefault(p["source_sha"], p)
        summary[name + "_unique"] = group(list(unique.values()), idx)
    totals = {}
    for a in ARMS:
        ar = [r for r in rows if r["arm"] == a and r["kind"] == r["dy"] == 0]
        good = [
            {r["page"] for r in ar if r["target"] == q and r["hit"]} for q in range(2)
        ]
        totals[a] = dict(
            total=len(good[0]), sub=len(good[1]), both=len(good[0] & good[1])
        )
    summary["original"] = totals
    save(out / "paired.json", summary)
    finish(
        out,
        rows,
        compact,
        {
            k: digest(out / k)
            for k in ["choices.jsonl", "ungraded.jsonl", "paired.json"]
        },
    )
    print(len(rows), len(missing), len(choices), compact, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
