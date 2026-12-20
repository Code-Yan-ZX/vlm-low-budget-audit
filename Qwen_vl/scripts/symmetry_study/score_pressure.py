"""Reconstruct every rank, grade complete outputs, and bootstrap by original receipt."""

from pathlib import Path
from collections import Counter
import csv
import sys
import json
import numpy as np
from pressure import ARMS, REF, EXPECTED, N, SEED, COUNTS, RULES, BUDGET, plan
from study import verify, digest, save, load
from score_realrem import money

BASELINES = ["cover", "compact", "split", "wrong", "top", "top_cover"]
COMPS = [("ask", a) for a in BASELINES] + [
    ("focus", "compact"),
    ("top_ask", "top_cover"),
    ("top_ask", "top"),
    ("ask", "native"),
    ("ask", "plus"),
]
NATIVE = {64: "native64", 128: "native121", 256: "native256"}
PLUS = {64: "native81", 128: "native144", 256: "native289"}


def evaluate(out):
    pages = verify(out)
    assert digest(out / "freeze.json") == load(out / "runtime.json")["freeze_sha256"]
    tallies = {a: Counter(n=0, hits=0, truncated=0) for a in ARMS}
    matrices = {n: np.zeros((N, 2, n, len(ARMS)), np.int8) for n in COUNTS}
    with (
        (out / "predictions.jsonl").open() as pred,
        (out / "choices.jsonl").open() as choices,
        (out / "answers.csv").open("w", newline="") as data,
    ):
        w = csv.writer(data)
        w.writerow(
            [
                "page",
                "source",
                "fields",
                "target",
                "dy",
                "arm",
                "answer",
                "gold",
                "hit",
                "truncated",
                "partner",
                "other",
            ]
        )
        for p in pages:
            j, n, i = p["page"], p["n"], p["source"]
            values = [money(v) for v in p["values"]]
            maskrank = None
            for h in range(2):
                sel = json.loads(next(choices))
                assert (sel["page"], sel["phase"]) == (j, h)
                opts = plan(p["points"], sel["masked"], sel["clean"])
                assert opts == sel["plans"]
                if h:
                    assert maskrank == sel["masked"]
                else:
                    maskrank = sel["masked"]
                seen = set()
                cache = {}
                for _ in range(n * len(ARMS)):
                    r = json.loads(next(pred))
                    q, a = r["target"], r["arm"]
                    assert (
                        (r["page"], r["dy"]) == (j, h)
                        and 0 <= q < n
                        and a in ARMS
                        and r["question"] == p["questions"][q]
                    )
                    assert (q, a) not in seen
                    seen.add((q, a))
                    if a in REF:
                        k = (REF[a] // 32) ** 2
                    else:
                        k = int(a.split("_")[-1])
                        ids = tuple(opts[q][a])
                        assert (
                            len(ids) == len(set(ids)) == k
                            and min(ids) >= 0
                            and max(ids) < 1024
                        )
                        assert (
                            cache.setdefault((q, ids), r["prediction"])
                            == r["prediction"]
                        )
                    assert (
                        r["n_vis"] == k
                        and r["ds_lengths"] == [k] * 3
                        and r["side"] == REF.get(a, 1024)
                    )
                    assert r["truncated"] == (len(r["tokens"]) == 24)
                    amount = money(r["prediction"])
                    ok = int(amount == values[q ^ h])
                    partner = int(amount == values[q ^ h ^ 1])
                    other = int(not ok and amount in values)
                    matrices[n][i, h, q, ARMS.index(a)] = ok
                    w.writerow(
                        [
                            j,
                            i,
                            n,
                            q,
                            h,
                            a,
                            r["prediction"],
                            p["values"][q ^ h],
                            ok,
                            int(r["truncated"]),
                            partner,
                            other,
                        ]
                    )
                    tallies[a].update(n=1, hits=ok, truncated=int(r["truncated"]))
        assert (
            not choices.read()
            and not pred.read()
            and sum(c["n"] for c in tallies.values()) == EXPECTED
        )
    return matrices, tallies


def metrics(raw, indices):
    m = len(indices)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, m, size=(10000, m))
    weights = np.array([np.bincount(r, minlength=m) for r in draws], dtype=float) / m

    def ci(vec):
        return [float(vec.mean()), *np.percentile(weights @ vec, [2.5, 97.5]).tolist()]

    results = {}
    gaps = {}
    for n in COUNTS:
        x = raw[n][indices].astype(float)
        for k in BUDGET:
            names = {a: f"{a}_{k}" for a in RULES} | dict(
                native=NATIVE[k], plus=PLUS[k], full="native1024"
            )
            item = {a: x[:, :, :, ARMS.index(key)] for a, key in names.items()}
            pairs = {a: v.reshape(m, 2, n // 2, 2).min((1, 3)) for a, v in item.items()}
            counts = {}
            for a, r in pairs.items():
                counts[a] = dict(
                    pairs=int(r.sum()),
                    fraction=float(r.mean()),
                    first=int(r[:, 0].sum()),
                    all=int(r.min(1).sum()),
                    fields=int(item[a].min(1).sum()),
                    hits=int(item[a].sum()),
                )
            differences = {}
            for a, b in COMPS:
                delta = pairs[a] - pairs[b]
                gaps[a, b, n, k] = delta.mean(1)
                differences[a + "-" + b] = dict(
                    pair=ci(delta.mean(1)),
                    first=ci(delta[:, 0]),
                    item=ci((item[a] - item[b]).mean((1, 2))),
                    wins=int((delta > 0).sum()),
                    losses=int((delta < 0).sum()),
                )
            results[f"{n}_{k}"] = dict(counts=counts, deltas=differences)
    trends = {}
    for a, b in COMPS:

        def d(n, k):
            return gaps[a, b, n, k]

        trends[a + "-" + b] = dict(
            fields_at64=ci(d(16, 64) - d(2, 64)),
            budget_at16=ci(d(16, 64) - d(16, 256)),
            interaction=ci(d(16, 64) - d(2, 64) - d(16, 256) + d(2, 256)),
            field_mean=ci(np.mean([d(16, k) - d(2, k) for k in BUDGET], 0)),
            budget_mean=ci(np.mean([d(n, 64) - d(n, 256) for n in COUNTS], 0)),
        )
    return dict(n=m, cells=results, trends=trends)


def main(out):
    raw, arms = evaluate(out)
    seen = {}
    for p in load(out / "panel.json"):
        seen.setdefault(p["source_sha"], p["source"])
    report = metrics(raw, list(range(N)))
    unique = metrics(raw, list(seen.values()))
    save(out / "paired.json", report)
    save(out / "dedup.json", unique)
    contrasts = {}
    for a in [
        "ask-cover",
        "ask-compact",
        "focus-compact",
        "top_ask-top_cover",
        "ask-native",
        "ask-plus",
    ]:
        key = a.replace("-", "_vs_")
        contrasts[key + "_hard"] = report["cells"]["16_64"]["deltas"][a]["pair"]
        contrasts[key + "_interaction"] = report["trends"][a]["interaction"]
    save(
        out / "summary.json",
        dict(
            arms=arms,
            contrasts=contrasts,
            sha256={
                k: digest(out / k)
                for k in [
                    "freeze.json",
                    "runtime.json",
                    "choices.jsonl",
                    "predictions.jsonl",
                    "answers.csv",
                    "paired.json",
                    "dedup.json",
                ]
            },
        ),
    )
    print(EXPECTED, contrasts, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
