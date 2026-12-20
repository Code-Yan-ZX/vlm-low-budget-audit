"""Paired real-receipt scoring after the complete model ledger exists."""

import sys
import re
import json
import unicodedata
from decimal import Decimal
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from study import verify, load, digest, ledger, finish, save
from realrem import N, SOURCE, SHA, ARMS, EXPECTED, SEED, CONTEXTS, plan, QUESTION


def money(s):
    text = "".join(unicodedata.normalize("NFKC", s or "").upper().split())
    m = re.fullmatch(r"(?:RM|MYR|\$)?([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", text)
    return Decimal(m[1].replace(",", "")) if m else None


def read_data(out):
    pages = verify(out)
    idx = ledger(out, EXPECTED)
    assert digest(SOURCE / "test.parquet") == SHA
    choices = {}
    with (out / "choices.jsonl").open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            j, h = divmod(i, 2)
            assert (row["page"], row["phase"]) == (j, h)
            opts = plan(pages[j]["images"][str(h)], row["score"])
            assert opts == row["selections"]
            choices[j, h] = opts
    assert len(choices) == 2 * N
    objects = pq.read_table(SOURCE / "test.parquet", columns=["objects"])[
        "objects"
    ].to_pylist()
    return pages, idx, choices, objects


def main(out):
    pages, idx, choices, objects = read_data(out)
    refs = [o["entities"]["total"] or "" for o in objects]
    rows = []
    raw = {}
    for j in range(N):
        for h in range(2):
            for name in ARMS:
                r = idx[j, h, 0, name]
                assert r["question"] == QUESTION
                value = r["prediction"]
                hit = int(money(refs[j]) is not None and money(refs[j]) == money(value))
                raw[j, h, name] = hit
                rows.append(
                    dict(
                        page=j,
                        target=h,
                        dy=0,
                        arm=name,
                        answer=value,
                        gold=refs[j],
                        hit=hit,
                        literal=int(value.strip() == refs[j].strip()),
                        truncated=int(r["truncated"]),
                    )
                )
    draws = np.random.default_rng(SEED).integers(0, N, size=(10000, N))

    def ci(x):
        return [float(x.mean()), *np.percentile(x[draws].mean(1), [2.5, 97.5]).tolist()]

    details = {}
    contrasts = {}
    for h in (0, 1):
        hits = {a: np.array([raw[j, h, a] for j in range(N)]) for a in ARMS}
        top = hits["top"]

        def ids(x):
            return np.flatnonzero(x).tolist()

        def pair(a, b):
            diff = hits[a] - hits[b]
            return dict(delta=ci(diff), wins=ids(diff > 0), losses=ids(diff < 0))

        focus = [
            "one_neighbor",
            "one_digit",
            "free_AB",
            "two_digit",
            "two_far",
            "rres",
            "question118",
            "vz",
            "full",
        ]
        compare = {
            a: {
                b: pair(a, b)
                for b in ["top", "rres", "question118", "one_digit", "two_digit"]
            }
            for a in focus
        }
        for b in ("top", "one_digit", "rres"):
            contrasts[f"{h}_neighbor_minus_{b}"] = compare["one_neighbor"][b]["delta"]
        interactions = {}
        gap = {}
        for ctx in CONTEXTS:
            both = hits[ctx + "_AB"]
            strict = np.ones(N, dtype=bool)
            for kind in ("rank", "alt"):
                key = ctx + "_" + kind
                af, ag, bf, bg, none = [
                    hits[key + "_" + x] for x in ("AF", "AG", "BF", "BG", "FG")
                ]
                a = (af + ag) / 2
                b = (bf + bg) / 2
                good = (both + af + ag + bf + bg == 5) & (none == 0)
                strict &= good
                interactions[key] = dict(
                    loss=ci(both - none),
                    extra=ci(a + b - both - none),
                    strict=ids(good),
                    only_a=float(a.sum()),
                    only_b=float(b.sum()),
                    fg=int(none.sum()),
                    ab=int(both.sum()),
                )
                if ctx == "gap":
                    contrasts[f"{h}_{key}"] = ci(a + b - both - none)
                if ctx == "gap":
                    gap[kind] = a + b - both - none
                if ctx == "direct":
                    contrasts[f"{h}_diff_{kind}"] = ci(
                        gap[kind] - (a + b - both - none)
                    )
            interactions[ctx + "_robust"] = ids(strict)
        overlap = {
            a: ids((hits[a] == 1) & (top == 0) & (hits["rres"] == 0)) for a in focus
        }
        coverage = []
        for j, p in enumerate(pages):
            a, b, d, e = p["images"][str(h)]["cells"]
            natural = set(choices[j, h]["top"])
            coverage.append([int(k in natural) for k in [a, b, d, e]])
        details[str(h)] = dict(
            counts={a: int(x.sum()) for a, x in hits.items()},
            pairs=compare,
            interactions=interactions,
            overlap=overlap,
            coverage=coverage,
        )
    save(out / "paired.json", details)
    summary = dict(
        invalid=[i for i, v in enumerate(refs) if money(v) is None],
        paired=digest(out / "paired.json"),
        choices=digest(out / "choices.jsonl"),
    )
    finish(out, rows, contrasts, summary)
    print(summary, load(out / "summary.json")["contrasts"])


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
