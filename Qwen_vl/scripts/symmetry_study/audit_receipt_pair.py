"""Independent ledger, exchange, region and paired-count checks. No model calls."""

import csv
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from study import load, save, digest
from receipt_pair import ARMS, BLIND, SEED, pools
from score_receipt_pair import read
from audit_realrem import amount


def grid(box):
    x, y, r, b = box
    return {
        j * 32 + i
        for i in range(x // 32, (r - 1) // 32 + 1)
        for j in range(y // 32, (b - 1) // 32 + 1)
    }


def main(out):
    pages, idx, missing, choices = read(out)
    report = load(out / "paired.json")
    summary = load(out / "summary.json")
    assert all(
        digest(out / k) == v for k, v in (summary["sha256"] | summary["detail"]).items()
    )
    with (out / "answers.csv").open() as f:
        scores = {
            (int(r["page"]), int(r["target"]), int(r["dy"]), r["arm"]): r
            for r in csv.DictReader(f)
        }
    assert scores.keys() == idx.keys()
    for k, r in scores.items():
        j, q, h, a = k
        val = pages[j]["values"][q ^ h]
        assert r["gold"] == val and r["answer"] == idx[k]["prediction"]
        assert (
            int(r["hit"]) == int(amount(r["answer"]) == amount(val))
            and amount(val) is not None
        )
    full = idx | missing
    assert len(full) == 39600
    review = []
    stats = {}
    for p in pages:
        j = p["page"]
        vals, labels, split = pools(p["points"])
        rec = {
            k: p[k]
            for k in ["page", "source", "kind", "boxes", "values", "points", "images"]
        }
        rec.update(arms={}, regions=vals, shared=split)
        for h in range(len(p["images"]) - 1):
            plans = choices[j, h]
            for q in range(2):
                sel = plans[q]
                seen = {}
                for a, ids in sel.items():
                    assert sorted(set(ids)) == ids and len(ids) == 256
                    pred = full[j, q, h, a]["prediction"]
                    assert seen.setdefault(tuple(ids), pred) == pred
                    if h and a in BLIND:
                        assert choices[j, 0][q][a] == ids
                assert sel["ask"] == plans[1 - q]["reverse"]
                assert sel["locked"] == plans[1 - q]["locked_reverse"]
                assert sel["top_ask"] == plans[1 - q]["top_reverse"]
                for a in ["blind", "split", "both", "top", "top_split", "locked_split"]:
                    assert sel[a] == plans[1 - q][a]
                core = set(sel["locked"]) - set(vals[q])
                assert len(core) == 244 and not core.intersection(vals[0] + vals[1])
                assert set(sel["locked_reverse"]) == core.union(vals[1 - q])
                assert set(sel["locked_split"]) == core.union(split)
                for a in ARMS:
                    r = full[j, q, h, a]
                    rec["arms"].setdefault(a, []).append(
                        [
                            r["prediction"],
                            int(scores[j, q, h, a]["hit"])
                            if (j, q, h, a) in scores
                            else None,
                        ]
                    )
        review.append(rec)
    for kind, name in enumerate(["real", "semi"]):
        rr = [r for r in review if r["kind"] == kind and "1" in r["images"]]
        assert len(rr) == [59, 347][kind]
        flags = {}
        x = {}
        for a in ARMS:
            x[a] = np.array([[v[1] for v in r["arms"][a]] for r in rr], int)
            c = report[name]["counts"][a]
            assert (
                int(x[a].sum()) == c["hits"]
                and x[a].sum(0).reshape(2, 2).tolist() == c["by_phase_question"]
            )
            assert c["cross"] == sum(
                amount(v[0]) == amount(r["values"][1 ^ (k % 2) ^ (k // 2)])
                for r in rr
                for k, v in enumerate(r["arms"][a])
            )
        for pre, a, b in [
            ("fixed", "ask", "reverse"),
            ("locked_fixed", "locked", "locked_reverse"),
            ("top_fixed", "top_ask", "top_reverse"),
        ]:
            for q, post in enumerate(["total", "sub"]):
                x[pre + "_" + post] = np.where(np.arange(4) % 2 == q, x[a], x[b])
        strict = {a: v.min(1) for a, v in x.items()}
        for a, v in strict.items():
            assert sum(v) == report[name]["counts"][a]["strict"]
        draws = np.random.default_rng(SEED).integers(len(rr), size=(10000, len(rr)))
        for comp, ref in report[name]["contrasts"].items():
            a, b = comp.split("-")
            for key, diff in [
                ("strict", strict[a] - strict[b]),
                ("item", (x[a] - x[b]).mean(1)),
            ]:
                ci = [
                    float(diff.mean()),
                    *np.percentile(diff[draws].mean(1), [2.5, 97.5]),
                ]
                assert np.allclose(ci, ref[key])
        for r in rr:
            qboxes = [grid(b) for b in r["boxes"]]
            flags[r["source"]] = dict(
                both_labels=all(pt[-1] for pt in r["points"]),
                both_touch=all(set(g) & b for g, b in zip(r["regions"], qboxes)),
                separated=all(
                    set(g) & b and not set(g) & qboxes[1 - j]
                    for j, (g, b) in enumerate(zip(r["regions"], qboxes))
                ),
                total_first=r["boxes"][0][1] < r["boxes"][1][1],
                same_candidates=r["regions"][0] == r["regions"][1],
                close=abs(r["points"][0][1] - r["points"][1][1]) < 64,
            )
            r["flags"] = flags[r["source"]]
        groups = {}
        for g in [
            "all",
            "both_labels",
            "both_touch",
            "separated",
            "total_first",
            "sub_first",
            "close",
            "far",
            "full_pass",
            "same_candidates",
        ]:
            z = np.array(
                [
                    bool(
                        {
                            "all": True,
                            "full_pass": strict["full"][i],
                            "far": not r["flags"]["close"],
                            "sub_first": not r["flags"]["total_first"],
                        }.get(g, r["flags"].get(g))
                    )
                    for i, r in enumerate(rr)
                ]
            )
            groups[g] = dict(
                n=int(z.sum()),
                strict={a: int(s[z].sum()) for a, s in strict.items()},
                hits={a: int(s[z].sum()) for a, s in x.items()},
            )
        effects = {}
        for a, b in [
            ("ask", "reverse"),
            ("ask", "split"),
            ("ask", "both"),
            ("locked", "locked_reverse"),
            ("top_ask", "top_split"),
        ]:
            effects[a + "-" + b] = {
                k: [
                    r["source"]
                    for i, r in enumerate(rr)
                    if (strict[a][i] - strict[b][i]) == d
                ]
                for k, d in [("wins", 1), ("losses", -1)]
            }
        coverage = {}
        for a in (
            "blind",
            "ask",
            "split",
            "both",
            "reverse",
            "locked",
            "locked_reverse",
            "top",
            "top_ask",
            "top_split",
        ):
            overlap = []
            for r in rr:
                for h in range(2):
                    for q in range(2):
                        target = grid(r["boxes"][q])
                        sel = set(choices[r["page"], h][q][a])
                        overlap.append(len(target & sel) / len(target))
            coverage[a] = dict(
                n=len(overlap),
                any=sum(k > 0 for k in overlap),
                full=sum(k == 1 for k in overlap),
                fraction=float(np.mean(overlap)),
            )
        stats[name] = dict(groups=groups, effects=effects, coverage=coverage)
    save(out / "review_data.json", review)
    save(
        out / "audit.json",
        dict(
            stats=stats,
            summary=digest(out / "summary.json"),
            script=digest(Path(__file__)),
            review=digest(out / "review_data.json"),
            truncated=dict(Counter(k[3] for k, r in full.items() if r["truncated"])),
        ),
    )
    print("checked", len(idx), len(missing), len(choices))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
