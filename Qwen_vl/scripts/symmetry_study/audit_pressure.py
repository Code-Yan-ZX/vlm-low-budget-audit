"""Independent pair reconstruction, token-accounting and ink overlap diagnostics."""

import csv
from collections import Counter, defaultdict
import json
import sys
from pathlib import Path
from PIL import Image
import numpy as np
from audit_realrem import amount
from pressure import ARMS, RULES, BUDGET, COUNTS, SEED, N, EXPECTED, MASK
from study import digest, load, save, verify
from score_pressure import COMPS, NATIVE, PLUS


def ink(pic, box):
    x, y, r, b = box
    yy, xx = np.where(pic[y:b, x:r] < 160)
    weights = Counter(((yy + y) // 32 * 32 + (xx + x) // 32).tolist())
    assert weights
    return {k: v / len(xx) for k, v in weights.items()}


def name(a, k):
    return {"native": NATIVE[k], "plus": PLUS[k], "full": "native1024"}.get(
        a, f"{a}_{k}"
    )


def main(out):
    pages = verify(out)
    summary = load(out / "summary.json")
    assert all(digest(out / k) == h for k, h in summary["sha256"].items())
    data = load(out / "paired.json")
    arrays = {
        (n, k): {
            a: np.zeros((N, n // 2), int) for a in RULES + ("native", "plus", "full")
        }
        for n in COUNTS
        for k in BUDGET
    }
    stats = defaultdict(Counter)
    examples = []
    physical = 0
    checked = 0
    with (out / "answers.csv").open() as results, (out / "choices.jsonl").open() as f:
        reader = csv.DictReader(results)
        for p in pages:
            j, n, i = p["page"], p["n"], p["source"]
            prices = [amount(v) for v in p["values"]]
            records = {}
            ex = []
            for h in range(2):
                s = json.loads(next(f))
                opts = s["plans"]
                if h == 0:
                    first = opts
                pic = np.asarray(
                    Image.open(out / p["images"][str(h)]["file"]).convert("L")
                )
                for q, plan in enumerate(opts):
                    physical += len({tuple(v) for v in plan.values()}) + 7
                    for k in BUDGET:
                        for a in ("cover", "compact", "split", "top", "top_cover"):
                            assert plan[name(a, k)] == opts[0][name(a, k)]
                        assert plan[name("ask", k)] == opts[q ^ 1][name("wrong", k)]
                        for a in MASK:
                            assert plan[name(a, k)] == first[q][name(a, k)]
                for _ in range(n * len(ARMS)):
                    row = next(reader)
                    q = int(row["target"])
                    a = row["arm"]
                    assert (j, h) == (int(row["page"]), int(row["dy"]))
                    ans = amount(row["answer"])
                    ok = int(ans == prices[q ^ h])
                    assert ok == int(row["hit"]) and int(row["partner"]) == int(
                        ans == prices[q ^ h ^ 1]
                    )
                    assert int(row["other"]) == int(not ok and ans in prices)
                    records[q, h, a] = [row["answer"], ok]
                    checked += 1
                for q in range(n):
                    x, y = p["points"][q]["center"]
                    label = ink(pic, [x - 266, y - 14, x - 146, y + 14])
                    value = ink(pic, p["boxes"][q])
                    for k in BUDGET:
                        for a in RULES:
                            ids = set(opts[q][name(a, k)])
                            cov = [
                                sum(v for t, v in weights.items() if t in ids)
                                for weights in (label, value)
                            ]
                            flags = stats[f"{n}_{k}_{a}"]
                            ans, ok = records[q, h, name(a, k)]
                            flags.update(
                                count=1,
                                label=cov[0],
                                number=cov[1],
                                zero_label=int(cov[0] == 0),
                                zero_number=int(cov[1] == 0),
                                hit=ok,
                                other=int(not ok and amount(ans) in prices),
                                partner=int(amount(ans) == prices[q ^ h ^ 1]),
                            )
                            group = "miss" if cov[0] == 0 else "seen"
                            flags[group] += 1
                            flags[group + "_ok"] += ok
            for k in BUDGET:
                for a, v in arrays[n, k].items():
                    for pair in range(n // 2):
                        v[i, pair] = all(
                            records[q, h, name(a, k)][1]
                            for h in (0, 1)
                            for q in (2 * pair, 2 * pair + 1)
                        )
            for q in range(0, n, 2):
                if n == 16 and (i < 12 or i % 50 == 0):
                    ex.append(
                        dict(
                            q=q,
                            labels=p["labels"][q : q + 2],
                            values=p["values"][q : q + 2],
                            answers={
                                a: [
                                    records[t, h, name(a, 64)][0]
                                    for h in (0, 1)
                                    for t in (q, q + 1)
                                ]
                                for a in (
                                    "ask",
                                    "compact",
                                    "cover",
                                    "focus",
                                    "native",
                                    "full",
                                )
                            },
                            positions={
                                a: [first[t][name(a, 64)] for t in (q, q + 1)]
                                for a in ("ask", "compact", "cover", "focus")
                            },
                        )
                    )
            if ex:
                examples.append(dict(source=i, images=p["images"], pairs=ex))
        assert not f.read() and not list(reader) and checked == EXPECTED
    rng = np.random.default_rng(SEED)
    draw = rng.integers(0, N, size=(10000, N))

    def ci(v):
        return np.r_[v.mean(), np.quantile(v[draw].mean(1), [0.025, 0.975])]

    for (n, k), arm in arrays.items():
        c = data["cells"][f"{n}_{k}"]
        for a, v in arm.items():
            assert c["counts"][a]["pairs"] == int(v.sum())
        for a, b in COMPS:
            diff = arm[a] - arm[b]
            assert np.allclose(ci(diff.mean(1)), c["deltas"][a + "-" + b]["pair"])
    for a, b in COMPS:

        def delta(n, k):
            s = arrays[n, k]
            return (s[a] - s[b]).mean(1)

        val = delta(16, 64) - delta(16, 256) + delta(2, 256) - delta(2, 64)
        assert np.allclose(ci(val), data["trends"][a + "-" + b]["interaction"])
    save(out / "examples.json", examples)
    save(
        out / "audit.json",
        dict(
            checked=checked,
            physical=physical,
            stats=dict(stats),
            examples=digest(out / "examples.json"),
            summary=digest(out / "summary.json"),
            script=digest(Path(__file__)),
        ),
    )
    print(checked, physical, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
