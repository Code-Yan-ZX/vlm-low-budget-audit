"""Independent audit of the four masks and generated ledger, plus flagged follow-ups."""

from pathlib import Path
import csv
import json
import sys
from collections import Counter, defaultdict
import numpy as np
from PIL import Image
from verify_stage import read, sha, correct, key
from study import intervals

LEVELS = ("none", "upper", "lower", "both")


def audit(out):
    s = read(out / "summary.json")
    seal = read(out / "freeze.json")
    assert sha(out / "panel.json") == seal["panel_sha256"]
    assert read(out / "runtime.json")["freeze_sha256"] == sha(out / "freeze.json")
    for f, h in s["sha256"].items():
        assert sha(out / f) == h
    for f, h in seal["snapshot"].items():
        assert sha(out / "snapshot" / f) == h
    with (out / "answers.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    idx = {key(r): r for r in rows}
    pages = read(out / "panel.json")
    raw = [json.loads(r) for r in (out / "predictions.jsonl").read_text().splitlines()]
    choices = [json.loads(r) for r in (out / "choices.jsonl").read_text().splitlines()]
    assert len(choices) == len(pages) == 34
    assert len(raw) == len(rows) == len(idx) == len({key(r) for r in raw}) == 3440
    counts = Counter()
    for r in raw:
        i, t, j, a = key(r)
        p = pages[i]
        x = p["numbers"][p["slots"][t]]
        y = p["alt"][t]
        assert [k for k, (b, c) in enumerate(zip(x, y)) if b != c] == [p["digit"][t]]
        ans = idx[i, t, j, a]
        assert r["prediction"] == ans["answer"] and r["question"] == p["questions"][t]
        assert [ans["gold"], ans["donor"]] == ([x, y] if not j else [y, x])
        for k, ref in (("hit", "gold"), ("follow", "donor")):
            assert int(ans[k]) == correct(ans["answer"], [ans[ref]])
        assert int(ans["truncated"]) == r["truncated"] == (len(r["tokens"]) == 24)
        if "xy_logits" in r:
            assert all(np.isfinite(r["xy_logits"]))
            assert float(ans["donor_margin"]) == (-1) ** j * (
                r["xy_logits"][1] - r["xy_logits"][0]
            )
        counts[a] += int(ans["hit"])
    assert all(counts[k] == v["hits"] for k, v in s["arms"].items())
    ci = intervals(pages[2:], seal["seed"])
    measures = defaultdict(list)
    cross = defaultdict(Counter)
    witnesses = []
    seen = 0
    for i, p in enumerate(pages):
        c = choices[i]
        assert p["page"] == c["page"] == i
        for r in p["images"].values():
            assert sha(out / r["file"]) == r["sha256"]

        def pixels(k):
            return np.array(Image.open(out / p["images"][k]["file"]))

        x = pixels("0")
        for k, z in c["plans"].items():
            t = int(k)
            y = pixels("single" + k)
            yy, xx = np.where((x != y).any(2))
            u, v, right, bottom = p["boxes"][p["slots"][t]][1]
            assert (
                u <= xx.min() <= xx.max() < right and v <= yy.min() <= yy.max() < bottom
            )
            hist = Counter((yy // 32 * 32 + xx // 32).tolist())
            top, low = sorted(hist)
            assert top + 32 == low and z["direct"] == [top, low]
            side = -1 if p["digit"][t] == 0 else 1
            edge = {top + side, low + side}
            pool = edge | {top - 3 * side, low - 3 * side}
            assert len(pool) == 4 and pool == set(z["q"] + z["r"])
            assert all(
                (x.reshape(32, 32, 32, 32, 3)[b // 32, :, b % 32] == 255).all()
                for b in pool
            )
            cores = [set(z["cores"][a]) for a in LEVELS]
            base = set.intersection(*cores)
            assert len(base) == 252
            for h, core in enumerate(cores):
                assert len(core) == 254 and not core & pool
                assert core - base == {
                    z["direct"][b] if h & (1 << b) else z["fillers"][b]
                    for b in range(2)
                }
            empty = cores[0] | pool
            assert len(empty) == 258
            assert not set(hist) & empty

            def tiles(im):
                return (
                    im.reshape(32, 32, 32, 32, 3)
                    .transpose(0, 2, 1, 3, 4)
                    .reshape(1024, 32, 32, 3)[sorted(empty)]
                )

            assert np.array_equal(tiles(x), tiles(y))
            seen += 1
            if i < 2:
                continue

            def get(a, field):
                return np.array([float(idx[i, t, j, a][field]) for j in (0, 1)])

            def measure(name, value):
                measures[name].append(float(value))

            measure("more_upper", hist[top] - hist[low])
            measure("digit", p["digit"][t])
            measure("edge", len(edge & set(z["q"])))
            for level in LEVELS:
                for method in ("q", "r"):
                    name = level + "_" + method
                    h = get(name, "hit")
                    follow = get(name + "_swap", "follow")
                    remain = get(name + "_swap", "hit")
                    move = get(name + "_swap", "donor_margin") - get(
                        name, "donor_margin"
                    )
                    dual = int(h.prod())
                    strict = dual * int(follow.prod())
                    stay = dual * int(remain.prod())
                    measure(name + "_strict", strict)
                    measure(name + "_both", dual)
                    measure(name + "_stay", stay)
                    measure(name + "_move", move.mean())
                    if method == "q":
                        measure(
                            name + "_sham", dual * get(name + "_sham", "follow").prod()
                        )
                        measure(
                            name + "_noise",
                            (
                                get(name + "_sham", "donor_margin")
                                - get(name, "donor_margin")
                            ).mean(),
                        )
                    if level == "none":
                        g = cross[method, len(edge & set(z[method]))]
                        g["n"] += 1
                        g["hits"] += int(h.sum())
                        g["both"] += dual
                        g["strict"] += strict
                        g["stay"] += stay
                        if strict:
                            witnesses.append((i, t, method, p["orig"][t], p["alt"][t]))
    assert seen == 66
    m = {k: np.asarray(v) for k, v in measures.items()}
    for lev in LEVELS:
        for branch in ("q", "r"):
            name = lev + "_" + branch
            g = s["detail"]["groups"][name]
            for k in ("strict", "both", "stay"):
                assert g[k] == m[name + "_" + k].sum()
            assert np.allclose(g["move"], ci(m[name + "_move"]))
    mid = (m["upper_q_strict"] + m["lower_q_strict"]) / 2
    for tag, other in (
        ("none", m["none_q_strict"]),
        ("both", m["both_q_strict"]),
        ("sham", (m["upper_q_sham"] + m["lower_q_sham"]) / 2),
    ):
        assert np.allclose(s["contrasts"]["half_minus_" + tag], ci(mid - other))
    print("verified", len(rows), "answers", seen, "pairs")
    print("zero-mask strict", witnesses)
    print("by side", dict(cross))
    print("upper minus lower changed pixels", Counter(np.sign(m["more_upper"])))
    for h, sub in (
        ("all", np.ones(64, bool)),
        ("first", m["digit"] == 0),
        ("last", m["digit"] == 4),
    ):
        print(h)
        for k in ("strict", "move"):
            a, b, c, d = [m[lev + "_q_" + k] for lev in LEVELS]
            print(k, "means", np.round([v[sub].mean() for v in (a, b, c, d)], 4))
            print("upper-lower", ci(b - c, sub), "none-both", ci(a - d, sub))
            sign = np.sign(m["more_upper"])
            print("less-more", ci((c - b) * sign, sub & (sign != 0)))
    for lev in LEVELS:
        diff = m[lev + "_q_move"] - m[lev + "_q_noise"]
        print(
            "net margin",
            lev,
            np.percentile(diff, [0, 25, 50, 75, 100]),
            "positive",
            int((diff > 0).sum()),
        )


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
