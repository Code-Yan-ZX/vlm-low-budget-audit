"""Check all image hashes, actual selections, answers and factorial estimates."""

from pathlib import Path
import csv
import json
import sys
from collections import Counter
import numpy as np
from verify_stage import sha, read, key, correct

NAMES = ("O", "N", "W", "O_blur", "N_blur", "W_blur")


def verify_options(p, c):
    a, b = [p["cells"][t] for t in "AB"]
    excluded = set().union(*p["edits"].values())
    q = c["selections"]
    assert len(q) == 34
    for x in q.values():
        assert len(x) == 256 and sorted(set(x)) == x and min(x) >= 0 and max(x) < 1024
    clean = sorted(range(1024), key=lambda k: (-c["clean"][k], k))
    assert q["top"] == sorted(clean[:256])
    common = sorted(
        set(range(1024)) - excluded - set(p["cells"].values()),
        key=lambda k: (-c["masked"][k], k),
    )
    for prefix in ("gap", "direct", "free"):
        order = {
            "gap": common,
            "direct": sorted(excluded) + common,
            "free": [k for k in clean if k not in (a, b)],
        }[prefix]
        core = set(order[:254])
        assert set(q[prefix + "_AB"]) == core | {a, b}
        for mode in ("rank", "alt"):

            def extra(code):
                keep = set(q[f"{prefix}_{mode}_{code}"])
                assert core <= keep
                return keep - core

            (f,) = extra("AF") - {a}
            (g,) = extra("AG") - {a}
            assert (
                extra("BF") == {b, f}
                and extra("BG") == {b, g}
                and extra("FG") == {f, g}
            )
            assert (
                [f, g] == order[254:256]
                if mode == "rank"
                else {f, g} <= set(order[256:320])
            )
        if prefix == "gap":
            assert all(
                not excluded.intersection(q[k]) for k in q if k.startswith("gap_")
            )
        if prefix == "direct":
            assert excluded <= core
    return len({a, b} & set(q["top"]))


def audit(out):
    s = read(out / "summary.json")
    for f, h in s["sha256"].items():
        assert sha(out / f) == h
    seal = read(out / "freeze.json")
    for f, h in seal["snapshot"].items():
        assert sha(out / "snapshot" / f) == h
    assert sha(out / "panel.json") == seal["panel_sha256"]
    assert sha(out / "freeze.json") == read(out / "runtime.json")["freeze_sha256"]
    pages = read(out / "panel.json")
    assert Counter(p["block"] for p in pages) == {i: 16 for i in range(16)}
    for p in pages:
        for rec in p["images"].values():
            assert sha(out / rec["file"]) == rec["sha256"]
    cases = read(out / "cases.json")
    assert len(cases) == 1536
    with (out / "choices.jsonl").open() as choices:
        for n, m in enumerate(cases):
            c = json.loads(next(choices))
            i, h, j = n // 6, (n % 6) // 2, n % 2
            assert (
                (c["page"], c["phase"], c["dy"])
                == (i, h, j)
                == (m["page"], m["h"], m["j"])
            )
            assert verify_options(pages[i], c) == m["ab"]
        assert not choices.read().strip()
    with (out / "answers.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    table = {key(r): r for r in rows}
    assert len(rows) == len(table) == 116736
    seen = set()
    hits = {}
    diffs = 0
    with (out / "predictions.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            i, h, j, a = k = key(r)
            assert k not in seen
            seen.add(k)
            p = pages[i]
            ans = r["prediction"]
            gold = p["values"][j]
            assert (
                ans == table[k]["answer"]
                and gold == table[k]["gold"]
                and r["question"] == p["questions"][0]
            )
            assert int(table[k]["truncated"]) == (len(r["tokens"]) == 24)
            assert int(table[k]["hit"]) == correct(ans, [gold])
            diffs += int((ans == gold) != correct(ans, [gold]))
            hits[k] = int(table[k]["hit"])
            if a == "top":
                for arm in cases[i * 6 + (h % 3) * 2 + j]["top_match"]:
                    assert table[i, h, j, arm]["answer"] == ans
    assert len(seen) == len(rows)
    rng = np.random.default_rng(seal["seed"])
    draws = np.hstack(
        [
            rng.choice([i for i, p in enumerate(pages) if p["block"] == k], (10000, 16))
            for k in range(16)
        ]
    )

    def interval(arr):
        x = np.array(arr).reshape(256, 2).mean(1)
        return np.r_[x.mean(), np.percentile(x[draws].mean(1), [2.5, 97.5])]

    for h, name in enumerate(NAMES):
        for ctx in ("gap", "direct", "free"):
            for mode in ("rank", "alt"):
                g = s["detail"]["phase"][name][ctx + "_" + mode]
                harm = []
                interaction = []
                protect = []
                errors = []
                for i in range(256):
                    kept = True
                    failures = 0
                    for j in range(2):

                        def val(code):
                            return hits[
                                i,
                                h,
                                j,
                                ctx
                                + ("_" if code == "AB" else "_" + mode + "_")
                                + code,
                            ]

                        ab = val("AB")
                        fg = val("FG")
                        singles = [val(code) for code in ("AF", "AG", "BF", "BG")]
                        harm.append(ab - fg)
                        interaction.append((ab - fg) - sum(ab - z for z in singles) / 2)
                        kept = kept and ab == 1 and all(singles)
                        failures += 1 - fg
                    if kept and failures:
                        protect.append(i)
                    if kept and failures == 2:
                        errors.append(i)
                assert protect == g["protected"] and errors == g["both_wrong"]
                assert np.allclose(g["loss"]["ci"], interval(harm))
                assert np.allclose(g["interaction"], interval(interaction))
    print(
        "audited",
        len(seen),
        "responses",
        len(cases),
        "selection plans",
        36,
        "paired comparisons. Literal mismatches",
        diffs,
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
