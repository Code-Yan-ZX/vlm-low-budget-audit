"""Post hoc check of horizontal neighbors in payload_v1 and matched_v1."""

from collections import Counter, defaultdict
import csv
import json
from verify_stage import ROOT, read, sha
from matched import changed, distance, GRID


def audit(name):
    out = ROOT / "symmetry_study" / name
    for f, h in read(out / "summary.json")["sha256"].items():
        assert sha(out / f) == h
    assert sha(out / "panel.json") == read(out / "freeze.json")["panel_sha256"]
    pages = read(out / "panel.json")
    with (out / "answers.csv").open(newline="") as f:
        idx = {
            (int(r["page"]), int(r["target"]), r["arm"]): r for r in csv.DictReader(f)
        }
    data = [
        json.loads(line)
        for line in (out / "predictions.jsonl").read_text().splitlines()
    ]
    base = {
        (r["parent"], r["target"]): r
        for r in data
        if r["arm"] == "vz" and r["version"] == 0
    }
    previous = name == "payload_v1"
    choices = (
        None
        if previous
        else [json.loads(x) for x in (out / "choices.jsonl").read_text().splitlines()]
    )
    totals = defaultdict(Counter)
    cases = []
    supply = Counter()
    strong = defaultdict(Counter)
    rescued = defaultdict(list)
    for (i, t), r in sorted(base.items()):
        p = pages[i]
        mask, num = [set(map(int, area)) for area in p["images"]["0"]["ink"][t]]

        def flank(k):
            return any(k // 32 == j // 32 and abs(k - j) == 1 for j in num)

        def count(pair):
            return sum(map(flank, pair))

        def hits(a, key="hit"):
            return [int(idx[2 * i + j, t, a][key]) for j in (0, 1)]

        arm = "near" if previous else "own"
        source = r if previous else r["policy"]
        own = source["adds"][arm]
        edits = changed(out, p, t)
        meta = r if previous else choices[i]
        d, a = map(set, meta["pair"])
        pool = GRID - d - a - mask - num - edits.keys()
        ranks = {
            k: n for n, k in enumerate(sorted(pool, key=lambda x: (meta["imp"][x], x)))
        }

        def signature(k):
            return (distance(k, num), distance(k, edits), flank(k))

        def alternatives(j):
            return {
                k
                for k in pool - set(own)
                if abs(ranks[j] - ranks[k]) <= 0.2 * (len(pool) - 1)
                and signature(k) == signature(j)
            }

        left, right = map(alternatives, own)
        possible = bool(left and right and len(left | right) >= 2)
        strict = all(hits(arm)) and all(hits(arm + "_swap", "follow"))
        supply["possible"] += possible
        supply["strict_possible"] += possible and strict
        supply["strict_with_flank"] += strict and count(own) > 0
        original = hits(arm)
        if previous:
            group = count(own)
        else:
            for block in ["all", "main"] if source["width"] in (10, 20) else ["all"]:
                strong[block]["pairs"] += 1
                for v, x in enumerate(original):
                    baseline = {
                        a: hits(a)[v] for a in ("rres", "question118", "vz", "match")
                    }
                    for a in ("rres", "question118"):
                        strong[block][a + "_wins"] += x > baseline[a]
                        strong[block][a + "_losses"] += x < baseline[a]
                    if not (baseline["rres"] or baseline["question118"]):
                        strong[block]["joint_errors"] += 1
                        for a in ("vz", "match"):
                            strong[block][a] += baseline[a]
                        if x:
                            rescued[block].append((i, t, v))
            control = source["adds"]["match"]
            if source["width"] not in (10, 20):
                if strict:
                    print(
                        "outside matched",
                        i,
                        t,
                        own,
                        source["width"],
                        hits(arm),
                        hits(arm + "_swap", "follow"),
                    )
                continue
            group = (count(own) > count(control)) - (count(own) < count(control))
        z = totals[group]
        z["pairs"] += 1
        z["both"] += all(original)
        z["strict"] += strict
        z["hits"] += sum(original)
        z["oneway"] += sum(
            x * y for x, y in zip(original, hits(arm + "_swap", "follow"))
        )
        if previous:
            z["gained"] += all(original) and not all(hits("vz"))
            continue
        m = hits("match")
        z["match"] += sum(m)
        z["match_both"] += all(m)
        z["wins"] += sum(x > y for x, y in zip(original, m))
        z["losses"] += sum(x < y for x, y in zip(original, m))
        z["possible"] += possible
        z["both_whole_wrong_own_win"] += sum(
            x and not low and not b
            for x, low, b in zip(original, hits("rres"), hits("question118"))
        )
        if m != original:
            cases.append(
                [
                    i,
                    t,
                    source["width"],
                    count(own),
                    count(control),
                    original,
                    m,
                    possible,
                ]
            )
    print(name, "same-flank matching supply", dict(supply))
    for k, v in sorted(totals.items()):
        print(k, dict(v))
    print("discordant pairs", cases)
    for block, counts in strong.items():
        assert counts["pairs"] == (64 if block == "all" else 50)
        print(block, dict(counts), "own rescues", rescued[block])


if __name__ == "__main__":
    for name in ("payload_v1", "matched_v1"):
        audit(name)
