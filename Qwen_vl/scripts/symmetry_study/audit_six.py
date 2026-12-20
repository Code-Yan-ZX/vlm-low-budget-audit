"""Read-only audit of each RGB patch, choice and counterfactual score."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from collections import Counter
import json
import csv
import sys
import numpy as np
from PIL import Image
from verify_stage import read, sha, correct, key

CODES = tuple("".join(letters) for letters in combinations("ABCD", 2))


def check_pixels(args):
    root, p, h, c = args
    assert c["page"] == p["page"] and c["phase"] == h

    def pixels(tag):
        meta = p["images"][str(h) + tag]
        assert sha(root / meta["file"]) == meta["sha256"]
        return (
            np.array(Image.open(root / meta["file"]).convert("RGB"))
            .reshape(32, 32, 32, 32, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(1024, 32, 32, 3)
        )

    x = pixels("x")
    u, v = p["xy"]
    row = v // 32
    left = u // 32 + 5
    corners = [32 * y + b for b in (left, left + 4) for y in (row - 1, row)]
    assert corners == [p["cells"][k] for k in "ABCD"] and (x[corners] == 255).all()
    z = c["plan"]
    for s, m in zip(c["scores"][:2], ("own", "other")):
        ranked = sorted(
            "ABCD", key=lambda j: (-s[p["cells"][j]] / c["scores"][2][p["cells"][j]], j)
        )
        assert "".join(sorted(ranked[:2])) == z[m]
    for tag in ("f", "l"):
        y = pixels(tag)
        changes = np.flatnonzero((x != y).any(axis=(1, 2, 3))).tolist()
        assert changes == p["edits"][h][tag]
        kept = z[tag]["core"] + corners
        assert len(set(kept)) == 258 and np.array_equal(x[kept], y[kept])
        assert (
            set(changes) <= set(z[tag]["direct"]) and len(set(z[tag]["direct"])) == 256
        )
        importance = c["importance"][tag]
        eligible = [k for k in range(1024) if k not in changes + corners]
        assert (
            sorted(eligible, key=lambda k: (-importance[k], k))[:254] == z[tag]["core"]
        )
    return 1


def audit(out):
    summary = read(out / "summary.json")
    seal = read(out / "freeze.json")
    assert sha(out / "panel.json") == seal["panel_sha256"]
    for f, h in seal["snapshot"].items():
        assert sha(out / "snapshot" / f) == h
    for f, h in summary["sha256"].items():
        assert sha(out / f) == h
    assert read(out / "runtime.json")["freeze_sha256"] == sha(out / "freeze.json")
    pages = read(out / "panel.json")
    choices = list(map(json.loads, (out / "choices.jsonl").read_text().splitlines()))
    assert len(pages) == 256 and len(choices) == 512
    assert Counter(p["block"] for p in pages) == {k: 16 for k in range(16)}
    with ProcessPoolExecutor(max_workers=4) as executor:
        assert (
            sum(
                executor.map(
                    check_pixels,
                    [
                        (out, p, h, choices[2 * p["page"] + h])
                        for p in pages
                        for h in range(2)
                    ],
                )
            )
            == 512
        )
    raw = list(map(json.loads, (out / "predictions.jsonl").read_text().splitlines()))
    with (out / "answers.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    table = {key(r): r for r in rows}
    assert len(raw) == len(rows) == len(table) == len({key(r) for r in raw}) == 73728
    for r in raw:
        i, h, j, a = key(r)
        p = pages[i]
        rec = table[key(r)]
        assert rec["answer"] == r["prediction"] and r["question"] == p["questions"][0]
        assert int(rec["truncated"]) == r["truncated"] == (len(r["tokens"]) == 24)
        if a.startswith(("f_", "l_")):
            vals = [p["values"][0], p["values"][1 + (a[0] == "l")]]
            gold = vals[j]
            assert rec["donor"] == vals[1 - j] and int(rec["follow"]) == correct(
                r["prediction"], [vals[1 - j]]
            )
        else:
            assert a in ("full", "vz", "rres", "question118")
            gold = p["values"][j]
        assert rec["gold"] == gold and int(rec["hit"]) == correct(
            r["prediction"], [gold]
        )
    cases = read(out / "cases.json")
    assert len(cases) == 1024
    mat = np.zeros((256, 2, 2, 6), dtype=float)
    lhs = Counter()
    examples = []
    for n, record in enumerate(cases):
        i, h, e = record["page"], record["phase"], record["edit"]
        assert n == 4 * i + 2 * h + (e == "l")
        z = choices[2 * i + h]["plan"]
        assert record["own"] == z["own"] and record["other"] == z["other"]
        for ix, code in enumerate((*CODES, "positive")):

            def field(suffix, k):
                return [
                    int(table[i, h, j, e + "_" + code + suffix][k]) for j in range(2)
                ]

            result = record["positive"] if code == "positive" else record["pairs"][code]
            hit = field("", "hit")
            assert (
                hit == result["correct"]
                and sum(hit) == result["hits"]
                and all(hit) == result["both"]
            )
            for suffix, k in [("_sham", "sham"), ("_swap", "strict")] + (
                []
                if code == "positive"
                else [("_" + code[0], "one"), ("_" + code[1], "two")]
            ):
                assert (all(hit) and all(field(suffix, "follow"))) == result[k]
            assert (all(hit) and all(field("_swap", "hit"))) == result["stay"]
            if code == "positive":
                continue
            mat[i, h, int(e == "l"), ix] = result["strict"]
            if e == "l" and "C" in code:
                own, other = ("one", "two") if code[0] == "C" else ("two", "one")
                if result["strict"]:
                    lhs[h, result[own], result[other]] += 1
                    if result[own] and not result[other] and len(examples) < 6:
                        examples.append([i, h, e, code])
    c = [j for j, code in enumerate(CODES) if "C" in code]
    diffs = mat[:, :, :, c].mean(-1) - np.delete(mat, c, axis=-1).mean(-1)
    for h in (0, 1):
        assert np.isclose(
            diffs[:, h, 1].mean(), summary["contrasts"]["last_corner_phase" + str(h)][0]
        )
    for m in ("own", "other", "BC"):
        for j, name in enumerate(("first", "last")):
            x = sum(
                r["pairs"][r.get(m, m)]["strict"] for r in cases if r["edit"] == "fl"[j]
            )
            assert x == summary["detail"]["methods"][m][name]["strict"]
    print("regraded", len(raw), "RGB and choices", len(choices), "pairs", len(cases))
    print(
        "last edit, joint swap succeeded, by (phase, C alone, partner alone)", dict(lhs)
    )
    print("examples", examples)


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
