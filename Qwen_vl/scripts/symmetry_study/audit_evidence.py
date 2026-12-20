"""Read-only checks independent of the evidence scorer, including literal outcomes."""

from concurrent.futures import ProcessPoolExecutor
import csv
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image
from verify_stage import key, read, sha


def pixels(args):
    root, p, c = args
    assert c["page"] == p["page"]
    x, y = p["xy"]
    first = 32 * (y // 32) + x // 32 + 6
    corners = [first - 33, first - 1, first - 29, first + 3]
    assert [p["cells"][k] for k in "ABCD"] == corners
    plan = c["plan"]
    ids = plan["core"] + corners
    assert len(set(ids)) == len(ids) == 258
    excluded = set()
    for h in range(3):

        def read_image(name):
            v = p["images"][str(h) + name]
            assert sha(root / v["file"]) == v["sha256"]
            arr = np.array(Image.open(root / v["file"]))
            tiles = (
                arr.reshape(32, 32, 32, 32, 3)
                .transpose(0, 2, 1, 3, 4)
                .reshape(1024, 32, 32, 3)
            )
            assert (tiles[corners] == 255).all()
            return tiles

        source, edit = read_image("x"), read_image("y")
        for k in ("y", "m", "u", "v", "lx", "ly"):
            a = read_image(k) if k != "y" else edit
            ref = edit if k == "ly" else source
            changes = np.flatnonzero((ref != a).any(axis=(1, 2, 3))).tolist()
            assert changes == p["edits"][h][k]
            if not k.startswith("l"):
                assert np.array_equal(ref[ids], a[ids])
                excluded.update(changes)
            if k == "y":
                assert (
                    set(changes) <= set(plan["direct"][h])
                    and len(set(plan["direct"][h])) == 256
                )
    assert sorted(excluded) == plan["excluded"]
    candidates = set(range(1024)) - excluded - set(corners)
    assert (
        sorted(candidates, key=lambda k: (-c["importance"][k], k))[:254] == plan["core"]
    )
    return 1


def audit(out):
    summary = read(out / "summary.json")
    for f, h in summary["sha256"].items():
        assert sha(out / f) == h
    freeze = read(out / "freeze.json")
    assert sha(out / "panel.json") == freeze["panel_sha256"]
    assert sha(out / "freeze.json") == read(out / "runtime.json")["freeze_sha256"]
    for f, h in freeze["snapshot"].items():
        assert sha(out / "snapshot" / f) == h
    pages = read(out / "panel.json")
    choices = list(map(json.loads, (out / "choices.jsonl").read_text().splitlines()))
    assert len(pages) == len(choices) == 256 and Counter(p["block"] for p in pages) == {
        k: 16 for k in range(16)
    }
    with ProcessPoolExecutor(max_workers=4) as pool:
        assert (
            sum(pool.map(pixels, [(out, p, c) for p, c in zip(pages, choices)])) == 256
        )
    with (out / "answers.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    idx = {key(r): r for r in rows}
    assert len(rows) == len(idx) == 92672
    seen = set()
    for line in (out / "predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        i, h, j, a = k = key(r)
        assert k not in seen
        seen.add(k)
        p = pages[i]
        x, y, u, v = p["values"]
        assert r["question"] == p["questions"][0] and r["truncated"] == (
            len(r["tokens"]) == 24
        )
        answer = r["prediction"]
        choices = [(x, y)[j], (y, x)[j], u, v]
        label = "RDUV"[choices.index(answer)] if answer in choices else "?"
        item = idx[k]
        assert item["answer"] == answer and item["label"] == label
        assert item["gold"] == choices[0] and item["donor"] == choices[1]
        assert int(item["hit"]) == (label == "R") and int(item["follow"]) == (
            label == "D"
        )
        if a.startswith("a"):
            assert len(r["dose"]) == 4 * (int(a[1] in "SH") + int(a[4] == "S"))
    assert len(seen) == len(idx)
    cases = read(out / "cases.json")
    assert len(cases) == 1280
    for h, name in enumerate(("O", "N", "W", "Nstar", "Wstar")):
        d = summary["detail"][name]
        count = Counter()
        rigid = []
        third = []
        for i in range(256):

            def readpair(a, b):
                return "".join(
                    idx[i, h, j, "a" + a + "_b" + b]["label"] for j in (0, 1)
                )

            base = readpair("R", "R") == "RR"
            rec = cases[i * 5 + h]
            assert rec["page"] == i and rec["phase"] == h
            for a in "RDMLUVHS":
                for b in "RDMS":
                    assert list(readpair(a, b)) == rec["outputs"][a + b]
                count[a, "t"] += (
                    base and readpair(a, "R") == "RR" and readpair(a, "D") == "DD"
                )
                count[a, "follow"] += base and readpair(a, "D") == "DD"
                count[a, "keep"] += base and readpair(a, "D") == "RR"
            if (
                base
                and readpair("R", "D") == "RR"
                and readpair("M", "R") == "RR"
                and readpair("M", "D") == "DD"
            ):
                rigid.append(i)
            if readpair("U", "M") == "UU" and readpair("V", "M") == "VV":
                third.append(i)
            count["own"] += readpair("U", "M").count("U") + readpair("V", "M").count(
                "V"
            )
            count["cross"] += readpair("U", "M").count("V") + readpair("V", "M").count(
                "U"
            )
        for a in "RDMLUVHS":
            for k in ("t", "follow", "keep"):
                assert count[a, k] == d["states"][a][k]
        assert rigid == d["release_pages"] and third == d["third"]["M"]["both"]
        assert (
            d["third"]["M"]["match"]["ci"][0] == (count["own"] - count["cross"]) / 1024
        )
        print(
            name,
            "release",
            len(rigid),
            "both novel numbers on both receivers",
            len(third),
            "overlap",
            sorted(set(rigid) & set(third)),
        )
    print("checked", len(idx), "responses", len(cases), "cases")


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
