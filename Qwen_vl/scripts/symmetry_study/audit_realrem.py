"""CPU audit with a second scoring implementation and receipt-level review."""

from pathlib import Path
import csv
import json
import re
import sys
import unicodedata
from decimal import Decimal
from collections import Counter
import numpy as np
from study import digest, load, save
from score_realrem import read_data
from realrem import ARMS, N, SEED, SOURCE


def amount(s):
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or "").upper())
    for pref in ("MYR", "RM", "$"):
        if s.startswith(pref):
            s = s[len(pref) :]
            break
    if not re.fullmatch(r"[+-]?[0-9,]+(?:\.[0-9]+)?", s):
        return None
    chunks = s.lstrip("+-").split(".")[0].split(",")
    if len(chunks) > 1 and (
        not 1 <= len(chunks[0]) <= 3 or any(len(x) != 3 for x in chunks[1:])
    ):
        return None
    return Decimal(s.replace(",", ""))


def boxes(p, h, obj):
    gold = amount(obj["entities"]["total"])
    found = []
    info = p["images"][str(h)]
    orig = np.array(p["original"])
    ratio = np.array(p["size"]) / orig
    for poly, text in zip(obj["bbox"], obj["text"], strict=True):
        if gold is None or amount(text) != gold:
            continue
        pts = np.array(poly).T * ratio + p["offset"] + np.array(info["shift"])
        found.append([*pts.min(0).tolist(), *pts.max(0).tolist()])
    return found


def touch(k, box):
    x, y = (k % 32) * 32, (k // 32) * 32
    return x < box[2] and y < box[3] and box[0] < x + 32 and box[1] < y + 32


def check(out):
    pages, idx, choices, objs = read_data(out)
    summary = load(out / "summary.json")
    paired = load(out / "paired.json")
    assert all(digest(out / k) == v for k, v in summary["sha256"].items())
    assert all(
        digest(out / (k + ext)) == summary["detail"][k]
        for k, ext in (("choices", ".jsonl"), ("paired", ".json"))
    )
    with (out / "answers.csv").open() as f:
        table = {
            (int(r["page"]), int(r["target"]), r["arm"]): r for r in csv.DictReader(f)
        }
    assert len(table) == len(idx)
    review = []
    draws = np.random.default_rng(SEED).integers(0, N, size=(10000, N))

    def interval(x):
        x = np.asarray(x)
        return [
            float(np.mean(x)),
            *np.quantile(np.mean(x[draws], axis=1), [0.025, 0.975]).tolist(),
        ]

    stats = {}
    for h in range(2):
        detail = paired[str(h)]
        counts = Counter()
        literal = Counter()
        records = []
        for j, p in enumerate(pages):
            obj = objs[j]
            gold = obj["entities"]["total"] or ""
            options = choices[j, h]
            same = {}
            answers = {}
            hits = {}
            for a in ARMS:
                r = table[j, h, a]
                pred = idx[j, h, 0, a]["prediction"]
                assert pred == r["answer"] and gold == r["gold"]
                correct = int(amount(gold) is not None and amount(pred) == amount(gold))
                assert correct == int(r["hit"]) and int(r["literal"]) == int(
                    pred.strip() == gold.strip()
                )
                hits[a] = correct
                answers[a] = pred
                literal[a] += int(r["literal"])
                counts[a] += correct
                if a in options:
                    key = tuple(options[a])
                    if key in same:
                        assert same[key] == pred
                    same[key] = pred
            info = p["images"][str(h)]
            a, b, d, e = info["cells"]
            natural = set(options["top"])
            for ctx in ("gap", "direct", "free"):
                joint = set(options[ctx + "_AB"])
                core = joint - {a, b}
                assert len(core) == 254
                for kind in ("rank", "alt"):
                    name = ctx + "_" + kind + "_"
                    f, g = [(set(options[name + "A" + k]) - joint).pop() for k in "FG"]
                    lookup = dict(zip("ABFG", [a, b, f, g]))
                    for code in ("AF", "AG", "BF", "BG", "FG"):
                        subset = set(options[name + code])
                        assert subset == core | {lookup[k] for k in code}
                        if ctx == "gap":
                            assert not subset & {d, e}
                        if ctx == "direct":
                            assert {d, e} <= subset
            rects = boxes(p, h, obj)
            matched = [
                box
                for box in rects
                if any(touch(k, box) for k in (d, e))
                and d % 32 * 32 <= box[0] < (d % 32 + 1) * 32
            ]
            clear = bool(matched) and not any(
                touch(k, box) for k in (a, b) for box in rects
            )
            tags = []
            for arm in ("one_neighbor", "one_digit", "free_AB", "two_digit"):
                if hits[arm] and not hits["top"] and not hits["rres"]:
                    tags.append(arm)
            for ctx in ("gap", "free", "direct"):
                if j in detail["interactions"][ctx + "_robust"]:
                    tags.append(ctx + "_robust")
            if not natural & {d, e}:
                tags.append("omitted")
            if clear:
                tags.append("clear")
            records.append(
                dict(
                    page=j,
                    h=h,
                    gold=gold,
                    answers=answers,
                    hits=hits,
                    tags=tags,
                    boxes=rects,
                    cells=info["cells"],
                    top=sorted(natural),
                    near=info["near"],
                    shift=info["shift"],
                    mode=p["mode"],
                    ocrbox=p["box"],
                    file=info["file"],
                )
            )
        assert dict(counts) == detail["counts"]

        def hit(k):
            return np.array([r["hits"][k] for r in records])

        for a, refs in detail["pairs"].items():
            for b, values in refs.items():
                delta = hit(a) - hit(b)
                assert np.allclose(interval(delta), values["delta"])
                assert (
                    np.flatnonzero(delta > 0).tolist() == values["wins"]
                    and np.flatnonzero(delta < 0).tolist() == values["losses"]
                )
        for kind in ("rank", "alt"):
            diffs = {}
            for ctx in ("gap", "direct", "free"):
                key = ctx + "_" + kind
                ref = detail["interactions"][key]
                joint = hit(ctx + "_AB")
                none = hit(key + "_FG")
                single = sum(hit(key + "_" + arm) for arm in ("AF", "AG", "BF", "BG"))
                diffs[ctx] = single * 0.5 - joint - none
                assert np.allclose(interval(diffs[ctx]), ref["extra"])
                assert np.allclose(interval(joint - none), ref["loss"])
                assert (
                    np.flatnonzero((joint + single == 5) & (none == 0)).tolist()
                    == ref["strict"]
                )
            assert np.allclose(
                interval(diffs["gap"] - diffs["direct"]),
                summary["contrasts"][f"{h}_diff_{kind}"],
            )
        review.extend(records)
        stats[h] = dict(
            literal=literal,
            counts=counts,
            tags=Counter(t for r in records for t in r["tags"]),
        )
    save(
        out / "audit.json",
        dict(
            stats=stats,
            source=digest(SOURCE / "test.parquet"),
            summary=digest(out / "summary.json"),
        ),
    )
    save(out / "review_data.json", review)
    return review


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    rows = check(out)
    print("verified", len(rows) * len(ARMS), len(rows), "panels")
    print(json.dumps(load(out / "audit.json")["stats"]["0"]["tags"]))
