"""Read-only exploratory checks on groups 9–11. No new model predictions."""

import csv
import json

import numpy as np
from PIL import Image

from verify_stage import ROOT, read, sha, correct

STUDY = ROOT / "symmetry_study"


def records(name):
    folder = STUDY / f"{name}_v1"
    for file, digest in read(folder / "summary.json")["sha256"].items():
        assert sha(folder / file) == digest
    assert sha(folder / "panel.json") == read(folder / "freeze.json")["panel_sha256"]
    return folder, read(folder / "panel.json")


def zero_coverage(name):
    folder, pages = records(name)
    with (folder / "answers.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    index = {(int(r["page"]), int(r["target"]), r["arm"]): r for r in rows}
    assert len(index) == len(rows) == 26 * len(pages)
    measure = "number" if name == "ratio" else "coverage"
    blocks = [(0, 32)] if name == "ratio" else [(0, 22), (22, 62)]
    for start, stop in blocks:
        for arm in ("ratio", "exclude", "ring"):
            pairs = []
            for i in range(start, stop):
                for target in range(2):
                    x, y = (index[i, target, a] for a in (arm, "other"))
                    if float(x[measure]) == float(y[measure]) == 0:
                        pairs.append((int(x["hit"]), int(y["hit"])))
            print(
                name,
                start,
                arm,
                "vs other, zero added value coverage",
                len(pairs),
                "wins/losses",
                pairs.count((1, 0)),
                pairs.count((0, 1)),
            )


def distance(cell, region):
    return min(max(abs(cell // 32 - j // 32), abs(cell % 32 - j % 32)) for j in region)


def match_width(pool, chosen, impact, edited, number):
    """Smallest worst percentile gap for two distinct, disjoint control cells."""
    order = sorted(pool, key=lambda j: (impact[j], j))
    rank = {j: i for i, j in enumerate(order)}
    geometry = {j: (distance(j, edited), distance(j, number)) for j in pool}

    def candidates(j):
        # At most the closest candidate can conflict with the other match.
        gaps = [
            (abs(rank[k] - rank[j]), k)
            for k in pool.difference(chosen)
            if geometry[k] == geometry[j]
        ]
        return sorted(gaps)[:2]

    left, right = map(candidates, chosen)
    return min(
        (max(a, b) / (len(pool) - 1) for a, j in left for b, k in right if j != k),
        default=float("inf"),
    )


def payload():
    folder, pages = records("payload")
    with (folder / "predictions.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    index = {(r["page"], r["target"], r["arm"]): r for r in rows}
    assert len(rows) == len(index) == 1408

    def pixels(record):
        path = folder / record["file"]
        assert sha(path) == record["sha256"]
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"))

    for i, page in enumerate(pages):
        src = page["images"]["0"]
        original = pixels(src)
        for t, slot in enumerate(page["slots"]):
            edit = page["edits"][t]
            values = [page["numbers"][slot], edit["gold"]]
            assert sum(a != b for a, b in zip(*values)) == 1
            y, x = np.where((original != pixels(edit)).any(axis=2))
            edited = set((y // 32 * 32 + x // 32).tolist())
            label, number = [set(map(int, area)) for area in src["ink"][t]]
            base = index[2 * i, t, "vz"]
            dominant, anchors = map(set, base["pair"])
            core = (dominant - set(base["drop"])) | anchors
            pool = set(range(1024)) - dominant - anchors - label - number - edited
            assert len(core) == 254

            def select(question):
                probe = index[2 * i, question, "vz"]
                assert probe["pair"] == base["pair"] and probe["drop"] == base["drop"]
                q, neutral = probe["scores"]
                assert neutral == base["scores"][1]
                return sorted(pool, key=lambda j: (-q[j] / neutral[j], j))[:2]

            chosen, other = select(t), select(1 - t)
            assert (
                chosen
                == base["adds"]["near"]
                == index[2 * i + 1, t, "vz"]["adds"]["near"]
            )

            def both(arm, reverse=False):
                return all(
                    correct(
                        index[2 * i + j, t, arm]["prediction"], [values[j ^ reverse]]
                    )
                    for j in (0, 1)
                )

            near = both("near")
            strict = near and both("near_swap", True)
            if strict:
                assert all(
                    index[2 * i + j, t, "near_swap"]["prediction"] == values[1 - j]
                    for j in (0, 1)
                )
            yield dict(
                page=i,
                font=page["font"],
                target=t,
                vz_original=correct(index[2 * i, t, "vz"]["prediction"], [values[0]]),
                vz=both("vz"),
                near=near,
                strict=strict,
                sham=near and both("near_sham", True),
                own_close=any(distance(j, number) == 1 for j in chosen),
                other_close=any(distance(j, number) == 1 for j in other),
                edit_close=any(distance(j, edited) == 1 for j in chosen),
                value_kept=bool(core & number),
                edit_kept=bool(core & edited),
                width=match_width(pool, chosen, base["imp"], edited, number),
            )


def contrasts(pairs):
    """Exploratory parent bootstrap, stratified by font as in payload_v1."""
    assert [(r["page"], r["target"]) for r in pairs] == [
        (i, t) for i in range(32) for t in range(2)
    ]
    fonts = np.array([r["font"] for r in pairs[::2]])
    rng = np.random.default_rng(2026121711)
    draws = np.hstack(
        [
            rng.choice(g, (10000, len(g)))
            for g in (np.flatnonzero(fonts == f) for f in np.unique(fonts))
        ]
    )

    def field(name):
        return np.array([r[name] for r in pairs], dtype=float).reshape(32, 2)

    near, vz, strict = map(field, ("near", "vz", "strict"))

    def rate(num, den):
        top = num.sum(axis=1)[draws].sum(axis=1)
        bottom = den.sum(axis=1)[draws].sum(axis=1)
        return np.divide(top, bottom, out=np.full_like(top, np.nan), where=bottom > 0)

    for label, sample in [
        ("paired double correct gain", (near - vz)[draws].mean(axis=(1, 2))),
        (
            "strict among gained vs preserved",
            rate(strict * (1 - vz), near * (1 - vz)) - rate(strict * vz, near * vz),
        ),
    ]:
        print(
            label,
            "95% interval (pp)",
            np.nanpercentile(sample * 100, [2.5, 97.5]),
            "valid draws",
            np.isfinite(sample).sum(),
        )


if __name__ == "__main__":
    for name in ("ratio", "scan"):
        zero_coverage(name)
    pairs = list(payload())
    print(
        "Strict transfer (parent, target)",
        [(r["page"], r["target"]) for r in pairs if r["strict"]],
    )
    print("All pairs, VZ both, near both, strict, sham")

    def show(group, label):
        print(
            label,
            len(group),
            *(sum(r[k] for r in group) for k in ("vz", "near", "strict", "sham")),
        )

    show(pairs, "all")
    for field in (
        "vz",
        "vz_original",
        "own_close",
        "other_close",
        "edit_close",
        "value_kept",
        "edit_kept",
    ):
        for flag in (True, False):
            show([r for r in pairs if r[field] == flag], f"{field}={flag}")
    for width in (1, 0.2, 0.1, 0.05):
        show([r for r in pairs if r["width"] <= width], f"matchable within {width}")
    contrasts(pairs)
