"""Matched two-cell intervention. Freeze inputs, infer, then independently replay scores."""

from io import StringIO
from pathlib import Path
import json
import random
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from study import ROOT, OUT, FONT, digest, load, save, weights, verify
from panel import NAMES
from plans import PLAIN, GRID
from payload import changed, transplant
from query import probe

SEED = 2026121712
FONTS = [
    FONT.parent / "DejaVuSansMono-Bold.ttf",
    FONT.parents[1] / "liberation2/LiberationMono-Regular.ttf",
]
GROUPS = ("own", "match", "other", "direct")
PROTOCOL = "docs/symmetry_matched_protocol_20261217.md"


def page(out, i, rng):
    size = (15, 18, 21, 24)[i % 4]
    font_id = (i // 4) % 2
    font = ImageFont.truetype(str(FONTS[font_id]), size)
    pitch = (48, 54)[(i // 8) % 2]
    names = rng.sample(NAMES, 45)
    values = list(map(str, rng.sample(range(10000, 100000), 45)))
    c = rng.randrange(3)
    j = rng.randrange(14)
    slots = [
        c * 15 + j,
        c * 15 + j + 1 if i < 16 else ((c + 1) % 3) * 15 + rng.randrange(15),
    ]
    rng.shuffle(slots)
    origin = 49 + rng.randrange(32)
    left = 18 + rng.randrange(16)
    im = Image.new("RGB", (1024, 1024), "white")
    draw = ImageDraw.Draw(im)
    boxes = []
    for col in range(3):
        x = left + col * 328
        draw.rectangle((x, origin, x + 302, origin + 37), fill="#2b4254")
        draw.text((x + 10, origin + 19), "NAME", font=font, anchor="lm", fill="white")
        draw.text(
            (x + 180, origin + 19), "NUMBER", font=font, anchor="lm", fill="white"
        )
        for row in range(15):
            s = col * 15 + row
            y = origin + 38 + row * pitch + pitch // 2
            draw.line(
                (x, y + pitch // 2 - 1, x + 302, y + pitch // 2 - 1), fill="#d2dbe3"
            )
            pair = []
            for dx, text in ((10, names[s]), (180, values[s])):
                box = (x + dx - 3, y - 20, x + dx + 110, y + 20)
                bounds = draw.textbbox((x + dx, y), text, font=font, anchor="lm")
                assert all(a <= b for a, b in zip(box[:2], bounds[:2])) and all(
                    a >= b for a, b in zip(box[2:], bounds[2:])
                )
                draw.text((x + dx, y), text, font=font, anchor="lm", fill="#171717")
                pair.append(box)
            boxes.append(pair)

    def store(image, suffix):
        f = f"images/{i:02d}_{suffix}.png"
        image.save(out / f)
        return dict(file=f, sha256=digest(out / f))

    p = dict(
        page=i,
        slots=slots,
        names=names,
        numbers=values,
        boxes=boxes,
        font=size,
        font_id=font_id,
        pitch=pitch,
        questions=[f"What is the number for {names[s]}?" for s in slots],
        edits=[],
        images={"0": store(im, "x")},
    )
    p["images"]["0"]["ink"] = weights(im, p, 0)["targets"]
    for t, s in enumerate(slots):
        digit = (i * 2 + t) % 5
        v = values[s]
        options = [
            v[:digit] + str(k) + v[digit + 1 :] for k in range(int(digit == 0), 10)
        ]
        w = rng.choice([a for a in options if a not in values])
        alt = im.copy()
        x0, u, r, b = boxes[s][1]
        alt.paste("white", (x0, u, r, b))
        ImageDraw.Draw(alt).text(
            (x0 + 3, u + 20), w, font=font, anchor="lm", fill="#171717"
        )
        p["edits"].append(dict(gold=w, digit=digit, **store(alt, f"y{t}")))
    return p


def check(out):
    pages = verify(out)
    assert [digest(f) for f in FONTS] == load(out / "freeze.json")["fonts"]
    seen = set()
    for p in pages:
        for rec in [p["images"]["0"], *p["edits"]]:
            assert rec["sha256"] not in seen
            seen.add(rec["sha256"])
        for t in (0, 1):
            assert changed(out, p, t)
    assert len(seen) == 96
    return pages


def freeze(out):
    (out / "images").mkdir(parents=True)
    rng = random.Random(SEED)
    pages = [page(out, i, rng) for i in range(32)]
    old = {
        r["sha256"]
        for path in (OUT / "symmetry_study").glob("*/panel.json")
        for p in load(path)
        for r in [*p.get("images", {}).values(), *p.get("edits", [])]
    }
    assert all(
        r["sha256"] not in old for p in pages for r in [p["images"]["0"], *p["edits"]]
    )
    save(out / "panel.json", pages)
    deps = load(OUT / "symmetry_study/payload_v1/freeze.json")["snapshot"]
    paths = {name for name in deps if name.endswith(".py")}
    assert all(digest(ROOT / name) == deps[name] for name in paths)
    paths.update(
        [
            str(Path(__file__).resolve().relative_to(ROOT)),
            PROTOCOL,
            "AGENTS.md",
            "docs/RESEARCH_CURRENT.md",
            "docs/SYMMETRY_ROADMAP.md",
        ]
    )
    hashes = {}
    for name in sorted(paths):
        dest = out / "snapshot" / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, dest)
        hashes[name] = digest(dest)
    save(
        out / "freeze.json",
        dict(
            seed=SEED,
            n=32,
            offsets=[0],
            fonts=[digest(f) for f in FONTS],
            font_sha256=digest(FONT),
            snapshot=hashes,
            panel_sha256=digest(out / "panel.json"),
            head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
        ),
    )
    print("frozen", len(check(out)), digest(out / "freeze.json"))


def distance(j, region):
    return min(max(abs(j // 32 - k // 32), abs(j % 32 - k % 32)) for k in region)


def plan(p, t, pair, imp, scores, edits):
    d, a = map(set, pair)
    label, num = [set(map(int, region)) for region in p["images"]["0"]["ink"][t]]
    pool = GRID - d - a
    legal = pool - label - num - set(edits)
    ratio = np.array(scores[:2]) / np.array(scores[-1])
    assert np.isfinite(ratio).all()

    def top(q):
        return sorted(legal, key=lambda j: (-ratio[q, j], j))[:2]

    own = top(t)
    other = top(1 - t)
    rank = {k: i for i, k in enumerate(sorted(legal, key=lambda j: (imp[j], j)))}
    geom = {j: (distance(j, num), distance(j, edits)) for j in legal}

    def candidates(j):
        return sorted(k for k in legal - set(own) if geom[k] == geom[j])

    rng = random.Random(SEED + p["page"] * 2 + t)
    c0, c1 = map(candidates, own)
    for width in (10, 20, 100):
        pairs = [
            (x, y)
            for x in c0
            for y in c1
            if x != y
            and 100 * max(abs(rank[x] - rank[own[0]]), abs(rank[y] - rank[own[1]]))
            <= width * (len(legal) - 1)
        ]
        if pairs:
            match = list(rng.choice(pairs))
            break
    else:
        width = None
        match = rng.sample(sorted(legal - set(own)), 2)
    direct = sorted(pool, key=lambda j: (-edits.get(j, 0), -ratio[t, j], j))[:2]
    adds = dict(own=own, match=match, other=other, direct=direct)
    assert not set(match) & set(own)
    drop = sorted(d, key=lambda j: (imp[j], j))[:2]
    return dict(
        adds=adds,
        drop=drop,
        width=width,
        n_candidates=len(pairs),
        ndirect=len(set(direct) & edits.keys()),
        geometry={
            k: [list(geom[j]) for j in v] for k, v in adds.items() if k != "direct"
        },
        gaps=[abs(rank[j] - rank[k]) / (len(legal) - 1) for j, k in zip(own, match)],
        half=sorted({j ^ 512 for j in num} & set(own)),
    )


def common_context(features, pair, policy):
    from engine import deterministic_selection, torch
    from binding_selectors import _assign, _aggregate

    v, ds, key = features

    def tensor(s):
        return torch.tensor(sorted(s), device=v.device, dtype=torch.long)

    d, a = map(set, pair)
    main = d - set(policy["drop"])
    kept = main | a
    adds = policy["adds"]
    excluded = set().union(*(adds[k] for k in ("own", "other", "match")))
    assert len(kept) == 254 and not excluded & kept
    with deterministic_selection():
        members, assign = _assign(key, tensor(GRID - main - excluded), tensor(a))
        assert set(members.tolist()) == GRID - kept - excluded
        core = [
            _aggregate(x, tensor(kept), tensor(a), members, assign) for x in [v, *ds]
        ]
    results = {}
    for name in ("own", "other", "match"):
        add = set(adds[name])
        keep = tensor(kept | add)
        pos = torch.searchsorted(keep, tensor(kept))
        assert len(keep) == 256 and torch.equal(keep[pos], tensor(kept))
        streams = []
        for x, c in zip([v, *ds], core):
            vals = x[keep].clone()
            vals[pos] = c
            assert torch.equal(vals[pos], c)
            streams.append(vals)
        results[name] = (keep, streams[0], streams[1:], {})
    return results


def evaluate(eng, out, p, stream):
    from engine import prepare, encode, sparse, emit, torch

    check_hook = p["page"] == 0
    path = out / p["images"]["0"]["file"]
    qs = p["questions"]
    high = prepare(
        eng, path, qs + ["What is the number of columns in this table?"], 1024
    )
    v, ds, imp, key, pair = encode(eng, high[0])
    scores = [
        probe(eng, q, v, ds, check_hook and h == 0)[28] for h, q in enumerate(high)
    ]
    imp = imp.tolist()
    feats = [(v, ds, key)]
    edits = []
    alts = []
    for t, rec in enumerate(p["edits"]):
        q = prepare(eng, out / rec["file"], [qs[t]], 1024)[0]
        assert torch.equal(q["ids"], high[t]["ids"])
        u, deep, _, key2, _ = encode(eng, q)
        feats.append((u, deep, key2))
        edits.append(changed(out, p, t))
        delta = (q["pv"] != high[t]["pv"]).reshape(1024, -1).any(1)
        assert set(torch.where(delta)[0].tolist()) == set(edits[t])
        alts.append(q)
    policies = [plan(p, t, pair, imp, scores, edits[t]) for t in (0, 1)]
    with (out / "choices.jsonl").open("a") as log:
        log.write(
            json.dumps(
                dict(
                    page=p["page"], pair=pair, imp=imp, scores=scores, policies=policies
                )
            )
            + "\n"
        )

    def generate(t, q, side, batch, gate=False):
        buf = StringIO()
        emit(eng, buf, p, t, q, side, batch, gate)
        for line in buf.getvalue().splitlines():
            r = json.loads(line)
            r.update(parent=p["page"], page=p["page"] * 2 + r["version"])
            stream.write(json.dumps(r) + "\n")
        stream.flush()

    for t, policy in enumerate(policies):
        adds = policy["adds"]
        own, alt = feats[0], feats[t + 1]
        norms = [
            (x.float() - y.float()).norm(dim=1).tolist()
            for x, y in zip([v, *ds], [alt[0], *alt[1]])
        ]
        for name in ("own", "other", "match"):
            assert torch.equal(
                high[t]["pv"].reshape(1024, -1)[adds[name]],
                alts[t]["pv"].reshape(1024, -1)[adds[name]],
            )
        sel = []
        for f in (own, alt):
            row = common_context(f, pair, policy)
            row["vz"] = sparse(*f, pair)
            d = sorted((set(pair[0]) - set(policy["drop"])) | set(adds["direct"]))
            row["direct"] = sparse(*f, (d, pair[1]))
            sel.append(row)
        batch = []
        for j in (0, 1):
            batch.append(
                (
                    "vz",
                    0,
                    sel[j]["vz"],
                    dict(version=j, policy=policy, norms=norms if not j else None),
                )
            )
            for name in GROUPS:
                orig = sel[j][name]
                swap, sham, doses = transplant(orig, sel[1 - j][name], adds[name])
                for suff, item in [("", orig), ("_swap", swap), ("_sham", sham)]:
                    batch.append((name + suff, 0, item, dict(version=j, doses=doses)))
        irrelevant = common_context(feats[2 - t], pair, policy)
        for name in ("own", "match"):
            swap, _, doses = transplant(sel[0][name], irrelevant[name], adds[name])
            batch.append(
                (
                    name + "_unrelated",
                    0,
                    swap,
                    dict(
                        version=0,
                        doses=doses,
                        input_same=not bool(set(adds[name]) & edits[1 - t].keys()),
                    ),
                )
            )
        assert len(batch) == 28
        generate(t, high[t], 1024, batch, check_hook and t == 0)
        generate(
            t,
            high[t],
            1024,
            [
                ("full", 0, (None, x, y, None), dict(version=j))
                for j, (x, y, _) in enumerate((own, alt))
            ],
        )
    for side, name in zip((512, 544), PLAIN[1:]):
        base = prepare(eng, path, qs, side)
        x, y = eng.encode(base[0])
        for t, rec in enumerate(p["edits"]):
            q = prepare(eng, out / rec["file"], [qs[t]], side)[0]
            assert torch.equal(q["ids"], base[t]["ids"])
            alt = eng.encode(q)
            generate(
                t,
                base[t],
                side,
                [
                    (name, 0, (None, u, w, None), dict(version=j))
                    for j, (u, w) in enumerate(((x, y), alt))
                ],
            )


if __name__ == "__main__":
    mode, folder = sys.argv[1:]
    folder = Path(folder).resolve()
    if mode == "freeze":
        freeze(folder)
    elif mode == "infer":
        check(folder)
        assert not (folder / "choices.jsonl").exists()
        from engine import run

        run(folder, SEED, evaluate)
    else:
        assert mode == "check"
        print("verified", len(check(folder)))
