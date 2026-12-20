"""Two isolated channels: indices from a different table and values in fixed slots."""

from pathlib import Path
import random
import shutil
import subprocess
import json
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from study import ROOT, OUT, FONT, digest, load, save, weights, verify
from matched import FONTS
from panel import NAMES
from plans import GRID, PLAIN
from query import probe
from payload import transplant

SEED = 2026121713
PROTO = "docs/symmetry_channels_protocol_20261217.md"
LOC = ("route", "coords", "forced", "conflict", "identity", "identity_q", "labels")
VAL = (
    "value",
    "sham",
    "coin",
    "rest",
    "edge",
    "vertical",
    "direct",
    "rich",
    "swap",
    "roll",
    "thin",
    "thin_swap",
)
REF = (*PLAIN, "vz")
TAGS = ("0", "S", "Y", "B", "M", "D0", "D1")


def render(out, i, rng):
    font_id = (i // 4) % 2
    size = (20, 22, 24, 26)[i % 4]
    font = ImageFont.truetype(str(FONTS[font_id]), size)
    names = rng.sample(NAMES, 27)
    numbers = list(map(str, rng.sample(range(10000, 100000), 27)))
    col = rng.randrange(3)
    gap = 1 if i < 16 else rng.randrange(3, 7)
    first = 9 * col + rng.randrange(9 - gap)
    slots = [first, first + gap]
    rng.shuffle(slots)
    orig = [numbers[s] for s in slots]
    digit = [4 * rng.randrange(2), 0]
    digit[1] = 4 - digit[0]
    alt, decoy = [], []
    for val, j in zip(orig, digit):
        alt.append(
            rng.choice(
                [
                    val[:j] + str(n) + val[j + 1 :]
                    for n in range(int(j == 0), 10)
                    if val[:j] + str(n) + val[j + 1 :] not in numbers + alt
                ]
            )
        )
    for v in orig:
        while True:
            w = str(rng.randrange(10000, 100000))
            if w not in numbers + alt + decoy and all(a != b for a, b in zip(w, v)):
                decoy.append(w)
                break
    left = (18, 17, 16, 15)[i % 4]
    canvas = Image.new("RGB", (1024, 1024), "white")
    draw = ImageDraw.Draw(canvas)
    boxes = []
    for c in range(3):
        x = 32 + 320 * c
        draw.rectangle((x, 12, x + 305, 55), fill="#283e53")
        for dx, title in ((14, "NAME"), (183, "NUMBER")):
            draw.text((x + dx, 34), title, font=font, anchor="lm", fill="white")
        for j in range(9):
            y = 128 + 96 * j
            boxes.append(
                [(x + 12, y - 24, x + 116, y + 24), (x + 192, y - 24, x + 288, y + 24)]
            )
    for k, pair in enumerate(boxes):
        if k in slots:
            continue
        for (x, y, _, _), txt, dx in zip(pair, (names[k], numbers[k]), (2, left)):
            draw.text((x + dx, y + 24), txt, font=font, anchor="lm", fill="#171717")
    p = dict(
        page=i,
        font=size,
        font_id=font_id,
        slots=slots,
        names=names,
        numbers=numbers,
        boxes=boxes,
        questions=[f"What is the number for {names[k]}?" for k in slots],
        orig=orig,
        alt=alt,
        decoy=decoy,
        digit=digit,
        coin=[rng.randrange(2), rng.randrange(2)],
        images={},
    )
    for tag in TAGS:
        im = canvas.copy()
        d = ImageDraw.Draw(im)
        for t, s in enumerate(slots):
            label = names[slots[t ^ int(tag in ("S", "D1"))]] if tag != "B" else ""
            num = decoy[t] if tag.startswith("D") else alt[t] if tag == "Y" else orig[t]
            if tag == "M":
                j = digit[t]
                num = num[:j] + " " + num[j + 1 :]
            for (x, y, r, b), txt, dx in zip(boxes[s], (label, num), (2, left)):
                coord = x + dx, y + 24
                left_bound, u, h, v = d.textbbox(coord, txt, font=font, anchor="lm")
                assert x <= left_bound <= h <= r and y <= u <= v <= b
                d.text(coord, txt, font=font, anchor="lm", fill="#171717")
        path = out / f"images/{i:02d}_{tag}.png"
        im.save(path)
        p["images"][tag] = dict(file=str(path.relative_to(out)), sha256=digest(path))
        if tag == "0":
            p["images"][tag]["ink"] = weights(im, p, 0)["targets"]
    return p


def areas(p):
    rows = []
    for s, j in zip(p["slots"], p["digit"]):
        (x, y, _, _), (u, v, _, _) = p["boxes"][s]
        g = ((v + 24) // 32) * 32 + u // 32
        a = g + int(j == 4) * 2
        rows.append(
            dict(
                horizontal=[g - 33, g - 1, g - 29, g + 3],
                vertical=[a - 64, a + 32],
                direct=[a - 32, a],
                number=[g + offset + k for offset in (-32, 0) for k in range(3)],
                name=[g - 6 + offset + k for offset in (-32, 0) for k in range(4)],
            )
        )
    return rows


def delta(a, b):
    y, x = np.where((a != b).any(axis=2))
    return set((y // 32 * 32 + x // 32).tolist())


def validate(out, p):
    pics = {}
    for tag in TAGS:
        rec = p["images"][tag]
        assert digest(out / rec["file"]) == rec["sha256"]
        pics[tag] = np.asarray(Image.open(out / rec["file"]).convert("RGB"))
    ar = areas(p)
    nums, names, edits = [
        set().union(*(a[k] for a in ar)) for k in ("number", "name", "direct")
    ]
    for a in ar:
        for k in a["horizontal"] + a["vertical"]:
            y, x = divmod(k, 32)
            assert all(
                (im[y * 32 : y * 32 + 32, x * 32 : x * 32 + 32] == 255).all()
                for im in pics.values()
            )
    assert delta(pics["0"], pics["Y"]) == edits
    for tag in ("0", "Y"):
        assert delta(pics[tag], pics["M"]) == edits
    assert delta(pics["0"], pics["D0"]) <= nums
    assert delta(pics["0"], pics["S"]) == delta(pics["D0"], pics["D1"]) <= names
    assert delta(pics["0"], pics["B"]) <= names
    for t, a in enumerate(ar):
        assert set(map(int, p["images"]["0"]["ink"][t][1])) == set(a["number"])
    assert len(set(p["numbers"] + p["alt"] + p["decoy"])) == 31


def check(out):
    ps = verify(out)
    assert [digest(f) for f in FONTS] == load(out / "freeze.json")["fonts"]
    assert len({r["sha256"] for p in ps for r in p["images"].values()}) == 224
    for p in ps:
        validate(out, p)
    return ps


def freeze(out):
    (out / "images").mkdir(parents=True)
    rng = random.Random(SEED)
    ps = [render(out, i, rng) for i in range(32)]
    for p in ps:
        validate(out, p)
    old = {
        r["sha256"]
        for f in (OUT / "symmetry_study").glob("*/panel.json")
        for p in load(f)
        for r in [*p["images"].values(), *p.get("edits", [])]
    }
    assert not old & {r["sha256"] for p in ps for r in p["images"].values()}
    save(out / "panel.json", ps)
    deps = load(OUT / "symmetry_study/matched_v1/freeze.json")["snapshot"]
    files = {n for n in deps if n.endswith(".py")}
    assert all(digest(ROOT / n) == deps[n] for n in files)
    files.update(
        [
            str(Path(__file__).resolve().relative_to(ROOT)),
            PROTO,
            "AGENTS.md",
            "docs/RESEARCH_CURRENT.md",
            "docs/SYMMETRY_ROADMAP.md",
        ]
    )
    hashes = {}
    for name in sorted(files):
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
                ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
            ).strip(),
        ),
    )
    print("verified", len(check(out)), digest(out / "freeze.json"))


def policy(p, t, scores, imp):
    ar = areas(p)
    hs = [a["horizontal"] for a in ar]
    flat = sum(hs, [])
    ratios = [np.asarray(scores[k][t]) / np.asarray(scores[k][2]) for k in ("D0", "D1")]
    assert np.isfinite(ratios).all()

    def best(pool, r, n):
        return sorted(pool, key=lambda j: (-r[j], j))[:n]

    winners = [int(best(flat, r, 1)[0] in hs[1]) for r in ratios]
    routes = [best(hs[w], r, 2) for w, r in zip(winners, ratios)]
    fixed = [best(a, ratios[0] + ratios[1], 1)[0] for a in hs]
    q = best(hs[t], ratios[0], 2)
    edge = 2 * int(p["digit"][t] == 4)

    def side(j):
        return hs[j][2 * p["coin"][j] : 2 * p["coin"][j] + 2]

    adds = dict(
        value=q,
        rest=sorted(set(hs[t]) - set(q)),
        coin=side(t),
        edge=hs[t][edge : edge + 2],
        vertical=ar[t]["vertical"],
        direct=ar[t]["direct"],
    )
    exclude = set(flat + sum((a["vertical"] for a in ar), []))
    names = set(sum((a["name"] for a in ar), []))
    mandatory = names | set(sum((a["number"] for a in ar), []))
    assert not mandatory & exclude

    def core(tag, force, extra=()):
        reject = exclude | set(extra)
        must = force - reject
        return sorted(must | set(best(GRID - must - reject, imp[tag], 254 - len(must))))

    cores = dict(
        loc=core("B", mandatory),
        value=core("M", mandatory),
        direct=core("M", mandatory, adds["direct"]),
        thin=core("M", set()),
    )
    return dict(
        rows=winners,
        route=routes,
        forced=[side(t), side(1 - t)],
        identity=fixed,
        adds=adds,
        cores=cores,
        names=sorted(names),
        flat=flat,
    )


def evaluate(eng, out, p, stream):
    from engine import prepare, encode, sparse, emit, torch

    texts = p["questions"] + ["What is the number of columns in this table?"]
    feat, scores, imp, vz = {}, {}, {}, {}
    raw = {}
    for tag in TAGS:
        inputs = prepare(
            eng,
            out / p["images"][tag]["file"],
            texts if tag.startswith("D") else texts[:2],
            1024,
        )
        if tag == "0":
            prompts = inputs
        assert all(torch.equal(a["ids"], b["ids"]) for a, b in zip(prompts, inputs))
        raw[tag] = inputs[0]["pv"].reshape(1024, -1)
        v, ds, importance, key, pair = encode(eng, inputs[0])
        feat[tag] = [v, *ds]
        if tag in ("0", "S", "Y"):
            vz[tag] = sparse(v, ds, key, pair)
        if tag in ("B", "M"):
            imp[tag] = importance.tolist()
        if tag in ("D0", "D1"):
            scores[tag] = [
                probe(eng, x, v, ds, p["page"] == 0 and tag == "D0" and h == 0)[28]
                for h, x in enumerate(inputs)
            ]
    test = set().union(*(a["horizontal"] + a["vertical"] for a in areas(p)))
    edits = set().union(*(a["direct"] for a in areas(p)))
    for tag, x in raw.items():
        assert torch.equal(x[sorted(test)], raw["0"][sorted(test)])
        if tag in ("M", "Y"):
            assert set((x != raw["0"]).any(1).nonzero().flatten().tolist()) == edits
    policies = [policy(p, t, scores, imp) for t in (0, 1)]
    with (out / "choices.jsonl").open("a") as log:
        log.write(
            json.dumps(dict(page=p["page"], scores=scores, imp=imp, policies=policies))
            + "\n"
        )

    def combine(base, core, add, source, shared=None):
        keep = sorted(set(core) | set(add))
        assert len(core) + len(add) == len(keep) == 256
        ids = torch.tensor(keep, device=v.device)
        where = torch.searchsorted(ids, ids.new_tensor(sorted(add)))
        rest = torch.searchsorted(ids, ids.new_tensor(sorted(core)))
        rows = []
        for x, y in zip(feat[base], feat[source]):
            vals = x[ids].clone()
            donor = (
                y[sorted(add)]
                if shared is None
                else y[shared].float().mean(0).to(y.dtype).expand(len(add), -1)
            )
            vals[where] = donor
            assert torch.equal(vals[rest], x[sorted(core)]) and torch.equal(
                vals[where], donor
            )
            rows.append(vals)
        return ids, rows[0], rows[1:], {}

    for t, z in enumerate(policies):
        ctx = z["cores"]
        a = z["adds"]
        batch = []
        for j, tag in enumerate(("0", "Y")):
            d = f"D{j}"
            loc = ctx["loc"]
            route = z["route"][j]
            forced = z["forced"][j]
            arms = dict(
                route=combine("B", loc, route, "B"),
                coords=combine("B", loc, route, "B", z["flat"]),
                forced=combine("B", loc, forced, "B"),
                conflict=combine("0", loc, route, "0"),
                identity=combine("B", loc, z["identity"], d),
                identity_q=combine("B", loc, a["value"], d),
            )
            # Same 256 positions as the forced-row reference, with all label cells replaced.
            lab = set(z["names"])
            arms["labels"] = combine(
                "B", sorted((set(loc) | set(z["forced"][0])) - lab), sorted(lab), d
            )
            for name, add in a.items():
                arms[name] = combine(
                    "M", ctx["direct" if name == "direct" else "value"], add, tag
                )
            q = a["value"]
            opposite = ("Y", "0")[j]
            for name, k in (("rich", "value"), ("thin", "thin")):
                arms[name] = combine(tag, ctx[k], q, tag)
                donor = combine(opposite, ctx[k], q, opposite)
                swap, sham, doses = transplant(arms[name], donor, q)
                if name == "rich":
                    arms["swap"] = swap
                    arms["roll"] = sham
                else:
                    arms["thin_swap"] = swap
            start = combine("M", ctx["value"], q, opposite)
            real, arms["sham"], doses = transplant(start, arms["value"], q)
            assert all(
                torch.equal(a1, b1)
                for a1, b1 in zip(
                    [real[1], *real[2]], [arms["value"][1], *arms["value"][2]]
                )
            )
            assert set(arms) == set(LOC + VAL)
            for name in LOC + VAL:
                batch.append(
                    (name, j, arms[name], dict(doses=doses if name == "sham" else None))
                )
        batch.extend(("vz", j, vz[tag], {}) for j, tag in enumerate(("0", "S", "Y")))
        emit(eng, stream, p, t, prompts[t], 1024, batch, p["page"] == 0 and t == 0)
        emit(
            eng,
            stream,
            p,
            t,
            prompts[t],
            1024,
            [
                ("full", j, (None, feat[tag][0], feat[tag][1:], None), {})
                for j, tag in enumerate(("0", "S", "Y"))
            ],
        )
    for side, name in ((512, "rres"), (544, "question118")):
        items = []
        for j, tag in enumerate(("0", "S", "Y")):
            inputs = prepare(eng, out / p["images"][tag]["file"], texts[:2], side)
            if not j:
                refs = inputs
            assert all(torch.equal(a["ids"], b["ids"]) for a, b in zip(refs, inputs))
            x, y = eng.encode(inputs[0])
            items.append((name, j, (None, x, y, None), {}))
        for t in (0, 1):
            emit(eng, stream, p, t, refs[t], side, items)


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    folder = Path(path).resolve()
    if mode == "freeze":
        freeze(folder)
    elif mode == "check":
        print("verified", len(check(folder)))
    else:
        assert mode == "infer" and not (folder / "choices.jsonl").exists()
        check(folder)
        from engine import run

        run(folder, SEED, evaluate)
