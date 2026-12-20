"""Randomized same-coordinate interventions on the content of A, with B fixed."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json
import random
import shutil
import subprocess
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from study import ROOT, OUT, FONT, digest, load, save, verify
from channels import FONTS, transplant
from plans import GRID
from neighbor_pairs import N, render as template, SEED as PREVIOUS

SEED = 2026121719
EXPECTED = N * 362
PROTO = "docs/symmetry_evidence_protocol_20261217.md"
A_STATES = "RDMLUVHS"
B_STATES = "RDMS"
TAGS = ("x", "y", "m", "u", "v", "lx", "ly")


def render(args):
    out, i = args
    offset = (SEED - PREVIOUS) * 1000
    assert offset % 16 == 0
    rng = random.Random(SEED * 1000 + i + 700)
    with tempfile.TemporaryDirectory(dir=out) as t:
        tmp = Path(t)
        (tmp / "images").mkdir()
        p = template((tmp, i + offset))
        old = p["images"]

        def base(tag):
            return Image.open(tmp / old["0" + tag]["file"]).convert("RGB")

        x, y = p["values"][:2]
        pool = [
            str(k) + x[1:]
            for k in range(1, 10)
            if str(k) + x[1:] not in p["numbers"] + [y]
        ]
        u, v = rng.sample(pool, 2)
        p.update(page=i, values=[x, y, u, v], images={})
        a, b = p["xy"]
        box = (a + 192, b - 32, a + 288, b + 32)
        font = ImageFont.truetype(str(FONTS[p["face"]]), p["font"])
        left = (18, 17, 16, 15)[p["block"] % 4]

        def draw(value):
            im = base("x")
            im.paste("white", box)
            ImageDraw.Draw(im).text(
                (a + 192 + left, b), value, font=font, anchor="lm", fill="#171717"
            )
            return im

        for tag, value in zip(
            TAGS, (x, y, " " + x[1:], u, v, x[:4] + " ", y[:4] + " ")
        ):
            orig = draw(value)
            if tag in ("x", "y", "m", "lx"):
                assert (
                    orig.tobytes()
                    == base({"x": "x", "y": "f", "m": "mf", "lx": "ml"}[tag]).tobytes()
                )
            whole = Image.new("RGB", orig.size, "white")
            whole.paste(orig, (-8, 0))
            number = orig.copy()
            number.paste(whole.crop(box), box)
            for h, im in enumerate((orig, number, whole)):
                file = f"images/{i:03}_{h}{tag}.png"
                im.save(out / file, compress_level=2)
                p["images"][str(h) + tag] = dict(file=file, sha256=digest(out / file))
    p["edits"] = verify_page((out, p))
    return p


def verify_page(args):
    out, p = args
    u, v = p["xy"]
    vals = p["values"]
    assert len({x[0] for x in vals}) == 4 and len({x[1:] for x in vals}) == 1
    assert not set(vals[1:]) & set(p["numbers"])

    def read(key):
        rec = p["images"][key]
        assert digest(out / rec["file"]) == rec["sha256"]
        im = np.array(Image.open(out / rec["file"]))
        assert im.shape == (1024, 1024, 3)
        for k in p["cells"].values():
            r, c = divmod(k, 32)
            assert (im[32 * r : 32 * r + 32, 32 * c : 32 * c + 32] == 255).all()
        return im

    edits = [{} for _ in range(3)]
    for tag in TAGS:
        orig, num, whole = photos = [read(str(h) + tag) for h in range(3)]
        assert (
            np.array_equal(orig[:, 8:], whole[:, :-8]) and (whole[:, -8:] == 255).all()
        )
        area = np.s_[v - 32 : v + 32, u + 192 : u + 288]
        expected = orig.copy()
        expected[area] = whole[area]
        assert np.array_equal(expected, num) and not np.array_equal(orig, num)
        if tag == "x":
            x = photos
            continue
        if tag == "y":
            y = photos
        for h, pic in enumerate(photos):
            ref = y[h] if tag == "ly" else x[h]
            yy, xx = np.where((ref != pic).any(axis=2))
            assert (
                u + 192 <= xx.min() <= xx.max() < u + 288
                and v - 20 < yy.min() <= yy.max() < v + 20
            )
            if tag in ("m", "lx", "ly"):
                assert (pic[yy, xx] == 255).all()
            if tag == "m":
                assert np.all((pic == 255) | (pic == y[h]))
            edits[h][tag] = sorted(set((yy // 32 * 32 + xx // 32).tolist()))
    assert edits[1] == edits[2]
    return edits


def freeze(out):
    (out / "images").mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        pages = list(pool.map(render, [(out, i) for i in range(N)]))
    hashes = {r["sha256"] for p in pages for r in p["images"].values()}
    assert len(hashes) == N * 21
    for path in out.parent.glob("*/panel.json"):
        assert not hashes & {
            r["sha256"] for p in load(path) for r in p["images"].values()
        }
    save(out / "panel.json", pages)
    snap = load(OUT / "symmetry_study/locked_v1/freeze.json")["snapshot"]
    files = {k for k in snap if k.endswith(".py")}
    assert all(snap[k] == digest(ROOT / k) for k in files)
    files.update(
        [
            str(Path(__file__).resolve().relative_to(ROOT)),
            PROTO,
            "AGENTS.md",
            "docs/RESEARCH_CURRENT.md",
            "docs/SYMMETRY_ROADMAP.md",
        ]
    )
    sealed = {}
    for f in sorted(files):
        dest = out / "snapshot" / f
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / f, dest)
        sealed[f] = digest(dest)
    save(
        out / "freeze.json",
        dict(
            seed=SEED,
            n=N,
            offsets=[],
            expected=EXPECTED,
            fonts=[digest(f) for f in FONTS],
            font_sha256=digest(FONT),
            panel_sha256=digest(out / "panel.json"),
            snapshot=sealed,
            head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
            ).strip(),
        ),
    )
    print("frozen", len(verify(out)), digest(out / "freeze.json"))


def check(out):
    pages = verify(out)
    assert load(out / "freeze.json")["fonts"] == [digest(f) for f in FONTS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for p, result in zip(pages, pool.map(verify_page, [(out, p) for p in pages])):
            assert p["edits"] == result
    print("verified", len(pages))


def plan(p, imp):
    assert len(imp) == 1024 and np.isfinite(imp).all()
    excluded = set().union(*(h[t] for h in p["edits"] for t in ("y", "m", "u", "v")))
    eligible = GRID - set(p["cells"].values()) - excluded
    order = sorted(eligible, key=lambda k: (-imp[k], k))
    return dict(
        core=order[:254],
        excluded=sorted(excluded),
        direct=[h["y"] + order[: 256 - len(h["y"])] for h in p["edits"]],
    )


def evaluate(eng, out, p, stream):
    from engine import prepare, encode, encode_vz, sparse, torch, emit

    i = p["page"]
    page = dict(page=i, questions=[p["questions"][0]] * 5)

    def get(h, tag, side=1024):
        return prepare(
            eng, out / p["images"][str(h) + tag]["file"], p["questions"][:1], side
        )[0]

    imp = encode_vz(eng, get(0, "m"))[2].tolist()
    z = plan(p, imp)
    with (out / "choices.jsonl").open("a") as log:
        log.write(json.dumps(dict(page=i, plan=z, importance=imp)) + "\n")
    a, b = [p["cells"][c] for c in "AB"]
    keep = sorted(z["core"] + [a, b])
    assert len(set(keep)) == 256
    ia, ib = keep.index(a), keep.index(b)
    for h in range(3):
        full = []
        vz = []
        bank = {}
        for tag in TAGS:
            q = get(h, tag)
            if tag == "x":
                prep = q
            assert torch.equal(prep["ids"], q["ids"])
            if tag in ("x", "y"):
                v, ds, _, key, pair = encode(eng, q)
                j = len(full)
                full.append(("full", j, (None, v, ds, None), {}))
                vz.append(("vz", j, sparse(v, ds, key, pair), {}))
            else:
                v, ds = eng.encode(q)
            bank[tag] = (v, *ds)
            if tag in ("y", "m", "u", "v"):
                mask = (prep["pv"] != q["pv"]).reshape(1024, -1).any(1)
                assert (
                    torch.where(mask)[0].tolist() == p["edits"][h][tag]
                    and not mask[keep].any()
                )
        if not h:
            original = {k: bank[k] for k in ("x", "y")}
        ids = torch.tensor(keep, device=v.device)
        rest = (ids != a) & (ids != b)
        assert rest.sum().item() == 254
        pos = z["direct"][h]
        assert len(set(pos)) == len(pos) == 256
        direct_ids = ids.new_tensor(sorted(pos))
        direct = [
            (direct_ids, t[0][direct_ids], [x[direct_ids] for x in t[1:]], {})
            for t in (bank["x"], bank["y"])
        ]
        refs = []
        for j in (0, 1):
            swap, sham, dose = transplant(direct[j], direct[1 - j], p["edits"][h]["y"])
            refs.extend(
                [
                    ("direct", j, direct[j], {}),
                    ("direct_swap", j, swap, {}),
                    ("direct_sham", j, sham, dict(dose=dose)),
                ]
            )
        for clamp in range(1 + int(h > 0)):
            for j, (r, d) in enumerate((("x", "y"), ("y", "x"))):
                base = original[r] if clamp else bank[r]

                def states(k):
                    values = {
                        c: [t[k] for t in bank[tag]]
                        for c, tag in zip("RDMLUV", (r, d, "m", "l" + r, "u", "v"))
                    }
                    doses = {}
                    for c, src in (("H", "M"), ("S", "D")):
                        values[c] = []
                        doses[c] = []
                        for rec, don in zip(values["R"], values[src]):
                            delta = don.float() - rec.float()
                            ctrl = (
                                rec.float() + delta.roll(delta.shape[-1] // 2, dims=-1)
                            ).to(rec.dtype)
                            doses[c].append(
                                [
                                    float(delta.norm()),
                                    float((ctrl.float() - rec.float()).norm()),
                                ]
                            )
                            values[c].append(ctrl)
                    return values, doses

                av, ad = states(a)
                bv, bd = states(b)
                batch = []
                baseline = torch.stack([t[ids] for t in base])
                assert len(baseline) == 4
                for bs in B_STATES:
                    background = baseline.clone()
                    background[:, ib] = torch.stack(bv[bs])
                    assert torch.equal(background[:, rest], baseline[:, rest])
                    for ac in A_STATES:
                        vec = background.clone()
                        vec[:, ia] = torch.stack(av[ac])
                        assert torch.equal(vec[:, ids != a], background[:, ids != a])
                        assert torch.equal(
                            vec[:, ia], torch.stack(av[ac])
                        ) and torch.equal(vec[:, ib], torch.stack(bv[bs]))
                        if not clamp and ac == bs == "R":
                            assert torch.equal(vec, baseline)
                        item = (ids, vec[0], list(vec[1:]), {})
                        batch.append(
                            (
                                f"a{ac}_b{bs}",
                                j,
                                item,
                                dict(dose=ad.get(ac, []) + bd.get(bs, [])),
                            )
                        )
                assert len(batch) == 32
                emit(
                    eng,
                    stream,
                    page,
                    h + 2 * clamp,
                    prep,
                    1024,
                    batch,
                    i == h == j == 0,
                )
        emit(eng, stream, page, h, prep, 1024, refs + vz)
        emit(eng, stream, page, h, prep, 1024, full)
        for name, side in (("rres", 512), ("question118", 544)):
            items = []
            for j, tag in enumerate(("x", "y")):
                q = get(h, tag, side)
                if j == 0:
                    anchor = q
                assert torch.equal(q["ids"], anchor["ids"])
                v, ds = eng.encode(q)
                items.append((name, j, (None, v, ds, None), {}))
            emit(eng, stream, page, h, anchor, side, items)
        print(f"page {3 * i + h + 1}/{3 * N}", flush=True)


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    folder = Path(path).resolve()
    if mode == "freeze":
        freeze(folder)
    elif mode == "check":
        check(folder)
    else:
        assert mode == "infer" and not (folder / "choices.jsonl").exists()
        assert load(folder / "freeze.json")["fonts"] == [digest(f) for f in FONTS]
        from engine import run

        run(folder, SEED, evaluate)
