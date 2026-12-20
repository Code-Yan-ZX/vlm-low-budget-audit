"""Six combinations of four pure-white positions, matched edits and paired phase."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import sys
import random
import json
import shutil
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from study import ROOT, OUT, FONT, digest, load, save, verify
from channels import FONTS, NAMES, probe, transplant
from plans import GRID, PLAIN

SEED = 2026121715
N = 256
EXPECTED = N * 288
COMB = tuple("".join(x) for x in combinations("ABCD", 2))
REF = (*PLAIN, "vz")
PROTO = "docs/symmetry_six_protocol_20261217.md"


def render(args):
    out, i = args
    rng = random.Random(SEED * 1000 + i)
    block = i % 16
    size = (20, 22, 24, 26)[block % 4]
    face = (block // 4) % 2
    gap = 1 if block < 8 else rng.randrange(3, 7)
    font = ImageFont.truetype(str(FONTS[face]), size)
    names = rng.sample(NAMES, 27)
    nums = list(map(str, rng.sample(range(10000, 100000), 27)))
    a = 9 * rng.randrange(3) + rng.randrange(9 - gap)
    slots = [a, a + gap]
    rng.shuffle(slots)
    s = slots[0]
    while True:
        x = str(rng.randrange(10000, 100000))
        if x[-1] == "0" or x in nums:
            continue
        f = rng.choice([str(d) for d in range(1, 10) if str(d) != x[0]]) + x[1:]
        last = x[:4] + rng.choice([str(d) for d in range(1, 10) if str(d) != x[4]])
        d0, d1 = map(str, rng.sample(range(10000, 100000), 2))
        if len(set(nums + [x, f, last, d0, d1])) == 32:
            break
    nums[s] = x
    p = dict(
        page=i,
        block=block,
        font=size,
        face=face,
        gap=gap,
        names=names,
        numbers=nums,
        slots=slots,
        values=[x, f, last],
        questions=[f"What is the number for {names[k]}?" for k in slots],
        decoys=[d0, d1],
        images={},
    )
    im = Image.new("RGB", (1024, 1024), "white")
    draw = ImageDraw.Draw(im)
    left = (18, 17, 16, 15)[block % 4]

    def origin(k):
        return 32 + 320 * (k // 9), 128 + 96 * (k % 9)

    def number(draw, k, num):
        u, v = origin(k)
        draw.text((u + 192 + left, v), num, font=font, anchor="lm", fill="#171717")

    for c in range(3):
        u = 32 + 320 * c
        draw.rectangle((u, 12, u + 305, 55), fill="#283e53")
        for dx, title in ((14, "NAME"), (183, "NUMBER")):
            draw.text((u + dx, 34), title, font=font, anchor="lm", fill="white")
    for k in range(27):
        u, v = origin(k)
        draw.text((u + 14, v), names[k], font=font, anchor="lm", fill="#171717")
        if k not in slots:
            number(draw, k, nums[k])
    u, v = origin(s)
    g = v // 32 * 32 + (u + 192) // 32
    p["cells"] = dict(A=g - 33, B=g - 1, C=g - 29, D=g + 3)
    p["xy"] = [u, v]
    for tag, num in (
        ("x", x),
        ("f", f),
        ("l", last),
        ("mf", " " + x[1:]),
        ("ml", x[:4] + " "),
        ("d", d0),
    ):
        pic = im.copy()
        dr = ImageDraw.Draw(pic)
        number(dr, s, num)
        number(dr, slots[1], d1 if tag == "d" else nums[slots[1]])
        for h in range(2):
            img = pic
            if h:
                img = Image.new("RGB", pic.size, "white")
                img.paste(pic, (-8, 0))
            file = f"images/{i:03}_{h}{tag}.png"
            img.save(out / file, compress_level=2)
            p["images"][str(h) + tag] = dict(file=file, sha256=digest(out / file))
    p["edits"] = verify_page((out, p))
    return p


def verify_page(args):
    out, p = args
    result = []
    u, v = p["xy"]
    base = {}
    for h in (0, 1):
        photos = {}
        for tag in ("x", "f", "l", "mf", "ml", "d"):
            rec = p["images"][str(h) + tag]
            assert digest(out / rec["file"]) == rec["sha256"]
            im = np.asarray(Image.open(out / rec["file"]))[:, :, 0].copy()
            assert im.shape == (1024, 1024)
            if h:
                assert (
                    np.array_equal(base[tag][:, 8:], im[:, :-8])
                    and (im[:, -8:] == 255).all()
                )
            else:
                base[tag] = im
            photos[tag] = im
            for n in p["cells"].values():
                row, col = divmod(n, 32)
                assert (
                    im[row * 32 : row * 32 + 32, col * 32 : col * 32 + 32] == 255
                ).all()
        changed = {}
        for tag, j in (("f", 0), ("l", 4)):
            x, y = photos["x"], photos[tag]
            assert [
                k
                for k, (a, b) in enumerate(
                    zip(p["values"][0], p["values"][1 + (j == 4)])
                )
                if a != b
            ] == [j]
            yy, xx = np.where(x != y)
            assert (
                u + 192 <= xx.min() <= xx.max() < u + 288
                and v - 20 < yy.min() <= yy.max() < v + 20
            )
            changed[tag] = sorted(set((yy // 32 * 32 + xx // 32).tolist()))
            assert not set(changed[tag]) & set(p["cells"].values())
            m = photos["m" + tag]
            assert np.all((m == 255) | (m == x)) and np.all((m == 255) | (m == y))
        result.append(changed)
    return result


def freeze(out):
    (out / "images").mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        pages = list(pool.map(render, [(out, i) for i in range(N)]))
    hashes = {r["sha256"] for p in pages for r in p["images"].values()}
    assert len(hashes) == N * 12
    for path in out.parent.glob("*/panel.json"):
        if path.parent.name == "six_v1" and not (path.parent / "predictions.jsonl").exists():
            assert load(path) == json.loads(json.dumps(pages))
            continue
        assert not hashes & {
            r["sha256"] for p in load(path) for r in p["images"].values()
        }
    save(out / "panel.json", pages)
    snap = load(OUT / "symmetry_study/strokes_v1/freeze.json")["snapshot"]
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


def plan(p, h, imp, ratios):
    cells = p["cells"]

    def pick(s):
        return "".join(sorted(sorted(cells, key=lambda c: (-s[cells[c]], c))[:2]))

    result = dict(own=pick(ratios[0]), other=pick(ratios[1]))
    for tag in ("f", "l"):
        changed = set(p["edits"][h][tag])
        order = sorted(
            GRID - set(cells.values()) - changed, key=lambda k: (-imp[tag][k], k)
        )
        result[tag] = dict(
            core=order[:254], direct=sorted(changed) + order[: 256 - len(changed)]
        )
    return result


def evaluate(eng, out, p, stream):
    from engine import prepare, encode, encode_vz, sparse, torch, emit

    i = p["page"]
    # The two phase indices in the ledger always use the same final question.
    page = dict(page=i, questions=[p["questions"][0]] * 2)
    for h in range(2):

        def get(tag, side=1024, queries=None):
            return prepare(
                eng,
                out / p["images"][str(h) + tag]["file"],
                queries or p["questions"][:1],
                side,
            )

        d = get(
            "d",
            queries=p["questions"] + ["What is the number of columns in this table?"],
        )
        v, deep = eng.encode(d[0])
        scores = np.array(
            [probe(eng, q, v, deep, i == h == j == 0)[28] for j, q in enumerate(d)]
        )
        ratios = scores[:2] / scores[2]
        assert np.isfinite(ratios).all()
        imp = {tag: encode_vz(eng, get("m" + tag)[0])[2].tolist() for tag in ("f", "l")}
        z = plan(p, h, imp, ratios)
        with (out / "choices.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    dict(
                        page=i, phase=h, plan=z, importance=imp, scores=scores.tolist()
                    )
                )
                + "\n"
            )
        high = [get(tag)[0] for tag in ("x", "f", "l")]
        full = []
        vz = []
        for j, q in enumerate(high):
            assert torch.equal(q["ids"], high[0]["ids"])
            v, ds, _, key, pair = encode(eng, q)
            full.append(("full", j, (None, v, ds, None), {}))
            vz.append(("vz", j, sparse(v, ds, key, pair), {}))

        def take(src, keep):
            ids = torch.tensor(sorted(keep), device=v.device)
            assert len(keep) == len(set(keep)) == 256
            return ids, src[1][ids], [a[ids] for a in src[2]], {}

        def send(items, check=False):
            emit(eng, stream, page, h, high[0], 1024, items, check)

        for k, tag in enumerate(("f", "l"), 1):
            mask = (high[0]["pv"] != high[k]["pv"]).reshape(1024, -1).any(1)
            edits = p["edits"][h][tag]
            assert torch.where(mask)[0].tolist() == edits
            assert not mask[z[tag]["core"] + list(p["cells"].values())].any()
            batch = []
            for ab in (*COMB, "positive"):
                if ab == "positive":
                    add = edits
                    keep = z[tag]["direct"]
                else:
                    add = [p["cells"][c] for c in ab]
                    keep = z[tag]["core"] + add
                sel = [take(full[j][2], keep) for j in (0, k)]
                name = tag + "_" + ab
                for j in (0, 1):
                    source, donor = sel[j], sel[1 - j]
                    swap, sham, dose = transplant(source, donor, add)
                    batch.extend(
                        [
                            (name, j, source, {}),
                            (name + "_swap", j, swap, {}),
                            (name + "_sham", j, sham, dict(dose=dose)),
                        ]
                    )
                    if ab != "positive":
                        for c, pos in zip(ab, add):
                            one = transplant(source, donor, [pos])[0]
                            batch.append((name + "_" + c, j, one, {}))
            assert len(batch) == 66
            send(batch[:33], i == h == 0 and k == 1)
            send(batch[33:] + (vz if k == 2 else []))
        send(full)
        for name, side in (("rres", 512), ("question118", 544)):
            refs = []
            for j, tag in enumerate(("x", "f", "l")):
                q = get(tag, side)[0]
                if j == 0:
                    anchor = q
                assert torch.equal(q["ids"], anchor["ids"])
                x, y = eng.encode(q)
                refs.append((name, j, (None, x, y, None), {}))
            emit(eng, stream, page, h, anchor, side, refs)
        print(f"page {i * 2 + h + 1}/{N * 2}", flush=True)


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
