"""Separate motion of the queried number from context with fixed core positions."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json
import shutil
import subprocess
import tempfile
import numpy as np
from PIL import Image
from study import ROOT, OUT, FONT, digest, load, save, verify
from channels import FONTS, transplant
from plans import GRID
from neighbor_pairs import COMB, N, render as previous_render, SEED as PREVIOUS

SEED = 2026121717
EXPECTED = N * 552
TRIO = ("AB", "AC", "BC")
PROTO = "docs/symmetry_locked_protocol_20261217.md"


def render(args):
    out, i = args
    # Previous renderer seeds with PREVIOUS*1000+index and stratifies by index % 16.
    offset = (SEED - PREVIOUS) * 1000
    assert offset % 16 == 0 and offset > N
    with tempfile.TemporaryDirectory(dir=out) as t:
        tmp = Path(t)
        (tmp / "images").mkdir()
        p = previous_render((tmp, i + offset))
        assert p["block"] == i % 16
        old = p["images"]
        p.update(page=i, images={})
        u, v = p["xy"]
        box = (u + 192, v - 32, u + 288, v + 32)
        for tag in ("x", "f", "l", "mf", "ml"):
            orig, whole = [
                Image.open(tmp / old[str(h) + tag]["file"]).convert("RGB")
                for h in (0, 1)
            ]
            number = orig.copy()
            number.paste(whole.crop(box), box)
            for h, im in enumerate((orig, number, whole)):
                if h and tag.startswith("m"):
                    continue
                file = f"images/{i:03}_{h}{tag}.png"
                im.save(out / file, compress_level=2)
                p["images"][str(h) + tag] = dict(file=file, sha256=digest(out / file))
    p["edits"] = verify_page((out, p))
    return p


def verify_page(args):
    out, p = args
    u, v = p["xy"]

    def read(key):
        rec = p["images"][key]
        assert digest(out / rec["file"]) == rec["sha256"]
        im = np.array(Image.open(out / rec["file"]))
        assert im.shape == (1024, 1024, 3)
        for k in p["cells"].values():
            r, c = divmod(k, 32)
            assert (im[32 * r : 32 * r + 32, 32 * c : 32 * c + 32] == 255).all()
        return im

    changes = [{} for _ in range(3)]
    for tag in "xfl":
        o, n, w = photos = [read(str(h) + tag) for h in range(3)]
        assert np.array_equal(o[:, 8:], w[:, :-8]) and (w[:, -8:] == 255).all()
        area = np.s_[v - 32 : v + 32, u + 192 : u + 288]
        expected = o.copy()
        expected[area] = w[area]
        assert np.array_equal(expected, n) and not np.array_equal(o, n)
        if tag == "x":
            x = photos
            continue
        m = read("0m" + tag)
        assert np.all((m == 255) | (m == x[0])) and np.all((m == 255) | (m == o))
        for h, image in enumerate(photos):
            yy, xx = np.where((x[h] != image).any(axis=2))
            assert (
                u + 192 <= xx.min() <= xx.max() < u + 288
                and v - 20 < yy.min() <= yy.max() < v + 20
            )
            changes[h][tag] = sorted(set((yy // 32 * 32 + xx // 32).tolist()))
    assert changes[1] == changes[2]
    return changes


def freeze(out):
    (out / "images").mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        pages = list(pool.map(render, [(out, i) for i in range(N)]))
    hashes = {r["sha256"] for p in pages for r in p["images"].values()}
    assert len(hashes) == N * 11
    for path in out.parent.glob("*/panel.json"):
        assert not hashes & {
            r["sha256"] for p in load(path) for r in p["images"].values()
        }
    save(out / "panel.json", pages)
    snap = load(OUT / "symmetry_study/six_v2/freeze.json")["snapshot"]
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


def plan(p, importance):
    result = {}
    for tag in "fl":
        union = set().union(*(a[tag] for a in p["edits"]))
        assert len(importance[tag]) == 1024 and np.isfinite(importance[tag]).all()
        eligible = GRID - set(p["cells"].values()) - union
        order = sorted(eligible, key=lambda k: (-importance[tag][k], k))
        result[tag] = dict(
            core=order[:254],
            excluded=sorted(union),
            direct=[a[tag] + order[: 256 - len(a[tag])] for a in p["edits"]],
        )
    return result


def evaluate(eng, out, p, stream):
    from engine import prepare, encode, encode_vz, sparse, torch, emit

    i = p["page"]
    page = dict(page=i, questions=[p["questions"][0]] * 5)

    def get(h, tag, side=1024):
        return prepare(
            eng, out / p["images"][str(h) + tag]["file"], p["questions"][:1], side
        )[0]

    imp = {tag: encode_vz(eng, get(0, "m" + tag))[2].tolist() for tag in "fl"}
    z = plan(p, imp)
    with (out / "choices.jsonl").open("a") as log:
        log.write(json.dumps(dict(page=i, plan=z, importance=imp)) + "\n")

    def take(src, keep, anchor, add):
        ids = torch.tensor(sorted(keep), device=src[1].device)
        assert len(keep) == len(set(keep)) == 256
        vec = [s[ids] for s in (src[1], *src[2])]
        if anchor is not None:
            core = ~torch.isin(ids, ids.new_tensor(add))
            assert core.sum().item() == 254
            for x, base, here in zip(vec, (anchor[1], *anchor[2]), (src[1], *src[2])):
                x[core] = base[ids[core]]
                assert torch.equal(x[core], base[ids[core]]) and torch.equal(
                    x[~core], here[ids[~core]]
                )
        return ids, vec[0], vec[1:], {}

    for h in range(3):
        high = [get(h, t) for t in "xfl"]
        full = []
        vz = []
        for j, q in enumerate(high):
            assert torch.equal(q["ids"], high[0]["ids"])
            v, ds, _, key, pair = encode(eng, q)
            full.append(("full", j, (None, v, ds, None), {}))
            vz.append(("vz", j, sparse(v, ds, key, pair), {}))
        if h == 0:
            original = full
        for k, tag in enumerate("fl", 1):
            mask = (high[0]["pv"] != high[k]["pv"]).reshape(1024, -1).any(1)
            edits = p["edits"][h][tag]
            assert torch.where(mask)[0].tolist() == edits
            assert not mask[z[tag]["core"] + list(p["cells"].values())].any()
            for clamp in range(1 + int(h > 0)):
                batch = []
                for ab in TRIO if clamp else (*COMB, "positive"):
                    if ab == "positive":
                        add = edits
                        keep = z[tag]["direct"][h]
                    else:
                        add = [p["cells"][c] for c in ab]
                        keep = z[tag]["core"] + add
                    sel = [
                        take(full[j][2], keep, original[j][2] if clamp else None, add)
                        for j in (0, k)
                    ]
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
                if clamp:
                    assert len(batch) == 30
                    emit(eng, stream, page, h + 2, high[0], 1024, batch)
                else:
                    assert len(batch) == 66
                    emit(
                        eng,
                        stream,
                        page,
                        h,
                        high[0],
                        1024,
                        batch[:33],
                        i == h == 0 and k == 1,
                    )
                    emit(
                        eng,
                        stream,
                        page,
                        h,
                        high[0],
                        1024,
                        batch[33:] + (vz if k == 2 else []),
                    )
        emit(eng, stream, page, h, high[0], 1024, full)
        for name, side in (("rres", 512), ("question118", 544)):
            refs = []
            for j, tag in enumerate("xfl"):
                q = get(h, tag, side)
                if j == 0:
                    anchor = q
                assert torch.equal(q["ids"], anchor["ids"])
                x, y = eng.encode(q)
                refs.append((name, j, (None, x, y, None), {}))
            emit(eng, stream, page, h, anchor, side, refs)
        print(f"phase {i * 3 + h + 1}/{N * 3}", flush=True)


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
