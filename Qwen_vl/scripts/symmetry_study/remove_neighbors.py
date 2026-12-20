"""Same-image factorial ablation with an exactly matched 256-token budget."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json
import random
import shutil
import subprocess
import tempfile
import numpy as np
from PIL import Image, ImageFilter
from study import ROOT, OUT, FONT, digest, load, save, verify
from channels import FONTS
from neighbor_pairs import N, render as template, SEED as PREVIOUS

SEED = 2026121820
EXPECTED = N * 456
PROTO = "docs/symmetry_removal_protocol_20261218.md"
CONTEXTS = ("gap", "direct", "free")
PAIRS = ("AF", "AG", "BF", "BG", "FG")
REF = ("top", "vz", "full", "rres", "question118")
PHASES = ("O", "N", "W", "O_blur", "N_blur", "W_blur")


def render(args):
    out, i = args
    with tempfile.TemporaryDirectory(dir=out) as t:
        tmp = Path(t)
        (tmp / "images").mkdir()
        p = template((tmp, i + (SEED - PREVIOUS) * 1000))
        old = p["images"]
        p.update(page=i, images={}, values=p["values"][:2])
        u, v = p["xy"]
        box = (u + 192, v - 32, u + 288, v + 32)

        def write(key, pic):
            file = f"images/{i:03}_{key}.png"
            pic.save(out / file, compress_level=2)
            p["images"][key] = dict(file=file, sha256=digest(out / file))

        write("mask", Image.open(tmp / old["0mf"]["file"]).convert("RGB"))
        for tag, orig_tag in zip("xy", "xf"):
            o, w = [
                Image.open(tmp / old[str(h) + orig_tag]["file"]).convert("RGB")
                for h in (0, 1)
            ]
            n = o.copy()
            n.paste(w.crop(box), box)
            for h, pic in enumerate((o, n, w)):
                write(str(h) + tag, pic)
                write(str(h + 3) + tag, pic.filter(ImageFilter.GaussianBlur(0.8)))
    p["edits"] = verify_page((out, p))
    return p


def verify_page(args):
    out, p = args

    def get(key):
        rec = p["images"][key]
        assert digest(out / rec["file"]) == rec["sha256"]
        im = np.array(Image.open(out / rec["file"]))
        assert im.shape == (1024, 1024, 3)
        for k in p["cells"].values():
            r, c = divmod(k, 32)
            assert (im[32 * r : 32 * r + 32, 32 * c : 32 * c + 32] == 255).all()
        return im

    x, y = p["values"]
    assert x[0] != y[0] and x[1:] == y[1:]
    u, v = p["xy"]
    area = np.s_[v - 32 : v + 32, u + 192 : u + 288]

    def changes(a, b):
        yy, xx = np.where((a != b).any(2))
        assert (
            u + 192 <= xx.min() <= xx.max() < u + 240
            and v - 25 < yy.min() <= yy.max() < v + 25
        )
        return sorted(set((yy // 32 * 32 + xx // 32).tolist()))

    mask = get("mask")
    result = {}
    for h in range(3):
        pair = [get(str(h) + tag) for tag in "xy"]
        if h == 0:
            original = pair
            assert all(np.all((mask == 255) | (mask == a)) for a in pair)
            result["mask"] = sorted(
                set(changes(pair[0], mask) + changes(pair[1], mask))
            )
        if h == 1:
            number = pair
        if h == 2:
            for o, n, w in zip(original, number, pair):
                assert np.array_equal(o[:, 8:], w[:, :-8]) and (w[:, -8:] == 255).all()
                expected = o.copy()
                expected[area] = w[area]
                assert np.array_equal(expected, n)
        blurred = [get(str(h + 3) + tag) for tag in "xy"]
        for a, b in zip(pair, blurred):
            assert np.array_equal(
                np.array(Image.fromarray(a).filter(ImageFilter.GaussianBlur(0.8))), b
            )
        result[str(h)] = changes(*pair)
        result[str(h + 3)] = changes(*blurred)
    return result


def freeze(out):
    (out / "images").mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        pages = list(pool.map(render, [(out, i) for i in range(N)]))
    hashes = {r["sha256"] for p in pages for r in p["images"].values()}
    assert len(hashes) == N * 13
    for path in out.parent.glob("*/panel.json"):
        assert not hashes & {
            r["sha256"] for p in load(path) for r in p["images"].values()
        }
    save(out / "panel.json", pages)
    snap = load(OUT / "symmetry_study/evidence_v1/freeze.json")["snapshot"]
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


def ranked(scores):
    assert len(scores) == 1024 and np.isfinite(scores).all()
    return sorted(range(1024), key=lambda k: (-scores[k], k))


def plan(p, masked, clean):
    a, b = [p["cells"][k] for k in "AB"]
    excluded = set().union(*p["edits"].values())
    assert not excluded.intersection(p["cells"].values())
    order = [
        k for k in ranked(masked) if k not in excluded and k not in p["cells"].values()
    ]
    free = ranked(clean)
    rest = [k for k in free if k not in (a, b)]
    result = {"top": sorted(free[:256])}
    for context, rank in zip(CONTEXTS, (order, sorted(excluded) + order, rest)):
        core = rank[:254]
        assert len(set(core)) == 254
        result[context + "_AB"] = sorted(core + [a, b])
        rng = random.Random(SEED * 1000 + p["page"])
        for name, fill in (
            ("rank", rank[254:256]),
            ("alt", rng.sample(rank[256:320], 2)),
        ):
            lookup = dict(zip("ABFG", [a, b, *fill]))
            for code in PAIRS:
                keep = sorted(core + [lookup[k] for k in code])
                assert len(set(keep)) == 256
                result[context + "_" + name + "_" + code] = keep
    assert len(result) == 34
    assert any(
        keep == result["top"] for key, keep in result.items() if key.startswith("free_")
    )
    return result


def evaluate(eng, out, p, stream):
    from engine import prepare, encode_vz, encode, emit, sparse, torch

    i = p["page"]
    page = dict(page=i, questions=[p["questions"][0]] * 6)

    def get(key, side=1024):
        return prepare(eng, out / p["images"][key]["file"], p["questions"][:1], side)[0]

    masked = encode_vz(eng, get("mask"))[2].tolist()
    cache = {}
    for h in range(6):
        full = []
        for j, tag in enumerate("xy"):
            q = get(str(h) + tag)
            if j == 0:
                anchor = q
            assert torch.equal(q["ids"], anchor["ids"])
            v, ds, score, key, pair = encode(eng, q)
            if h < 3:
                opts = plan(p, masked, score.tolist())
                cache[h, j] = opts
                with (out / "choices.jsonl").open("a") as log:
                    log.write(
                        json.dumps(
                            dict(
                                page=i,
                                phase=h,
                                dy=j,
                                masked=masked,
                                clean=score.tolist(),
                                selections=opts,
                                vz=pair,
                            )
                        )
                        + "\n"
                    )
            opts = cache[h % 3, j]
            full.append(("full", j, (None, v, ds, None), {}))
            batch = []
            for name, keep in opts.items():
                indices = torch.tensor(keep, device=v.device)
                assert len(keep) == len(set(keep)) == 256 and keep == sorted(keep)
                subset = (indices, v[indices], [d[indices] for d in ds], {})
                batch.append((name, j, subset, {}))
            batch.append(("vz", j, sparse(v, ds, key, pair), {}))
            assert len(batch) == 35
            emit(eng, stream, page, h, q, 1024, batch, i == h == j == 0)
        emit(eng, stream, page, h, anchor, 1024, full)
        for name, side in (("rres", 512), ("question118", 544)):
            items = []
            for j, tag in enumerate("xy"):
                q = get(str(h) + tag, side)
                if j == 0:
                    anchor = q
                assert torch.equal(q["ids"], anchor["ids"])
                v, ds = eng.encode(q)
                items.append((name, j, (None, v, ds, None), {}))
            emit(eng, stream, page, h, anchor, side, items)
        print(f"page {i * 6 + h + 1}/{N * 6}", flush=True)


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
