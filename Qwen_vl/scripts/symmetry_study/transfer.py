"""Known-source document pages, unchanged text, lossless 32px translation."""

from pathlib import Path
import sys
import shutil
import time
import random
import subprocess

from PIL import Image, ImageOps
import numpy as np

from study import HERE, ROOT, OUT, correct, digest, load, save, intervals, finish
from plans import PLAIN, FACTOR, GRID, factorial

SEED = 2026121708
ARMS = PLAIN + FACTOR
EXTRA = ("own28", "other28", "random", "oracle")
MANIFEST = OUT / "binding_oracle/data/combined_manifest.json"
PRIOR = OUT / "symmetry_study/query_v1"


def sources():
    assert (
        digest(MANIFEST)
        == "74262cca3197c6b369cf75bcf197796639c18f265c6e38927304d42a897383ff"
    )
    rows = [x for x in load(MANIFEST)["records"] if x["dataset"] == "DocVQA_TRAIN"]
    assert len(rows) == len(set(x["source_document_id"] for x in rows)) == 40
    return rows


def panel(out, write):
    pages = []
    for i, x in enumerate(sources()):
        original = Path(x["source_image"])
        assert digest(original) == x["source_sha256"]
        im = Image.open(original).convert("RGB")
        assert list(im.size) == x["source_image_size"]
        doc = ImageOps.contain(im, (960, 960), Image.Resampling.BICUBIC)
        left = (1024 - doc.width) // 2
        top = (960 - doc.height) // 2 + 16
        p = dict(
            page=i,
            font=0,
            doc=x["source_document_id"],
            sha=x["source_sha256"],
            questions=[],
            answers=[],
            ids=[],
            areas=[],
            images={},
            size=doc.size,
        )
        for f in x["fields"]:
            qa = next(q for q in x["source_qa"] if q["question_id"] == f["question_id"])
            assert (qa["question"], qa["answers"]) == (
                f["question"],
                f["answers_original"],
            )
            p["questions"].append(qa["question"])
            p["answers"].append(qa["answers"])
            p["ids"].append(qa["question_id"])
            u, v, w, h = f["value_bbox"]
            x0, x1 = [left + j * doc.width / im.width for j in (u, u + w)]
            y0, y1 = [top + j * doc.height / im.height for j in (v, v + h)]
            a = {}
            for j in range(1024):
                l, r = (j % 32) * 32, (j // 32) * 32
                area = max(0, min(x1, l + 32) - max(x0, l)) * max(
                    0, min(y1, r + 32) - max(y0, r)
                )
                if area:
                    a[str(j)] = area
            assert abs(sum(a.values()) - (x1 - x0) * (y1 - y0)) < 1e-5
            p["areas"].append(a)
        for y in (0, 32):
            canvas = Image.new("RGB", (1024, 1024), "white")
            canvas.paste(doc, (left, top + y))
            if not y:
                reference = canvas.tobytes()
            else:
                assert canvas.tobytes() == b"\xff" * 98304 + reference[:-98304]
                assert reference[-98304:] == b"\xff" * 98304
            file = f"images/{i:02d}_{y}.png"
            if write:
                canvas.save(out / file)
            else:
                assert Image.open(out / file).tobytes() == canvas.tobytes()
            p["images"][str(y)] = dict(file=file, sha256=digest(out / file))
        pages.append(p)
    return pages


def freeze(out, include):
    (out / "images").mkdir(parents=True)
    save(out / "panel.json", panel(out, True))
    old = load(PRIOR / "freeze.json")
    paths = [ROOT / k for k in old["snapshot"] if k.endswith(".py")]
    assert all(digest(f) == old["snapshot"][str(f.relative_to(ROOT))] for f in paths)
    hashes = {}
    paths.extend(
        [
            Path(__file__).resolve(),
            HERE / "launch.sh",
            ROOT / "AGENTS.md",
            ROOT / "docs/RESEARCH_CURRENT.md",
            ROOT / "docs/SYMMETRY_ROADMAP.md",
            ROOT / "docs/symmetry_transfer_protocol_20261217.md",
            ROOT / "docs/symmetry_factor_protocol_20261217.md",
            ROOT / "docs/symmetry_query_protocol_20261217.md",
        ]
    )
    for f in paths:
        rel = f.relative_to(ROOT)
        dest = out / "snapshot" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
        hashes[str(rel)] = digest(dest)
    save(
        out / "freeze.json",
        dict(
            seed=SEED,
            query=include,
            manifest=digest(MANIFEST),
            panel_sha256=digest(out / "panel.json"),
            snapshot=hashes,
            head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
        ),
    )
    print("frozen", len(verify(out)), include, digest(out / "freeze.json"))


def verify(out):
    import json

    seal = load(out / "freeze.json")
    for rel, h in seal["snapshot"].items():
        assert digest(out / "snapshot" / rel) == h
        if rel.endswith(".py"):
            assert digest(ROOT / rel) == h
    pages = load(out / "panel.json")
    assert digest(out / "panel.json") == seal["panel_sha256"]
    assert pages == json.loads(json.dumps(panel(out, False)))
    return pages


def allocate(p, t, pair, importance, scores):
    d, a = map(set, pair)
    pool = GRID - d - a
    drop = sorted(d, key=lambda j: (importance[j], j))[:2]
    rand = random.Random(SEED + p["page"]).sample(sorted(pool), 2)
    weights = {int(j): v for j, v in p["areas"][t].items()}
    oracle = sorted(pool & weights.keys(), key=lambda j: (-weights[j], j))[:2]
    oracle += [j for j in rand if j not in oracle]

    def top(target):
        return sorted(pool, key=lambda j: (-scores[target][j], j))[:2]

    return drop, dict(random=rand, oracle=oracle[:2], own28=top(t), other28=top(1 - t))


def evaluate(eng, out, p, stream, include):
    from engine import encode, emit, sparse, message, question_hints, resolution, torch
    from query import probe

    trig = [question_hints(q)["text_readout"] for q in p["questions"]]
    check = p["page"] == 0
    for side, plain in zip((1024, 512, 544), PLAIN):
        if side == 544 and not any(trig):
            continue
        batch = []
        compressed = [[], []]
        for y in (0, 32):
            with resolution(eng, side):
                path = out / p["images"][str(y)]["file"]
                q = [
                    eng.prepare(message(path, text), "DocVQA_VAL")
                    for text in p["questions"]
                ]
            assert torch.equal(q[0]["pv"], q[1]["pv"]) and all(
                z["n_vis"] == (side // 32) ** 2 for z in q
            )
            if not y:
                prompts = q
            assert all(torch.equal(r["ids"], s["ids"]) for r, s in zip(q, prompts))
            if side == 1024:
                V, DS, importance, key, pair = encode(eng, q[0])
                if not y:
                    orig = pair
                plans = factorial(p["page"], y, orig, pair)
                for a in FACTOR:
                    d, h = plans[a]
                    entry = (
                        a,
                        y,
                        sparse(V, DS, key, (d, h)),
                        dict(dominant=d, anchors=h),
                    )
                    for arm in compressed:
                        arm.append(entry)
                if include and not y:
                    scores = [
                        probe(eng, z, V, DS, check and t == 0)[28]
                        for t, z in enumerate(q)
                    ]
                    for t in range(2):
                        drop, adds = allocate(p, t, pair, importance.tolist(), scores)
                        for a in EXTRA:
                            d = sorted((set(pair[0]) - set(drop)) | set(adds[a]))
                            meta = dict(
                                drop=drop, add=adds[a], dominant=d, anchors=pair[1]
                            )
                            if a == "own28" and not t:
                                meta.update(
                                    scores=scores, importance=importance.tolist()
                                )
                            compressed[t].append(
                                (a, y, sparse(V, DS, key, (d, pair[1])), meta)
                            )
            else:
                V, DS = eng.encode(q[0])
            batch.append((plain, y, (None, V, DS, None), {}))
        for t, prep in enumerate(prompts):
            if side == 544 and not trig[t]:
                continue
            emit(eng, stream, p, t, prep, side, batch, check)
            if side == 512 and not trig[t]:
                emit(
                    eng,
                    stream,
                    p,
                    t,
                    prep,
                    side,
                    [
                        ("question118", y, f, dict(reused_rres=True))
                        for _, y, f, _ in batch
                    ],
                )
            if side == 1024:
                emit(eng, stream, p, t, prep, side, compressed[t], check)


def run(out):
    from importlib.metadata import version
    from engine import NativeEngine, common, torch

    pages = verify(out)
    include = load(out / "freeze.json")["query"]
    torch.manual_seed(SEED)
    with torch.no_grad():
        eng = NativeEngine(common.load_model(common.BASELINE_MODEL, max_new_tokens=24))
        meta = dict(
            gpu=torch.cuda.get_device_name(),
            dtype=str(eng.model.dtype),
            attn=eng.text.config._attn_implementation,
            vision_attn=eng.inner.visual.config._attn_implementation,
            revision=eng.model.config._commit_hash,
            freeze_sha256=digest(out / "freeze.json"),
            versions={
                k: version(k)
                for k in ("torch", "transformers", "qwen-vl-utils", "Pillow", "numpy")
            },
        )
        assert (
            meta["attn"] == meta["vision_attn"] == "sdpa"
            and eng.model.dtype == torch.bfloat16
        )
        assert meta["revision"] == "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
        save(out / "runtime.json", meta)
        start = time.monotonic()
        with (out / "predictions.jsonl").open("x") as stream:
            for p in pages:
                evaluate(eng, out, p, stream, include)
                print(
                    f"page {p['page'] + 1}/40, {time.monotonic() - start:.2f}s",
                    flush=True,
                )
    print("completed", digest(out / "predictions.jsonl"))


def score(out):
    import json

    sys.path.insert(0, str(HERE.parent / "rres_auto_roi"))
    from locator import question_hints as hints

    pages = verify(out)
    assert load(out / "runtime.json")["freeze_sha256"] == digest(out / "freeze.json")
    include = load(out / "freeze.json")["query"]
    records = [
        json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()
    ]
    idx = {(r["page"], r["target"], r["dy"], r["arm"]): r for r in records}
    assert len(idx) == len(records) == (2080 if include else 1760)
    rows = []
    for p in pages:
        i = p["page"]
        for t, text in enumerate(p["questions"]):
            trigger = hints(text)["text_readout"]
            for y in (0, 32):
                z = idx[i, 0, y, "rawF"]
                pair = z["dominant"], z["anchors"]
                if not y:
                    orig = pair
                plans = factorial(i, y, orig, pair)
                aliases = {}
                for a in ARMS + (EXTRA if include and not y else ()):
                    r = idx[i, t, y, a]
                    assert r["question"] == text and r["truncated"] == (
                        len(r["tokens"]) == 24
                    )
                    side = dict(rres=512, question118=544 if trigger else 512).get(
                        a, 1024
                    )
                    k = (side // 32) ** 2 if a in PLAIN else 256
                    assert (
                        r["side"] == side
                        and r["n_vis"] == k
                        and r["ds_lengths"] == [k] * 3
                    )
                    if a == "question118" and not trigger:
                        assert r["tokens"] == idx[i, t, y, "rres"]["tokens"]
                    if a in FACTOR:
                        assert [r["dominant"], r["anchors"]] == plans[a]
                    if a in EXTRA:
                        ref = idx[i, 0, 0, "own28"]
                        drop, adds = allocate(
                            p, t, pair, ref["importance"], ref["scores"]
                        )
                        assert r["drop"] == drop and r["add"] == adds[a]
                        assert set(r["dominant"]) == (set(pair[0]) - set(drop)) | set(
                            r["add"]
                        )
                        assert set(r["anchors"]) == set(pair[1])
                    if a not in PLAIN:
                        sig = tuple(sorted(r["dominant"])), tuple(sorted(r["anchors"]))
                        assert aliases.setdefault(sig, r["tokens"]) == r["tokens"]
                    area = p["areas"][t]
                    cov = sum(
                        v for j, v in area.items() if int(j) in r.get("add", [])
                    ) / sum(area.values())
                    rows.append(
                        dict(
                            page=i,
                            target=t,
                            arm=a,
                            dy=y,
                            answer=r["prediction"],
                            trigger=int(trigger),
                            hit=int(correct(r["prediction"], p["answers"][t])),
                            truncated=int(r["truncated"]),
                            coverage=cov,
                        )
                    )
    ci = intervals(pages, SEED)

    def arr(a, k="hit"):
        return np.array([r[k] for r in rows if r["arm"] == a]).reshape(40, 2, -1)

    flips = {}
    caps = {}
    acc = {}
    stats = {}
    for a in ARMS:
        u, v = arr(a).transpose(2, 0, 1)
        f = abs(v - u)
        caps[a] = arr(a, "truncated").max(2)
        flips[a] = f
        acc[a] = v
        stats[a] = dict(
            origin=int(u.sum()),
            moved=int(v.sum()),
            flips=int(f.sum()),
            flip=ci(f),
            retention=ci(v, u),
            repair=ci(v, 1 - u),
            retained=int((u * v).sum()),
            repaired=int(((1 - u) * v).sum()),
        )
    contrasts = {}
    for name, coef in [
        ("raw", dict(rawF=1, rawT=-1)),
        ("dominant", dict(FF=0.5, FT=0.5, TF=-0.5, TT=-0.5)),
        ("anchors", dict(FF=0.5, TF=0.5, FT=-0.5, TT=-0.5)),
        ("interaction", dict(FF=1, FT=-1, TF=-1, TT=1)),
    ]:
        diff = sum(w * flips[a] for a, w in coef.items())
        delta = sum(w * acc[a] for a, w in coef.items())
        contrasts[name + "_flip"] = ci(diff)
        contrasts[name + "_accuracy"] = ci(delta)
        lower = sum(
            w * np.where(caps[a], int(w < 0), flips[a]) for a, w in coef.items()
        )
        upper = sum(
            w * np.where(caps[a], int(w > 0), flips[a]) for a, w in coef.items()
        )
        stats[name + "_cap_outer"] = [ci(lower)[1], ci(upper)[2]]
    stats["triggered"] = int(arr("full", "trigger")[:, :, 0].sum())
    if include:
        h = arr("own28")[:, :, 0]
        for a in EXTRA:
            v = arr(a)[:, :, 0]
            stats[a] = dict(
                coverage=ci(arr(a, "coverage")),
                pairs=int(v.prod(1).sum()),
                plus=int((h > v).sum()),
                minus=int((h < v).sum()),
            )
        for a in ("other28", "random", "rawF"):
            v = arr(a)[:, :, 0]
            contrasts["own_minus_" + a] = ci(h - v)
            contrasts["both_minus_" + a] = ci(h.prod(1) - v.prod(1))
        contrasts["coverage_own_minus_other"] = ci(
            arr("own28", "coverage") - arr("other28", "coverage")
        )
    finish(out, rows, contrasts, stats)


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    out = Path(path).resolve()
    if mode == "freeze":
        effects = load(PRIOR / "summary.json")["detail"]["effects"]
        e = effects["own28_minus_other28"]
        para = effects["para28_minus_other28"]
        include = (
            all(e[k][1] > 0 and para[k][0] > 0 for k in ("accuracy", "number"))
            and e["both"][0] > 0
        )
        freeze(out, include)
    elif mode == "infer":
        run(out)
    else:
        assert mode == "score"
        score(out)
