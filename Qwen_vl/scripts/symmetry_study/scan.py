"""Known-source document pages, same-image relative attention on source scans."""

from pathlib import Path
import sys
import shutil
import time
import random
import subprocess

from PIL import Image, ImageOps
import numpy as np

from study import HERE, ROOT, OUT, correct, digest, load, save, intervals, finish
from plans import PLAIN, GRID

SEED = 2026121710
ARMS = PLAIN + (
    "vz",
    "random",
    "oracle",
    "own28",
    "other28",
    "ratio",
    "other",
    "exclude",
    "placebo",
    "ring",
)
MANIFEST = OUT / "binding_oracle/data/combined_manifest.json"
PRIOR = OUT / "symmetry_study/query_v1"


def sources():
    assert (
        digest(MANIFEST)
        == "74262cca3197c6b369cf75bcf197796639c18f265c6e38927304d42a897383ff"
    )
    rows = load(MANIFEST)["records"]
    assert [x["dataset"] for x in rows] == ["DocVQA_VAL"] * 22 + ["DocVQA_TRAIN"] * 40
    assert len(rows) == len(set(x["source_document_id"] for x in rows)) == 62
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
        canvas = Image.new("RGB", (1024, 1024), "white")
        canvas.paste(doc, (left, top))
        file = f"images/{i:02d}_0.png"
        if write:
            canvas.save(out / file)
        else:
            assert Image.open(out / file).tobytes() == canvas.tobytes()
        p["images"]["0"] = dict(file=file, sha256=digest(out / file))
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
            ROOT / "docs/symmetry_scan_protocol_20261217.md",
            ROOT / "docs/symmetry_ratio_protocol_20261217.md",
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
    rand = random.Random(
        2026121708 + p["page"] - 22 if p["page"] >= 22 else SEED + p["page"] + 100
    ).sample(sorted(pool), 2)
    weights = {int(j): v for j, v in p["areas"][t].items()}
    oracle = sorted(pool & weights.keys(), key=lambda j: (-weights[j], j))[:2]
    oracle += [j for j in rand if j not in oracle]

    def top(target):
        return sorted(pool, key=lambda j: (-scores[target][j], j))[:2]

    adds = dict(vz=[], random=rand, oracle=oracle[:2], own28=top(t), other28=top(1 - t))
    boxes = [set(map(int, b)) for b in p["areas"]]
    ring = {
        k
        for j in boxes[t]
        for k in GRID
        if max(abs(j % 32 - k % 32), abs(j // 32 - k // 32)) <= 1
    }
    maps = np.array(scores)
    assert np.isfinite(maps).all() and maps.min() > 0
    relative = maps / maps[2]
    for a, h, ban in [
        ("ratio", t, set()),
        ("other", 1 - t, set()),
        ("exclude", t, boxes[t]),
        ("placebo", t, boxes[1 - t]),
        ("ring", t, ring),
    ]:
        adds[a] = sorted(pool - ban, key=lambda j: (-relative[h, j], j))[:2]
        assert len(adds[a]) == 2 and not set(adds[a]) & ban
    return drop, adds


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
                    f"page {p['page'] + 1}/62, {time.monotonic() - start:.2f}s",
                    flush=True,
                )
    print("completed", digest(out / "predictions.jsonl"))


def evaluate(eng, out, p, stream, include):
    from engine import emit, encode, sparse, torch, question_hints, resolution, message
    from query import probe

    check = p["page"] == 0
    questions = p["questions"]
    trigger = [question_hints(q)["text_readout"] for q in questions]
    for side, plain in zip((1024, 512, 544), PLAIN):
        if side == 544 and not any(trigger):
            continue
        qs = questions + (
            ["What is the number of columns in this table?"] if side == 1024 else []
        )
        with resolution(eng, side):
            prep = [
                eng.prepare(message(out / p["images"]["0"]["file"], q), "DocVQA_VAL")
                for q in qs
            ]
        assert all(
            z["n_vis"] == (side // 32) ** 2 and torch.equal(z["pv"], prep[0]["pv"])
            for z in prep
        )
        if side == 1024:
            V, DS, imp, key, pair = encode(eng, prep[0])
            scores = [
                probe(eng, q, V, DS, check and j == 0)[28] for j, q in enumerate(prep)
            ]
            imp = imp.tolist()
        else:
            V, DS = eng.encode(prep[0])
        for t in (0, 1):
            if side == 544 and not trigger[t]:
                continue
            emit(
                eng, stream, p, t, prep[t], side, [(plain, 0, (None, V, DS, None), {})]
            )
            if side == 512 and not trigger[t]:
                emit(
                    eng,
                    stream,
                    p,
                    t,
                    prep[t],
                    side,
                    [("question118", 0, (None, V, DS, None), dict(reused_rres=True))],
                )
            if side != 1024:
                continue
            drop, adds = allocate(p, t, pair, imp, scores)
            items = []
            for a in ARMS[3:]:
                add = adds[a]
                d = sorted((set(pair[0]) - set(drop)) | set(add)) if add else pair[0]
                meta = dict(add=add, dominant=d, anchors=pair[1])
                if a == "vz" and t == 0:
                    meta.update(importance=imp, scores=scores)
                items.append((a, 0, sparse(V, DS, key, (d, pair[1])), meta))
            emit(eng, stream, p, t, prep[t], side, items, check)


def score(out):
    import json

    sys.path.insert(0, str(HERE.parent / "rres_auto_roi"))
    from locator import question_hints

    pages = verify(out)
    assert load(out / "runtime.json")["freeze_sha256"] == digest(out / "freeze.json")
    records = [
        json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()
    ]
    idx = {(r["page"], r["target"], r["arm"]): r for r in records}
    assert len(records) == len(idx) == 1612
    prior = OUT / "symmetry_study/transfer_v1"
    assert (
        digest(prior / "predictions.jsonl")
        == "7ebf8a73122583c5a4927590004eea4b17eb10b2f073407e20ddff32233abc0c"
    )
    orig = {
        (r["page"], r["target"], r["arm"]): r
        for r in map(json.loads, (prior / "predictions.jsonl").open())
        if not r["dy"]
    }
    old_images = load(prior / "panel.json")
    replay = {}
    rows = []
    for i, p in enumerate(pages):
        base = idx[i, 0, "vz"]
        pair = base["dominant"], base["anchors"]
        if i >= 22:
            assert (
                p["images"]["0"]["sha256"]
                == old_images[i - 22]["images"]["0"]["sha256"]
            )
        for t, q in enumerate(p["questions"]):
            trigger = question_hints(q)["text_readout"]
            aliases = {}
            drop, adds = allocate(p, t, pair, base["importance"], base["scores"])
            for a in ARMS:
                r = idx[i, t, a]
                assert (
                    r["dy"] == 0
                    and r["question"] == q
                    and r["truncated"] == (len(r["tokens"]) == 24)
                )
                side = dict(rres=512, question118=544 if trigger else 512).get(a, 1024)
                k = (side // 32) ** 2 if a in PLAIN else 256
                assert (
                    r["side"] == side and r["n_vis"] == k and r["ds_lengths"] == [k] * 3
                )
                if a == "question118" and not trigger:
                    assert r["tokens"] == idx[i, t, "rres"]["tokens"]
                if a not in PLAIN:
                    assert r["add"] == adds[a] and r["anchors"] == pair[1]
                    assert set(r["dominant"]) == (
                        (set(pair[0]) - set(drop)) | set(r["add"])
                        if r["add"]
                        else set(pair[0])
                    )
                    sig = tuple(sorted(r["add"]))
                    assert aliases.setdefault(sig, r["tokens"]) == r["tokens"]
                if i >= 22 and a in ARMS[:8]:
                    old = orig[i - 22, t, "rawF" if a == "vz" else a]
                    if a not in PLAIN:
                        assert set(old["dominant"]) == set(r["dominant"]) and set(
                            old["anchors"]
                        ) == set(r["anchors"])
                    replay[a] = replay.get(a, 0) + int(old["tokens"] == r["tokens"])
                area = p["areas"][t]
                cov = sum(
                    v for j, v in area.items() if int(j) in r.get("add", [])
                ) / sum(area.values())
                rows.append(
                    dict(
                        page=i,
                        target=t,
                        dy=0,
                        arm=a,
                        answer=r["prediction"],
                        truncated=int(r["truncated"]),
                        hit=int(correct(r["prediction"], p["answers"][t])),
                        coverage=cov,
                        trigger=int(trigger),
                    )
                )
    detail = dict(replay=replay)
    contrasts = {}
    for tag, lr in [("val", (0, 22)), ("train", (22, 62))]:
        sub = pages[slice(*lr)]
        ci = intervals(sub, SEED)

        def mat(a, k="hit"):
            return np.array(
                [r[k] for r in rows if r["arm"] == a and lr[0] <= r["page"] < lr[1]]
            ).reshape(len(sub), 2)

        g = {}
        for a in ARMS:
            h = mat(a)
            g[a] = dict(
                hits=int(h.sum()),
                pairs=int(h.prod(1).sum()),
                coverage=ci(mat(a, "coverage")),
                truncated=int(mat(a, "truncated").sum()),
            )
        for a, b in [
            ("ratio", "own28"),
            ("ratio", "other"),
            ("placebo", "exclude"),
            ("ratio", "vz"),
            ("ratio", "question118"),
            ("ratio", "random"),
            ("ratio", "rres"),
            ("exclude", "ring"),
            ("ring", "vz"),
            ("own28", "other28"),
        ]:
            x, y = mat(a), mat(b)
            k = a + "_minus_" + b
            g[k] = dict(
                acc=ci(x - y),
                cov=ci(mat(a, "coverage") - mat(b, "coverage")),
                both=ci(x.prod(1) - y.prod(1)),
                plus=int((x > y).sum()),
                minus=int((x < y).sum()),
            )
            if b in ("own28", "other", "exclude"):
                contrasts[tag + "_" + k] = g[k]["acc"]
                if b == "own28":
                    contrasts[tag + "_coverage"] = g[k]["cov"]
        detail[tag] = g
    finish(out, rows, contrasts, detail)


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    out = Path(path).resolve()
    if mode == "freeze":
        stats = load(OUT / "symmetry_study/ratio_v1/summary.json")["detail"]
        assert all(
            stats["ratio_minus_raw"][m][1] > 0 and stats["ratio_minus_other"][m][0] > 0
            for m in ("number", "accuracy")
        )
        freeze(out, True)
    elif mode == "infer":
        run(out)
    else:
        assert mode == "score"
        score(out)
