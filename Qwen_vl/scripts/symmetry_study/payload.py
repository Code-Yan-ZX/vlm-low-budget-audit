"""Cross-image readout intervention on exactly two promoted raster rows."""

from pathlib import Path
import json
import sys
from io import StringIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from study import FONT, correct, digest, finish, freeze, intervals, ledger, verify
from plans import PLAIN, GRID
from query import probe

SEED = 2026121711
ARMS = PLAIN + (
    "vz",
    "near",
    "near_swap",
    "near_sham",
    "direct",
    "direct_swap",
    "direct_sham",
    "ring",
)


def edit(out, p, orig):
    im = Image.new("RGB", orig.size, "white")
    im.paste(orig, (0, -16))
    font = ImageFont.truetype(str(FONT), p["font"])
    p["edits"] = []
    for t, s in enumerate(p["slots"]):
        x = p["numbers"][s]
        j = (2 * p["page"] + t) % 5
        for step in range(1, 10):
            y = x[:j] + str((int(x[j]) + step) % 10) + x[j + 1 :]
            if y[0] != "0" and y not in p["numbers"]:
                break
        assert y[0] != "0" and y not in p["numbers"]
        l, u, r, b = p["boxes"][s][1]
        alt = im.copy()
        alt.paste("white", (l, u - 16, r, b - 16))
        ImageDraw.Draw(alt).text(
            (l + 4, u + 4), y, font=font, anchor="lm", fill="#171717"
        )
        f = f"images/{p['page']:02d}_alt{t}.png"
        alt.save(out / f)
        p["edits"].append(dict(gold=y, digit=j, file=f, sha256=digest(out / f)))


def changed(out, p, t):
    rec = p["edits"][t]
    assert digest(out / rec["file"]) == rec["sha256"]
    s = p["slots"][t]
    assert [
        i for i, (a, b) in enumerate(zip(p["numbers"][s], rec["gold"])) if a != b
    ] == [rec["digit"]]
    im = np.asarray(Image.open(out / p["images"]["0"]["file"]))
    alt = np.asarray(Image.open(out / rec["file"]))
    yy, xx = np.where((im != alt).any(2))
    l, u, r, b = p["boxes"][s][1]
    assert l <= xx.min() <= xx.max() < r and u <= yy.min() <= yy.max() < b
    cells, counts = np.unique(yy // 32 * 32 + xx // 32, return_counts=True)
    return dict(zip(cells.tolist(), counts.tolist()))


def choose(p, t, pair, imp, scores, edits):
    d, a = map(set, pair)
    pool = GRID - d - a
    drop = sorted(d, key=lambda j: (imp[j], j))[:2]
    ratio = np.array(scores[0]) / np.array(scores[1])
    assert np.isfinite(ratio).all()
    target = {int(j) for area in p["images"]["0"]["ink"][t] for j in area} | set(edits)
    ring = {
        k
        for j in target
        for k in GRID
        if max(abs(j % 32 - k % 32), abs(j // 32 - k // 32)) <= 1
    }
    order = sorted(pool, key=lambda j: (-ratio[j], j))
    near = [j for j in order if j not in target][:2]
    far = [j for j in order if j not in ring][:2]
    direct = sorted(order, key=lambda j: (-edits.get(j, 0), -ratio[j], j))[:2]
    assert len(far) == len(near) == 2 and not set(near) & edits.keys()
    return (
        drop,
        dict(near=near, ring=far, direct=direct),
        len(set(near) & ring),
        len(set(direct) & edits.keys()),
    )


def transplant(recipient, donor, add):
    from engine import torch

    keep = recipient[0]
    assert torch.equal(keep, donor[0])
    pos = torch.searchsorted(keep, keep.new_tensor(sorted(add)))
    assert keep[pos].tolist() == sorted(add)
    rest = torch.ones(256, dtype=torch.bool, device=keep.device)
    rest[pos] = False
    swapped = []
    control = []
    doses = []
    for x, y in zip([recipient[1], *recipient[2]], [donor[1], *donor[2]]):
        s = x.clone()
        c = x.clone()
        s[pos] = y[pos]
        delta = y[pos].float() - x[pos].float()
        c[pos] = (x[pos].float() + delta.roll(delta.shape[-1] // 2, dims=-1)).to(
            x.dtype
        )
        assert torch.equal(s[rest], x[rest]) and torch.equal(c[rest], x[rest])
        assert torch.equal(s[pos], y[pos]) and torch.isfinite(c).all()
        doses.append(
            [float(delta.norm()), float((c[pos].float() - x[pos].float()).norm())]
        )
        swapped.append(s)
        control.append(c)
    assert len(doses) == 4
    return (
        (keep, swapped[0], swapped[1:], {}),
        (keep, control[0], control[1:], {}),
        doses,
    )


def evaluate(eng, out, p, stream):
    from engine import encode, sparse, prepare, emit, torch

    questions = p["questions"] + ["What is the number of columns in this table?"]
    check = p["page"] == 0
    for side, plain in zip((1024, 512, 544), PLAIN):
        preps = prepare(eng, out / p["images"]["0"]["file"], questions, side)
        if side == 1024:
            V, DS, imp, key, pair = encode(eng, preps[0])
            imp = imp.tolist()
            neutral = probe(eng, preps[-1], V, DS, check)[28]
        else:
            V, DS = eng.encode(preps[0])
        for t, rec in enumerate(p["edits"]):
            q = prepare(eng, out / rec["file"], [p["questions"][t]], side)[0]
            assert torch.equal(q["ids"], preps[t]["ids"])
            extra = []
            if side == 1024:
                v2, ds2, _, k2, _ = encode(eng, q)
                edits = changed(out, p, t)
                scores = [probe(eng, preps[t], V, DS, False)[28], neutral]
                drop, adds, nnear, ndirect = choose(p, t, pair, imp, scores, edits)
                pv1, pv2 = [z["pv"].reshape(1024, -1) for z in (preps[t], q)]
                assert torch.equal(pv1[adds["near"]], pv2[adds["near"]])
                assert set(torch.where((pv1 != pv2).any(1))[0].tolist()) <= edits.keys()
                selections = {}
                for name, add in [("vz", []), *adds.items()]:
                    d = (
                        sorted((set(pair[0]) - set(drop)) | set(add))
                        if add
                        else pair[0]
                    )
                    selections[name] = [
                        sparse(u, ds, k, (d, pair[1]))
                        for u, ds, k in [(V, DS, key), (v2, ds2, k2)]
                    ]
                for j in (0, 1):
                    meta = dict(
                        pair=pair,
                        imp=imp,
                        scores=scores,
                        drop=drop,
                        adds=adds,
                        nnear=nnear,
                        ndirect=ndirect,
                    )
                    extra.append(
                        ("vz", 0, selections["vz"][j], dict(version=j, **meta))
                    )
                    for name in ("near", "direct"):
                        own = selections[name][j]
                        swap, sham, doses = transplant(
                            own, selections[name][1 - j], adds[name]
                        )
                        for suffix, selection in [
                            ("", own),
                            ("_swap", swap),
                            ("_sham", sham),
                        ]:
                            extra.append(
                                (
                                    name + suffix,
                                    0,
                                    selection,
                                    dict(version=j, doses=doses),
                                )
                            )
                    extra.append(("ring", 0, selections["ring"][j], dict(version=j)))
            else:
                v2, ds2 = eng.encode(q)
            items = [
                (plain, 0, (None, v, ds, None), dict(version=j))
                for j, (v, ds) in enumerate([(V, DS), (v2, ds2)])
            ]
            for batch in (items, extra):
                if not batch:
                    continue
                buf = StringIO()
                emit(eng, buf, p, t, preps[t], side, batch, check)
                for line in buf.getvalue().splitlines():
                    r = json.loads(line)
                    r.update(parent=p["page"], page=2 * p["page"] + r["version"])
                    stream.write(json.dumps(r) + "\n")
                stream.flush()


def score(out):
    pages = verify(out)
    idx = ledger(out, len(pages) * 44)
    rows = []
    doses = []
    neighbors = []
    direct = []
    for p in pages:
        for t, slot in enumerate(p["slots"]):
            values = [p["numbers"][slot], p["edits"][t]["gold"]]
            edits = changed(out, p, t)
            for j in (0, 1):
                i = 2 * p["page"] + j
                z = idx[i, t, 0, "vz"]
                drop, adds, nnear, ndirect = choose(
                    p, t, z["pair"], z["imp"], z["scores"], edits
                )
                assert (drop, adds, nnear, ndirect) == (
                    z["drop"],
                    z["adds"],
                    z["nnear"],
                    z["ndirect"],
                )
                assert adds == idx[2 * p["page"], t, 0, "vz"]["adds"]
                if not j:
                    neighbors.append(nnear)
                    direct.append(ndirect)
                for a in ARMS:
                    r = idx[i, t, 0, a]
                    assert (r["version"], r["parent"], r["question"]) == (
                        j,
                        p["page"],
                        p["questions"][t],
                    )
                    if a in ("near", "direct"):
                        doses.append(r["doses"])
                    rows.append(
                        dict(
                            page=i,
                            parent=p["page"],
                            target=t,
                            dy=0,
                            arm=a,
                            gold=values[j],
                            donor=values[1 - j],
                            answer=r["prediction"],
                            hit=int(correct(r["prediction"], [values[j]])),
                            follow=int(correct(r["prediction"], [values[1 - j]])),
                            truncated=int(r["truncated"]),
                            near_cells=nnear,
                            direct_cells=ndirect,
                        )
                    )
    ci = intervals(pages, SEED)

    def arr(a, k="hit"):
        return np.array([r[k] for r in rows if r["arm"] == a]).reshape(-1, 2, 2)

    dose = np.array(doses)
    norm = dose[:, :, 0]
    rel = abs(dose[:, :, 1] - norm) / np.maximum(norm, 1e-12)
    detail = dict(
        near_cells=np.bincount(neighbors, minlength=3).tolist(),
        direct_cells=np.bincount(direct, minlength=3).tolist(),
        relative_norm_error=[float(np.median(rel)), float(rel.max())],
        zero_norm=int((norm == 0).sum()),
    )
    contrasts = {}
    for a in ("near", "direct"):
        x = arr(a)
        valid = x.prod(2)
        result = {}
        pairs = {}
        for suffix in ("_swap", "_sham"):
            v = arr(a + suffix, "follow") * x
            both = v.prod(2)
            pairs[suffix] = both
            result[suffix] = dict(
                strict=int(both.sum()),
                parents=int(both.any(1).sum()),
                single=int(v.sum()),
                rate=ci(both),
                conditional=ci(both, valid),
                single_rate=ci(v, x),
            )
        detail[a] = dict(
            opportunities=int(valid.sum()), original=int(x.sum()), **result
        )
        contrasts[a + "_strict_delta"] = ci(pairs["_swap"] - pairs["_sham"])
    for a, b in [("near", "ring"), ("near", "vz"), ("ring", "vz")]:
        contrasts[a + "_minus_" + b] = ci(arr(a) - arr(b))
    finish(out, rows, contrasts, detail)


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    out = Path(path).resolve()
    if mode == "freeze":
        freeze(
            out,
            SEED,
            32,
            [0],
            "symmetry_payload_protocol_20261217.md",
            lambda p, im: edit(out, p, im),
        )
        for p in verify(out):
            for t in (0, 1):
                changed(out, p, t)
    elif mode == "infer":
        from engine import run

        run(out, SEED, evaluate)
    else:
        assert mode == "score"
        score(out)
