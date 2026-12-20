"""Independent replication of the ratio probe with target exclusions."""

from pathlib import Path
import sys
import numpy as np

from study import correct, finish, freeze, intervals, ledger, verify
from plans import PLAIN, GRID
from query import probe, choices

SEED = 2026121709
ARMS = PLAIN + (
    "vz",
    "random",
    "oracle",
    "raw",
    "ratio",
    "paraphrase",
    "other",
    "exclude",
    "placebo",
    "ring",
)


def allocations(p, t, pair, importance, reads):
    drop, reference = choices(p, t, pair, importance, reads)
    adds = {a: reference[a] for a in ("vz", "random", "oracle")}
    adds["raw"] = reference["own28"]
    maps = np.array([r[28] for r in reads])
    assert np.isfinite(maps).all() and maps.min() > 0
    relative = maps / maps[-1]
    pool = GRID - set(pair[0]) - set(pair[1])
    ink = [{int(j) for area in row for j in area} for row in p["images"]["0"]["ink"]]
    ring = {
        k
        for j in ink[t]
        for k in GRID
        if max(abs(j % 32 - k % 32), abs(j // 32 - k // 32)) <= 1
    }
    for a, h, ban in [
        ("ratio", t, set()),
        ("other", 1 - t, set()),
        ("paraphrase", 2 + t, set()),
        ("exclude", t, ink[t]),
        ("placebo", t, ink[1 - t]),
        ("ring", t, ring),
    ]:
        adds[a] = sorted(pool - ban, key=lambda j: (-relative[h, j], j))[:2]
        assert len(adds[a]) == 2 and not set(adds[a]) & ban
    return drop, adds


def evaluate(eng, out, p, stream):
    from engine import prepare, encode, emit, sparse

    path = out / p["images"]["0"]["file"]
    texts = p["questions"] + [
        f"Which number is listed next to {p['names'][s]}?" for s in p["slots"]
    ]
    texts += ["What is the number of columns in this table?"]
    check = p["page"] == 0
    for side, plain in zip((1024, 512, 544), PLAIN):
        prompts = prepare(eng, path, texts if side == 1024 else texts[:2], side)
        if side == 1024:
            V, DS, importance, key, pair = encode(eng, prompts[0])
            reads = [
                probe(eng, q, V, DS, check and h == 0) for h, q in enumerate(prompts)
            ]
            importance = importance.tolist()
        else:
            V, DS = eng.encode(prompts[0])
        for t in range(2):
            emit(
                eng,
                stream,
                p,
                t,
                prompts[t],
                side,
                [(plain, 0, (None, V, DS, None), {})],
            )
            if side != 1024:
                continue
            d, a = pair
            drop, adds = allocations(p, t, pair, importance, reads)
            batch = []
            for arm in ARMS[3:]:
                add = adds[arm]
                new = sorted((set(d) - set(drop)) | set(add)) if add else d
                meta = dict(dominant=new, anchors=a, drop=drop if add else [], add=add)
                if arm == "vz" and not t:
                    meta.update(
                        probe_questions=texts, importance=importance, reads=reads
                    )
                batch.append((arm, 0, sparse(V, DS, key, (new, a)), meta))
            emit(eng, stream, p, t, prompts[t], side, batch, check)


def score(out):
    pages = verify(out)
    idx = ledger(out, len(pages) * 2 * len(ARMS))
    rows = []
    for p in pages:
        i = p["page"]
        base = idx[i, 0, 0, "vz"]
        reads = [{int(l): v for l, v in rec.items()} for rec in base["reads"]]
        pair = base["dominant"], base["anchors"]
        for t, s in enumerate(p["slots"]):
            gold = p["numbers"][s]
            drop, adds = allocations(p, t, pair, base["importance"], reads)
            aliases = {}
            for a in ARMS:
                r = idx[i, t, 0, a]
                assert r["question"] == p["questions"][t]
                add = set(r.get("add", []))
                if a not in PLAIN:
                    assert adds[a] == r["add"] and r["anchors"] == pair[1]
                    assert set(r["dominant"]) == (
                        (set(pair[0]) - set(drop)) | add if add else set(pair[0])
                    )
                    assert (
                        len(add) == (0 if a == "vz" else 2)
                        and len(set(r["dominant"] + r["anchors"])) == 256
                    )
                    sig = tuple(sorted(add))
                    assert aliases.setdefault(sig, r["tokens"]) == r["tokens"]
                    if a == "other":
                        assert add == set(idx[i, 1 - t, 0, "ratio"]["add"])

                def coverage(box):
                    return sum(c for j, c in box.items() if int(j) in add) / sum(
                        box.values()
                    )

                name, num = map(coverage, p["images"]["0"]["ink"][t])
                rows.append(
                    dict(
                        page=i,
                        target=t,
                        dy=0,
                        arm=a,
                        gold=gold,
                        answer=r["prediction"],
                        hit=int(correct(r["prediction"], [gold])),
                        truncated=int(r["truncated"]),
                        name=name,
                        number=num,
                    )
                )
    ci = intervals(pages, SEED)

    def field(a, k="hit"):
        return np.array([r[k] for r in rows if r["arm"] == a]).reshape(-1, 2)

    stats = {}
    contrasts = {}
    for a in ARMS:
        x = field(a)
        stats[a] = dict(
            number=ci(field(a, "number")),
            name=ci(field(a, "name")),
            touched=int((field(a, "number") > 0).sum()),
            pairs=np.bincount(x.sum(1), minlength=3).tolist(),
        )
    for a, b in [
        ("ratio", "raw"),
        ("ratio", "other"),
        ("placebo", "exclude"),
        ("exclude", "vz"),
        ("exclude", "ring"),
        ("ring", "vz"),
        ("ratio", "vz"),
        ("ratio", "rres"),
        ("paraphrase", "other"),
        ("ratio", "paraphrase"),
    ]:
        x, y = field(a), field(b)
        k = a + "_minus_" + b
        changed = sum(
            set(idx[i, t, 0, a].get("add", [])) != set(idx[i, t, 0, b].get("add", []))
            for i in range(len(pages))
            for t in range(2)
        )
        stats[k] = dict(
            number=ci(field(a, "number") - field(b, "number")),
            accuracy=ci(x - y),
            both=ci(x.prod(1) - y.prod(1)),
            plus=int((x > y).sum()),
            minus=int((x < y).sum()),
            changed=changed,
        )
        contrasts[k] = ci(x - y)
        if a == "ratio" and b == "raw":
            contrasts["number_ratio_minus_raw"] = stats[k]["number"]
    finish(out, rows, contrasts, stats)


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    out = Path(path).resolve()
    if mode == "freeze":
        freeze(out, SEED, 32, [0], "symmetry_ratio_protocol_20261217.md")
    elif mode == "infer":
        from engine import run

        run(out, SEED, evaluate)
    else:
        assert mode == "score"
        score(out)
