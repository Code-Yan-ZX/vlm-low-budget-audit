"""Matched anchor changes with complete original target-carrier clusters frozen."""

from pathlib import Path
import random
import sys
import numpy as np

from study import correct, finish, freeze, intervals, ledger, verify
from plans import GRID, PLAIN, factorial

SEED = 2026121707
ARMS = PLAIN + ("base", "transport", "free", "lock", "sham")


def plan(p, t, y, dominant, anchors, transport, clusters):
    carriers = {int(j) for area in p["images"][str(y)]["ink"][t] for j in area}
    a, b, d = map(set, (anchors, transport, dominant))
    assert set(clusters) == a and len(a) == len(b) == 51 and not (a | b) & d
    assert sum(map(len, clusters.values())) == 819
    assert set().union(*clusters.values()) == GRID - d
    protected = {k for k, v in clusters.items() if v & carriers}
    assert len(protected) <= 25 and all(j in clusters[j] for j in a)
    control = set()
    for k in sorted(protected):
        control.add(
            min(
                a - protected - control,
                key=lambda j: (abs(len(clusters[j]) - len(clusters[k])), j),
            )
        )
    reserved = set().union(*(clusters[k] for k in protected | control))
    rng = random.Random(SEED + 1000 * p["page"] + 10 * y + t)
    remove = sorted(a - b - reserved)
    add = sorted(b - a - reserved)
    n = min(len(remove), len(add))
    new = (a - set(rng.sample(remove, n))) | set(rng.sample(add, n))
    assert len(new) == 51 and not new & d and not (new ^ a) & reserved
    return dict(
        new=sorted(new),
        protected=sorted(protected),
        control=sorted(control),
        dose=n,
        direct=sorted(d & carriers),
        members=sum(len(clusters[k]) - 1 for k in protected),
        control_members=sum(len(clusters[k]) - 1 for k in control),
    )


def cluster_map(key, d, a):
    from engine import torch
    from binding_selectors import _assign

    def tensor(xs):
        return torch.tensor(sorted(xs), device=key.device, dtype=torch.long)

    centers = sorted(a)
    m, z = _assign(key, tensor(GRID - set(d)), tensor(centers))
    groups = {j: {j} for j in centers}
    for j, k in zip(m.tolist(), z.tolist()):
        groups[centers[k]].add(j)
    return groups


def locked(V, DS, key, d, groups, new, protected, base, direct):
    from engine import torch
    from binding_selectors import _aggregate, _assign

    def tensor(xs):
        return torch.tensor(sorted(xs), device=key.device, dtype=torch.long)

    keep = tensor(set(d) | set(new))
    fixed = set().union(*(groups[j] for j in protected))
    open_set = sorted(set(new) - set(protected))
    assert open_set and not fixed & set(open_set)
    m, z = _assign(key, tensor(GRID - set(d) - fixed), tensor(open_set))
    mapping = {j: k for k, j in enumerate(new)}
    reserve = {s: mapping[j] for j in protected for s in groups[j] if s != j}
    assert not set(m.tolist()) & reserve.keys()
    reserve.update({s: mapping[open_set[k]] for s, k in zip(m.tolist(), z.tolist())})
    assert len(reserve) == 768 and set(reserve) == GRID - set(keep.tolist())
    src = tensor(reserve)
    assignment = torch.tensor([reserve[j] for j in sorted(reserve)], device=V.device)
    output = [_aggregate(x, keep, tensor(new), src, assignment) for x in (V, *DS)]
    check = tensor(set(protected) | set(direct))
    left, right = [torch.searchsorted(s, check) for s in (base[0], keep)]
    assert torch.equal(base[0][left], check) and torch.equal(keep[right], check)
    for x, b in zip(output, (base[1], *base[2])):
        assert torch.equal(x[right], b[left])
    return keep, output[0], output[1:], {}


def evaluate(eng, out, p, stream):
    from engine import (
        prepare,
        encode,
        emit,
        sparse,
        deterministic_selection,
        torch,
        compare,
    )

    q = prepare(eng, out / p["images"]["0"]["file"], p["questions"][:1], 1024)
    original = encode(eng, q[0])[-1]
    for y in (32, 64):
        path = out / p["images"][str(y)]["file"]
        for side, plain in zip((1024, 512, 544), PLAIN):
            prompts = prepare(eng, path, p["questions"], side)
            if side == 1024:
                V, DS, _, key, pair = encode(eng, prompts[0])
                d, a = map(sorted, pair)
                b = factorial(p["page"], y, original, pair)["FT"][1]
                with deterministic_selection():
                    base = sparse(V, DS, key, (d, a))
                    trans = sparse(V, DS, key, (d, b))
                    groups = cluster_map(key, d, a)
            else:
                V, DS = eng.encode(prompts[0])
            for t, prep in enumerate(prompts):
                emit(
                    eng, stream, p, t, prep, side, [(plain, y, (None, V, DS, None), {})]
                )
                if side != 1024:
                    continue
                info = plan(p, t, y, d, a, b, groups)
                new = info["new"]
                with deterministic_selection():
                    free = sparse(V, DS, key, (d, new))
                    lock = locked(
                        V,
                        DS,
                        key,
                        d,
                        groups,
                        new,
                        info["protected"],
                        base,
                        info["direct"],
                    )
                    sham = locked(
                        V,
                        DS,
                        key,
                        d,
                        groups,
                        new,
                        info["control"],
                        base,
                        info["direct"],
                    )
                    assert torch.equal(lock[0], sham[0]) and torch.equal(
                        free[0], lock[0]
                    )
                    check = p["page"] == 0 and y == 32 and not t
                    if check:
                        for keys in [info["protected"], info["control"]]:
                            identity = locked(
                                V, DS, key, d, groups, a, keys, base, info["direct"]
                            )
                            assert compare(identity, base) == [0.0] * 5
                    if info["dose"] == 0:
                        assert all(
                            compare(v, base) == [0.0] * 5 for v in (free, lock, sham)
                        )
                meta = dict(
                    dominant=d,
                    anchors=a,
                    transport=b,
                    original=original,
                    groups={k: sorted(v) for k, v in groups.items()},
                    plan=info,
                )
                batch = [
                    ("base", y, base, meta),
                    ("transport", y, trans, {}),
                    ("free", y, free, dict(anchors=new)),
                    ("lock", y, lock, dict(anchors=new)),
                    ("sham", y, sham, dict(anchors=new)),
                ]
                emit(eng, stream, p, t, prep, side, batch, check)


def score(out):
    pages = verify(out)
    idx = ledger(out, len(pages) * 32)
    rows = []
    plans = []
    for p in pages:
        i = p["page"]
        for t, slot in enumerate(p["slots"]):
            for y in (32, 64):
                z = idx[i, t, y, "base"]
                d, a, b = z["dominant"], z["anchors"], z["transport"]
                assert b == factorial(i, y, z["original"], (d, a))["FT"][1]
                groups = {int(k): set(v) for k, v in z["groups"].items()}
                info = plan(p, t, y, d, a, b, groups)
                assert info == z["plan"]
                plans.append(info)
                for arm in ARMS:
                    r = idx[i, t, y, arm]
                    assert r["question"] == p["questions"][t]
                    if arm in ("free", "lock", "sham"):
                        assert r["anchors"] == info["new"]
                        if not info["dose"]:
                            assert r["tokens"] == z["tokens"]
                    gold = p["numbers"][slot]
                    rows.append(
                        dict(
                            page=i,
                            target=t,
                            dy=y,
                            arm=arm,
                            gold=gold,
                            answer=r["prediction"],
                            hit=int(correct(r["prediction"], [gold])),
                            truncated=int(r["truncated"]),
                            dose=info["dose"],
                            protected=len(info["protected"]),
                            members=info["members"],
                            control_members=info["control_members"],
                        )
                    )
    ci = intervals(pages, SEED)

    def field(a, k="hit"):
        return np.array([r[k] for r in rows if r["arm"] == a]).reshape(-1, 2, 2)

    base = field("base")
    stats = {}
    flips = {}
    for a in ARMS[4:]:
        v = field(a)
        f = abs(v - base)
        flips[a] = f
        capped = np.maximum(field(a, "truncated"), field("base", "truncated"))
        stats[a] = dict(
            discordance=ci(f),
            by_dy=f.sum((0, 1)).tolist(),
            plus=int((v > base).sum()),
            minus=int((v < base).sum()),
            n=int(f.sum()),
            accuracy_delta=ci(v - base),
            lower=ci(f * (1 - capped)),
            upper=ci(np.maximum(f, capped)),
        )
    c = dict(
        lock_discordance=ci(flips["lock"]),
        lock_minus_sham=ci(flips["lock"] - flips["sham"]),
        lock_minus_free=ci(flips["lock"] - flips["free"]),
        free_discordance=ci(flips["free"]),
        sham_discordance=ci(flips["sham"]),
        transport_discordance=ci(flips["transport"]),
    )
    for k in ("dose", "protected", "members", "control_members"):
        v = field("base", k)
        stats[k] = [int(v.min()), float(v.mean()), int(v.max())]
    finish(out, rows, c, stats)


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    out = Path(path).resolve()
    if mode == "freeze":
        freeze(out, SEED, 32, [0, 32, 64], "symmetry_lock_protocol_20261217.md")
    elif mode == "infer":
        from engine import run

        run(out, SEED, evaluate)
    else:
        assert mode == "score"
        score(out)
