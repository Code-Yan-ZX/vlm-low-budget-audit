"""Exhaustive ledger checks and source-clustered paired inference."""

import csv
import json
import sys
from pathlib import Path
import numpy as np
from score_realrem import money
from study import digest, load, save, verify
from riskphase import ARMS, EXPECTED, N, SEED, SHIFTS, selections, signature, jobs


def ledger(out, pages):
    seal = load(out / "freeze.json")
    assert load(out / "runtime.json")["freeze_sha256"] == digest(out / "freeze.json")
    assert seal["expected"] == EXPECTED and seal["arms"] == list(ARMS)
    hits = np.full((N, 32, 16, 2, len(ARMS)), -1, np.int8)
    caps = np.zeros(len(ARMS), int)
    decodes = 0
    with (
        (out / "predictions.jsonl").open() as f,
        (out / "answers.csv").open("x", newline="") as g,
    ):
        w = csv.writer(g)
        w.writerow("page source shift target dy arm answer gold hit truncated".split())
        for i, p in enumerate(pages):
            for t, d in enumerate(SHIFTS):
                plans = selections(p["points"], d)
                assert signature(plans) == p["plans"][t]["sha256"]
                todo = jobs(plans)
                assert len(todo) + 32 == p["plans"][t]["decodes"]
                for h in (0, 1):
                    raw = {}
                    decodes += len(todo) + 32
                    for _ in range(16 * len(ARMS)):
                        r = json.loads(next(f))
                        q, a = r["target"], r["arm"]
                        j = ARMS.index(a)
                        side = {"native64": 256, "native81": 288}.get(a, 1024)
                        k = 81 if side == 288 else 64
                        assert (r["page"], r["dy"], r["side"]) == (32 * i + t, h, side)
                        assert 0 <= q < 16 and r["question"] == p["questions"][q]
                        assert (
                            r["ds_lengths"] == [k] * 3
                            and r["n_vis"] == k
                            and len(r["tokens"]) <= 24
                        )
                        assert r["truncated"] == (len(r["tokens"]) == 24)
                        assert hits[i, t, q, h, j] == -1
                        raw[q, a] = (r["tokens"], r["prediction"])
                        gold = p["values"][q ^ h]
                        hit = int(money(gold) == money(r["prediction"]))
                        cap = int(r["truncated"])
                        w.writerow(
                            [32 * i + t, i, d, q, h, a, r["prediction"], gold, hit, cap]
                        )
                        hits[i, t, q, h, j] = hit
                        caps[j] += cap
                    for (q, s), names in todo.items():
                        assert all(raw[q, a] == raw[q, names[0]] for a in names)
        assert not f.read(1) and hits.min() >= 0 and hits.size == EXPECTED
    assert decodes == seal["decodes"]
    arms = {
        a: dict(
            n=EXPECTED // len(ARMS),
            hits=int(hits[..., j].sum()),
            truncated=int(caps[j]),
        )
        for j, a in enumerate(ARMS)
    }
    return hits, arms


def analysis(pages, hits):
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(N, np.full(N, 1 / N), size=10000).astype(float)
    groups = {k: np.array([p[k] for p in pages]) for k in ("font", "size", "step")}
    unique = np.unique([p["source_sha"] for p in pages], return_index=True)[1]
    assert len(unique) == 344
    uy = np.array([[pt["center"][1] for pt in p["points"]] for p in pages])
    y = uy[:, None, :] + np.array(SHIFTS)[None, :, None]
    phase = y % 32
    cross = (y - 9) // 32 != (y + 8) // 32
    assert np.all(cross.sum(1) == 17) and np.all(
        np.sort(phase, axis=1) == np.arange(32)[None, :, None]
    )
    counts = cross.reshape(N, 32, 8, 2).sum(3)
    fields = hits.min(3)
    pairs = fields.reshape(N, 32, 8, 2, len(ARMS)).min(3)
    gate, floor, allrisk, fixed, own, other = range(6)
    assert np.array_equal(
        hits[..., gate], np.where(cross[..., None], hits[..., own], hits[..., fixed])
    )

    def ci(num, den, w=weights):
        ratio = (w @ num) / (w @ den)
        return [
            float(num.sum() / den.sum()),
            *np.percentile(ratio, [2.5, 97.5]).tolist(),
        ]

    def compare(matrix, mask, base=(floor, allrisk, fixed, own, other), w=weights):
        m = mask.reshape(len(mask), -1)
        den = m.sum(1).astype(float)
        x = matrix.reshape(len(mask), -1, len(ARMS))
        totals = (x * m[:, :, None]).sum(1)
        stats = dict(n=int(den.sum()), correct=totals.sum(0).tolist(), vs={})
        for b in base:
            diff = totals[:, gate] - totals[:, b]
            delta = (x[:, :, gate] - x[:, :, b]) * m
            stats["vs"][ARMS[b]] = dict(
                ci=ci(diff, den, w),
                wins=int((delta > 0).sum()),
                losses=int((delta < 0).sum()),
                pages=[int((diff > 0).sum()), int((diff < 0).sum())],
            )
        return stats

    stats = dict(
        pairs=compare(pairs, counts >= 0),
        cross=compare(fields, cross),
        inside=compare(fields, ~cross),
    )
    stats["by_cross"] = {str(k): compare(pairs, counts == k) for k in range(3)}
    w = rng.multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), size=10000
    ).astype(float)
    stats["dedup"] = compare(pairs[unique], counts[unique] >= 0, w=w)
    stats["groups"] = {}
    for name, g in groups.items():
        stats["groups"][name] = {}
        for k in np.unique(g):
            pick = g == k
            w = rng.multinomial(
                int(pick.sum()), np.full(pick.sum(), 1 / pick.sum()), size=10000
            ).astype(float)
            stats["groups"][name][str(k)] = dict(
                n=int(pick.sum()),
                pairs=compare(pairs[pick], counts[pick] >= 0, w=w),
                cross=compare(fields[pick], cross[pick], w=w),
            )
    diff = fields[..., own] - fields[..., fixed]
    effects = []
    for m in (cross, ~cross):
        effects.append((diff * m).sum(1) / m.sum(1))
    stats["phase_interaction"] = {
        key: ci(x.mean(1), np.ones(N))
        for key, x in zip(
            ("cross", "inside", "interaction"), [*effects, effects[0] - effects[1]]
        )
    }
    stats["phase"] = [compare(fields, phase == r) for r in range(32)]
    stats["arms"] = list(ARMS)
    contrasts = {
        "pairs_gate_minus_" + a: stats["pairs"]["vs"][a]["ci"]
        for a in ("floor", "allrisk", "fixed")
    }
    contrasts.update(
        cross_gate_minus_floor=stats["cross"]["vs"]["floor"]["ci"],
        cross_gate_minus_other=stats["cross"]["vs"]["other"]["ci"],
        phase_interaction=stats["phase_interaction"]["interaction"],
    )
    return stats, contrasts


if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve()
    panel = verify(dest)
    matrix, arms = ledger(dest, panel)
    stats, contrasts = analysis(panel, matrix)
    save(dest / "effects.json", stats)
    sha = {
        k: digest(dest / k)
        for k in (
            "freeze.json",
            "predictions.jsonl",
            "answers.csv",
            "runtime.json",
            "effects.json",
        )
    }
    save(dest / "summary.json", dict(arms=arms, contrasts=contrasts, sha256=sha))
    print(contrasts, flush=True)
