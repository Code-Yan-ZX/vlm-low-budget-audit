"""Validate paired outputs, then condition on a nominal 18 px high amount crossing a row boundary."""

import sys
import csv
from pathlib import Path
import numpy as np
from study import digest, load, save, verify
from pressure_order import ARMS, CELLS, EXPECTED
from pressure import SEED, N, geometry
from audit_realrem import amount


def main(out):
    pages = verify(out)
    summary = load(out / "summary.json")
    assert all(digest(out / k) == v for k, v in summary["sha256"].items())
    rows = {}
    with (out / "answers.csv").open() as f:
        for r in csv.DictReader(f):
            j, q, h = int(r["page"]), int(r["target"]), int(r["dy"])
            p = pages[j]
            assert r["gold"] == p["values"][q ^ h] and int(r["hit"]) == int(
                amount(r["answer"]) == amount(r["gold"])
            )
            rows[j, q, h, r["arm"]] = int(r["hit"])
    assert len(rows) == EXPECTED
    matrices = {(n, k): np.zeros((N, n, 2, 4), int) for n, k in CELLS}
    flags = {(n, k): np.zeros((N, n), bool) for n, k in CELLS}
    unique_jobs = 0
    for p in pages:
        j, n, i = p["page"], p["n"], p["source"]
        for k, plans in p["plans"].items():
            m = matrices[n, int(k)]
            for q, plan in enumerate(plans):
                y = p["points"][q]["center"][1]
                crosses = (y - 9) // 32 != (y + 8) // 32
                flags[n, int(k)][i, q] = crosses
                assert (
                    plan["fixed"] == plans[0]["fixed"]
                    and plan["own"] == plans[q ^ 1]["partner"]
                )
                assert all(len(set(keep)) == int(k) for keep in plan.values())
                assert set(geometry([p["points"][q]])[2]) <= set(plan["own"])
                unique_jobs += len({tuple(plan[a]) for a in ARMS}) * 2
                for h in range(2):
                    hits = [rows[j, q, h, a + "_" + k] for a in ARMS]
                    if plan["own"] == plan["fixed"]:
                        assert hits[0] == hits[1]
                    m[i, q, h] = hits + [hits[int(crosses)]]
    draws = np.random.default_rng(SEED).integers(N, size=(10000, N))

    def ci(d):
        return [float(d.mean()), *np.percentile(d[draws].mean(1), [2.5, 97.5])]

    stats = {}
    for (n, k), m in matrices.items():
        name = f"{n}_{k}"
        f = flags[n, k]
        pair = m.reshape(N, n // 2, 2, 2, 4).min((2, 3))
        strict = pair.sum((0, 1)).tolist()
        ref = summary["detail"]["cells"][name]
        assert strict[:3] == ref["strict"][:3]
        assert np.allclose(
            ci((pair[:, :, 1] - pair[:, :, 0]).mean(1)), ref["fixed"]["delta"]
        )
        groups = {}
        for g, mask in [("cross", f), ("single", ~f)]:
            field = m.min(2)
            diff = field[:, :, 1] - field[:, :, 0]
            num = (diff * mask).sum(1)
            den = mask.sum(1)
            estimates = num[draws].sum(1) / den[draws].sum(1)
            groups[g] = dict(
                n=int(mask.sum()),
                both_versions=field[mask].sum(0).tolist(),
                wins=int((diff[mask] > 0).sum()),
                losses=int((diff[mask] < 0).sum()),
                delta=[
                    float(num.sum() / den.sum()),
                    *np.percentile(estimates, [2.5, 97.5]),
                ],
            )
        contrast = {}
        for a in [0, 1]:
            d = pair[:, :, 3] - pair[:, :, a]
            contrast[ARMS[a]] = dict(
                pair=ci(d.mean(1)), wins=int((d > 0).sum()), losses=int((d < 0).sum())
            )
        stats[name] = dict(strict=strict, groups=groups, contrast=contrast)
    # A diagnostic stability check of the single inherited height, no threshold fitting.
    hard = [p for p in pages if p["n"] == 16]
    assert [p["source"] for p in hard] == list(range(N))
    m = matrices[16, 64]
    pair = m.reshape(N, 8, 2, 2, 4).min((2, 3))
    delta = (pair[:, :, 3] - pair[:, :, 0]).mean(1)
    stable = {}
    for key, meta in [
        ("font", [i % 4 for i in range(N)]),
        ("size", [p["size"] for p in hard]),
        ("step", [p["step"] for p in hard]),
        ("half", [i >= 174 for i in range(N)]),
    ]:
        stable[key] = {
            str(k): [
                int(sum(i == k for i in meta)),
                float(delta[np.array(meta) == k].mean()),
            ]
            for k in sorted(set(meta))
        }
    dedup = {}
    for r in hard:
        dedup.setdefault(r["source_sha"], r["source"])
    z = delta[list(dedup.values())]
    boot = np.random.default_rng(SEED).choice(z, (10000, len(z))).mean(1)
    stable["dedup"] = [float(z.mean()), *np.percentile(boot, [2.5, 97.5])]
    stable["masked_boundary_half"] = float(flags[16, 64].mean())
    stats["stability"] = stable
    save(
        out / "geometry.json",
        dict(
            stats=stats,
            decoded=unique_jobs,
            script=digest(Path(__file__)),
            summary=digest(out / "summary.json"),
        ),
    )
    print(unique_jobs, stats)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
