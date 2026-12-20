"""Descriptive read-only prefix check requested while decoding. Never used to select arms."""

import sys
import json
from pathlib import Path
import numpy as np
from study import verify, save
from score_realrem import money
from riskphase import ARMS, SHIFTS

out = Path(sys.argv[1])
n = int(sys.argv[2])
assert n <= max(
    int(s.split()[1])
    for s in (out / "gpu.log").read_text().splitlines()
    if s.startswith("page ")
)
pages = verify(out)[:n]
x = np.full((n, 32, 16, 2, len(ARMS)), -1, np.int8)
with (out / "predictions.jsonl").open() as f:
    for _ in range(x.size):
        r = json.loads(next(f))
        i, t = divmod(r["page"], 32)
        q, h, a = r["target"], r["dy"], ARMS.index(r["arm"])
        assert (
            0 <= i < n
            and x[i, t, q, h, a] < 0
            and r["question"] == pages[i]["questions"][q]
        )
        assert r["n_vis"] == (81 if a == 7 else 64)
        x[i, t, q, h, a] = int(
            money(r["prediction"]) == money(pages[i]["values"][q ^ h])
        )
assert x.min() == 0
y = (
    np.array([[pt["center"][1] for pt in p["points"]] for p in pages])[:, None, :]
    + np.array(SHIFTS)[None, :, None]
)
c = (y - 9) // 32 != (y + 8) // 32
assert (c.sum(1) == 17).all()
assert np.array_equal(x[..., 0], np.where(c[..., None], x[..., 4], x[..., 3]))
z = x.min(3)
pairs = z.reshape(n, 32, 8, 2, -1).min(3)
rng = np.random.default_rng(2026121907)


def describe(v, mask):
    nums = (v * mask[..., None]).sum((1, 2))
    den = mask.sum((1, 2))
    draws = rng.integers(len(v), size=(10000, len(v)))
    scores = nums.sum(0) / den.sum()
    deltas = nums[:, 0, None] - nums
    ci = np.percentile(
        deltas[draws].sum(1) / den[draws].sum(1)[:, None], [2.5, 97.5], axis=0
    )
    return dict(
        n=int(den.sum()),
        correct=nums.sum(0).tolist(),
        rates=(scores * 100).round(3).tolist(),
        diff=((scores[0] - scores) * 100).round(3).tolist(),
        ci=(ci.T * 100).round(3).tolist(),
    )


s = dict(
    arms=ARMS,
    n=n,
    pairs=describe(pairs, np.ones(pairs.shape[:-1], bool)),
    cross=describe(z, c),
    inside=describe(z, ~c),
)
for k in ["font", "size", "step"]:
    g = np.array([p[k] for p in pages])
    s[k] = {}
    for j in sorted(set(g)):
        v = pairs[g == j].mean((0, 1, 2))
        s[k][str(j)] = [int((g == j).sum()), *((v[0] - v[1:4]) * 100).round(2).tolist()]
print(json.dumps(s, ensure_ascii=False))
dest = out.parent / ("riskphase_interim_" + str(n))
dest.mkdir(exist_ok=True)
save(dest / "descriptive.json", s)
