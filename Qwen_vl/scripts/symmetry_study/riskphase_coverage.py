"""Post-hoc, CPU-only raster and selection checks for the two shared sets."""

import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from riskphase import selections, signature, SHIFTS
from study import digest, verify, save

NAMES = ("fixed", "gate", "floor", "allrisk")


def scan(item):
    out, p = item
    ink = []
    for h in ("0", "1"):
        r = p["images"][h]
        assert digest(out / r["file"]) == r["sha256"]
        im = np.asarray(Image.open(out / r["file"]).convert("L"))
        pix = []
        for j, b in enumerate(p["boxes"]):
            for x, y, u, v in (p["words"][p["slots"][j]], b):
                yy, xx = np.nonzero(im[y:v, x:u] < 160)
                assert yy.size
                pix.append((yy + y, xx + x))
        ink.append(pix)
    cover = np.zeros((2, 4, 2, 3))
    sizes = []
    for t, d in enumerate(SHIFTS):
        opts = selections(p["points"], d)
        assert signature(opts) == p["plans"][t]["sha256"]
        sets = [set(opts[0][a]) for a in ("fixed", "allrisk")]
        assert all(
            set(o[a]) == s for o in opts for s, a in zip(sets, ("fixed", "allrisk"))
        )
        assert len(sets[0]) == len(sets[1]) == 64
        sizes.append(
            [
                len(sets[0] | sets[1]),
                len(set(o["gate"] for o in opts)),
                len({k for o in opts for k in o["gate"]}),
            ]
        )
        mask = np.zeros((16, 4, 1024), bool)
        for j, o in enumerate(opts):
            for a, name in enumerate(NAMES):
                mask[j, a, list(o[name])] = True
        for pix in ink:
            for idx, (yy, xx) in enumerate(pix):
                j, k = divmod(idx, 2)
                c = int((p["boxes"][j][1] + 13 + d) % 32 in (*range(9), *range(24, 32)))
                bins = (yy + d) // 32 * 32 + xx // 32
                frac = mask[j][:, bins].mean(1)
                cover[c, :, k, 0] += frac
                cover[c, :, k, 1] += frac == 0
                cover[c, :, k, 2] += 1
    return sizes, cover


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    pages = verify(out)
    with ProcessPoolExecutor(6) as pool:
        zz, cov = zip(*pool.map(scan, [(out, p) for p in pages]))
    q = np.array(zz).reshape(-1, 3)
    c = np.sum(cov, axis=0)
    data = dict(
        per_raster={
            name: [int(v.min()), float(v.mean()), int(v.max())]
            for name, v in zip(("two_mask_union", "gate_mask_count", "gate_union"), q.T)
        },
        coverage={},
    )
    for a, name in enumerate(NAMES):
        data["coverage"][name] = {}
        for k, part in enumerate(("label", "value")):
            for cross in (0, 1):
                frac, zero, n = c[cross, a, k]
                data["coverage"][name][part + str(cross)] = [
                    float(frac / n),
                    int(zero),
                    int(n),
                ]
    save(out / "coverage.json", data)
    print(data)
