"""Independent CPU recount and explicitly retrospective policy replay. No new inference."""

from pathlib import Path
import csv
import sys
import re
import unicodedata
from decimal import Decimal
import numpy as np
from study import load, save, verify, digest


def number(s):
    line = "".join(unicodedata.normalize("NFKC", s).upper().split())
    line = re.sub(r"^(?:MYR|RM|\$)", "", line)
    if re.fullmatch(r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?", line):
        return Decimal(line.replace(",", ""))
    return None


def audit(out):
    pages = verify(out)
    meta = load(out / "summary.json")
    assert all(digest(out / f) == sha for f, sha in meta["sha256"].items())
    report = load(out / "effects.json")
    arms = report["arms"]
    assert arms == [
        "gate",
        "floor",
        "allrisk",
        "fixed",
        "own",
        "other",
        "native64",
        "native81",
    ]
    n = len(pages)
    assert n == 347
    scores = np.full((n, 32, 16, 2, 8), -1, np.int8)
    cap = np.zeros(8, int)
    for p in pages:
        for pt, b in zip(p["points"], p["boxes"], strict=True):
            assert pt["center"] == [(b[0] + b[2]) // 2, (b[1] + b[3]) // 2]
    cy = np.array(
        [
            [
                p["offset"][1] + 4 + p["step"] // 2 + row * p["step"]
                for row in p["slots"]
            ]
            for p in pages
        ]
    )
    phase = (cy[:, None, :] + np.arange(-16, 16)[None, :, None]) % 32
    risk = (phase <= 8) | (phase >= 24)
    assert np.all(risk.sum(1) == 17)
    with (out / "answers.csv").open(newline="") as f:
        rd = csv.reader(f)
        assert (
            next(rd)
            == "page source shift target dy arm answer gold hit truncated".split()
        )
        for page, i, d, q, h, name, reply, gold, hit, tr in rd:
            i, t, q, h, a = int(i), int(d) + 16, int(q), int(h), arms.index(name)
            assert int(page) == i * 32 + t and scores[i, t, q, h, a] < 0
            p = pages[i]
            assert (
                gold == p["values"][q if h == 0 else (q + 1 if q % 2 == 0 else q - 1)]
            )
            val = int(number(reply) == Decimal(gold))
            assert val == int(hit)
            scores[i, t, q, h, a] = val
            cap[a] += int(tr)
    assert scores.min() == 0 and scores.size == 2842624
    for a, name in enumerate(arms):
        assert meta["arms"][name] == dict(
            n=355328, hits=int(scores[..., a].sum()), truncated=int(cap[a])
        )
    f = scores[:, :, :, 0, :] * scores[:, :, :, 1, :]
    pair = f[:, :, ::2] * f[:, :, 1::2]

    def check(v, group):
        assert v.shape == (group["n"], 8) and v.sum(0).tolist() == group["correct"]
        for arm, s in group["vs"].items():
            delta = v[:, 0] - v[:, arms.index(arm)]
            assert (delta == 1).sum() == s["wins"] and (delta == -1).sum() == s[
                "losses"
            ]

    check(pair.reshape(-1, 8), report["pairs"])
    check(f[risk], report["cross"])
    check(f[~risk], report["inside"])
    for j in range(32):
        check(f[phase == j], report["phase"][j])
    both = risk[:, :, ::2].astype(int) + risk[:, :, 1::2]
    for j in range(3):
        check(pair[both == j], report["by_cross"][str(j)])
    rng = np.random.default_rng(2026122001)
    draws = rng.integers(n, size=(10000, n))

    def delta(left, right, ix=draws):
        x = left - right
        m = x.reshape(len(x), -1).mean(1)
        return dict(
            diff=[float(m.mean()), *np.percentile(m[ix].mean(1), [2.5, 97.5]).tolist()],
            wins=int((x > 0).sum()),
            losses=int((x < 0).sum()),
            sources=[int((m > 0).sum()), int((m < 0).sum())],
        )

    data = dict(
        verified=scores.size, primary=delta(pair[..., 0], pair[..., 3]), replay={}
    )
    for a in (1, 2):
        # If the same masked trigger fires, serve the cached static risk view to every such question.
        chosen = np.where(risk, f[..., a], f[..., 3])
        replay = chosen[:, :, ::2] * chosen[:, :, 1::2]
        z = dict(
            correct=int(replay.sum()),
            n=int(replay.size),
            by_cross=[int(replay[both == k].sum()) for k in range(3)],
            vs={arms[j]: delta(replay, pair[..., j]) for j in (0, 1, 2, 3)},
            strata={},
        )
        for key in ("size", "step", "font"):
            vals = np.array([p[key] for p in pages])
            z["strata"][key] = {
                str(g): [
                    int(replay[vals == g].sum()),
                    int(replay[vals == g].size),
                    int(pair[vals == g, ..., 0].sum()),
                    int(pair[vals == g, ..., 3].sum()),
                ]
                for g in np.unique(vals)
            }
        ix = np.unique([p["source_sha"] for p in pages], return_index=True)[1]
        z["dedup"] = [int(replay[ix].sum()), int(replay[ix].size)]
        data["replay"][arms[a]] = z
    save(out / "audit.json", data)
    print(data)


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
