"""Score fixed-budget removal and clustered paired contrasts."""

from pathlib import Path
import json
import shutil
import sys
from collections import Counter
import numpy as np
from study import verify, ledger, correct, finish, save, load, digest
from remove_neighbors import N, SEED, EXPECTED, CONTEXTS, PHASES, REF, PAIRS, plan


def analyze(pages, answers, meta):
    rng = np.random.default_rng(SEED)
    block = np.array([p["block"] for p in pages])
    draws = np.hstack(
        [rng.choice(np.flatnonzero(block == k), (10000, 16)) for k in range(16)]
    )
    assert Counter(block) == {k: 16 for k in range(16)}

    def ci(x):
        parent = x.reshape(N, -1).mean(1)
        return [
            float(parent.mean()),
            *np.percentile(parent[draws].mean(1), [2.5, 97.5]).tolist(),
        ]

    def compare(a, b):
        return dict(ci=ci(a - b), wins=int((a > b).sum()), losses=int((a < b).sum()))

    data = {
        k: np.array([row[k] for row in answers], dtype=int).reshape(N, 6, 2)
        for k in answers[0]
    }
    detail = dict(phase={}, coverage={}, blur={}, matched={})
    raw = {}
    for h, label in enumerate(PHASES):
        group = detail["phase"][label] = {}
        group["refs"] = {a: int(data[a][:, h].sum()) for a in REF}
        for context in CONTEXTS:
            ab = data[context + "_AB"][:, h]
            for version in ("rank", "alt"):
                tag = context + "_" + version
                pairs = {k: data[tag + "_" + k][:, h] for k in PAIRS}
                fg = pairs["FG"]
                a = (pairs["AF"] + pairs["AG"]) / 2
                b = (pairs["BF"] + pairs["BG"]) / 2
                all_kept = ab & pairs["AF"] & pairs["AG"] & pairs["BF"] & pairs["BG"]
                protected = all_kept.all(1) & ~fg.all(1)
                all_bad = all_kept.all(1) & ~fg.any(1)
                raw[h, tag] = dict(
                    AB=ab, A=a, B=b, FG=fg, loss=ab - fg, I=a + b - ab - fg
                )
                g = group[tag] = dict(
                    hits={
                        k: float(z.sum())
                        for k, z in raw[h, tag].items()
                        if k in ("AB", "A", "B", "FG")
                    },
                    single_loss_A=ci(ab - b),
                    single_loss_B=ci(ab - a),
                    loss=compare(ab, fg),
                    interaction=ci(a + b - ab - fg),
                    orientations=[
                        ci(pairs[x] + pairs[y] - ab - fg)
                        for x, y in (("AF", "BG"), ("AG", "BF"))
                    ],
                    protected=np.flatnonzero(protected).tolist(),
                    both_wrong=np.flatnonzero(all_bad).tolist(),
                    strict_items=int((all_kept * (1 - fg)).sum()),
                    opposite=int(
                        (
                            (1 - ab)
                            * (1 - pairs["AF"])
                            * (1 - pairs["AG"])
                            * (1 - pairs["BF"])
                            * (1 - pairs["BG"])
                            * fg
                        ).sum()
                    ),
                    transitions={
                        k: [
                            int(z.sum()),
                            int(((ab == 1) & (z == 0)).sum()),
                            int(((ab == 0) & (z == 1)).sum()),
                        ]
                        for k, z in pairs.items()
                    },
                )
                assert len(g["protected"]) >= len(g["both_wrong"])
        structural = {}
        for what in ("loss", "I"):
            structural[what] = ci(
                raw[h, "gap_rank"][what] - raw[h, "direct_rank"][what]
            )
        detail["matched"][label] = structural
        sub = detail["coverage"][label] = {}
        counts = np.array([r["ab"] for r in meta]).reshape(N, 3, 2)[:, h % 3]
        direct = np.array([r["covered"][h // 3] for r in meta]).reshape(N, 3, 2)[
            :, h % 3
        ]
        for field, groups in (("ab", counts), ("direct", direct)):
            for v in range(3):
                mask = groups == v
                baseline = data["top"][:, h]
                remove = raw[h, "free_rank"]["FG"]
                add = raw[h, "free_rank"]["AB"]
                sub[field + str(v)] = dict(
                    n=int(mask.sum()),
                    pages=int(mask.any(1).sum()),
                    top=int(baseline[mask].sum()),
                    FG=int(remove[mask].sum()),
                    AB=int(add[mask].sum()),
                    harm=int(((baseline > remove) & mask).sum()),
                    repair=int(((baseline < remove) & mask).sum()),
                    add_harm=int(((baseline > add) & mask).sum()),
                    add_repair=int(((baseline < add) & mask).sum()),
                )
        for v in range(3):
            mask = counts == v
            if v == 2:
                assert np.array_equal(
                    data["top"][:, h][mask], raw[h, "free_rank"]["AB"][mask]
                )
            if v == 0:
                assert np.array_equal(
                    data["top"][:, h][mask], raw[h, "free_rank"]["FG"][mask]
                )
    for h, name in enumerate(PHASES[:3]):
        groups = detail["blur"][name] = {}
        for context in CONTEXTS:
            tag = context + "_rank"
            clean, blur = raw[h, tag], raw[h + 3, tag]
            g = groups[tag] = dict(
                loss_change=ci(blur["loss"] - clean["loss"]),
                interaction_change=ci(blur["I"] - clean["I"]),
            )
            for k in ("AB", "AF", "AG", "BF", "BG", "FG"):
                arr = data[context + "_AB" if k == "AB" else tag + "_" + k]
                a, b = arr[:, h], arr[:, h + 3]
                g[k] = dict(
                    both=int((a * b).sum()),
                    harm=int((a > b).sum()),
                    repair=int((a < b).sum()),
                )
    w = detail["phase"]["W"]
    main = {}
    for ctx in CONTEXTS:
        g = w[ctx + "_rank"]
        main[ctx + "_joint_loss"] = g["loss"]["ci"]
        main[ctx + "_interaction"] = g["interaction"]
    main["gap_loss_change"] = detail["blur"]["W"]["gap_rank"]["loss_change"]
    return main, detail


def score(out):
    assert not (out / "summary.json").exists() and not (out / "answers.csv").exists()
    pages = verify(out)
    idx = ledger(out, EXPECTED)
    rows = []
    meta = []
    answers = []
    with (out / "choices.jsonl").open() as stream:
        for i, p in enumerate(pages):
            ab = {p["cells"][k] for k in "AB"}
            for h in range(3):
                for j in range(2):
                    c = json.loads(next(stream))
                    assert (c["page"], c["phase"], c["dy"]) == (i, h, j)
                    opts = plan(p, c["masked"], c["clean"])
                    assert opts == c["selections"]
                    if not h and not j:
                        masked = c["masked"]
                    assert c["masked"] == masked
                    top = set(opts["top"])

                    def coverage(t):
                        edits = set(p["edits"][str(t)])
                        return 2 if edits <= top else int(bool(edits & top))

                    meta.append(
                        dict(
                            page=i,
                            h=h,
                            j=j,
                            ab=len(ab & top),
                            covered=[coverage(h), coverage(h + 3)],
                            top_match=[
                                k
                                for k, v in opts.items()
                                if k.startswith("free_") and v == opts["top"]
                            ],
                        )
                    )
            for h in range(6):
                for j, gold in enumerate(p["values"]):
                    result = {}
                    for a in [*opts, "vz", "full", "rres", "question118"]:
                        r = idx.pop((i, h, j, a))
                        assert r["question"] == p["questions"][0]
                        ans = r["prediction"]
                        hit = int(correct(ans, [gold]))
                        result[a] = hit
                        rows.append(
                            dict(
                                page=i,
                                target=h,
                                dy=j,
                                arm=a,
                                gold=gold,
                                answer=ans,
                                hit=hit,
                                truncated=int(r["truncated"]),
                            )
                        )
                    assert all(
                        result[k] == result["top"]
                        for k in meta[i * 6 + 2 * (h % 3) + j]["top_match"]
                    )
                    answers.append(result)
        assert not stream.read().strip()
    assert not idx and len(rows) == EXPECTED
    main, detail = analyze(pages, answers, meta)
    detail["caps"] = sum(r["truncated"] for r in rows)
    save(out / "cases.json", meta)
    source = Path(__file__).resolve()
    shutil.copyfile(source, out / source.name)
    finish(out, rows, main, detail)
    s = load(out / "summary.json")
    for name in ("cases.json", "choices.jsonl", source.name):
        s["sha256"][name] = digest(out / name)
    save(out / "summary.json", s)
    print(main, detail["caps"])


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
