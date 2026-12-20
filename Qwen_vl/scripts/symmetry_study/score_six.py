"""Score six exhaustive choices. All bootstrap rows resample the source pages."""

from pathlib import Path
import json
import sys
import shutil
import numpy as np
from neighbor_pairs import N, COMB, REF, SEED, EXPECTED, plan
from study import load, save, verify, ledger, correct, digest, finish


def analyze(pages, records):
    # One item per parent, then phase, then edited end.
    rng = np.random.default_rng(SEED)
    blocks = np.array([p["block"] for p in pages])
    draws = np.hstack(
        [rng.choice(np.flatnonzero(blocks == k), (10000, 16)) for k in range(16)]
    )

    def interval(x):
        x = np.asarray(x, dtype=float).reshape(N, -1).mean(1)
        return [float(x.mean()), *np.percentile(x[draws].mean(1), [2.5, 97.5]).tolist()]

    def report(x, y):
        d = np.asarray(x, float) - np.asarray(y, float)
        parent = d.reshape(N, -1).mean(1)
        return dict(
            ci=interval(d),
            wins=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            pages=[int((parent > 0).sum()), int((parent < 0).sum())],
        )

    assert len(records) == N * 4
    assert [(r["page"], r["phase"], r["edit"]) for r in records] == [
        (i, h, e) for i in range(N) for h in (0, 1) for e in ("f", "l")
    ]
    data = {
        m: np.array(
            [[r["pairs"][a][m] for a in COMB] for r in records], dtype=int
        ).reshape(N, 2, 2, 6)
        for m in ("hits", "both", "strict", "stay", "sham", "one", "two", "single")
    }

    def sum_info(group):
        return {key: int(x.sum()) for key, x in group.items()}

    def select(pairs):
        ix = np.array([COMB.index(a) for a in pairs]).reshape(N, 2, 2, 1)
        return {k: np.take_along_axis(x, ix, axis=3)[..., 0] for k, x in data.items()}

    def groups(xs, side=slice(None)):
        return {
            name: sum_info({k: v[:, side, j] for k, v in xs.items()})
            for j, name in enumerate(("first", "last"))
        }

    methods = {m: select([r[m] for r in records]) for m in ("own", "other")}
    methods.update({a: select([a] * len(records)) for a in COMB})
    detail = {
        "methods": {m: groups(v) for m, v in methods.items()},
        "phase": {},
        "contrasts": {},
    }
    main = {}
    incl = np.array(["C" in a for a in COMB])

    def avg(k, mask):
        return data[k][..., mask].mean(-1)

    plus = avg("strict", incl)
    minus = avg("strict", ~incl)
    c_only = np.stack(
        [
            data["one" if a[0] == "C" else "two"][..., j]
            for j, a in enumerate(COMB)
            if "C" in a
        ],
        -1,
    )
    mate = np.stack(
        [
            data["one" if a[0] != "C" else "two"][..., j]
            for j, a in enumerate(COMB)
            if "C" in a
        ],
        -1,
    )
    for h in (0, 1):
        section = dict(methods={k: groups(v, h) for k, v in methods.items()})
        for j, tag in enumerate(("first", "last")):
            x, y = plus[:, h, j], minus[:, h, j]
            section[tag] = dict(
                include={k: int(v[:, h, j, incl].sum()) for k, v in data.items()},
                exclude={k: int(v[:, h, j, ~incl].sum()) for k, v in data.items()},
                corner=report(x, y),
                vs_sham=report(x, avg("sham", incl)[:, h, j]),
                c_only=int(c_only[:, h, j].sum()),
                mate=int(mate[:, h, j].sum()),
                single_effect=report(c_only[:, h, j], mate[:, h, j]),
                hit_effect=report(
                    avg("hits", incl)[:, h, j] / 2, avg("hits", ~incl)[:, h, j] / 2
                ),
            )
            if j == 1:
                main["last_corner_phase" + str(h)] = section[tag]["corner"]["ci"]
        detail["phase"][str(h)] = section
    diff = plus - minus
    detail["end_interaction"] = report(diff[:, :, 1], diff[:, :, 0])
    detail["phase_interaction"] = report(diff[:, 1, 1], diff[:, 0, 1])
    for alt in ("other", "BC"):
        for j, tag in enumerate(("first", "last")):
            x, y = methods["own"], methods[alt]
            for k in ("strict", "hit", "both"):
                if k == "hit":

                    def hits(method):
                        return np.asarray(
                            [
                                r["pairs"][r.get(method, method)]["correct"]
                                for r in records
                            ]
                        ).reshape(N, 2, 2, 2)[:, :, j, :]

                    a, b = hits("own"), hits(alt)
                else:
                    a, b = x[k][:, :, j], y[k][:, :, j]
                name = tag + "_own_vs_" + alt + "_" + k
                d = report(a, b)
                if j == 1 and k != "both":
                    main[name] = d["ci"]
                d["each_phase"] = [report(a[:, h], b[:, h]) for h in (0, 1)]
                detail["contrasts"][name] = d
            common = x["both"][:, :, j] * y["both"][:, :, j]
            detail["contrasts"][tag + "_common_" + alt] = [
                int(common.sum()),
                int((common * x["strict"][:, :, j]).sum()),
                int((common * y["strict"][:, :, j]).sum()),
            ]
    detail["coverage"] = {}
    for j, tag in enumerate(("first", "last")):
        detail["coverage"][tag] = dict(
            any_strict=int(data["strict"][:, :, j].max(2).sum()),
            any_both=int(data["both"][:, :, j].max(2).sum()),
            same=sum(r["own"] == r["other"] for r in records if r["edit"] == tag[0]),
            own_C=sum("C" in r["own"] for r in records if r["edit"] == tag[0]),
            other_C=sum("C" in r["other"] for r in records if r["edit"] == tag[0]),
        )
    changed = np.array([r["changes"] for r in records]).reshape(N, 2, 2)
    detail["changed_counts"] = {}
    for n in sorted(set(changed[:, 1, 1])):
        m = changed[:, 1, 1] == n
        detail["changed_counts"][str(n)] = {
            "n": int(m.sum()),
            "before_after": [
                [int(data["strict"][m, h, 1, :][:, a].sum()) for a in (incl, ~incl)]
                for h in (0, 1)
            ],
        }
    detail["controls"] = {
        m: int(sum(r["positive"][m] for r in records))
        for m in ("strict", "both", "sham", "hits")
    }
    detail["refs"] = {
        a: [sum(r["refs"][a][k] for r in records if r["edit"] == "f") for k in range(3)]
        for a in REF
    }
    return main, detail


def score(out):
    assert not (out / "summary.json").exists() and not (out / "answers.csv").exists()
    pages = verify(out)
    idx = ledger(out, EXPECTED)
    cs = [json.loads(r) for r in (out / "choices.jsonl").read_text().splitlines()]
    assert len(cs) == 2 * N
    rows = []
    records = []
    dosis = []
    for i, p in enumerate(pages):
        for h in (0, 1):
            c = cs[2 * i + h]
            assert (i, h) == (c["page"], c["phase"])
            s = np.array(c["scores"])
            z = plan(p, h, c["importance"], s[:2] / s[2])
            assert z == c["plan"]

            def read(a, j, gold, donor=""):
                r = idx[i, h, j, a]
                assert r["question"] == p["questions"][0]
                ans = r["prediction"]
                row = dict(
                    page=i,
                    target=h,
                    dy=j,
                    arm=a,
                    answer=ans,
                    gold=gold,
                    donor=donor,
                    hit=int(correct(ans, [gold])),
                    follow=int(bool(donor) and correct(ans, [donor])),
                    literal=int(ans == gold),
                    truncated=int(r["truncated"]),
                )
                if "dose" in r:
                    dosis.extend(abs(x - y) / x for x, y in r["dose"] if x)
                rows.append(row)
                return row

            refs = {
                a: [read(a, j, x)["hit"] for j, x in enumerate(p["values"])]
                for a in REF
            }
            for e, tag in enumerate(("f", "l")):
                vals = [p["values"][0], p["values"][e + 1]]
                rec = dict(
                    page=i,
                    phase=h,
                    edit=tag,
                    changes=len(p["edits"][h][tag]),
                    own=z["own"],
                    other=z["other"],
                    refs=refs,
                    pairs={},
                )
                for code in (*COMB, "positive"):
                    base = tag + "_" + code
                    types = ["", "_swap", "_sham"] + (
                        [] if code == "positive" else ["_" + k for k in code]
                    )
                    tests = [
                        [read(base + k, b, vals[b], vals[1 - b]) for b in (0, 1)]
                        for k in types
                    ]
                    hit = [r["hit"] for r in tests[0]]
                    dual = int(all(hit))
                    strict = [
                        int(dual and all(r["follow"] for r in w)) for w in tests[1:]
                    ]
                    result = dict(
                        correct=hit,
                        hits=sum(hit),
                        both=dual,
                        strict=strict[0],
                        sham=strict[1],
                        stay=int(dual and all(r["hit"] for r in tests[1])),
                        single=sum(x * y["follow"] for x, y in zip(hit, tests[1])),
                    )
                    if code == "positive":
                        rec["positive"] = result
                    else:
                        result.update(one=strict[2], two=strict[3])
                        rec["pairs"][code] = result
                records.append(rec)
    assert len(rows) == EXPECTED
    main, detail = analyze(pages, records)
    detail["caps"] = sum(r["truncated"] for r in rows)
    detail["dose_relative_error"] = [float(np.median(dosis)), float(max(dosis))]
    save(out / "cases.json", records)
    source = Path(__file__).resolve()
    shutil.copyfile(source, out / source.name)
    finish(out, rows, main, detail)
    summary = load(out / "summary.json")
    for f in ("cases.json", "choices.jsonl", source.name):
        summary["sha256"][f] = digest(out / f)
    save(out / "summary.json", summary)
    print(main, detail["controls"], detail["refs"])


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
