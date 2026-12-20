"""Parent-paired effects of digit motion, context motion and retained neighbours."""

from pathlib import Path
import sys
import shutil
import json
import numpy as np
from locked_neighbors import N, SEED, EXPECTED, COMB, TRIO, plan
from neighbor_pairs import REF
from study import verify, ledger, save, load, correct, digest, finish

PHASES = ("O", "N", "W", "Nstar", "Wstar")


def analyze(pages, records):
    assert [(r["page"], r["phase"], r["edit"]) for r in records] == [
        (i, h, e) for i in range(N) for h in range(5) for e in "fl"
    ]
    rng = np.random.default_rng(SEED)
    blocks = np.array([p["block"] for p in pages])
    draws = np.hstack(
        [rng.choice(np.flatnonzero(blocks == k), (10000, 16)) for k in range(16)]
    )

    def paired(a, b, mask=None):
        mask = np.ones(N, dtype=bool) if mask is None else mask.astype(bool)
        delta = (a.astype(float) - b) * mask
        denom = mask[draws].sum(1)
        boot = delta[draws].sum(1)[denom > 0] / denom[denom > 0]
        return dict(
            n=int(mask.sum()),
            left=int(a[mask].sum()),
            right=int(b[mask].sum()),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            ci=[float(delta[mask].mean()), *np.percentile(boot, [2.5, 97.5]).tolist()]
            if len(boot)
            else None,
        )

    def col(h, e, pair, k):
        return np.array(
            [r["pairs"][pair][k] for r in records[2 * h + int(e == "l") :: 10]]
        )

    def contrast(a, b):
        (h, e, c, _), (j, t, d, _) = a, b
        x, y = col(*a), col(*b)
        ok = col(h, e, c, "both") & col(j, t, d, "both")
        return dict(all=paired(x, y), common=paired(x, y, ok))

    detail = dict(phase={}, changes={}, partners={}, refs={}, controls={})
    for h, label in enumerate(PHASES):
        phase = detail["phase"][label] = {}
        for ei, e in enumerate("fl"):
            subset = records[2 * h + ei :: 10]
            phase[e] = {
                c: {
                    k: int(col(h, e, c, k).sum())
                    for k in subset[0]["pairs"][c]
                    if k != "correct"
                }
                for c in subset[0]["pairs"]
            }
            if h < 3:
                detail["controls"][label + e] = {
                    k: sum(r["positive"][k] for r in subset)
                    for k in ("strict", "both", "sham", "hits")
                }
            key = "one" if e == "f" else "two"
            detail["changes"][label + "_vs_sham_" + e] = contrast(
                (h, e, "BC", key), (h, e, "BC", "sham")
            )
        if h < 3:
            detail["refs"][label] = {
                a: [
                    sum(r["refs"][a][j] for r in records[2 * h :: 10]) for j in range(3)
                ]
                for a in REF
            }
        a = col(h, "f", "AC", "one")
        b = col(h, "f", "BC", "one")
        joint = col(h, "f", "AB", "strict")
        held = col(h, "f", "AB", "one_stay") & col(h, "f", "AB", "two_stay")
        rigid = joint & held & a & b
        reverse = (
            col(h, "f", "AB", "one")
            & col(h, "f", "AB", "two")
            & col(h, "f", "AC", "one_stay")
            & col(h, "f", "BC", "one_stay")
        )
        detail["partners"][label] = dict(
            A=contrast((h, "f", "AC", "one"), (h, "f", "AB", "one")),
            B=contrast((h, "f", "BC", "one"), (h, "f", "AB", "two")),
            strict_pages=np.flatnonzero(rigid).tolist(),
            reverse_pages=np.flatnonzero(reverse).tolist(),
            joint_and_held=int((joint & held).sum()),
            joint_only=int(
                (
                    joint
                    & (1 - col(h, "f", "AB", "one"))
                    & (1 - col(h, "f", "AB", "two"))
                ).sum()
            ),
        )
    for j, k in ((1, 0), (2, 0), (2, 1), (3, 0), (4, 0), (4, 3), (1, 3), (2, 4)):
        for e, v in (("f", "one"), ("l", "two")):
            for metric in (v, "strict"):
                name = f"{PHASES[j]}_minus_{PHASES[k]}_{e}_{metric}"
                detail["changes"][name] = contrast(
                    (j, e, "BC", metric), (k, e, "BC", metric)
                )
    main = {
        k: detail["changes"][k]["all"]["ci"]
        for k in (
            "N_minus_O_f_one",
            "W_minus_O_f_one",
            "W_minus_N_f_one",
            "Nstar_minus_O_f_one",
            "Wstar_minus_O_f_one",
        )
    }
    for c in "AB":
        main["W_partner_" + c] = detail["partners"]["W"][c]["all"]["ci"]
    return main, detail


def score(out):
    assert not (out / "summary.json").exists() and not (out / "answers.csv").exists()
    pages = verify(out)
    idx = ledger(out, EXPECTED)
    cs = [json.loads(r) for r in (out / "choices.jsonl").read_text().splitlines()]
    assert len(cs) == N
    rows = []
    records = []
    dosis = []
    for i, p in enumerate(pages):
        c = cs[i]
        assert c["page"] == i
        assert plan(p, c["importance"]) == c["plan"]
        for h in range(5):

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

            refs = (
                {
                    a: [read(a, j, x)["hit"] for j, x in enumerate(p["values"])]
                    for a in REF
                }
                if h < 3
                else {}
            )
            for e, tag in enumerate(("f", "l")):
                vals = [p["values"][0], p["values"][e + 1]]
                rec = dict(
                    page=i,
                    phase=h,
                    edit=tag,
                    changes=len(p["edits"][h if h < 3 else h - 2][tag]),
                    refs=refs,
                    pairs={},
                )
                for code in (*COMB, "positive") if h < 3 else TRIO:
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
                        result.update(
                            one=strict[2],
                            two=strict[3],
                            one_stay=int(dual and all(r["hit"] for r in tests[3])),
                            two_stay=int(dual and all(r["hit"] for r in tests[4])),
                        )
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
