"""Paired tests for protection, agreement and third-value readout."""

import json
from pathlib import Path
import sys
import shutil
import numpy as np
from study import verify, ledger, finish, save, load, correct, digest
from partner_evidence import N, EXPECTED, SEED, A_STATES, B_STATES, plan

PHASES = ("O", "N", "W", "Nstar", "Wstar")
REF = ("full", "rres", "question118", "vz")


def analyze(pages, cases):
    blocks = np.array([p["block"] for p in pages])
    rng = np.random.default_rng(SEED)
    draws = np.hstack(
        [rng.choice(np.flatnonzero(blocks == k), (10000, 16)) for k in range(16)]
    )

    def effect(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        assert x.shape == y.shape and len(x) == N
        diff = x - y
        parent = diff.reshape(N, -1).mean(1)
        return dict(
            n=x.size,
            left=int(x.sum()),
            right=int(y.sum()),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            ci=[
                float(parent.mean()),
                *np.percentile(parent[draws].mean(1), [2.5, 97.5]).tolist(),
            ],
        )

    detail = {}
    for h, phase in enumerate(PHASES):
        subset = cases[h::5]
        assert [r["page"] for r in subset] == list(range(N)) and all(
            r["phase"] == h for r in subset
        )

        def hit(a, b, c):
            return np.array([r["outputs"][a + b] for r in subset]) == c

        both = hit("R", "R", "R").all(1)
        d = detail[phase] = dict(
            baseline=int(both.sum()), states={}, contrasts={}, third={}, counts={}
        )
        t, keep, follow = {}, {}, {}
        for a in A_STATES:
            clean = hit(a, "R", "R").all(1)
            follow[a] = both & hit(a, "D", "D").all(1)
            keep[a] = both & hit(a, "D", "R").all(1)
            t[a] = clean & follow[a]
            d["states"][a] = dict(
                clean=int(clean.sum()),
                clean_hits=int(hit(a, "R", "R").sum()),
                both_clean=int((clean & both).sum()),
                t=int(t[a].sum()),
                follow=int(follow[a].sum()),
                keep=int(keep[a].sum()),
                sham=int((clean & both & hit(a, "S", "D").all(1)).sum()),
            )
            for b in B_STATES:
                d["counts"][a + b] = {v: int(hit(a, b, v).sum()) for v in "RDUV?"}
                assert sum(d["counts"][a + b].values()) == N * 2
        c = d["contrasts"]
        for a in "RLH":
            c["T_M_" + a] = effect(t["M"], t[a])
        c["keep_R_M"] = effect(keep["R"], keep["M"])
        c["follow_M_R"] = effect(follow["M"], follow["R"])
        c["clean_R_M"] = effect(hit("R", "R", "R"), hit("M", "R", "R"))
        for a in "RS":
            c["follow_D_" + a] = effect(follow["D"], follow[a])
        for b in B_STATES:
            own = np.stack([hit(a, b, a) for a in "UV"], axis=2)
            cross = np.stack([hit("U", b, "V"), hit("V", b, "U")], axis=2)
            dual = own.all(2)
            d["third"][b] = dict(
                match=effect(own, cross),
                dual=int(dual.sum()),
                cross_dual=int(cross.all(2).sum()),
                either=np.flatnonzero(dual.any(1)).tolist(),
                both=np.flatnonzero(dual.all(1)).tolist(),
            )
        d["release_pages"] = np.flatnonzero(keep["R"] & t["M"]).tolist()
        d["protected_joint"] = np.flatnonzero(
            keep["R"] & t["M"] & follow["D"] & ~t["H"] & ~t["L"]
        ).tolist()
        if h < 3:
            d["refs"] = {a: sum(sum(r["refs"][a]) for r in subset) for a in REF}
            d["controls"] = {
                k: sum(r["controls"][k] for r in subset)
                for k in ("both", "swap", "sham")
            }
    w = detail["W"]
    main = {
        k: w["contrasts"][k]["ci"]
        for k in ("T_M_R", "T_M_L", "T_M_H", "keep_R_M", "follow_D_R", "follow_D_S")
    }
    main["third_M"] = w["third"]["M"]["match"]["ci"]
    return main, detail


def score(out):
    assert not (out / "summary.json").exists() and not (out / "answers.csv").exists()
    pages = verify(out)
    idx = ledger(out, EXPECTED)
    choices = list(map(json.loads, (out / "choices.jsonl").read_text().splitlines()))
    assert len(choices) == len(pages) == N
    cases = []
    rows = []
    doses = []
    for i, p in enumerate(pages):
        rec = choices[i]
        assert rec["page"] == i and plan(p, rec["importance"]) == rec["plan"]
        x, y, u, v = p["values"]
        for h in range(5):

            def read(a, j):
                r = idx.pop((i, h, j, a))
                assert r["question"] == p["questions"][0]
                gold, donor = (x, y) if j == 0 else (y, x)
                answer = r["prediction"]
                matches = [
                    key
                    for key, val in zip("RDUV", (gold, donor, u, v))
                    if correct(answer, [val])
                ]
                assert len(matches) <= 1
                label = matches[0] if matches else "?"
                row = dict(
                    page=i,
                    target=h,
                    dy=j,
                    arm=a,
                    answer=answer,
                    gold=gold,
                    donor=donor,
                    u=u,
                    v=v,
                    hit=int(label == "R"),
                    follow=int(label == "D"),
                    label=label,
                    truncated=int(r["truncated"]),
                )
                rows.append(row)
                doses.extend(abs(b - a) / a for a, b in r.get("dose", []) if a)
                return label

            case = dict(
                page=i,
                phase=h,
                outputs={
                    a + b: [read(f"a{a}_b{b}", j) for j in (0, 1)]
                    for a in A_STATES
                    for b in B_STATES
                },
            )
            if h < 3:
                case["refs"] = {
                    k: [int(read(k, j) == "R") for j in (0, 1)] for k in REF
                }
                acts = [
                    [read(k, j) for j in (0, 1)]
                    for k in ("direct", "direct_swap", "direct_sham")
                ]
                dual = acts[0] == ["R", "R"]
                case["controls"] = dict(
                    both=int(dual),
                    swap=int(dual and acts[1] == ["D", "D"]),
                    sham=int(dual and acts[2] == ["D", "D"]),
                )
            cases.append(case)
    assert len(rows) == EXPECTED and not idx
    main, detail = analyze(pages, cases)
    detail["caps"] = sum(r["truncated"] for r in rows)
    detail["dose_error"] = [float(np.median(doses)), float(max(doses))]
    save(out / "cases.json", cases)
    source = Path(__file__).resolve()
    shutil.copyfile(source, out / source.name)
    finish(out, rows, main, detail)
    s = load(out / "summary.json")
    for name in ("choices.jsonl", "cases.json", source.name):
        s["sha256"][name] = digest(out / name)
    save(out / "summary.json", s)
    print(main, detail["caps"])


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
