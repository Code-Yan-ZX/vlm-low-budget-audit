"""Score predeclared contrasts on new pages only, with an isolated replay report."""

import json
from pathlib import Path
import shutil
import sys
import math
import numpy as np
from strokes import SEED, targets, plan, LEVELS, METHODS, REF
from study import verify, ledger, digest, load, finish, intervals, save, correct


def score(out):
    assert not (out / "answers.csv").exists() and not (out / "summary.json").exists()
    pages = verify(out)
    idx = ledger(out, 3440)
    prior = load(out / "prior.json")
    assert digest(out / "prior.json") == load(out / "freeze.json")["prior_sha256"]
    choices = [
        json.loads(line) for line in (out / "choices.jsonl").read_text().splitlines()
    ]
    assert len(choices) == 34
    rows = []
    cases = []
    replays = []
    arms = [lev + "_" + k for lev in LEVELS for k in METHODS] + [
        "direct_swap",
        "direct_sham",
        *REF,
    ]
    agrees = matches = 0
    errors = []
    for i, p in enumerate(pages):
        c = choices[i]
        assert i == c["page"]
        for t in targets(p):
            z = c["plans"][str(t)]
            assert z == plan(p, t, c["imp"], c["score"])
            vals = [p["orig"][t], p["alt"][t]]

            def record(a):
                return [idx[i, t, j, a] for j in range(2)]

            def pair(a):
                return [r["prediction"] for r in record(a)]

            def hits(a, rev=False):
                return np.array(
                    [
                        int(correct(v, [vals[j ^ int(rev)]]))
                        for j, v in enumerate(pair(a))
                    ]
                )

            def margin(a):
                return np.array(
                    [
                        r["xy_logits"][1 - j] - r["xy_logits"][j]
                        for j, r in enumerate(record(a))
                    ]
                )

            replay = []
            if i < 2:
                replay = ["replay", "replay_swap"]
                old = prior[i]
                assert z["q"] == old["q"] and z["cores"][z["original"]] == old["thin"]
                replays.append(
                    [
                        record(r["arm"].replace("thin", "replay"))[r["dy"]]["tokens"]
                        == r["tokens"]
                        for r in old["predictions"]
                    ]
                )
            for a in arms + replay:
                for j, r in enumerate(record(a)):
                    assert r["question"] == p["questions"][t]
                    if "xy_logits" in r:
                        assert (
                            len(r["prefix"]) == p["digit"][t]
                            and len(r["xy_logits"]) == 2
                        )
                        if r["prefix_agrees"] and len(r["tokens"]) > len(r["prefix"]):
                            agrees += 1
                            matches += int(
                                r["forced_top"] == r["tokens"][len(r["prefix"])]
                            )
                        if a.endswith("sham"):
                            errors.extend(abs(u - v) / u for u, v in r["dose"] if u)
                    rows.append(
                        dict(
                            page=i,
                            target=t,
                            dy=j,
                            arm=a,
                            seen=int(i < 2),
                            answer=r["prediction"],
                            gold=vals[j],
                            donor=vals[1 - j],
                            hit=int(hits(a)[j]),
                            follow=int(hits(a, True)[j]),
                            truncated=int(r["truncated"]),
                            donor_margin=float(margin(a)[j])
                            if "xy_logits" in r
                            else "",
                        )
                    )
            item = dict(
                page=i,
                target=t,
                digit=p["digit"][t],
                original=z["original"],
                name=p["names"][p["slots"][t]],
                values=vals,
                ref={a: hits(a).tolist() for a in REF},
                groups={},
            )
            for base in [
                lev + "_" + method for lev in LEVELS for method in ("q", "r")
            ] + ["direct"]:
                src = "both_q" if base == "direct" else base
                swap = base + "_swap"
                h = hits(src)
                dual = int(h.prod())
                follow = hits(swap, True)
                trial = dict(
                    hits=h.tolist(),
                    both=dual,
                    strict=dual * int(follow.prod()),
                    stay=dual * int(hits(swap).prod()),
                    responses=pair(src) + pair(swap),
                    single=int((follow * h).sum()),
                    move=float((margin(swap) - margin(src)).mean()),
                    start=float(-margin(src).mean()),
                )
                if not base.endswith("_r"):
                    sham = base + "_sham"
                    trial.update(
                        sham=dual * int(hits(sham, True).prod()),
                        noise=float((margin(sham) - margin(src)).mean()),
                    )
                item["groups"][base] = trial
            cases.append(item)
    assert len(rows) == len(idx) and len(cases) == 66
    ci = intervals(pages[2:], SEED)
    new = cases[2:]

    def v(a, k):
        return np.array([item["groups"][a][k] for item in new])

    def primary(k):
        return (v("upper_q", k) + v("lower_q", k)) / 2

    def compare(x, y):
        d = x - y
        means = d.reshape(32, -1).mean(1)
        w = int((means > 0).sum())
        loss = int((means < 0).sum())
        p = min(
            1.0,
            2
            * sum(math.comb(w + loss, k) for k in range(min(w, loss) + 1))
            / 2 ** (w + loss),
        )
        return dict(
            wins=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            pages=[w, loss],
            p=p,
            ci=ci(d),
        )

    contrasts = {}
    stats = {}
    for key, op in (
        ("half_minus_none", v("none_q", "strict")),
        ("half_minus_both", v("both_q", "strict")),
        ("half_minus_sham", primary("sham")),
    ):
        stats[key] = compare(primary("strict"), op)
        contrasts[key] = stats[key]["ci"]
    groups = {}
    first = np.array([x["digit"] == 0 for x in new])
    for a, g in new[0]["groups"].items():
        info = {
            k: int(v(a, k).sum())
            for k in ("hits", "both", "strict", "stay", "single", "sham")
            if k in g
        }
        info["ids"] = [
            [x["page"], x["target"]] for x in new if x["groups"][a]["strict"]
        ]
        info["move"] = ci(v(a, "move"))
        info["start"] = ci(v(a, "start"))
        info["by_digit"] = [ci(v(a, "move"), m) for m in (first, ~first)]
        if "sham" in g:
            info["noise"] = ci(v(a, "noise"))
            info["vs_noise"] = compare(v(a, "move"), v(a, "noise"))
        groups[a] = info
    for level in LEVELS:
        q = level + "_q"
        for k in ("strict", "hits", "move"):
            stats[q + "_vs_rest_" + k] = compare(v(q, k), v(level + "_r", k))
            for anchor in ("none_q", "both_q"):
                if anchor != q:
                    stats[q + "_vs_" + anchor + "_" + k] = compare(
                        v(q, k), v(anchor, k)
                    )
    refs = {a: np.array([x["ref"][a] for x in new]) for a in REF}
    for a in ("rres", "question118"):
        for b in LEVELS:
            stats[b + "_vs_" + a] = compare(v(b + "_q", "hits"), refs[a])
    details = dict(
        replay=replays,
        seen=cases[:2],
        groups=groups,
        paired=stats,
        refs={a: int(y.sum()) for a, y in refs.items()},
        logit_top=[matches, agrees],
        dose_error=[float(np.median(errors)), float(max(errors))],
        caps=sum(r["truncated"] for r in rows),
    )
    save(out / "cases.json", cases)
    source = Path(__file__).resolve()
    shutil.copyfile(source, out / source.name)
    finish(out, rows, contrasts, details)
    summary = load(out / "summary.json")
    for f in ("cases.json", "prior.json", "choices.jsonl", source.name):
        summary["sha256"][f] = digest(out / f)
    save(out / "summary.json", summary)
    print("contrasts", contrasts, "replays", replays, "refs", details["refs"])


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
