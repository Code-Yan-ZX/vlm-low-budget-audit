"""Reconstruct the matched intervention from sealed inputs, position scores and answers."""

from collections import Counter
from pathlib import Path
import json
import shutil
import sys
import numpy as np

from matched import SEED, GROUPS, PLAIN, check, changed, plan
from study import correct, digest, finish, intervals, ledger, load, save


def score(out):
    pages = check(out)
    idx = ledger(out, 2176)
    choices = list(map(json.loads, (out / "choices.jsonl").read_text().splitlines()))
    assert [r["page"] for r in choices] == list(range(32))
    arms = (*PLAIN, "vz", *(a + s for a in GROUPS for s in ("", "_sham", "_swap")))
    rows = []
    policies = []
    norm_errors = []
    for i, p in enumerate(pages):
        c = choices[i]
        for t, slot in enumerate(p["slots"]):
            values = [p["numbers"][slot], p["edits"][t]["gold"]]
            edits = changed(out, p, t)
            policy = plan(p, t, c["pair"], c["imp"], c["scores"], edits)
            assert policy == c["policies"][t]
            policies.append(policy)
            if policy["width"] in (10, 20):
                assert policy["geometry"]["own"] == policy["geometry"]["match"]
                assert max(policy["gaps"]) <= policy["width"] / 100
            for j in (0, 1):
                for a in arms if j else (*arms, "own_unrelated", "match_unrelated"):
                    r = idx[2 * i + j, t, 0, a]
                    assert r["question"] == p["questions"][t] and (
                        r["parent"],
                        r["version"],
                    ) == (i, j)
                    if a == "vz":
                        assert r["policy"] == policy
                        if not j:
                            assert (
                                np.array(r["norms"]).shape == (4, 1024)
                                and np.isfinite(r["norms"]).all()
                            )
                    if a.endswith("_sham"):
                        doses = np.array(r["doses"])
                        assert doses.shape == (4, 2) and np.isfinite(doses).all()
                        norm_errors.extend(
                            (
                                abs(doses[:, 0] - doses[:, 1])
                                / np.maximum(1e-12, doses[:, 0])
                            ).tolist()
                        )
                    pred = r["prediction"]
                    rows.append(
                        dict(
                            page=2 * i + j,
                            parent=i,
                            target=t,
                            dy=0,
                            arm=a,
                            answer=pred,
                            gold=values[j],
                            donor=values[1 - j],
                            hit=int(correct(pred, [values[j]])),
                            follow=int(correct(pred, [values[1 - j]])),
                            exact=int(pred == values[j]),
                            literal_follow=int(pred == values[1 - j]),
                            truncated=int(r["truncated"]),
                            width=policy["width"],
                            input_same=r.get("input_same", ""),
                        )
                    )
    assert len(rows) == len(idx)
    ci = intervals(pages, SEED)
    mask = np.array([p["width"] in (10, 20) for p in policies])
    tight = np.array([p["width"] == 10 for p in policies])
    positive = np.array([p["ndirect"] > 0 for p in policies])
    near = np.array([min(d[0] for d in p["geometry"]["own"]) == 1 for p in policies])

    def field(a, k="hit"):
        return np.array([r[k] for r in rows if r["arm"] == a], dtype=int).reshape(
            64, -1
        )

    both = {a: field(a).prod(1) for a in (*GROUPS, "vz", *PLAIN)}
    strict = {a: both[a] * field(a + "_swap", "follow").prod(1) for a in GROUPS}
    sham = {a: both[a] * field(a + "_sham", "follow").prod(1) for a in GROUPS}
    point = {}
    details = {
        "widths": dict(Counter(str(p["width"]) for p in policies)),
        "relative_norm_error_median_max": [
            float(np.median(norm_errors)),
            max(norm_errors),
        ],
    }
    for a in GROUPS:
        literal = field(a, "exact").prod(1) * field(a + "_swap", "literal_follow").prod(
            1
        )
        details[a + "_literal_strict"] = int(literal.sum())
        details[a + "_strict_ids"] = [
            list(divmod(int(q), 2)) for q in np.where(strict[a])[0]
        ]

    def compare(x, y, m):
        diff = x - y
        assert x.shape == y.shape
        if diff.ndim == 2:
            m = np.repeat(m[:, None], 2, axis=1)
        return [int((diff[m] > 0).sum()), int((diff[m] < 0).sum()), ci(diff, m)]

    for tag, m in [
        ("all", np.ones(64, bool)),
        ("main", mask),
        ("tight", tight),
        ("positive", positive),
        ("near_main", near & mask),
        ("adjacent_rows", np.arange(64) < 32),
        ("across_columns", np.arange(64) >= 32),
    ]:
        info = dict(n=int(m.sum()), parents=int(m.reshape(32, 2).any(1).sum()))
        for a, b in both.items():
            info[a] = dict(hits=int(field(a)[m].sum()), both=int(b[m].sum()))
            if a in GROUPS:
                info[a].update(
                    strict=int(strict[a][m].sum()),
                    sham=int(sham[a][m].sum()),
                    acquired=int((m & (b == 1) & (both["vz"] == 0)).sum()),
                    acquired_strict=int(
                        (m & (strict[a] == 1) & (both["vz"] == 0)).sum()
                    ),
                    lost=int((m & (b == 0) & (both["vz"] == 1)).sum()),
                )
        for b in ["match", "other"]:
            common = m & (both["own"] == 1) & (both[b] == 1)
            info["common_" + b] = [
                int(common.sum()),
                int(strict["own"][common].sum()),
                int(strict[b][common].sum()),
            ]
            for endpoint, series in [
                ("strict", strict),
                ("both", both),
                ("hit", {k: field(k) for k in ("own", b)}),
            ]:
                point[tag + "_own_minus_" + b + "_" + endpoint] = compare(
                    series["own"], series[b], m
                )
        for a in GROUPS:
            point[tag + "_" + a + "_vs_sham"] = compare(strict[a], sham[a], m)
        for a in ("own", "match"):
            valid = m & field(a + "_unrelated", "input_same")[:, 0].astype(bool)
            info[a]["irrelevant"] = [
                int(valid.sum()),
                int((field(a)[:, 0] * valid).sum()),
                int(
                    np.sum(
                        valid
                        & (field(a)[:, 0] == 1)
                        & (field(a + "_unrelated")[:, 0] == 0)
                    )
                ),
                int(
                    np.sum(
                        valid
                        & (field(a)[:, 0] == 1)
                        & (field(a + "_unrelated", "follow")[:, 0] == 1)
                    )
                ),
            ]
        details[tag] = info
    details["paired"] = point
    finish(
        out, rows, {k: v[2] for k, v in point.items() if k.startswith("main_")}, details
    )
    summary = load(out / "summary.json")
    path = Path(__file__).resolve()
    if not (out / path.name).exists():
        shutil.copyfile(path, out / path.name)
    assert digest(out / path.name) == digest(path)
    for name in ("choices.jsonl", path.name):
        summary["sha256"][name] = digest(out / name)
    save(out / "summary.json", summary)
    print(json.dumps(details, indent=1))
    for k, v in point.items():
        if k.startswith(
            (
                "main_",
                "tight_own_minus_match",
                "positive_direct",
                "all_own_minus_other",
                "near_main_own_minus_match",
            )
        ):
            print(k, v)


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
