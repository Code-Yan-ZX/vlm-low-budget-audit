"""Independent raw regrade and counterfactual checks. No model or GPU needed."""

from collections import Counter
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from verify_stage import read, sha, correct, key


def audit(out):
    summary = read(out / "summary.json")
    seal = read(out / "freeze.json")
    assert sha(out / "panel.json") == seal["panel_sha256"]
    assert read(out / "runtime.json")["freeze_sha256"] == sha(out / "freeze.json")
    for f, h in summary["sha256"].items():
        assert sha(out / f) == h
    for f, h in seal["snapshot"].items():
        assert sha(out / "snapshot" / f) == h
    pages = read(out / "panel.json")
    policies = [json.loads(s) for s in (out / "choices.jsonl").read_text().splitlines()]
    raw = [json.loads(s) for s in (out / "predictions.jsonl").read_text().splitlines()]
    with (out / "answers.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    idx = {key(r): r for r in rows}
    assert len(raw) == len(rows) == len(idx) == len({key(r) for r in raw}) == 3200
    totals = Counter()
    arms = set(summary["arms"])
    for r in raw:
        i, t, j, a = key(r)
        p = pages[i]
        s = idx[key(r)]
        assert r["prediction"] == s["answer"] and p["questions"][t] == r["question"]
        assert int(s["truncated"]) == r["truncated"] == (len(r["tokens"]) == 24)
        values = [p["numbers"][k] for k in p["slots"]]
        assert values == p["orig"]
        normal = values[t]
        other = values[1 - t]
        y = p["alt"][t]
        if a in ("full", "vz", "rres", "question118"):
            gold = [normal, other, y][j]
        elif a in (
            "route",
            "coords",
            "forced",
            "conflict",
            "identity",
            "identity_q",
            "labels",
        ):
            gold = [normal, other][j]
            assert s["opposite"] == [other, normal][j]
        else:
            gold = [normal, y][j]
            assert s["opposite"] == [y, normal][j]
        assert gold == s["gold"]
        assert int(s["hit"]) == correct(s["answer"], [gold])
        assert int(s["reverse"]) == correct(s["answer"], [s["opposite"]])
        assert int(s["literal"]) == (s["answer"] == gold)
        totals[a] += int(s["hit"])
    assert arms == set(totals) and all(
        totals[k] == summary["arms"][k]["hits"] for k in arms
    )
    d = summary["detail"]
    chosen, other, strict, reverse = [], [], {}, {}
    trace = Counter()
    effects = []
    for i, p in enumerate(pages):
        paths = p["images"]
        assert all(sha(out / r["file"]) == r["sha256"] for r in paths.values())
        ims = {k: np.array(Image.open(out / r["file"])) for k, r in paths.items()}
        assert all(v.shape == (1024, 1024, 3) for v in ims.values())
        # Reconstruct the two deletions from the recipient and check every changed pixel.
        allowed = np.zeros((1024, 1024), bool)
        masked = ims["0"].copy()
        for t, slot in enumerate(p["slots"]):
            x, y, r, b = p["boxes"][slot][0]
            masked[y:b, x:r] = 255
            x, y, r, b = p["boxes"][slot][1]
            allowed[y:b, x:r] = True
            assert [
                j for j, (a, z) in enumerate(zip(p["orig"][t], p["alt"][t])) if a != z
            ] == [p["digit"][t]]
        assert np.array_equal(masked, ims["B"])
        assert np.array_equal(ims["0"][~allowed], ims["D0"][~allowed])
        assert np.array_equal(ims["S"][~allowed], ims["D1"][~allowed])
        assert np.array_equal(ims["D0"][allowed], ims["D1"][allowed])
        assert np.array_equal(ims["0"][allowed], ims["S"][allowed])
        assert np.array_equal(ims["0"][~allowed], ims["M"][~allowed])
        assert np.array_equal(ims["0"][~allowed], ims["Y"][~allowed])
        assert ((ims["M"] == 255) | (ims["M"] == ims["0"])).all()
        assert ((ims["M"] == 255) | (ims["M"] == ims["Y"])).all()
        c = policies[i]
        assert c["page"] == i
        page_diff = []
        for t, z in enumerate(c["policies"]):
            a = z["adds"]
            pool = z["flat"]
            assert len(set(pool)) == 8
            for k in set(pool + a["vertical"]):
                y, x = divmod(k, 32)
                assert all(
                    (im[y * 32 : y * 32 + 32, x * 32 : x * 32 + 32] == 255).all()
                    for im in ims.values()
                )
            for core in z["cores"].values():
                assert len(set(core)) == 254 and not set(core) & set(pool)
            assert set(a["value"] + a["rest"]) == set(pool[4 * t : 4 * t + 4])
            assert not set(a["direct"]) & set(z["cores"]["direct"])
            flags = []
            for j in (0, 1):
                score = c["scores"]["D" + str(j)]

                def rank(k):
                    return (-score[t][k] / score[2][k], k)

                winner = pool.index(min(pool, key=rank)) // 4
                assert winner == z["rows"][j]
                assert (
                    z["route"][j]
                    == sorted(pool[4 * winner : 4 * winner + 4], key=rank)[:2]
                )
                if j == 0:
                    assert a["value"] == sorted(pool[4 * t : 4 * t + 4], key=rank)[:2]
                flags.append(winner == (t ^ j))
                row = idx[i, t, j, "route"]
                trace["follows_selected"] += correct(row["answer"], [p["orig"][winner]])
                trace["other_output"] += not correct(row["answer"], p["orig"])
            chosen.append(int(all(flags)))
            other.append(int(not any(flags)))
            for name in d["endpoints"]:
                if name == "choose":
                    continue
                for dest, k in ((strict, "hit"), (reverse, "reverse")):
                    dest.setdefault(name, []).append(
                        int(all(int(idx[i, t, j, name][k]) for j in (0, 1)))
                    )
            page_diff.append(
                [
                    strict["route"][-1] - reverse["route"][-1],
                    strict["value"][-1] - strict["sham"][-1],
                ]
            )
            trace["edge_" + str(len(set(a["edge"]) & set(a["value"])))] += 1
            trace[
                "thin_kept_" + str(len(set(a["direct"]) & set(z["cores"]["thin"])))
            ] += 1
        effects.append(np.sum(page_diff, axis=0).tolist())
    strict["choose"] = chosen
    reverse["choose"] = other
    for name in strict:
        assert sum(strict[name]) == d["endpoints"][name]["both"]
        assert sum(reverse[name]) == d["endpoints"][name]["reverse"]
    for name, base in (("swap", "rich"), ("thin_swap", "thin"), ("roll", "rich")):
        assert (
            sum(x * y for x, y in zip(strict[base], reverse[name]))
            == d["counts"][name + "_strict"][0]
        )
    for k, n in enumerate(("route_direction", "value_vs_sham")):
        assert np.isclose(
            np.array(effects)[:, k].sum() / 64, summary["contrasts"][n][0]
        )
    print("verified", len(raw), "requests", len(pages) * 7, "images", dict(trace))
    print("parent differences (route minus reverse, value minus sham)", effects)


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
