"""Post-hoc binding diagnostics. Never use correctness to replace the locked rules."""

from pathlib import Path
import json
import sys
import numpy as np
from study import digest, save, load
from receipt_pair import SEED
from audit_realrem import amount


def main(out):
    records = load(out / "review_data.json")
    choices = {}
    with (out / "choices.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            choices[r["page"], r["phase"]] = r["plans"]
    result = {}
    for k, name in enumerate(["real", "semi"]):
        g = [p for p in records if p["kind"] == k and "1" in p["images"]]
        stats = {}
        for a, b in [
            ("ask", "reverse"),
            ("locked", "locked_reverse"),
            ("top_ask", "top_reverse"),
        ]:
            crossed = []
            double = []
            right = []
            wrong = []
            change = []
            other = []
            for p in g:
                gold = [amount(p["values"][i % 2 ^ (i // 2) ^ 1]) for i in range(4)]
                mirror = [amount(v[0]) == o for v, o in zip(p["arms"][b], gold)]
                good = [v[1] for v in p["arms"][a]]
                if all(mirror):
                    crossed.append(p["source"])
                if all(mirror) and all(good):
                    double.append(p["source"])
                for q in (0, 1):
                    right.append(sum(good[q::2]) == 2)
                    wrong.append(all(mirror[q::2]) and all(good[q::2]))
                for i in range(4):
                    plan = choices[p["page"], i // 2][i % 2]
                    change.append(len(set(plan[a]) - set(plan[b])))
                    other.append(mirror[i] and good[i])
            stats[a] = dict(
                crossed=crossed,
                double=double,
                field_follow=sum(right),
                field_both=sum(wrong),
                correct_to_other=sum(other),
                mean_changed=float(np.mean(change)),
            )
        for a, b in [
            ("ask", "both"),
            ("ask", "split"),
            ("top_ask", "top_split"),
            ("top_ask", "top"),
            ("top_split", "top"),
            ("both", "rres"),
            ("both", "question118"),
        ]:
            diffs = []
            for p in g:
                aa = [s[1] for s in p["arms"][a]]
                bb = [s[1] for s in p["arms"][b]]
                diffs.append(
                    [
                        min(aa) - min(bb),
                        min(aa[:2]) - min(bb[:2]),
                        min(aa[2:]) - min(bb[2:]),
                    ]
                )
            d = np.array(diffs)
            stats[a + "-" + b] = dict(
                wins=(d > 0).sum(0).tolist(), losses=(d < 0).sum(0).tolist()
            )
        for flag in ["both_touch", "separated"]:
            for value in [True, False]:
                items = [p for p in g if p["flags"][flag] == value]
                stats[flag + str(value)] = {
                    "n": len(items),
                    **{
                        a: sum(all(v[1] for v in p["arms"][a]) for p in items)
                        for a in ("ask", "split", "both", "top_ask", "top", "full")
                    },
                }
        for rule in ["ask", "top_ask", "both", "top_split"]:
            only = []
            for p in g:

                def ok(a):
                    return all(v[1] for v in p["arms"][a])

                if ok(rule) and not any(ok(a) for a in ("top", "rres", "question118")):
                    only.append(p["source"])
            stats[rule + "_rescue"] = only
        axes = []
        for q in (0, 1):
            counts = dict(both=0, x_miss=0, y_miss=0, neither=0)
            for r in g:
                rect = r["boxes"][q]
                ids = r["regions"][q]
                x = any(
                    32 * (i % 32 + 1) > rect[0] and 32 * (i % 32) < rect[2] for i in ids
                )
                y = any(
                    32 * (i // 32 + 1) > rect[1] and 32 * (i // 32) < rect[3]
                    for i in ids
                )
                counts[
                    {
                        (True, True): "both",
                        (False, True): "x_miss",
                        (True, False): "y_miss",
                        (False, False): "neither",
                    }[x, y]
                ] += 1
            axes.append(counts)
        stats["axes"] = axes
        result[name] = stats
    orig = records[:347]

    def contrast(a, b):
        vec = np.array([r["arms"][a][0][1] - r["arms"][b][0][1] for r in orig])
        samples = np.random.default_rng(SEED).choice(vec, (10000, len(vec)))
        return dict(
            delta=[
                float(vec.mean()),
                *np.percentile(samples.mean(1), [2.5, 97.5]).tolist(),
            ],
            wins=int((vec > 0).sum()),
            losses=int((vec < 0).sum()),
        )

    result["original"] = {
        a + "-" + b: contrast(a, b)
        for a, b in [
            ("top_ask", "top"),
            ("top_ask", "top_split"),
            ("top_ask", "question118"),
            ("top_ask", "rres"),
            ("ask", "both"),
        ]
    }
    result["source"] = digest(out / "review_data.json")
    save(out / "follow.json", result)
    for k in ["real", "semi"]:
        print(
            k,
            {
                a: {
                    v: len(i) if isinstance(i, list) and len(i) > 5 else i
                    for v, i in b.items()
                }
                if isinstance(b, dict)
                else b
                if a == "axes"
                else len(b)
                for a, b in result[k].items()
            },
        )
    print(result["original"])


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
