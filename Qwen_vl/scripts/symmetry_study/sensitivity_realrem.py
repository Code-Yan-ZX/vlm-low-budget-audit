"""Post-hoc first-occurrence deduplication and localizer-only controls."""

import sys
from pathlib import Path
from collections import defaultdict
from study import load, save, digest
from realrem import N, SEED
from audit_realrem import amount
import numpy as np


def main(out):
    groups = defaultdict(list)
    for p in load(out / "panel.json"):
        groups[p["images"]["0"]["sha256"]].append(p["page"])
    clean = [v[0] for v in groups.values()]
    duplicate = [v for v in groups.values() if len(v) > 1]
    data = load(out / "review_data.json")[:N]
    ocr = load(out / "diagnostics.json")["ocr"]
    for i, r in enumerate(data):
        r["hits"]["ocr"] = int(amount(ocr[i]) == amount(r["gold"]))
    report = dict(
        duplicate=duplicate, labels=[[data[j]["gold"] for j in v] for v in duplicate]
    )
    for name, index in (("all", range(N)), ("unique", clean)):
        draws = np.random.default_rng(SEED).integers(
            0, len(index), size=(10000, len(index))
        )

        def ci(vec):
            return [
                float(vec.mean()),
                *np.percentile(vec[draws].mean(1), [2.5, 97.5]).tolist(),
            ]

        def hit(k):
            return np.array([data[j]["hits"][k] for j in index])

        def extra(c):
            return (
                sum(hit(c + "_rank_" + code) for code in ("AF", "AG", "BF", "BG")) / 2
                - hit(c + "_AB")
                - hit(c + "_rank_FG")
            )

        arms = (
            "top",
            "one_neighbor",
            "free_AB",
            "one_digit",
            "two_digit",
            "rres",
            "question118",
            "full",
            "ocr",
        )
        counts = {k: int(hit(k).sum()) for k in arms}
        contrasts = {}
        for a, b in (
            ("one_neighbor", "top"),
            ("one_digit", "top"),
            ("two_digit", "top"),
            ("one_neighbor", "one_digit"),
            ("ocr", "question118"),
            ("ocr", "one_digit"),
            ("ocr", "rres"),
        ):
            delta = hit(a) - hit(b)
            contrasts[a + "-" + b] = dict(
                wins=int((delta > 0).sum()),
                losses=int((delta < 0).sum()),
                interval=ci(delta),
            )
        report[name] = dict(
            n=len(index),
            counts=counts,
            contrasts=contrasts,
            extra=ci(extra("gap")),
            difference=ci(extra("gap") - extra("direct")),
        )
    save(out / "sensitivity.json", report)
    files = [
        Path(__file__).with_name(k + "_realrem.py")
        for k in ["audit", "view", "diagnose", "sensitivity"]
    ]
    save(
        out / "postcheck.json",
        dict(
            scripts={f.name: digest(f) for f in files},
            outputs={
                k: digest(out / k)
                for k in [
                    "summary.json",
                    "audit.json",
                    "diagnostics.json",
                    "sensitivity.json",
                    "review_data.json",
                    "review.html",
                ]
            },
        ),
    )
    print(report)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
