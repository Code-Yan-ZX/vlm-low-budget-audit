"""Independent regrade and post hoc location checks for matched_v1. CPU only."""

import csv
import json
from pathlib import Path
import sys
from collections import Counter
import numpy as np
from PIL import Image
from verify_stage import correct, read, sha


def audit(out):
    summary = read(out / "summary.json")
    frozen = read(out / "freeze.json")
    assert sha(out / "panel.json") == frozen["panel_sha256"]
    for f, h in summary["sha256"].items():
        assert sha(out / f) == h
    for f, h in frozen["snapshot"].items():
        assert sha(out / "snapshot" / f) == h
    pages = read(out / "panel.json")

    def key(r):
        return (int(r["page"]), int(r["target"]), r["arm"])

    with (out / "answers.csv").open(newline="") as f:
        answers = list(csv.DictReader(f))
    table = {key(r): r for r in answers}
    raw = [
        json.loads(line)
        for line in (out / "predictions.jsonl").read_text().splitlines()
    ]
    records = {key(r): r for r in raw}
    assert (
        len(records) == len(table) == len(answers) == len(raw) == 2176
        and table.keys() == records.keys()
    )
    counts = Counter()
    for (k, t, a), r in records.items():
        p = pages[k // 2]
        values = [p["numbers"][p["slots"][t]], p["edits"][t]["gold"]]
        s = table[k, t, a]
        assert p["questions"][t] == r["question"] and r["prediction"] == s["answer"]
        assert s["gold"] == values[k % 2] and s["donor"] == values[1 - k % 2]
        for field, target in (("hit", "gold"), ("follow", "donor")):
            assert int(s[field]) == correct(r["prediction"], [s[target]])
        counts[a] += int(s["hit"])
    assert all(v["hits"] == counts[a] for a, v in summary["arms"].items())
    sums = Counter()
    offset = []
    energy = []
    matches = 0
    for i, p in enumerate(pages):

        def image(r):
            assert sha(out / r["file"]) == r["sha256"]
            return np.asarray(Image.open(out / r["file"]).convert("RGB"))

        original = image(p["images"]["0"])
        changes = []
        for edit in p["edits"]:
            y, x = np.where((original != image(edit)).any(axis=2))
            changes.append(np.bincount(y // 32 * 32 + x // 32, minlength=1024))
        norms = np.array([records[2 * i, t, "vz"]["norms"] for t in range(2)])
        for t, delta in enumerate(changes):
            src = int(delta.argmax())
            j = src ^ 512
            same = np.array([j - 1, j, j + 1])
            if 0 < j % 32 < 31 and not np.any(np.array(changes)[:, same]):
                response = norms[t][:, same]
                other = norms[1 - t][:, same]
                offset.append(
                    (
                        i,
                        src < 512,
                        response[:, 1],
                        other[:, 1],
                        response[:, [0, 2]].mean(axis=1),
                        other[:, [0, 2]].mean(axis=1),
                    )
                )
            policy = records[2 * i, t, "vz"]["policy"]
            if policy["width"] not in (10, 20):
                continue
            matches += 1
            add = policy["adds"]
            assert not set(add["own"]) & set(add["match"])
            number = set(map(int, p["images"]["0"]["ink"][t][1]))
            for x, y in zip(add["own"], add["match"]):
                for positions in (list(number), np.flatnonzero(delta)):
                    cells = np.stack(np.divmod(positions, 32), axis=1)
                    distances = (
                        np.abs(
                            np.array([divmod(x, 32), divmod(y, 32)])[:, None, :] - cells
                        )
                        .max(-1)
                        .min(-1)
                    )
                    assert distances[0] == distances[1] > 0
            for a in ("own", "other", "match", "direct"):
                both = all(int(table[2 * i + v, t, a]["hit"]) for v in (0, 1))
                strict = both and all(
                    int(table[2 * i + v, t, a + "_swap"]["follow"]) for v in (0, 1)
                )
                sums[a, "strict"] += int(strict)
                sums[a, "both"] += int(both)
            energy.append(
                [np.linalg.norm(norms[t][:, add[a]], axis=1) for a in ("own", "match")]
            )
    assert matches == summary["detail"]["main"]["n"]
    for (a, k), n in sums.items():
        assert n == summary["detail"]["main"][a][k]
    for k in ("strict", "both"):
        assert np.isclose(
            (sums["own", k] - sums["match", k]) / matches,
            summary["contrasts"]["main_own_minus_match_" + k][0],
        )
    print("regraded", len(raw), "matched", matches, dict(sums))
    x, y = np.array(energy).transpose(1, 0, 2)
    print(
        "energy own, match, own larger counts V / DS1 / DS2 / DS3",
        np.median(x, axis=0),
        np.median(y, axis=0),
        (x > y).sum(0),
    )
    for group in (0, 1):
        for down in (True, False):
            rows = [r[2:] for r in offset if r[0] // 16 == group and r[1] == down]
            if not rows:
                continue
            middle, other, lateral, other_lat = np.array(rows).transpose(1, 0, 2)
            print(
                "block",
                group,
                "down",
                down,
                "n",
                len(rows),
                "own above unrelated",
                (middle > other).sum(0),
                "above sides",
                (middle > lateral).sum(0),
                "both",
                ((middle > other) & (middle > lateral)).sum(0),
                "median differences in differences",
                np.median(middle - lateral - other + other_lat, axis=0),
            )
    print(
        "half selections",
        sum(
            bool(records[2 * i, t, "vz"]["policy"]["half"])
            for i in range(32)
            for t in (0, 1)
        ),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
