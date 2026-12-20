"""Read-only audit. Check raw files, regrade answers and reconstruct parent contrasts."""

from collections import Counter
from pathlib import Path
import csv
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "binding_oracle"))
from analyze import correct

import hashlib

ROOT = Path(__file__).resolve().parents[2] / "outputs"
SIZES = dict(factor=2112, pair=1536, query=1152, lock=1024, transfer=2080, ratio=832)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def key(r):
    return int(r["page"]), int(r["target"]), int(r["dy"]), r["arm"]


def audit(name):
    out = ROOT / "symmetry_study" / (name + "_v1")
    relay = ROOT / "research_relay" / "symmetry_study" / out.name
    assert read(relay / "status.json")["state"] == "已核对"
    summary = read(out / "summary.json")
    freeze = read(out / "freeze.json")
    for f, h in summary["sha256"].items():
        assert sha(out / f) == h
    for f, h in freeze["snapshot"].items():
        assert sha(out / "snapshot" / f) == h
    assert sha(out / "panel.json") == freeze["panel_sha256"]
    assert read(out / "runtime.json")["freeze_sha256"] == sha(out / "freeze.json")
    pages = read(out / "panel.json")
    seen = set()
    for p in pages:
        for img in p.get("variants", p["images"]).values():
            h = sha(out / img["file"])
            assert h == img["sha256"] and h not in seen
            seen.add(h)
    rows = [
        json.loads(line)
        for line in (out / "predictions.jsonl").read_text().splitlines()
    ]
    with (out / "answers.csv").open(newline="") as stream:
        scored = list(csv.DictReader(stream))
    table = {key(r): r for r in scored}
    assert len(rows) == len(scored) == len(table) == SIZES[name]
    hits, counts, caps = {}, Counter(), Counter()
    for r in rows:
        k = key(r)
        assert k not in hits
        i, t, y, arm = k
        p = pages[i // 6 if name == "pair" else i]
        assert r["question"] == p["questions"][t]
        if name == "pair":
            tag = ("XXYY", "YYXX", "XYXY", "YXYX", "XYYX", "YXXY")[i % 6]
            assert tag == r["tag"]
            gold = [p["values"][int(tag[t] == "Y")]]
        elif name == "transfer":
            gold = p["answers"][t]
        else:
            gold = [p["numbers"][p["slots"][t]]]
        h = int(correct(r["prediction"], gold))
        assert h == int(table[k]["hit"]) and r["prediction"] == table[k]["answer"]
        assert r["truncated"] == (len(r["tokens"]) == 24)
        hits[k] = h
        counts[arm] += h
        caps[arm] += int(r["truncated"])
    for arm, stat in summary["arms"].items():
        assert counts[arm] == stat["hits"] and caps[arm] == stat["truncated"]
    c = summary["contrasts"]
    if name in ("factor", "transfer"):
        for a, b, label in [("rawF", "rawT", "raw"), ("FF", "TT", "diagonal")]:
            change, flip, keep, repair, n = 0, 0, 0, 0, 0
            for (i, t, y, arm), x in hits.items():
                if not y or a != arm:
                    continue
                z = hits[i, t, 0, a]
                v = hits[i, t, y, b]
                assert z == hits[i, t, 0, b]
                change += x - v
                flip += (x != z) - (v != z)
                keep += z * (x - v)
                repair += (1 - z) * (x - v)
                n += 1
            assert change == repair + keep and flip == repair - keep
            for metric, value in [("flip", flip), ("accuracy", change)]:
                if label == "raw":
                    prefix = "raw" if name == "transfer" else "rawF_minus_rawT"
                    point = c[prefix + "_" + metric][0]
                else:
                    point = sum(c[f + "_" + metric][0] for f in ("dominant", "anchors"))
                assert math.isclose(point, value / n, abs_tol=1e-12)
    if name == "pair":

        def gap(a):
            return (
                sum(
                    v * (2 if i % 6 < 2 else -1)
                    for (i, _, _, arm), v in hits.items()
                    if a == arm
                )
                / 256
            )

        assert gap("vz") - gap("full") == c["gap_vz_minus_full"][0]
    if name == "query":
        assert (counts["own28"] - counts["other28"]) / 64 == c[
            "own28_minus_other28_accuracy"
        ][0]
    if name == "lock":
        flip = sum(
            h != hits[i, t, y, "base"]
            for (i, t, y, a), h in hits.items()
            if a == "lock"
        )
        assert flip / 128 == c["lock_discordance"][0]
    if name == "ratio":
        assert (counts["ratio"] - counts["raw"]) / 64 == c["ratio_minus_raw"][0]
    print(name, len(rows), len(pages), "caps", sum(caps.values()), "ok")
    return seen


if __name__ == "__main__":
    previous = set()
    for name in sys.argv[1:] or SIZES:
        images = audit(name)
        assert not previous & images
        previous |= images
