"""Independent rejoin and regrade of the document follow-up and edited-digit study."""

from collections import Counter
import csv
import json
import math
from verify_stage import ROOT, read, sha, key, correct


def audit(name, n):
    out = ROOT / "symmetry_study" / name
    status = read(ROOT / "research_relay" / "symmetry_study" / name / "status.json")
    assert status["state"] == "已核对"
    data = read(out / "summary.json")
    freeze = read(out / "freeze.json")
    for f, h in data["sha256"].items():
        assert sha(out / f) == h
    for f, h in freeze["snapshot"].items():
        assert sha(out / "snapshot" / f) == h
    assert sha(out / "panel.json") == freeze["panel_sha256"]
    assert sha(out / "freeze.json") == read(out / "runtime.json")["freeze_sha256"]
    pages = read(out / "panel.json")
    scan = name == "scan_v1"
    seen = set()
    for p in pages:
        for im in [*p["images"].values(), *p.get("edits", [])]:
            h = sha(out / im["file"])
            assert h == im["sha256"] and h not in seen
            seen.add(h)
    originals = read(ROOT / "symmetry_study" / "transfer_v1" / "panel.json")
    hist = {im["sha256"] for p in originals for im in p["images"].values()}
    assert len(seen & hist) == (40 if scan else 0)
    with (out / "answers.csv").open(newline="") as f:
        csv_rows = list(csv.DictReader(f))
    scores = {key(r): r for r in csv_rows}
    hits = {}
    donor = {}
    counts = Counter()
    caps = Counter()
    for r in map(json.loads, (out / "predictions.jsonl").open()):
        k = key(r)
        i, t, y, a = k
        assert k not in hits and not y
        p = pages[i if scan else i // 2]
        assert (
            p["questions"][t] == r["question"]
            and r["prediction"] == scores[k]["answer"]
        )
        if scan:
            gold = p["answers"][t]
        else:
            values = [p["numbers"][p["slots"][t]], p["edits"][t]["gold"]]
            gold = [values[i % 2]]
            donor[k] = int(correct(r["prediction"], [values[1 - i % 2]]))
            assert donor[k] == int(scores[k]["follow"])
        hits[k] = int(correct(r["prediction"], gold))
        assert hits[k] == int(scores[k]["hit"])
        counts[a] += hits[k]
        caps[a] += int(r["truncated"])
    assert len(hits) == len(scores) == len(csv_rows) == n
    for a, c in data["arms"].items():
        assert counts[a] == c["hits"] and caps[a] == c["truncated"]
    if scan:
        for tag, ids in [("val", range(22)), ("train", range(22, 62))]:
            diff = sum(
                hits[i, t, 0, "ratio"] - hits[i, t, 0, "own28"]
                for i in ids
                for t in (0, 1)
            )
            assert math.isclose(
                diff / (2 * len(ids)), data["contrasts"][tag + "_ratio_minus_own28"][0]
            )
    else:
        for a in ("near", "direct"):
            for control in ("_swap", "_sham"):
                strict = sum(
                    all(
                        hits[2 * i + j, t, 0, a] and donor[2 * i + j, t, 0, a + control]
                        for j in (0, 1)
                    )
                    for t in (0, 1)
                    for i in range(32)
                )
                assert strict == data["detail"][a][control]["strict"]
    print(name, n, "caps", sum(caps.values()), "ok")


if __name__ == "__main__":
    audit("scan_v1", 1612)
    audit("payload_v1", 1408)
