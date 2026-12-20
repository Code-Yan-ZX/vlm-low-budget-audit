"""Exploratory fixed-two vs fixed-rest factorial from already generated answers."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from verify_stage import sha, read, correct


def table(out):
    seal = read(out / "freeze.json")
    for f, h in read(out / "summary.json")["sha256"].items():
        assert sha(out / f) == h
    assert sha(out / "panel.json") == seal["panel_sha256"]
    with (out / "answers.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    old = "parent" in rows[0]
    idx = {
        (
            int(r["parent"] if old else r["page"]),
            int(r["target"]),
            int(r["page"]) % 2 if old else int(r["dy"]),
            r["arm"],
        ): r["answer"]
        for r in rows
    }
    assert len(rows) == len(idx)
    return read(out / "panel.json"), idx


def audit(out):
    pages, idx = table(out)
    joint = defaultdict(Counter)
    special = []
    rates = Counter()
    errors = []
    modern = out.name.startswith("channels")
    if modern:
        choices = [
            json.loads(x) for x in (out / "choices.jsonl").read_text().splitlines()
        ]
    for i, p in enumerate(pages):
        if modern:

            def pixels(tag):
                rec = p["images"][tag]
                assert sha(out / rec["file"]) == rec["sha256"]
                return np.asarray(Image.open(out / rec["file"]))

            xp, yp = pixels("0"), pixels("Y")
            y, x = np.where((xp != yp).any(axis=2))
            diff = set((y // 32 * 32 + x // 32).tolist())
        for t, s in enumerate(p["slots"]):

            def pair(a):
                return [idx[i, t, j, a] for j in (0, 1)]

            orig = p["numbers"][s]
            alt = p["alt"][t] if modern else p["edits"][t]["gold"]
            if modern:
                z = choices[i]["policies"][t]
                k = p["digit"][t]
                remain = orig[:k] + orig[k + 1 :]
                for a in (
                    "value",
                    "coin",
                    "edge",
                    "vertical",
                    "rest",
                    "sham",
                    "direct",
                ):
                    rates[a + "_four"] += sum(v.strip() == remain for v in pair(a))
                for a in (
                    "route",
                    "coords",
                    "forced",
                    "identity",
                    "identity_q",
                    "labels",
                ):
                    rates[a + "_either"] += sum(correct(v, p["orig"]) for v in pair(a))
                rates["conflict_original"] += correct(pair("conflict")[1], [orig])
                rates["conflict_swapped"] += correct(
                    pair("conflict")[1], [p["orig"][1 - t]]
                )
                rates["route_second_select"] += z["rows"][1] != t
                rates["conflict_original_if_redirected"] += z["rows"][
                    1
                ] != t and correct(pair("conflict")[1], [orig])
                rates["unchanged_route_answer"] += pair("route")[0] == pair("route")[1]
                rates["unchanged_value_answer"] += pair("value")[0] == pair("value")[1]
                rates["unchanged_value_four"] += all(
                    v.strip() == remain for v in pair("value")
                )
                rates["pure_route"] += (
                    all(
                        correct(v, [p["orig"][u]])
                        for v, u in zip(pair("route"), z["rows"])
                    )
                    and z["rows"][0] != z["rows"][1]
                )
                label_ok = pair("labels") == [orig, p["orig"][1 - t]]
                digit_ok = pair("direct") == [orig, alt]
                rates["labels_and_direct_literal"] += label_ok and digit_ok
                rates["choose_and_labels_and_direct_literal"] += (
                    label_ok and digit_ok and z["rows"] == [t, 1 - t]
                )
                for name in ("route", "forced", "value", "sham", "labels", "direct"):
                    rr = [idx[i, t, j, name] for j in (0, 1)]
                    rates[name + "_number_only"] += sum(v.strip().isdigit() for v in rr)
                for v, (real, sham) in enumerate(zip(pair("value"), pair("sham"))):
                    rates["real_sham_different"] += real != sham
                    rates["value_changed_valid_digit"] += (
                        real == [orig, alt][v] and real != pair("value")[1 - v]
                    )
                tests = [("rich", "swap"), ("thin", "thin_swap")]
            else:
                a = "near" if out.name.startswith("payload") else "own"
                tests = [(a, a + "_swap")]
            for name, swap in tests:
                a, b = pair(name)
                ab, ba = pair(swap)
                if not (correct(a, [orig]) and correct(b, [alt])):
                    label = "base_miss"
                elif correct(ab, [alt]) and correct(ba, [orig]):
                    label = "two"
                elif correct(ab, [orig]) and correct(ba, [alt]):
                    label = "rest"
                else:
                    label = "mixed"
                groups = [name]
                if name == "thin":
                    keep = set(z["cores"]["thin"] + z["adds"]["value"])
                    assert len(keep) == 256
                    region = p["boxes"][s][1]
                    u, v, r, bottom = region
                    local = set(
                        (
                            y[(x >= u) & (x < r) & (y >= v) & (y < bottom)] // 32 * 32
                            + x[(x >= u) & (x < r) & (y >= v) & (y < bottom)] // 32
                        ).tolist()
                    )
                    assert local == set(z["adds"]["direct"])
                    n = len(keep & local)
                    groups.append("thin_direct_" + str(n))
                    if n == 0 and label == "rest":
                        special.append((i, t, orig, alt, len(keep & diff)))
                    if not keep & diff:
                        groups.append("thin_no_pixel_diff")
                        assert all(
                            np.array_equal(
                                xp.reshape(32, 32, 32, 32, 3)[k // 32, :, k % 32],
                                yp.reshape(32, 32, 32, 32, 3)[k // 32, :, k % 32],
                            )
                            for k in keep
                        )
                if label == "mixed":
                    errors.append((i, t, orig, alt, ab, ba))
                for g in groups:
                    joint[g][label] += 1
    print(out.name, {k: dict(v) for k, v in joint.items()})
    if modern:
        print("other indicators", dict(rates))
        print(
            "no queried change cells, follows rest (page, target, X, Y, any retained changes)",
            special,
        )
        print("mixed", errors)


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    for tag in ("payload_v1", "matched_v1", out.name):
        audit(out.parent / tag)
