"""Post-hoc upper bounds, localizer-only readout, and alternative amount matches."""

from pathlib import Path
import re
import sys
import pyarrow.parquet as pq
from study import digest, load, save
from receipt_position import select, SOURCE, N
from audit_realrem import amount


def ocr_value(i, box):
    data = load(SOURCE / f"ocr/{i:03}.json")
    assert select(data["lines"])[0] == box
    values = set()
    for (left, t, right, b), text, c in data["lines"]:
        if right < 450 or c < 0.45:
            continue
        for match in re.finditer(r"\d[\d,]*[.,]\d{2}(?!\d)", text):
            x, z = [round(left + (right - left) * v / len(text)) for v in match.span()]
            if [x, t, z, b] == box:
                values.add(match[0])
    assert len(values) == 1
    return values.pop()


def main(out):
    rows = load(out / "review_data.json")
    source = pq.read_table(SOURCE / "test.parquet", columns=["objects"])[
        "objects"
    ].to_pylist()
    prices = [ocr_value(i, r["ocrbox"]) for i, r in enumerate(rows[:N])]
    for r in rows:
        j = r["page"]
        h = r["hits"]
        h["ocr"] = int(amount(prices[j]) == amount(r["gold"]))
        h["if_missing"] = h["one_digit"] if "omitted" in r["tags"] else h["top"]
        h["if_missing_two"] = h["two_digit"] if "omitted" in r["tags"] else h["top"]
        other = {amount(s) for s in source[j]["text"]} - {None, amount(r["gold"])}
        r["other_amounts"] = [k for k, v in r["answers"].items() if amount(v) in other]
    result = {}
    for phase in range(2):
        rr = rows[phase * N : phase * N + N]

        def filter_rows(cond):
            return [r for r in rr if cond(r)]

        groups = dict(
            all=rr,
            omitted=filter_rows(lambda r: "omitted" in r["tags"]),
            clear=filter_rows(lambda r: "clear" in r["tags"]),
            both=filter_rows(lambda r: {"clear", "omitted"} <= set(r["tags"])),
            joint_wrong=filter_rows(
                lambda r: not r["hits"]["top"] and not r["hits"]["rres"]
            ),
            triple_wrong=filter_rows(
                lambda r: not any(r["hits"][a] for a in ["top", "rres", "question118"])
            ),
            ocr_wrong=filter_rows(lambda r: not r["hits"]["ocr"]),
            neither=filter_rows(lambda r: not set(r["cells"]) & set(r["top"])),
        )
        by = {}
        for key, group in groups.items():

            def show(a):
                wins = [r for r in group if r["hits"][a] and not r["hits"]["top"]]
                return dict(
                    correct=sum(r["hits"][a] for r in group),
                    wins=len(wins),
                    losses=sum(r["hits"]["top"] and not r["hits"][a] for r in group),
                    wins_ocr=sum(r["hits"]["ocr"] for r in wins),
                    wins_other=sum("top" in r["other_amounts"] for r in wins),
                    wins_id=[r["page"] for r in wins],
                )

            by[key] = dict(
                n=len(group),
                arms={
                    a: show(a)
                    for a in [
                        "top",
                        "one_neighbor",
                        "free_AB",
                        "one_digit",
                        "two_digit",
                        "rres",
                        "question118",
                        "full",
                        "ocr",
                        "if_missing",
                        "if_missing_two",
                    ]
                },
            )
        result[phase] = by
        for k, v in by.items():
            print(
                phase,
                k,
                v["n"],
                [
                    tuple(
                        s[b]
                        for b in ("correct", "wins", "losses", "wins_ocr", "wins_other")
                    )
                    for a, s in v["arms"].items()
                ],
            )
        for r in rr:
            if r["hits"]["two_digit"] and not r["hits"]["top"]:
                print(
                    r["page"],
                    r["gold"],
                    r["answers"]["top"],
                    prices[r["page"]],
                    "top" in r["other_amounts"],
                    r["tags"],
                )
        for arm in ("one_neighbor", "one_digit", "free_AB", "two_digit"):
            changed = sum(
                not set(
                    r["cells"][k]
                    for k in (
                        {
                            "one_neighbor": [r["near"]],
                            "one_digit": [2 + r["near"]],
                            "free_AB": [0, 1],
                            "two_digit": [2, 3],
                        }[arm]
                    )
                )
                <= set(r["top"])
                for r in rr
            )
            print(arm, changed)
    save(
        out / "diagnostics.json",
        dict(groups=result, ocr=prices, input=digest(out / "review_data.json")),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
