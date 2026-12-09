"""Replay causal reuse of a high-resolution image prefix on paired official questions."""

from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
from shutil import copy2

from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_budget_replay import analyze as old
from scripts.rres_repair.common import read, save, sha, verify_freeze


OUT = Path(__file__).resolve().parents[2] / "outputs/rres_budget_replay/cpu_online_shared_resolution_20261203"
SOURCE = old.RUN / "replay_v2.json"
METHODS = ("per_question_cached", "reuse_if_high_resident", "both_known_shared")
NATIVE, HIGH = "A", "C"


def stock_action(row):
    return HIGH if question_hints(row["question"])["text_readout"] else NATIVE


def geometry(row):
    return {arm: row["geometry"][name] for arm, name in ((NATIVE, "rres20"), (HIGH, "uniform118"))}


def replay(rows):
    first, second = rows
    a, b = map(stock_action, rows)
    menu = geometry(first)
    if menu != geometry(second) or first["image_sha256"] != second["image_sha256"]:
        raise ValueError("A session parent must have identical source JPEG and stock geometries")
    grids = {arm: tuple(value["grid"]) for arm, value in menu.items()}
    high = HIGH if HIGH in (a, b) else NATIVE
    chosen = {"per_question_cached": (a, b),
              "reuse_if_high_resident": (a, HIGH if a == HIGH else b),
              "both_known_shared": (high, high)}
    result = {}
    for policy, (one, two) in chosen.items():
        one_k, two_k = menu[one]["tokens"], menu[two]["tokens"]
        second_miss = grids[one] != grids[two]
        result[policy] = {"official_scores": [first["scores"][one], second["scores"][two]],
                          "encoder_calls": 1 + second_miss, "encoded_k": one_k + two_k * second_miss,
                          "decoder_visual_k": one_k + two_k, "first_answer_k": one_k}
    return {"parent": first["parent"], "questions": [first["id"], second["id"]], "actions": [a, b],
            "mixed_actual_grid": a != b and grids[a] != grids[b], "results": result}


def aggregate(rows):
    res = {}
    if not rows:
        return res
    for policy in METHODS:
        a = [row["results"][policy] for row in rows]
        ref = [row["results"][METHODS[0]] for row in rows]
        res[policy] = {key: sum(row[key] for row in a) for key in
                       ("encoder_calls", "encoded_k", "decoder_visual_k", "first_answer_k")}
        deltas = [(row["parent"], score - base) for row, candidate, baseline in zip(rows, a, ref, strict=True)
                  for score, base in zip(candidate["official_scores"], baseline["official_scores"], strict=True)]
        res[policy].update({"official_score_pct": 50 * sum(sum(row["official_scores"]) for row in a) / len(rows),
                            "quality_minus_per_question_cached": old.paired_stats(deltas),
                            "first_answer_scores_changed": sum(x["official_scores"][0] != y["official_scores"][0]
                                                               for x, y in zip(a, ref, strict=True))})
    return res


def run(out):
    results, files = old.stock_rows()
    previous = read(SOURCE)
    if any(sha(path) != previous["sources_sha256"][str(path)] for path in files):
        raise ValueError("Replay input differs from the audited historical analysis")
    groups = defaultdict(list)
    for item in read(old.VAL / "data/manifest.json")["items"]:
        groups[item["parent"]].append(results[item["id"]])
    if Counter(map(len, groups.values())) != {1: 1332, 2: 1834}:
        raise ValueError("Unexpected count of authentic repeated official questions")
    for pair in groups.values():
        for row in pair:
            menu = geometry(row)
            if menu[NATIVE]["grid"] == menu[HIGH]["grid"] and row["scores"][NATIVE] != row["scores"][HIGH]:
                raise ValueError("A native-grid alias changed score")
    paired = [pair for pair in groups.values() if len(pair) == 2]
    recorded = [replay(pair) for pair in paired]
    balanced = [replay(order) for pair in paired for order in permutations(pair)]
    scopes = {"stored_manifest_order": recorded, "both_orders_equal": balanced,
              "mixed_grid_both_orders_equal": [row for row in balanced if row["mixed_actual_grid"]]}
    out.mkdir(exist_ok=False)
    destination = out / "report.json"
    save(destination, {"scope": "Retrospective replay with cached encoded representations available within each two-question session. "
                                  "Manifest order and both permutations are synthetic arrival scenarios, not service logs. "
                                  "Uses official isolated answers and physical grids. No KV identity, timing, or multi-tenant behavior measured.",
                       "training": False, "gpu_requests": 0, "repeated_parents": len(paired),
                       "mixed_actual_grid_parents": sum(row["mixed_actual_grid"] for row in recorded),
                       "summaries": {name: aggregate(rows) for name, rows in scopes.items()}, "stored_order_rows": recorded})
    files.extend((SOURCE, destination, Path(copy2(__file__, out / Path(__file__).name)), Path(old.__file__)))
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in files]})
    print(verify_freeze(out), flush=True)


if __name__ == "__main__":
    run(OUT)
