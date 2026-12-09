"""Assign source pixels before Qwen evaluation on the full natural-photo roster."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import math
from pathlib import Path

from scripts.rres_auto_roi.analyze import exact
from scripts.rres_repair.common import read, save, sha


SALT = "rres-natural-boundary-prediction-policy-20261202"
STRATA = {"small": 69, "shoulder": 172, "guard": 64}
VIEWS = {"A": "native", "B": "same_pixels", "C": "source"}
POLICIES = ("agreement", "height", "hash")
ARMS = ("C0", "B1")


def similarity(left, right):
    if not isinstance(left, str) or not isinstance(right, str):
        raise ValueError("Reader transcripts must be strings")
    left, right = exact(left), exact(right)
    if not left or not right:
        return Fraction(0)
    previous = list(range(len(right) + 1))
    for i, character in enumerate(left, 1):
        row = [i]
        for j, other in enumerate(right, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (character != other)))
        previous = row
    length = max(len(left), len(right))
    return Fraction(length - previous[-1], length)


def assignment_rank(item):
    return sha256(f"{SALT}/{item['stratum']}/{item['parent']}".encode()).hexdigest()


def view_scores(item):
    scores = {}
    for label, name in VIEWS.items():
        view = item["views"][name]
        secondary = {"secondary", "easyocr", "tesseract"} & view.keys()
        if len(secondary) != 1:
            raise ValueError(f"Expected two independent reader transcripts for {item['id']}/{name}")
        other, = secondary
        scores[label] = similarity(view["ppocr"]["transcript"], view[other]["transcript"])
    return scores


def prepare(manifest_path, reader_path, output):
    if output.exists():
        raise FileExistsError(f"Preserving prior policy panel: {output}")
    manifest = read(manifest_path)
    reader = read(reader_path)
    manifest_digest, reader_digest = sha(manifest_path), sha(reader_path)
    candidates = manifest["items"]
    candidate_ids = {row["id"] for row in candidates}
    witnesses = {row["id"]: row for row in reader["rows"]}
    if (manifest.get("expanded_grid") or Counter(row["stratum"] for row in candidates) != STRATA
            or len(candidate_ids) != len(candidates) or len({row["parent"] for row in candidates}) != len(candidates)
            or reader["manifest_sha256"] != manifest_digest or witnesses.keys() != candidate_ids
            or len(witnesses) != len(reader["rows"])):
        raise ValueError("Expected the complete original +18% candidate roster and its exact reader coverage")

    records, heights = {}, {}
    for item in candidates:
        uid, parent, stratum = (item[key] for key in ("id", "parent", "stratum"))
        witness = witnesses[uid]
        a, b, c = (item["views"][name] for name in VIEWS.values())
        requested = a["requested_pixels"]
        height = item["glyph_height_native"]
        if (not 0 < height < math.inf or not requested > 0 or requested % 784
                or b["requested_pixels"] != math.ceil(1.18 * (requested // 784)) * 784
                or b["requested_pixels"] != c["requested_pixels"] or b["grid"] != c["grid"]
                or witness["parent"] != parent or witness["stratum"] != stratum
                or set(witness["views"]) != set(VIEWS.values())):
            raise ValueError(f"Reader identity or +18% raster geometry changed: {uid}")
        scores = view_scores(witness)
        gain = scores["C"] - max(scores["A"], scores["B"])
        heights[uid] = height
        records[uid] = {"id": uid, "parent": parent, "stratum": stratum,
                        "group": "guard" if stratum == "guard" else "unresolved", "pair_id": None,
                        "a": {key: float(value) for key, value in scores.items()}, "g": float(gain),
                        "assignments": {"agreement": "C0" if gain > 0 else "B1"}}

    counts = {"parents": len(records), "by_stratum": {}, "total_by_arm": {name: Counter() for name in POLICIES}}
    for stratum in STRATA:
        group = [row for row in records.values() if row["stratum"] == stratum]
        quota = sum(row["assignments"]["agreement"] == "C0" for row in group)
        hash_order = sorted(group, key=assignment_rank)
        height_order = sorted(hash_order, key=lambda row: heights[row["id"]])
        for policy, order in (("height", height_order), ("hash", hash_order)):
            for index, row in enumerate(order):
                row["assignments"][policy] = "C0" if index < quota else "B1"
        by_assignment = {}
        for name in POLICIES:
            by_assignment[name] = {arm: sum(row["assignments"][name] == arm for row in group) for arm in ARMS}
            if by_assignment[name] != {"C0": quota, "B1": len(group) - quota}:
                raise ValueError(f"Unequal source allocation in {stratum}/{name}")
            counts["total_by_arm"][name].update(by_assignment[name])
        counts["by_stratum"][stratum] = {"parents": len(group), "C0_quota": quota, "by_assignment": by_assignment}

    save(output, {"schema": 1, "study_kind": "prediction_policy", "candidate_manifest_sha256": manifest_digest,
                  "reader_sha256": reader_digest, "policy_sha256": sha(Path(__file__)), "salt": SALT,
                  "items": list(records.values()), "pairs": [], "counts": counts,
                  "agreement_definition": "1 - Levenshtein/max(lengths) after frozen lexical normalization; either empty gives 0",
                  "routing_definition": "C0 if a(C) > max(a(A), a(B)); B1 otherwise",
                  "comparator_definition": "within each stratum, same C0 quota; lowest native glyph height then salted parent hash, or hash only"})
    return counts


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--readers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.candidate_manifest, args.readers, args.output), flush=True)
