"""Match natural-photo reader strata before observing any VLM answers."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re

import networkx as nx

from scripts.rres_auto_roi.analyze import exact
from scripts.rres_repair.common import read, save, sha


ARMS = ("native", "same_pixels", "source")
TARGET_PAIRS = 80
PILOT_MINIMUM = 16
CONFIRMATION_MINIMUM = 40
GUARDS = 24
UNRESOLVED = 24
HEIGHT_CALIPER = 1.5
TOKEN_RATIO = 1.15
LENGTH_CALIPER = 2
SALT = "natural-evidence-boundary-20261202"


def rank(role, key):
    return hashlib.sha256(f"{SALT}/{role}/{key}".encode()).hexdigest()


def label(row):
    views = row["views"]
    if all(views[arm]["both_exact"] for arm in ARMS):
        return "retained"
    if views["source"]["both_exact"] and all(views[arm]["neither_exact"] for arm in ARMS[:2]):
        return "source"
    return "unresolved"


def reader_index(manifest, roster, reader_path):
    record = read(reader_path)
    rows = {row["id"]: row for row in record["rows"]}
    if record["manifest_sha256"] != sha(manifest) or rows.keys() != roster.keys() or len(rows) != len(record["rows"]):
        raise ValueError("The independent reader records must cover precisely the candidate manifest")
    labels = {}
    for uid, row in rows.items():
        item = roster[uid]
        if row["parent"] != item["parent"] or row["stratum"] != item["stratum"] or set(row["views"]) != set(ARMS):
            raise ValueError(f"Reader input identity changed: {uid}")
        for arm, view in row["views"].items():
            names = {"secondary", "easyocr", "tesseract"} & view.keys()
            if len(names) != 1:
                raise ValueError(f"Expected one independently trained secondary reader: {uid}/{arm}")
            outputs = [view[name] for name in ("ppocr", *names)]
            scores = [exact(output["transcript"]) == exact(item["gold"]) for output in outputs]
            if (any(output["exact"] is not score for output, score in zip(outputs, scores, strict=True))
                    or view["both_exact"] is not all(scores) or view["neither_exact"] is not (not any(scores))):
                raise ValueError(f"Reader agreement disagrees with its two transcripts: {uid}/{arm}")
        labels[uid] = label(row)
        if row["group"] != labels[uid]:
            raise ValueError(f"Reader label changed: {uid}")
    return labels


def word_shape(word):
    alpha = any(char.isalpha() for char in word)
    digit = any(char.isdecimal() for char in word)
    if alpha and digit:
        return "alphanumeric"
    if digit:
        return "numeric"
    return "alphabetic" if alpha else "other"


def question_family(text):
    if re.search(r"\b(number|digit|year|date|time|price|score|phone)\b", text, re.I):
        return "number"
    if re.search(r"\b(name|brand|company|team|store|street|city)\b", text, re.I):
        return "name"
    return "literal"


def matching_distance(source, retained):
    a, b = source["gold"], retained["gold"]
    height = abs(source["glyph_height_native"] - retained["glyph_height_native"])
    length = abs(len(a) - len(b))
    token_ratios = []
    for arm in ARMS[:2]:
        _, source_h, source_w = source["views"][arm]["grid"]
        _, retained_h, retained_w = retained["views"][arm]["grid"]
        k_source = source_h * source_w // 4
        k_retained = retained_h * retained_w // 4
        token_ratios.append(max(k_source, k_retained) / min(k_source, k_retained))
    if (height > HEIGHT_CALIPER or length > LENGTH_CALIPER or max(token_ratios) > TOKEN_RATIO
            or word_shape(a) != word_shape(b)):
        return None
    family_mismatch = question_family(source["question"]) != question_family(retained["question"])
    region_mismatch = source["cue_true_cell"] != retained["cue_true_cell"]
    cost = (height / HEIGHT_CALIPER + length / LENGTH_CALIPER + (max(token_ratios) - 1) / (TOKEN_RATIO - 1)
            + 0.35 * family_mismatch + 0.10 * region_mismatch)
    return {"cost": cost, "height_difference_px": height, "string_length_difference": length,
            "token_count_ratios": token_ratios, "same_question_family": not family_mismatch,
            "same_true_cell": not region_mismatch, "word_shape": word_shape(a)}


def pairs_for(roster, labels):
    def ordered(group):
        return sorted((uid for uid, item in roster.items() if labels[uid] == group and item["stratum"] != "guard"),
                      key=lambda uid: rank(group, uid))

    sources, retained = ordered("source"), ordered("retained")
    if not sources or not retained:
        return [], {"source_without_eligible_partner": len(sources), "eligible_edges": 0}
    graph = nx.Graph()
    choices = {}
    for source in sources:
        for keep in retained:
            distance = matching_distance(roster[source], roster[keep])
            if distance is not None:
                graph.add_edge(source, keep, weight=round(10**8 * distance["cost"]))
                choices[source, keep] = distance
    pairs = []
    for left, right in nx.min_weight_matching(graph):
        source, keep = (left, right) if (left, right) in choices else (right, left)
        pairs.append({"source": source, "retained": keep, "distance": choices[source, keep]})
    return pairs, {"source_without_eligible_partner": len(sources) - len({src for src, _ in choices}),
                   "eligible_edges": len(choices)}


def prepare(manifest, reader_path, output):
    if output.exists():
        raise FileExistsError(f"Preserving the prior panel: {output}")
    candidates = read(manifest)["items"]
    roster = {row["id"]: row for row in candidates}
    if len(roster) != len(candidates) or len({row["parent"] for row in candidates}) != len(candidates):
        raise ValueError("Expected one question per unique candidate parent")
    labels = reader_index(manifest, roster, reader_path)
    matched, diagnostics = pairs_for(roster, labels)
    chosen = sorted(matched, key=lambda row: rank("pair", row["source"]))[:TARGET_PAIRS]
    ordered = []
    for index, pair in enumerate(chosen, start=1):
        pair["pair_id"] = f"pair_{index:03d}"
        ordered.extend({"id": pair[group], "group": group, "pair_id": pair["pair_id"]}
                       for group in ("source", "retained"))
    extras = {"guard": [uid for uid, row in roster.items() if row["stratum"] == "guard"],
              "unresolved": [uid for uid, row in roster.items()
                             if row["stratum"] != "guard" and labels[uid] == "unresolved"]}
    for group, limit in (("guard", GUARDS), ("unresolved", UNRESOLVED)):
        for uid in sorted(extras[group], key=lambda key: rank(group, key))[:limit]:
            ordered.append({"id": uid, "group": group, "pair_id": None})
    by_height = {stratum: Counter(labels[row["id"]] for row in candidates if row["stratum"] == stratum)
                 for stratum in sorted({row["stratum"] for row in candidates})}
    n = len(chosen)
    decision = "confirmation_capable" if n >= CONFIRMATION_MINIMUM else "exploratory" if n >= PILOT_MINIMUM else "insufficient_overlap"
    result = {"schema": 1, "candidate_manifest_sha256": sha(manifest), "reader_sha256": sha(reader_path),
              "candidate_parents": len(roster), "candidate_reader_labels_by_height": by_height,
              "target_pairs": TARGET_PAIRS, "pilot_minimum_pairs": PILOT_MINIMUM,
              "confirmation_minimum_pairs": CONFIRMATION_MINIMUM,
              "selection_status": decision, "matched_pairs_available": len(matched), "pairs": chosen,
              "calipers": {"height_px": HEIGHT_CALIPER, "length_characters": LENGTH_CALIPER, "token_ratio": TOKEN_RATIO,
                           "word_shape_exact": True},
              "matching_diagnostics": diagnostics, "items": ordered,
              "matching_runtime": {"networkx": nx.__version__},
              "guard_and_unresolved_are_fixed_hash_samples": True}
    save(output, result)
    return {key: result[key] for key in ("candidate_reader_labels_by_height", "matched_pairs_available", "selection_status")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--readers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.candidate_manifest.resolve(), args.readers.resolve(), args.output.resolve()), flush=True)
