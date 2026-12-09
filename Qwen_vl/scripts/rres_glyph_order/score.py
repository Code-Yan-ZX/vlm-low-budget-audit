"""Score a frozen natural glyph transcription panel with matched output formats."""

from collections import Counter
import re
from statistics import mean

import numpy as np

from scripts.rres_natural_roi.report import edit_distance


ARMS = ("whole_word", "prefix_first", "suffix_first")
_SPLIT = ("Transcribe the text exactly as shown in the image. PREFIX is all characters before the final two. "
          "SUFFIX is the final two characters in the order shown. Reply with one line using exactly this order: "
          "{order}. Do not print the labels.")
PROMPTS = {"whole_word": "Transcribe the text exactly as shown in the image. Copy the visible characters. Reply with the text only.",
           "prefix_first": _SPLIT.format(order="PREFIX|SUFFIX"), "suffix_first": _SPLIT.format(order="SUFFIX|PREFIX")}
WORD = re.compile(r"[a-zA-Z0-9]+\Z")


def parse(arm, reply):
    text = reply["text"].strip()
    if reply["truncated"]:
        return "truncated", "", ""
    if "\n" in text or "\r" in text:
        return "format", "", ""
    if arm == "whole_word":
        return ("valid", text[:-2].lower(), text[-2:].lower()) if WORD.fullmatch(text) else ("format", "", "")
    parts = text.split("|")
    if len(parts) != 2:
        return "format", "", ""
    prefix, suffix = parts if arm == "prefix_first" else tuple(reversed(parts))
    prefix, suffix = prefix.strip(), suffix.strip()
    if not WORD.fullmatch(prefix) or not WORD.fullmatch(suffix) or len(suffix) != 2:
        return "format", "", ""
    return "valid", prefix.lower(), suffix.lower()


def evaluate(arm, reply, target):
    target = target.strip()
    if len(target) not in range(5, 13) or not WORD.fullmatch(target):
        raise ValueError("Expected a natural 5 to 12 character ASCII target")
    target = target.lower()
    state, prefix, suffix = parse(arm, reply)
    word = prefix + suffix
    return {"parse": state, "prefix_exact": prefix == target[:-2], "suffix_exact": suffix == target[-2:],
            "predicted_length": len(word) if state == "valid" else None,
            "exact_length": state == "valid" and len(word) == len(target),
            "word_exact": word == target, "cer": edit_distance(word, target) / len(target)}


def contrast(by_parent, baseline, metric):
    deltas = np.asarray([float(values["suffix_first"][metric]) - float(values[baseline][metric])
                         for values in by_parent.values()])
    sample = np.random.default_rng(20261203).integers(0, len(deltas), size=(10000, len(deltas)))
    return {"net": float(deltas.sum()), "difference": float(deltas.mean()),
            "parent_bootstrap_95": np.quantile(deltas[sample].mean(axis=1), [0.025, 0.975]).tolist(),
            "positive": int((deltas > 0).sum()), "negative": int((deltas < 0).sum())}


def summarize(records, targets):
    pairs = {key: {} for key in targets}
    for row in records:
        actions = pairs[row["parent"]]
        arm = row["arm"]
        if arm not in ARMS or arm in actions:
            raise ValueError("Unknown or duplicate transcription arm")
        actions[arm] = evaluate(arm, row, targets[row["parent"]])
    if len(pairs) != 32 or any(set(values) != set(ARMS) for values in pairs.values()):
        raise ValueError("Expected all 32 formal parents with each of the three arms")
    metrics = ("suffix_exact", "prefix_exact", "word_exact", "cer")
    contrasts = {arm: {metric: contrast(pairs, arm, metric) for metric in metrics} for arm in ARMS[:2]}
    summary = {}
    for arm in ARMS:
        values = [pair[arm] for pair in pairs.values()]
        summary[arm] = {"parse": dict(Counter(r["parse"] for r in values)),
                        "valid_exact_target_length": sum(r["exact_length"] for r in values),
                        "valid_prediction_lengths": dict(sorted(Counter(r["predicted_length"] for r in values
                                                                        if r["parse"] == "valid").items())),
                        **{metric: mean(r[metric] for r in values) for metric in metrics}}
    split_pair = {key: cells for key, cells in pairs.items()
                  if all(cells[arm]["parse"] == "valid" for arm in ARMS[1:])}
    matched_length = {key: cells for key, cells in split_pair.items()
                      if all(cells[arm]["exact_length"] for arm in ARMS[1:])}
    diagnostics = {}
    for name, subset in (("both_split_formats_valid", split_pair), ("both_split_lengths_exact", matched_length)):
        diagnostics[name] = {"parents": len(subset), "suffix_first_minus_prefix_first": {
            metric: contrast(subset, "prefix_first", metric) for metric in metrics} if subset else {}}
    passed = (contrasts["prefix_first"]["suffix_exact"]["net"] >= 4
              and all(contrasts[arm]["word_exact"]["net"] >= 3 for arm in ARMS[:2])
              and all(summary[arm]["parse"].get("valid", 0) >= 29 for arm in ARMS[1:]))
    return {"by_arm": summary, "suffix_first_contrasts": contrasts, "diagnostics": diagnostics, "meets_pilot_gate": passed}
