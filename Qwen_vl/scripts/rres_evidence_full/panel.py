"""Freeze the official suites, per-request geometry, and authorized references."""

from argparse import ArgumentParser
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import sys

from scripts.rres_night_uniform.common import COUNTS, HAWK, ROOT, UPSTREAM, stable_order
from scripts.rres_night_uniform.prepare import timing_roster
from scripts.rres_repair.common import read, save, sha


HOME = ROOT / "Qwen_vl/outputs/rres_evidence_full"
RUN = HOME / "run_20261126"
PROTOCOL = ROOT / "docs/rres_evidence_full_prereg_20261126.md"
SHALLOW = ROOT / "Qwen_vl/outputs/rres_shallow_dense/run_20261124"
AUTO = ROOT / "Qwen_vl/outputs/rres_auto_roi/run_20261126"
TEXT = "TextVQA_VAL"
CAP = 2048
FIXED = 16
REPEATS = 2


def rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return list(map(json.loads, handle))


def index(sequence):
    result = {row["id"]: row for row in sequence}
    if len(result) != len(sequence):
        raise ValueError("Duplicate source question identity")
    return result


def prepare(run):
    path = run / "panel.json"
    if path.exists():
        raise FileExistsError(path)
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    data = SHALLOW / "data"
    items = index(read(data / "manifest.json")["items"])
    sizes = read(data / "source_sizes.json")
    geometry = read(data / "geometry.json")
    targets = read(data / "targets_private.json")["targets"]
    references = index(rows(data / "references.jsonl"))
    historical = index([row for row in rows(AUTO / "analysis/scores.jsonl") if row["role"] == "val"])
    hawk_native = {}
    for row in rows(HAWK / "analysis_20261120T013128_539811Z_2621759/scores.jsonl"):
        if row["arm"] == "full":
            hawk_native[row["id"]] = row
    if not items.keys() == targets.keys() == sizes.keys() == geometry.keys() == references.keys() == hawk_native.keys():
        raise ValueError("Official manifests and historical QA are not aligned")
    if Counter(item["dataset"] for item in items.values()) != COUNTS:
        raise ValueError("Official dataset counts differ from the protocol")
    if {uid for uid, item in items.items() if item["dataset"] == TEXT} != historical.keys():
        raise ValueError("Missing paired TextVQA history")
    for uid, item in items.items():
        width, height = sizes[uid]
        original = geometry[uid]["rres20"]
        pixels = math.ceil(original["pixels"] / 784 * 1.18) * 784
        h, w = smart_resize(height, width, factor=28, min_pixels=pixels, max_pixels=pixels)
        geometry[uid]["uniform118"] = {"pixels": pixels, "grid": [1, h // 14, w // 14], "tokens": h * w // 784}
        reference = references[uid]
        if reference["parent"] != item["parent"] or reference["grids"]["rres20"] != [original["grid"]]:
            raise ValueError(f"Historical image geometry mismatch for {uid}")
        raw = hawk_native[uid]
        if raw["parent"] != item["parent"] or raw["dataset"] != item["dataset"]:
            raise ValueError(f"Historical Full identity mismatch for {uid}")
        reference["scores"]["full"] = raw["score"]
        if uid in historical:
            old = historical[uid]
            if old["question"] != item["question"] or old["predictions"]["native"] != reference["predictions"]["rres20"]:
                raise ValueError(f"TextVQA history differs for {uid}")
            reference["predictions"]["uniform118"] = old["predictions"]["uniform118"]
            reference["scores"]["uniform118"] = old["scores"]["uniform118"]
            reference["predictions"]["previous_auto_roi"] = old["predictions"]["auto"]
            reference["scores"]["previous_auto_roi"] = old["scores"]["auto"]
    timing = timing_roster(items)
    gates = [next(uid for uid in timing if items[uid]["dataset"] == domain) for domain in COUNTS]
    gates.append(max(items, key=lambda uid: geometry[uid]["rres20"]["tokens"]))
    for name, value in (("items", items), ("geometry", geometry), ("references", references), ("targets", targets)):
        save(run / f"{name}.json", value)
    save(path, {
        "datasets": COUNTS, "timing": timing, "gates": list(dict.fromkeys(gates)),
        "main": {domain: stable_order([uid for uid, item in items.items() if item["dataset"] == domain],
                                      f"evidence-full-{domain}") for domain in COUNTS},
        "sha256": {name: sha(run / f"{name}.json") for name in ("items", "geometry", "references", "targets")},
    })
    shutil.copy2(PROTOCOL, run / PROTOCOL.name)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    prepare(parser.parse_args().run)
