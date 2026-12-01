"""Build a label-blind independent TextVQA confirmation panel for the frozen axis rule."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

from scripts.rres_axis_sampling import axis
from scripts.rres_axis_sampling.data import RUN as SCREEN, extend_registry
from scripts.rres_context_strip.data import RUN as STRIP
from scripts.rres_counterfactual_train.data import (
    RUN as COUNTERFACTUAL, TEXT, TRAIN_PIN, Exposures, base_item, valid_frame,
)
from scripts.rres_effect_distill.data import RUN as DISTILL
from scripts.rres_keep_where.data import native_geometry, source_values, val_and_train_rows, visual_identity
from scripts.rres_patch_alignment.exposure import RUN as PATCH
from scripts.rres_repair.common import ROOT, UPSTREAM, read, sha
from scripts.rres_repair.prepare import save
from scripts.rres_row_transport.data import RUN as ROW


RUN = ROOT / "Qwen_vl/outputs/rres_axis_confirm/run_20261127"
DECODE = ROOT / "Qwen_vl/outputs/rres_conditional_decode/run_20261127"
AXIS_SHA256 = "dabbeece5411769b3bcfb8f8528a0128bbca632fd659b65a83bbf259bb6c0a41"
SALT = "rres-axis-confirm-20261127"
TEST_COUNT = 2048
TIMING_COUNT = 64
GATE_CLASSES = ("axis_horizontal", "uniform118", "rres20")


def rank(purpose, key):
    return sha256(f"{SALT}/{purpose}/{key}".encode()).digest()


def checked_roster(run, count):
    path = run / "data/manifest.json"
    freeze = run / "freeze.json"
    entries = {item["path"]: item.get("sha256") for item in read(freeze)["files"]}
    manifest_sha = sha(path)
    if entries.get(str(path)) != manifest_sha:
        raise ValueError(f"Historical exposure roster no longer matches its freeze: {path}")
    items = read(path)["items"]
    roster = {item["source_image_id"]: item for item in items}
    if len(roster) != count:
        raise ValueError(f"Expected {count} source parents in {path}, verified {len(roster)}")
    fields = ("source_image_sha256", "source_pixel_sha256", "source_dhash64", "original_wh")
    for item in items:
        first = roster[item["source_image_id"]]
        if any(item[field] != first[field] for field in fields):
            raise ValueError(f"Conflicting source identities for {item['source_image_id']} in {path}")
    return roster, {"manifest": str(path), "manifest_sha256": manifest_sha,
                    "freeze": str(freeze), "freeze_sha256": sha(freeze), "parents": count}


def historical_registry():
    registry = Exposures()
    exposure_path = PATCH / "data/exposure.json"
    source_rosters = {}
    counterfactual = {}
    for run, count in ((COUNTERFACTUAL, 950), (DISTILL, 950), (ROW, 768), (STRIP, 768), (SCREEN, 768), (DECODE, 128)):
        roster, witness = checked_roster(run, count)
        if run == COUNTERFACTUAL:
            counterfactual = roster
        if run == DECODE:
            fields = ("source_image_sha256", "source_pixel_sha256", "source_dhash64", "original_wh")
            if not roster.keys() <= counterfactual.keys() or any(
                    row[field] != counterfactual[source_id][field]
                    for source_id, row in roster.items() for field in fields):
                raise ValueError("Conditional-decoding exposure no longer matches its earlier source roster")
        extend_registry(registry, roster, witness["manifest"])
        source_rosters[run.parent.name] = witness
    return registry, {"earlier_exposure_index": {str(exposure_path): sha(exposure_path)},
                      "earlier_rosters": registry.witness, "recent_rosters": source_rosters}


def select_items(run, shards, registry, resize):
    pool = val_and_train_rows(shards, "train")
    if len(pool) != 34602 or len({row["image_id"] for row in pool.values()}) != 21953:
        raise ValueError("The pinned TRAIN pool does not match its official question and parent counts")
    parent_rows = {}
    for qid, row in pool.items():
        parent = row["image_id"]
        if parent in registry.parents:
            continue
        question_rank = rank("question", f"{parent}/{qid}")
        if parent not in parent_rows or question_rank < parent_rows[parent][0]:
            parent_rows[parent] = question_rank, row
    ordered = sorted(parent_rows, key=lambda parent: rank("test_parent", parent))
    print(f"Eligible TRAIN parents before raster checks: {len(ordered)}", flush=True)

    items, selected, rejected = [], [], Counter()
    block = TEST_COUNT + 128
    for start in range(0, len(ordered), block):
        rows = [parent_rows[parent][1] for parent in ordered[start:start + block]]
        raw = {locator: source["image"]["bytes"] for locator, source in source_values(rows, ["image"])}
        for row in rows:
            parent = row["image_id"]
            payload = raw.pop((row["source_parquet"], row["source_row"]))
            info = visual_identity(payload)
            if reason := registry.reason(parent, info):
                rejected[reason] += 1
                continue
            if not valid_frame(row, info):
                rejected["invalid_source_frame"] += 1
                continue
            item = base_item(run, row, payload, info, "test")
            items.append(item | {"variant": "base", "native_kind": "stock", "source_wh": info["image_size"],
                                 "image_path": item["source_image_path"], "image_sha256": info["image_sha256"],
                                 "geometry": native_geometry(resize, info["image_size"])})
            selected.append(row)
            registry.add(parent, info, item["parent"])
            if len(items) == TEST_COUNT:
                break
        if len(items) == TEST_COUNT:
            break
    if len(items) != TEST_COUNT or any(len({item[field] for item in items}) != TEST_COUNT
                                       for field in ("id", "parent", "image_sha256", "source_pixel_sha256")):
        raise ValueError("Independent confirmation roster is incomplete or has duplicated identities")
    return items, selected, len(ordered), rejected


def operational_rosters(items):
    def action(item):
        baseline, _, plan, _ = axis.policy(item)
        return "axis_horizontal" if plan else baseline

    actions = {item["id"]: action(item) for item in items}
    gate_order = [item["id"] for item in sorted(items, key=lambda item: rank("gate", item["parent"]))]
    if set(actions.values()) != set(GATE_CLASSES):
        raise ValueError("The fixed test cohort does not cover all frozen policy actions")
    gates = [next(uid for uid in gate_order if actions[uid] == name) for name in GATE_CLASSES]
    gates.append(next(uid for uid in gate_order if uid not in gates))
    timing = [item["id"] for item in sorted(items, key=lambda item: rank("timing", item["parent"]))
              if item["id"] not in gates][:TIMING_COUNT]
    return gates, timing, actions


def annotations(items, rows):
    locators = {(row["source_parquet"], row["source_row"]): item["id"]
                for row, item in zip(rows, items, strict=True)}
    targets = {}
    for locator, record in source_values(rows, ["answers"]):
        answers = record["answers"]
        if len(answers) != 10 or any(not isinstance(value, str) for value in answers):
            raise ValueError(f"Ten official votes are required for {locators[locator]}")
        targets[locators[locator]] = {"answers": answers}
    if targets.keys() != set(locators.values()):
        raise ValueError("The official vote keys differ from the locked panel")
    return targets


def build(run):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    rule_path = Path(axis.__file__).resolve()
    if sha(rule_path) != AXIS_SHA256:
        raise ValueError("The source-only gate policy differs from the previously frozen axis rule")
    shards = sorted(TEXT.glob("train-*.parquet"))
    pins = {entry["path"]: entry["sha256"] for entry in read(TRAIN_PIN)["source_shards"]}
    if len(shards) != 20 or set(map(str, shards)) != pins.keys() or any(sha(path) != pins[str(path)] for path in shards):
        raise ValueError("The 20 pinned local TextVQA TRAIN shards changed")
    registry, history = historical_registry()
    before = registry.snapshot_counts()
    items, rows, eligible, rejected = select_items(run, shards, registry, smart_resize)
    gates, timing, actions = operational_rosters(items)
    print("Locked test membership, gate actions and timing roster before reading official votes", flush=True)
    targets = annotations(items, rows)

    data = run / "data"
    counts = {"test": TEST_COUNT}
    save(data / "test_targets_private.json", {"targets": targets})
    save(data / "preparation_audit.json", {
        "selection_salt": SALT, "selected_counts": counts, "timing_count": TIMING_COUNT,
        "gate_actions": {uid: actions[uid] for uid in gates},
        "test_action_counts": Counter(actions.values()),
        "timing_action_counts": Counter(actions[uid] for uid in timing),
        "before_selection": before, "after_selection": registry.snapshot_counts(),
        "exposure_history": history, "official_train_shards_sha256": pins,
        "train_shards_pin": {str(TRAIN_PIN): sha(TRAIN_PIN)},
        "axis_source_sha256": {str(rule_path): AXIS_SHA256},
        "fresh_parent_ids_before_encoded_checks": eligible, "excluded_fresh_candidates": rejected,
        "notes": [
            "All previous rosters are provenance checks on stock source identity only. No earlier answers or scores were loaded.",
            "The full test cohort is ordered by seeded parent hash. The one released question per parent is chosen by seeded question hash before any visual checks. Test membership does not depend on the action or its eligibility.",
            "Gates take the first independently hashed ID for each required policy action, followed by the first remaining hashed ID. Timing takes the first 64 independent timing hashes outside the four gate IDs. These memberships are fixed before official vote extraction.",
            "Overlap checks cover known project exposure and the selected panel: parent ID, encoded SHA-256, exact RGB with dimensions, and 64-bit dHash within three bits and aspect ratio within a factor of 1.03. These checks do not establish novelty to model pretraining.",
        ],
    })
    save(data / "manifest.json", {"items": items, "counts": counts, "gates": gates, "timing": timing})
    print(f"Prepared {len(items)} fresh held-out parents with {len(timing)} separate timing IDs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    build(parser.parse_args().run_dir.resolve())
