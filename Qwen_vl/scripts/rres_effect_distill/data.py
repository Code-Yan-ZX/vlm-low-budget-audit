"""Reuse only the frozen fitting split and select an independent natural panel."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys

from scripts.rres_counterfactual_train.data import (
    Exposures, RUN as PREVIOUS, TEXT, TRAIN_PIN, base_item, valid_frame,
)
from scripts.rres_keep_where.data import native_geometry, source_values, val_and_train_rows, visual_identity
from scripts.rres_repair.common import ROOT, UPSTREAM, read, sha
from scripts.rres_repair.prepare import save, write_new


RUN = ROOT / "Qwen_vl/outputs/rres_effect_distill/run_20261127"
SALT = "rres-effect-distill-20261127"
FIT_COUNTS = {"fit_edit": 236, "fit_natural": 256}
NEW_COUNTS = {"dev_natural": 64, "test_natural": 512}
TIMING = 32


def rank(purpose, key):
    return sha256(f"{SALT}/{purpose}/{key}".encode()).digest()


def previous_inputs():
    manifest_path = PREVIOUS / "data/manifest.json"
    fit_path = PREVIOUS / "data/fit_targets_private.json"
    freeze_path = PREVIOUS / "freeze.json"
    recorded = {row["path"]: row.get("sha256") for row in read(freeze_path)["files"]}
    digests = {str(path): sha(path) for path in (manifest_path, fit_path)}
    if any(recorded.get(path) != digest for path, digest in digests.items()):
        raise ValueError("The previous training roster or fitting targets changed after freeze")
    manifest = read(manifest_path)
    fit = [item for item in manifest["items"] if item["role"] in FIT_COUNTS]
    fit_ids = {item["id"] for item in fit}
    if (Counter(item["role"] for item in fit) != FIT_COUNTS
            or len(fit_ids) != len(fit) or manifest["edit_families"] != 118
            or set(read(fit_path)["targets"]) != fit_ids):
        raise ValueError("The previous fitting roles or labels do not match the declared reuse")
    old_gates = [uid for uid in manifest["gates"] if uid in fit_ids]
    if len(old_gates) != 2:
        raise ValueError("Expected both fitting versions of the prior immutable gate family")
    unique = {item["source_image_id"]: item for item in manifest["items"]}
    if len(unique) != 950 or len({item["parent"] for item in fit}) != 374:
        raise ValueError("The previous source roster is incomplete")
    return fit, fit_path, old_gates, unique, digests | {str(freeze_path): sha(freeze_path)}


def selection_registry(previous):
    registry = Exposures()
    for source_id, item in previous.items():
        registry.add(source_id, {
            "image_sha256": item["source_image_sha256"], "pixel_sha256": item["source_pixel_sha256"],
            "qwen_rgb_pixel_sha256": None, "dhash64": item["source_dhash64"], "image_size": item["original_wh"],
        }, f"{PREVIOUS}/data/manifest.json#{item['id']}")
    if not previous.keys() <= registry.parents:
        raise ValueError("Missing prior study source exposure")
    return registry


def fresh_natural(run, shards, registry, resize):
    pool = val_and_train_rows(shards, "train")
    grouped = defaultdict(list)
    for qid, row in pool.items():
        grouped[row["image_id"]].append(qid)
    if len(pool) != 34602 or len(grouped) != 21953:
        raise ValueError("Pinned TextVQA TRAIN source roster does not match the reference")
    parent_order = sorted(grouped.keys() - registry.parents, key=lambda key: rank("parent", key))
    candidates = [pool[min(grouped[parent], key=lambda qid: rank("question", f"{parent}/{qid}"))]
                  for parent in parent_order]
    roles = [role for role, count in NEW_COUNTS.items() for _ in range(count)]
    items, selected, rejected = [], [], Counter()
    block = len(roles) + 128
    print(f"Eligible source parents before raster checks: {len(parent_order)}", flush=True)
    for start in range(0, len(candidates), block):
        shortlist = candidates[start:start+block]
        payloads = {locator: source["image"]["bytes"] for locator, source in source_values(shortlist, ["image"])}
        for row in shortlist:
            source_id = row["image_id"]
            payload = payloads.pop((row["source_parquet"], row["source_row"]))
            info = visual_identity(payload)
            if reason := registry.reason(source_id, info):
                rejected[reason] += 1
                continue
            if not valid_frame(row, info):
                rejected["invalid_source_frame"] += 1
                continue
            role = roles[len(items)]
            item = base_item(run, row, payload, info, role)
            items.append(item | {"variant": "base", "native_kind": "stock", "source_wh": info["image_size"],
                                 "image_path": item["source_image_path"], "image_sha256": info["image_sha256"],
                                 "geometry": native_geometry(resize, info["image_size"])})
            selected.append(row)
            registry.add(source_id, info, item["parent"])
            if len(items) == len(roles):
                break
        if len(items) == len(roles):
            break
    if len(items) != len(roles):
        raise ValueError(f"Expected {len(roles)} fresh natural parents, found {len(items)}")
    # Human votes are read only after the role and question selection is complete.
    ids = {(row["source_parquet"], row["source_row"]): item for row, item in zip(selected, items, strict=True)}
    targets = defaultdict(dict)
    for locator, record in source_values(selected, ["answers"]):
        item = ids[locator]
        answers = record["answers"]
        if len(answers) != 10 or any(not isinstance(x, str) for x in answers):
            raise ValueError(f"Missing ten official human votes for {item['id']}")
        targets[item["role"]][item["id"]] = {"answers": answers}
    if {role: len(rows) for role, rows in targets.items()} != NEW_COUNTS:
        raise ValueError("New target membership does not match frozen roles")
    return items, targets, dict(rejected), len(parent_order)


def build(run):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    shards = sorted(TEXT.glob("train-*.parquet"))
    pins = {entry["path"]: entry["sha256"] for entry in read(TRAIN_PIN)["source_shards"]}
    if len(shards) != 20 or set(map(str, shards)) != pins.keys() or any(sha(path) != pins[str(path)] for path in shards):
        raise ValueError("Pinned official TextVQA TRAIN shards changed")
    fit, fit_path, fit_gates, previous, dependencies = previous_inputs()
    registry = selection_registry(previous)
    history = registry.snapshot_counts()
    fresh, targets, rejected, eligible_parents = fresh_natural(run, shards, registry, smart_resize)
    if {item["source_image_id"] for item in fresh} & previous.keys():
        raise ValueError("New dev/test image source ID intersects the previous study")
    if len({item["parent"] for item in fresh}) != len(fresh):
        raise ValueError("New dev and test roles share parents")
    tests = [item for item in fresh if item["role"] == "test_natural"]
    stock_gates = sorted(tests, key=lambda item: rank("gate_stock", item["parent"]))[:2]
    gates = fit_gates + [item["id"] for item in stock_gates]
    timing = sorted((item for item in tests if item["id"] not in gates),
                    key=lambda item: rank("timing", item["parent"]))[:TIMING]
    items = fit + fresh
    counts = FIT_COUNTS | NEW_COUNTS
    if Counter(item["role"] for item in items) != counts or len({item["id"] for item in items}) != len(items):
        raise ValueError("Final manifest role or ID mismatch")
    data = run / "data"
    write_new(data / "fit_targets_private.json", fit_path.read_bytes())
    for split in ("dev", "test"):
        save(data / f"{split}_targets_private.json", {"targets": targets[f"{split}_natural"]})
    save(data / "preparation_audit.json", {
        "selection_salt": SALT, "counts": counts, "edit_families": 118, "timing_count": TIMING,
        "fit_reuse": {"rows": len(fit), "parents": 374, "prior_run": str(PREVIOUS),
                      "literal_groups": 118, "natural_anchors": 256,
                      "fit_targets_byte_sha256": sha(fit_path), "previous_heldout_targets_read": False},
        "previous_all_parents_in_exposure_cut": len(previous),
        "historical_rosters": registry.witness,
        "history_registry_before_fresh_selection": history, "history_registry_after_fresh_selection": registry.snapshot_counts(),
        "eligible_before_raster_checks": eligible_parents, "rejected": rejected,
        "official_train_shards_sha256": pins, "source_files_sha256": dependencies,
        "notes": [
            "Only the previous 492 fitting rows and matching private training answers are reused. Old dev/test paths and labels do not enter the new run.",
            "All 950 old source parents and their available raw bytes/RGB/dHash identities are in the fresh exclusion registry. Earlier recorded inputs, official VAL, reserved confirmation, and recent keep-where, phase and transplant studies remain excluded.",
            "New natural role selection and image checks finish before reading the ten official votes. Native and question-based scale routing share the same new original image bytes. Near-duplicate screening is heuristic; base pretraining exposure remains unknown.",
        ],
    })
    save(data / "manifest.json", {"items": items, "counts": counts, "edit_families": 118, "gates": gates,
                                  "timing": [item["id"] for item in timing]})
    print(f"Prepared new dev/test parents {NEW_COUNTS} and reused {len(fit)} frozen fit rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    build(parser.parse_args().run_dir.resolve())
