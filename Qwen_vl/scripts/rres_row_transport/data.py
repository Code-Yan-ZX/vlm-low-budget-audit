"""Freeze an exposed development sample and a fresh label-blind TextVQA panel."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

from scripts.rres_counterfactual_train.data import TEXT, TRAIN_PIN, base_item, valid_frame
from scripts.rres_effect_distill.data import RUN as PREVIOUS, previous_inputs, selection_registry
from scripts.rres_keep_where.data import native_geometry, source_values, val_and_train_rows, visual_identity
from scripts.rres_repair.common import ROOT, UPSTREAM, read, sha
from scripts.rres_repair.prepare import save


RUN = ROOT / "Qwen_vl/outputs/rres_row_transport/run_20261127"
SALT = "rres-row-transport-20261127"
COUNTS = {"dev": 256, "test": 512}
TIMING_COUNT = 32
GATE_COUNT = 4


def rank(purpose, key):
    return sha256(f"{SALT}/{purpose}/{key}".encode()).digest()


def older_inputs():
    path = PREVIOUS / "data/manifest.json"
    freeze_path = PREVIOUS / "freeze.json"
    status_path = PREVIOUS / "status.json"
    frozen = {entry["path"]: entry.get("sha256") for entry in read(freeze_path)["files"]}
    if frozen.get(str(path)) != sha(path) or read(status_path)["stage"] != "inference_complete":
        raise ValueError("The predeclared development source has no matching frozen completed inference")
    manifest = read(path)
    by_parent = {item["source_image_id"]: item for item in manifest["items"]}
    tests = [item for item in manifest["items"] if item["role"] == "test_natural"]
    if len(by_parent) != 950 or len(tests) != 512 or len({item["parent"] for item in tests}) != len(tests):
        raise ValueError("The exposed development source does not cover its frozen 512 independent parents")
    chosen = sorted(tests, key=lambda item: rank("development_parent", item["parent"]))[:COUNTS["dev"]]
    return [item | {"role": "dev"} for item in chosen], by_parent, {
        str(source): sha(source) for source in (path, freeze_path, status_path)
    }


def enrollment_registry(previous):
    _, _, _, older, _ = previous_inputs()
    registry = selection_registry(older)
    for source_id, item in previous.items():
        registry.add(source_id, {
            "image_sha256": item["source_image_sha256"], "pixel_sha256": item["source_pixel_sha256"],
            "qwen_rgb_pixel_sha256": None, "dhash64": item["source_dhash64"], "image_size": item["original_wh"],
        }, f"{PREVIOUS}/data/manifest.json#{item['id']}")
    if not (previous.keys() | older.keys()) <= registry.parents:
        raise ValueError("An immediately preceding source roster escaped exposure filtering")
    return registry


def fresh_items(run, shards, registry, resize):
    pool = val_and_train_rows(shards, "train")
    if len(pool) != 34602:
        raise ValueError("Pinned source unexpectedly no longer supplies 34,602 TRAIN questions")
    parent_rows = {}
    for qid, row in pool.items():
        parent = row["image_id"]
        if parent in registry.parents:
            continue
        candidate = rank("question", f"{parent}/{qid}"), row
        if parent not in parent_rows or candidate[0] < parent_rows[parent][0]:
            parent_rows[parent] = candidate
    ordered = sorted(parent_rows, key=lambda parent: rank("test_parent", parent))
    print(f"Eligible fresh parent IDs before exact and perceptual image checks: {len(ordered)}", flush=True)

    items, selected, excluded = [], [], {}
    batch = COUNTS["test"]+128
    for start in range(0, len(ordered), batch):
        rows = [parent_rows[parent][1] for parent in ordered[start:start+batch]]
        raw = {locator: row["image"]["bytes"] for locator, row in source_values(rows, ["image"])}
        for row in rows:
            parent = row["image_id"]
            payload = raw.pop((row["source_parquet"], row["source_row"]))
            metadata = visual_identity(payload)
            reason = registry.reason(parent, metadata)
            if reason or not valid_frame(row, metadata):
                key = reason or "invalid_source_frame"
                excluded[key] = excluded.get(key, 0) + 1
                continue
            base = base_item(run, row, payload, metadata, "test")
            items.append(base | {"variant": "base", "native_kind": "stock", "source_wh": metadata["image_size"],
                                 "image_path": base["source_image_path"], "image_sha256": metadata["image_sha256"],
                                 "geometry": native_geometry(resize, metadata["image_size"])})
            selected.append(row)
            registry.add(parent, metadata, base["parent"])
            if len(items) == COUNTS["test"]:
                break
        if len(items) == COUNTS["test"]:
            break
    if len(items) != COUNTS["test"] or len({item["parent"] for item in items}) != COUNTS["test"]:
        raise ValueError("Fresh test roster is incomplete or includes a duplicated parent")
    # The complete roster is fixed before selecting any answer column.
    by_locator = {(row["source_parquet"], row["source_row"]): item["id"]
                  for row, item in zip(selected, items, strict=True)}
    targets = {}
    for locator, record in source_values(selected, ["answers"]):
        answers = record["answers"]
        if len(answers) != 10 or any(not isinstance(value, str) for value in answers):
            raise ValueError("TextVQA annotation does not contain ten official votes")
        targets[by_locator[locator]] = {"answers": answers}
    if set(targets) != {item["id"] for item in items}:
        raise ValueError("Fresh target membership differs from the label-blind roster")
    return items, targets, len(ordered), excluded


def build(run):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    shards = sorted(TEXT.glob("train-*.parquet"))
    pins = {entry["path"]: entry["sha256"] for entry in read(TRAIN_PIN)["source_shards"]}
    if len(shards) != 20 or set(map(str, shards)) != pins.keys() or any(sha(path) != pins[str(path)] for path in shards):
        raise ValueError("The 20 official TextVQA TRAIN shard hashes differ from the stored release")
    development, previous, dependencies = older_inputs()
    registry = enrollment_registry(previous)
    hist = registry.snapshot_counts()
    test, targets, eligible, excluded = fresh_items(run, shards, registry, smart_resize)
    if {item["source_image_id"] for item in test} & previous.keys():
        raise ValueError("Fresh tests overlap the preceding run")
    if len({item["id"] for item in development+test}) != sum(COUNTS.values()):
        raise ValueError("Dev and test question identifiers are not unique")
    gates = sorted(development, key=lambda item: rank("gate", item["parent"]))[:GATE_COUNT]
    timing = sorted(test, key=lambda item: rank("timing", item["parent"]))[:TIMING_COUNT]

    data = run / "data"
    save(data / "test_targets_private.json", {"targets": targets})
    save(data / "preparation_audit.json", {
        "selection_salt": SALT, "selected_counts": COUNTS, "gates_count": GATE_COUNT, "timing_count": TIMING_COUNT,
        "development": "Hash subset of 256 already exposed effect-distillation test originals. Their model results and labels are excluded from this data build and development rule inputs.",
        "before_selection": hist, "after_selection": registry.snapshot_counts(), "historical_rosters": registry.witness,
        "immediately_preceding_parents_excluded": len(previous), "fresh_parent_ids_before_encoded_checks": eligible,
        "excluded_fresh_candidates": excluded, "official_train_shards_sha256": pins,
        "source_files_sha256": dependencies,
        "notes": [
            "Fresh roster is one salted-hash released question per eligible salted-hash parent. Source paths, dimensions and shared native/+18 geometry use original raw bytes.",
            "Raw bytes, RGB and dHash are checked against historical and within-role references. Similarity screening is approximate and base-model pretraining exposure is unknown.",
            "The fresh official votes are fetched only after the roster is fixed. Development labels are intentionally absent.",
        ],
    })
    save(data / "manifest.json", {"items": development+test, "counts": COUNTS,
                                  "gates": [item["id"] for item in gates],
                                  "timing": [item["id"] for item in timing]})
    print(f"Prepared {len(development)} exposed dev parents and {len(test)} fresh held-out parents", flush=True)


def export_development_references(run, expected_rule_sha):
    """Release prior development-only labels and QA after the transport rule is fixed."""
    rule_path = Path(__file__).with_name("transport.py")
    protocol = ROOT / "docs/rres_row_transport_prereg_20261127.md"
    if sha(rule_path) != expected_rule_sha:
        raise ValueError("Transport rule bytes differ from the declared development freeze")
    data = run / "data"
    manifest = data / "manifest.json"
    items = {item["id"]: item for item in read(manifest)["items"] if item["role"] == "dev"}
    if len(items) != COUNTS["dev"]:
        raise ValueError("Development reference release requires the immutable 256-item roster")
    previous_targets = PREVIOUS / "data/test_targets_private.json"
    previous_scores = PREVIOUS / "analysis/scores.json"
    ledger = PREVIOUS / "requests.sqlite"
    labels = read(previous_targets)["targets"]
    scores = {(row["id"], row["arm"]): row for row in read(previous_scores) if row["id"] in items}
    arms = ("rres20", "question_uniform118")
    refs = {uid: {} for uid in items}
    with closing(sqlite3.connect(ledger.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        for identifier, arm, record_id, body in db.execute(
                "SELECT id, arm, record_id, payload_json FROM records "
                "WHERE kind='qa' AND arm IN ('rres20','question_uniform118')"):
            if identifier not in items:
                continue
            item = items[identifier]
            row = json.loads(body)
            score = scores[identifier, arm]
            geometry = item["geometry"][row["action"]]
            if (row["status"] != "complete" or row["image_path"] != item["image_path"]
                    or row["prompt"] != item["prompt"] or row["image_grid_thw"] != [geometry["grid"]]
                    or row["actual_keep_tokens"] != geometry["tokens"] or score["record_id"] != record_id
                    or score["text"] != row["text"] or not all(row["runtime_integrity"].values())):
                raise ValueError(f"Prior development replay differs from the frozen raw request: {identifier}/{arm}")
            names = ("action", "text", "output_token_ids", "rgb_sha256", "input_ids_sha256",
                     "image_grid_thw", "actual_keep_tokens", "seed", "truncated")
            refs[identifier][arm] = {name: row[name] for name in names} | {
                "record_id": record_id, "score": score["score"],
            }
    if any(set(per_arm) != set(arms) for per_arm in refs.values()):
        raise ValueError("Missing prior native or question-rule references in the dev subset")
    save(data / "dev_targets_private.json", {"targets": {uid: labels[uid] for uid in items}})
    save(data / "dev_references.json", {
        "items": refs,
        "provenance": {str(path): sha(path) for path in (manifest, previous_targets, previous_scores,
                                                        ledger, rule_path, protocol)},
        "scope": "Exposed development replays after rule freeze, with source raw generation and scoring receipts",
    })
    print(f"Exported {sum(map(len, refs.values()))} immutable old dev replay witnesses", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--export-development-references", metavar="FROZEN_TRANSPORT_SHA256")
    args = parser.parse_args()
    if args.export_development_references:
        export_development_references(args.run_dir.resolve(), args.export_development_references)
    else:
        build(args.run_dir.resolve())
