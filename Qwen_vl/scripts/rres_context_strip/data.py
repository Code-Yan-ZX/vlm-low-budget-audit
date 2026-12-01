"""Freeze a context-strip development roster and a genuinely fresh evaluation panel."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

from scripts.rres_counterfactual_train.data import TEXT, TRAIN_PIN
from scripts.rres_repair.common import ROOT, UPSTREAM, read, sha
from scripts.rres_repair.prepare import save
from scripts.rres_row_transport.data import (
    RUN as PREVIOUS, SALT as SHARED_TEST_SALT, enrollment_registry, fresh_items,
    older_inputs as effect_inputs,
)


RUN = ROOT / "Qwen_vl/outputs/rres_context_strip/run_20261127"
SALT = "rres-context-strip-20261127"
COUNTS = {"dev": 256, "test": 512}
BASELINE = "question_uniform118"


def rank(purpose, key):
    return sha256(f"{SALT}/{purpose}/{key}".encode()).digest()


def row_transport_inputs():
    manifest_path = PREVIOUS / "data/manifest.json"
    freeze_path = PREVIOUS / "freeze.json"
    status_path = PREVIOUS / "status.json"
    files = {entry["path"]: entry.get("sha256") for entry in read(freeze_path)["files"]}
    if files.get(str(manifest_path)) != sha(manifest_path) or read(status_path)["stage"] != "inference_complete":
        raise ValueError("The previous row-transport study lacks its frozen completed manifest")
    previous = read(manifest_path)["items"]
    exposed = {item["source_image_id"]: item for item in previous}
    holdout = [item for item in previous if item["role"] == "test"]
    if len(exposed) != 768 or len(holdout) != 512 or len({item["parent"] for item in holdout}) != 512:
        raise ValueError("The previous row-transport manifest does not supply 512 exposed test parents")
    development = sorted(holdout, key=lambda item: rank("development_parent", item["parent"]))
    return [item | {"role": "dev"} for item in development[:COUNTS["dev"]]], exposed, {
        str(path): sha(path) for path in (manifest_path, freeze_path, status_path)
    }


def build(run):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    shards = sorted(TEXT.glob("train-*.parquet"))
    pins = {entry["path"]: entry["sha256"] for entry in read(TRAIN_PIN)["source_shards"]}
    if len(shards) != 20 or set(map(str, shards)) != pins.keys() or any(sha(path) != pins[str(path)] for path in shards):
        raise ValueError("The 20 pinned official TextVQA TRAIN shards changed")
    development, exposed, deps = row_transport_inputs()
    _, effect, older_deps = effect_inputs()
    registry = enrollment_registry(effect)
    for source_id, item in exposed.items():
        registry.add(source_id, {
            "image_sha256": item["source_image_sha256"], "pixel_sha256": item["source_pixel_sha256"],
            "qwen_rgb_pixel_sha256": None, "dhash64": item["source_dhash64"], "image_size": item["original_wh"],
        }, f"{PREVIOUS}/data/manifest.json#{item['id']}")
    if not (exposed.keys() | effect.keys()) <= registry.parents:
        raise ValueError("A previously evaluated parent escaped the exposure registry")
    before = registry.snapshot_counts()
    test, targets, available, rejected = fresh_items(run, shards, registry, smart_resize)
    items = development + test
    if len({item["parent"] for item in items}) != sum(COUNTS.values()) or len({item["id"] for item in items}) != len(items):
        raise ValueError("Fresh and exposed panel IDs or parents intersect")
    gates = sorted(development, key=lambda item: rank("gate", item["parent"]))[:4]
    timing = sorted(test, key=lambda item: rank("timing", item["parent"]))[:32]
    data = run / "data"
    save(data / "test_targets_private.json", {"targets": targets})
    save(data / "preparation_audit.json", {
        "selection_salt": SALT, "fresh_selection_salt": SHARED_TEST_SALT, "selected_counts": COUNTS,
        "dev_reused_after_previous_test": 256, "all_row_transport_parents_in_exposure_cut": len(exposed),
        "fresh_parent_ids_before_encoded_checks": available, "excluded_fresh_candidates": rejected,
        "before_selection": before, "after_selection": registry.snapshot_counts(),
        "historical_rosters": registry.witness, "official_train_shards_sha256": pins,
        "source_files_sha256": deps | older_deps, "timing_count": len(timing), "gates_count": len(gates),
        "notes": [
            "Development is a new fixed hash subset of already evaluated row-transport holdout parents. It contains raw source paths and prompt metadata. Prior scores and answers remain unopened until the strip rule is frozen.",
            "The fresh roster uses the next eligible parents under the existing row-transport questions/parents hash ordering after adding all previous row-transport source parents to the history. Parent ID, encoded SHA, RGB SHA and dHash/aspect audits are applied before assignment. Published test labels are ten original votes fetched after roster fixation.",
            "Native and question +18% views share the same original stock source. Development and held-out questions differ at the source-parent level. Exposure auditing is only as complete as known project records and does not address baseline pretraining.",
        ],
    })
    save(data / "manifest.json", {"items": items, "counts": COUNTS,
                                  "gates": [item["id"] for item in gates],
                                  "timing": [item["id"] for item in timing]})
    print(f"Prepared {len(development)} exposed development and {len(test)} fresh test parents", flush=True)


def export_development(run, rule, expected_rule_sha):
    """Release only same-ID old comparator records after the strip rule is frozen."""
    if not rule.is_file() or sha(rule) != expected_rule_sha:
        raise ValueError("The supplied context-strip implementation does not match the declared frozen SHA")
    data = run / "data"
    manifest = data / "manifest.json"
    development = {item["id"]: item for item in read(manifest)["items"] if item["role"] == "dev"}
    if len(development) != COUNTS["dev"]:
        raise ValueError("Development comparator requires the completed label-free roster")
    labels_path = PREVIOUS / "data/test_targets_private.json"
    scores_path = PREVIOUS / "analysis/scores.json"
    ledger = PREVIOUS / "requests.sqlite"
    labels = read(labels_path)["targets"]
    scores = {row["id"]: row for row in read(scores_path)
              if row["arm"] == BASELINE and row["id"] in development}
    refs = {}
    with closing(sqlite3.connect(ledger.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        for uid, rid, raw in db.execute("SELECT id, record_id, payload_json FROM records WHERE kind='qa' AND arm=?",
                                       (BASELINE,)):
            if uid not in development:
                continue
            row = json.loads(raw)
            item = development[uid]
            score = scores[uid]
            geom = item["geometry"][row["action"]]
            if (uid in refs or row["status"] != "complete" or row["image_path"] != item["image_path"]
                    or row["prompt"] != item["prompt"] or row["image_grid_thw"] != [geom["grid"]]
                    or row["actual_keep_tokens"] != geom["tokens"] or not all(row["runtime_integrity"].values())
                    or score["text"] != row["text"] or score["record_id"] != rid
                    or score["role"] != "test" or score["parent"] != item["parent"]
                    or score["action"] != row["action"]):
                raise ValueError(f"Previously scored baseline request differs from the immutable row: {uid}")
            keys = ("action", "text", "output_token_ids", "rgb_sha256", "input_ids_sha256",
                    "image_grid_thw", "actual_keep_tokens", "seed", "truncated")
            refs[uid] = {BASELINE: {key: row[key] for key in keys} |
                         {"record_id": rid, "score": score["score"]}}
    if development.keys() != refs.keys() or not development.keys() <= labels.keys():
        raise ValueError("Missing prior question-rule responses or original votes for one or more dev parents")
    save(data / "dev_targets_private.json", {"targets": {uid: labels[uid] for uid in development}})
    save(data / "dev_references.json", {
        "items": refs, "provenance": {str(path): sha(path)
                                       for path in (manifest, labels_path, scores_path, ledger, rule)},
        "scope": "Already exposed row-transport test baseline responses released after the context-strip rule freeze.",
    })
    print(f"Exported {len(refs)} validated immutable baseline replay witnesses", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--export-development-references", type=Path, metavar="FROZEN_RULE_FILE")
    parser.add_argument("--rule-sha256", metavar="FROZEN_RULE_SHA256")
    args = parser.parse_args()
    if args.export_development_references:
        if not args.rule_sha256:
            parser.error("--rule-sha256 is required for development export")
        export_development(args.run_dir.resolve(), args.export_development_references.resolve(), args.rule_sha256)
    else:
        build(args.run_dir.resolve())
