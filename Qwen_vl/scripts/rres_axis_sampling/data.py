"""Freeze fresh TextVQA parents for an equal-budget one-axis resize comparison."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

from scripts.rres_context_strip.data import RUN as PREVIOUS, row_transport_inputs
from scripts.rres_counterfactual_train.data import TEXT, TRAIN_PIN
from scripts.rres_repair.common import ROOT, UPSTREAM, read, sha
from scripts.rres_repair.prepare import save
from scripts.rres_row_transport.data import (
    SALT as SHARED_TEST_SALT, enrollment_registry, fresh_items, older_inputs as effect_inputs,
)


RUN = ROOT / "Qwen_vl/outputs/rres_axis_sampling/run_20261127"
SALT = "rres-axis-sampling-20261127"
COUNTS = {"dev": 256, "test": 512}
BASELINE = "question_uniform118"


def rank(purpose, key):
    return sha256(f"{SALT}/{purpose}/{key}".encode()).digest()


def previous_strip():
    manifest = PREVIOUS / "data/manifest.json"
    freeze = PREVIOUS / "freeze.json"
    status = PREVIOUS / "status.json"
    entries = {entry["path"]: entry.get("sha256") for entry in read(freeze)["files"]}
    if sha(manifest) != entries.get(str(manifest)) or read(status)["stage"] != "inference_complete":
        raise ValueError("The previous context-strip manifest lacks its frozen completed-inference witness")
    items = read(manifest)["items"]
    exposed = {item["source_image_id"]: item for item in items}
    holdout = [item for item in items if item["role"] == "test"]
    if len(exposed) != 768 or len(holdout) != 512 or len({item["parent"] for item in holdout}) != 512:
        raise ValueError("The context-strip manifest does not supply 512 exposed original holdout parents")
    development = sorted(holdout, key=lambda item: rank("development", item["parent"]))[:COUNTS["dev"]]
    return [item | {"role": "dev"} for item in development], exposed, {
        str(path): sha(path) for path in (manifest, freeze, status)
    }


def extend_registry(registry, inputs, roster):
    for source_id, row in inputs.items():
        registry.add(source_id, {
            "image_sha256": row["source_image_sha256"], "pixel_sha256": row["source_pixel_sha256"],
            "dhash64": row["source_dhash64"], "image_size": row["original_wh"], "qwen_rgb_pixel_sha256": None,
        }, f"{roster}#{row['id']}")
    if not inputs.keys() <= registry.parents:
        raise ValueError("A previous source roster escaped the exposure registry")


def build(run):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    shards = sorted(TEXT.glob("train-*.parquet"))
    pins = {entry["path"]: entry["sha256"] for entry in read(TRAIN_PIN)["source_shards"]}
    if len(shards) != 20 or set(map(str, shards)) != pins.keys() or any(sha(path) != pins[str(path)] for path in shards):
        raise ValueError("The 20 pinned TextVQA TRAIN shard identities changed")
    development, strip, strip_deps = previous_strip()
    _, row, row_deps = row_transport_inputs()
    _, effect, effect_deps = effect_inputs()
    registry = enrollment_registry(effect)
    extend_registry(registry, row, "previous row-transport")
    extend_registry(registry, strip, "previous context-strip")
    before = registry.snapshot_counts()
    test, targets, eligible, rejected = fresh_items(run, shards, registry, smart_resize)
    items = development + test
    if (len({item["parent"] for item in items}) != sum(COUNTS.values())
            or len({item["id"] for item in items}) != len(items)):
        raise ValueError("Development and test parent or question IDs overlap")
    gates = sorted(development, key=lambda item: rank("gate", item["parent"]))[:4]
    timing = sorted(test, key=lambda item: rank("timing", item["parent"]))[:32]
    dest = run / "data"
    save(dest / "test_targets_private.json", {"targets": targets})
    save(dest / "preparation_audit.json", {
        "selection_salt": SALT, "fresh_selection_salt": SHARED_TEST_SALT, "selected_counts": COUNTS,
        "gates_count": len(gates), "timing_count": len(timing),
        "before_selection": before, "after_selection": registry.snapshot_counts(),
        "historical_rosters": registry.witness, "official_train_shards_sha256": pins,
        "source_files_sha256": strip_deps | row_deps | effect_deps,
        "excluded_previous_stage_parent_counts": {"strip": len(strip), "row": len(row), "effect": len(effect)},
        "fresh_parent_ids_before_encoded_checks": eligible, "excluded_fresh_candidates": rejected,
        "notes": [
            "Development is a fixed source-parent hash subset of the preceding context-strip held-out images. No previous annotations or QA outcomes are used to determine data membership.",
            "Fresh test parents follow the existing label-blind row-transport hash order after extending the history with all previous row transport and context strip source identities. Fresh test annotations are saved only after selection.",
            "Both arms take original stock input bytes. The primary natural sample is not enriched by candidate geometry, question template, prior model failures or OCR labels. Near-duplicate signatures cover recorded source inputs and do not address baseline pretraining.",
        ],
    })
    save(dest / "manifest.json", {"items": items, "counts": COUNTS,
                                  "gates": [item["id"] for item in gates],
                                  "timing": [item["id"] for item in timing]})
    print(f"Prepared {len(development)} exposed development and {len(test)} fresh held-out parents", flush=True)


def export_development(run, rule, expected_sha):
    """Release old comparator answers and dev labels only for a frozen rule."""
    if sha(rule) != expected_sha:
        raise ValueError("Axis resize implementation changed after the declared rule freeze")
    data = run / "data"
    manifest = data / "manifest.json"
    development = {item["id"]: item for item in read(manifest)["items"] if item["role"] == "dev"}
    if len(development) != COUNTS["dev"]:
        raise ValueError("The completed label-blind development roster is required")
    labels_path = PREVIOUS / "data/test_targets_private.json"
    scores_path = PREVIOUS / "analysis/scores.json"
    ledger = PREVIOUS / "requests.sqlite"
    labels = read(labels_path)["targets"]
    scores = {row["id"]: row for row in read(scores_path)
              if row["arm"] == BASELINE and row["id"] in development}
    refs = {}
    with closing(sqlite3.connect(ledger.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        for uid, rid, raw in db.execute(
                "SELECT id, record_id, payload_json FROM records WHERE kind='qa' AND arm=?", (BASELINE,)):
            if uid not in development:
                continue
            source = development[uid]
            row = json.loads(raw)
            score = scores[uid]
            geo = source["geometry"][row["action"]]
            if (uid in refs or row["status"] != "complete" or row["image_path"] != source["image_path"]
                    or row["prompt"] != source["prompt"] or row["image_grid_thw"] != [geo["grid"]]
                    or row["actual_keep_tokens"] != geo["tokens"] or not all(row["runtime_integrity"].values())
                    or score["role"] != "test" or score["parent"] != source["parent"]
                    or score["record_id"] != rid or score["text"] != row["text"] or score["action"] != row["action"]):
                raise ValueError(f"Previous baseline answer differs from the qualified scored source: {uid}")
            fields = ("action", "text", "output_token_ids", "rgb_sha256", "input_ids_sha256",
                      "image_grid_thw", "actual_keep_tokens", "seed", "truncated")
            refs[uid] = {BASELINE: {key: row[key] for key in fields} | {"record_id": rid, "score": score["score"]}}
    if refs.keys() != development.keys() or not development.keys() <= labels.keys():
        raise ValueError("Missing original dev labels or baseline responses")
    save(data / "dev_targets_private.json", {"targets": {uid: labels[uid] for uid in development}})
    save(data / "dev_references.json", {"items": refs, "provenance": {str(path): sha(path)
         for path in (manifest, labels_path, scores_path, ledger, rule)},
         "scope": "Frozen context-strip comparator for previously exposed development graphs only."})
    print(f"Verified and exported {len(refs)} old question-rule QA witnesses", flush=True)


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
