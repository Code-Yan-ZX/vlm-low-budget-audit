"""Freeze the selected replay cohorts and a parent-random TextVQA comparison sample."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from scripts.rres_repair.common import ROOT, read, save, sha

OUTPUTS = ROOT / "Qwen_vl/outputs"
RUN = OUTPUTS / "rres_resolution_abc/run_20261122"
REPLAY = OUTPUTS / "rres_resolution_diagnostic/cpu_20261122"
NIGHT = OUTPUTS / "rres_night_uniform/run_20261120"
HAWK = OUTPUTS / "hawk_full/run_20261118"
DATASET = "TextVQA_VAL"
SALT = "rres-resolution-abc-20261122"
LOW_ARMS = ("uniform85", "rres20", "uniform106", "uniform112")
HIGH_ARMS = ("hawk20", "full")
GROUPS = {"high_only": 129, "low_only": 26, "ordinary": 128}
TIMING_COUNT = 12
NATURAL_CAP = 2048
PREPARED = ("manifest.json", "targets_private.json", "references.json")


def source(path):
    return {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)}


def hash_order(role, key):
    return hashlib.sha256(f"{SALT}/{role}/{key}".encode("utf-8")).hexdigest()


def read_index(path, *, arm=None):
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["dataset"] != DATASET or (arm is not None and row["arm"] != arm):
                continue
            if row["id"] in rows:
                raise ValueError(f"Duplicate source score row: {path}: {row['id']}")
            rows[row["id"]] = row
    return rows


def cohort_groups(replay_rows, trim, uniform, full):
    groups = {}
    for uid, replay_row in replay_rows.items():
        parents = {row[uid]["parent"] for row in (trim, uniform, full)}
        if parents != {replay_row["parent"]}:
            raise ValueError(f"Replay parent mismatch: {uid}")
    for uid, full_row in full.items():
        scores = {
            "uniform85": trim[uid]["scores"]["uniform85"],
            **{arm: uniform[uid]["scores"][arm] for arm in (*LOW_ARMS[1:], "hawk20")},
            "full": full_row["score"],
        }
        predictions = {
            "uniform85": trim[uid]["predictions"]["uniform85"],
            **{arm: uniform[uid]["predictions"][arm] for arm in (*LOW_ARMS[1:], "hawk20")},
            "full": full_row["text"],
        }
        grids = {
            "uniform85": trim[uid]["grids"]["uniform85"],
            **{arm: uniform[uid]["grids"][arm] for arm in LOW_ARMS[1:]},
        }
        lows = {scores[arm] for arm in LOW_ARMS}
        highs = {scores[arm] for arm in HIGH_ARMS}
        group = None
        if lows == {0.0} and highs == {1.0}:
            if predictions["full"].strip().casefold() == predictions["hawk20"].strip().casefold():
                group = "high_only"
        elif lows == {1.0} and highs == {0.0}:
            group = "low_only"
        if group is None:
            continue
        expected = {
            "id": uid, "parent": full_row["parent"], "group": group,
            "scores": scores, "predictions": predictions, "low_grids": grids,
        }
        if replay_rows.get(uid) != expected:
            raise ValueError(f"Frozen replay row differs from recalculated official sources: {uid}")
        groups[uid] = group
    if set(groups) != set(replay_rows):
        raise ValueError("Frozen replay selection differs from independently recalculated cohorts")
    if Counter(groups.values()) != {key: GROUPS[key] for key in ("high_only", "low_only")}:
        raise ValueError("Frozen replay cohort counts changed")
    return groups


def sample_ordinary(items, groups):
    selected = [items[uid] for uid in groups]
    selected_parents = {row["parent"] for row in selected}
    selected_bytes = {row["image_sha256"] for row in selected}
    selected_pixels = {row["pixel_sha256"] for row in selected}
    by_parent = defaultdict(list)
    blocked_parents = set(selected_parents)
    for row in items.values():
        parent = row["parent"]
        by_parent[parent].append(row)
        if row["image_sha256"] in selected_bytes or row["pixel_sha256"] in selected_pixels:
            blocked_parents.add(parent)
    eligible = set(by_parent) - blocked_parents
    ordinary = []
    seen_bytes = set()
    seen_pixels = set()
    for parent in sorted(eligible, key=lambda value: hash_order("ordinary-parent", value)):
        row = min(by_parent[parent], key=lambda value: hash_order("ordinary-question", value["id"]))
        if row["image_sha256"] in seen_bytes or row["pixel_sha256"] in seen_pixels:
            raise ValueError(f"Unexpected duplicate source image under distinct eligible parents: {parent}")
        seen_bytes.add(row["image_sha256"])
        seen_pixels.add(row["pixel_sha256"])
        ordinary.append(row)
        if len(ordinary) == GROUPS["ordinary"]:
            break
    if len(ordinary) != GROUPS["ordinary"]:
        raise ValueError("Insufficient ordinary parents")
    timing = sorted(ordinary, key=lambda row: hash_order("timing-parent", row["parent"]))[:TIMING_COUNT]
    return [row["id"] for row in ordinary], [row["id"] for row in timing], len(eligible)


def historical(db, db_path, item, arm, score):
    uid = item["id"]
    row = db.execute(
        "SELECT record_id,dataset,parent,payload_json FROM records "
        "WHERE kind='qa' AND id=? AND arm=? AND repeat=0 AND cap=?",
        (uid, arm, NATURAL_CAP),
    ).fetchone()
    if row is None:
        raise ValueError(f"Missing historical record: {uid}/{arm}")
    record_id, dataset, parent, payload = row
    native = json.loads(payload)
    if (
        dataset != DATASET or parent != item["parent"] or native["id"] != uid
        or native["dataset"] != dataset or native["parent"] != parent
        or native["image_path"] != item["image_path"] or native["prompt"] != item["prompt"]
        or native["status"] != "complete" or native["force_length"] or native["truncated"]
        or not native["text"].strip() or not native["stopped_on_eos"]
        or len(native["output_token_ids"]) != native["generated_tokens"]
        or native["actual_keep_tokens"] != native["initial_visual_tokens"]
        or native["pruning"]["applied"]
    ):
        raise ValueError(f"Historical native request was not a matching complete stock record: {uid}/{arm}")
    native["raw_record"] = {
        "path": str(db_path), "record_id": record_id, "kind": "qa", "id": uid,
        "arm": arm, "repeat": 0, "cap": NATURAL_CAP,
        "payload_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }
    native["score"] = score
    return native


def validate_source_image(item):
    path = Path(item["image_path"])
    if sha(path) != item["image_sha256"]:
        raise ValueError(f"Source image bytes changed: {path}")


def verify(run):
    data = Path(run) / "data"
    audit = read(data / "lineage.json")
    for name in PREPARED:
        if sha(data / name) != audit["files"][name]:
            raise ValueError(f"Prepared file changed: {data / name}")
    return audit


def prepare(run):
    data = Path(run).resolve() / "data"
    if (data / "lineage.json").exists():
        return verify(run)
    replay_summary = REPLAY / "summary.json"
    replay_path = REPLAY / "cohorts.jsonl"
    summary = read(replay_summary)
    origins = {key: Path(row["path"]) for key, row in summary["inputs"].items()}
    score_origins = {key: source(path) for key, path in origins.items()}
    if (
        summary["questions_examined"] != 5000 or summary["cohorts_sha256"] != sha(replay_path)
        or any(origin["sha256"] != summary["inputs"][key]["sha256"] for key, origin in score_origins.items())
    ):
        raise ValueError("Replay or its official score sources changed")
    with replay_path.open(encoding="utf-8") as handle:
        cohort_rows = list(map(json.loads, handle))
    replay_rows = {row["id"]: row for row in cohort_rows}
    if len(cohort_rows) != len(replay_rows):
        raise ValueError("Replay contains duplicate question IDs")

    panel_path = NIGHT / "panel.json"
    manifest_path = HAWK / "data/manifest.json"
    targets_path = HAWK / "data/targets_private.json"
    geometry_path = NIGHT / "data/geometry.json"
    night_freeze = NIGHT / "freeze.json"
    night_audit_path = NIGHT / "independent_audit/completion.json"
    night_audit = read(night_audit_path)
    panel = read(panel_path)
    inventories = [source(path) for path in (panel_path, manifest_path, targets_path, geometry_path)]
    inventory_hashes = {row["path"]: row["sha256"] for row in read(night_freeze)["files"]}
    if (
        not night_audit["complete"] or night_audit["score_disagreements"]
        or night_audit["freeze_sha256"] != sha(night_freeze)
        or Path(panel["items_manifest"]) != manifest_path or Path(panel["targets"]) != targets_path
        or any(row["sha256"] != inventory_hashes[row["path"]] for row in inventories)
    ):
        raise ValueError("Official corpus differs from the audited NightUniform inventory")

    inventory = [row for row in read(manifest_path)["items"] if row["dataset"] == DATASET]
    items = {row["id"]: row for row in inventory}
    geometry = read(geometry_path)
    all_targets = read(targets_path)["targets"]
    trim = read_index(origins["trim"])
    uniform = read_index(origins["uniform"])
    full = read_index(origins["high"], arm="full")
    if (
        len(inventory) != 5000 or len(items) != 5000 or set(panel["main"][DATASET]) != set(items)
        or set(items) != set(trim) or set(items) != set(uniform) or set(items) != set(full)
    ):
        raise ValueError("Official 5,000-question TextVQA manifest alignment failed")
    for uid, item in items.items():
        if (
            {trim[uid]["parent"], uniform[uid]["parent"], full[uid]["parent"]} != {item["parent"]}
            or item["parent"] != "pixel_" + item["pixel_sha256"]
            or all_targets[uid]["dataset"] != DATASET
            or all_targets[uid]["source_id"] != item["source_id"]
            or len(all_targets[uid]["answers"]) != 10
        ):
            raise ValueError(f"Official TextVQA source identity mismatch: {uid}")
    groups = cohort_groups(replay_rows, trim, uniform, full)
    ordinary, timing, eligible_count = sample_ordinary(items, groups)
    groups.update((uid, "ordinary") for uid in ordinary)

    a_path = NIGHT / "requests.sqlite"
    c_path = HAWK / "results.sqlite3"
    c_status_path = HAWK / "status.json"
    a_source, c_source = source(a_path), source(c_path)
    if (
        a_source["sha256"] != night_audit["request_db_sha256"]
        or read(c_status_path)["stage"] != "complete"
        or any(path.with_name(path.name + "-wal").stat().st_size for path in (a_path, c_path))
    ):
        raise ValueError("Historical ledgers are incomplete or differ from their audit")

    manifest = []
    refs = {}
    targets = {}
    with (
        closing(sqlite3.connect(a_path.as_uri() + "?mode=ro&immutable=1", uri=True)) as a_db,
        closing(sqlite3.connect(c_path.as_uri() + "?mode=ro&immutable=1", uri=True)) as c_db,
    ):
        for uid, group in groups.items():
            item = items[uid]
            a_score, c_score = uniform[uid], full[uid]
            a = historical(a_db, a_path, item, "uniform106", a_score["scores"]["uniform106"])
            c = historical(c_db, c_path, item, "full", c_score["score"])
            a_geometry = geometry[uid]["uniform106"]
            a_grid = a_geometry["grid"]
            c_grid = item["image_grid_thw"]
            if (
                a["source_image_size"] != c["source_image_size"] or a["rendered_prompt"] != c["rendered_prompt"]
                or a["image_grid_thw"] != [a_grid] or c["image_grid_thw"] != [c_grid]
                or a["min_pixels"] != a_geometry["pixels"] or a["max_pixels"] != a_geometry["pixels"]
                or a["actual_keep_tokens"] != a_geometry["tokens"]
                or c["actual_keep_tokens"] != item["native_visual_tokens"]
                or a["actual_keep_tokens"] >= c["actual_keep_tokens"]
                or a["text"] != a_score["predictions"]["uniform106"]
                or a["output_token_ids"] != a_score["output_ids"]["uniform106"]
                or c["text"] != c_score["text"] or c["generated_tokens"] != c_score["generated_tokens"]
            ):
                raise ValueError(f"Historical A/C comparison geometry or answer mismatch: {uid}")
            manifest.append({
                **item, "group": group, "source_wh": a["source_image_size"],
                "A_grid": a_grid, "C_grid": c_grid, "A_pixels": a_geometry["pixels"],
            })
            refs[uid] = {"A": a, "C": c, "rres_score": a_score["scores"]["rres20"]}
            targets[uid] = all_targets[uid]

    unique_images = {row["image_path"]: row for row in manifest}
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(validate_source_image, unique_images.values()))
    save(data / "manifest.json", {"items": manifest, "timing_ids": timing})
    save(data / "targets_private.json", {"targets": targets})
    save(data / "references.json", refs)
    lineage = {
        "dataset": DATASET,
        "questions": dict(Counter(row["group"] for row in manifest)),
        "parents": {
            group: len({row["parent"] for row in manifest if row["group"] == group}) for group in GROUPS
        },
        "unique_source_images": len(unique_images),
        "eligible_ordinary_parents": eligible_count,
        "sampling_salt": SALT,
        "sampling": (
            "Exclude whole replay parents and source-byte/pixel aliases. Rank remaining parents by "
            "SHA256(salt/ordinary-parent/parent). For each, take the question with smallest "
            "SHA256(salt/ordinary-question/id). Timing parents ranked within ordinary with salt/timing-parent/parent. "
            "Ordinary ranking uses IDs only. This random panel uses the already evaluated official validation split."
        ),
        "files": {name: sha(data / name) for name in PREPARED},
        "sources": [
            *inventories, *score_origins.values(), a_source, c_source, source(c_status_path),
            source(replay_summary), source(replay_path), source(night_freeze), source(night_audit_path),
        ],
    }
    save(data / "lineage.json", lineage)
    return verify(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    result = prepare(args.run_dir)
    print(json.dumps({key: result[key] for key in (
        "questions", "parents", "unique_source_images", "eligible_ordinary_parents", "files",
    )}, indent=2))


if __name__ == "__main__":
    main()
