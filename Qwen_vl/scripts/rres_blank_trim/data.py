"""Prepare the original official full QA inventory and frozen stock references."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import sys

from scripts.rres_repair.common import ROOT, UPSTREAM, read, save, sha


OUTPUTS = ROOT / "Qwen_vl/outputs"
RUN = OUTPUTS / "rres_blank_trim/run_20261122"
HAWK = OUTPUTS / "hawk_full/run_20261118"
NIGHT = OUTPUTS / "rres_night_uniform/run_20261120"
COUNTS = {"TextVQA_VAL": 5000, "ChartQA_TEST": 2500, "RealWorldQA": 765}
ROLES = {"TextVQA_VAL": "confirm", "ChartQA_TEST": "transfer", "RealWorldQA": "real"}
ARMS = ("rres20", "uniform106", "hawk20")
NATURAL_CAP = 2048
NATIVE_FIELDS = (
    "text", "output_token_ids", "generated_tokens", "original_prompt_tokens", "actual_keep_tokens",
    "initial_visual_tokens", "input_ids_sha256", "image_grid_thw", "source_image_size", "min_pixels",
    "max_pixels", "truncated", "image_path", "seed", "prompt", "variant", "force_length",
)
PUBLIC_FIELDS = ("id", "parent", "dataset", "image_path", "prompt", "question")
PREPARED = ("manifest.json", "targets_private.json", "historical.json")


def source_record(path):
    path = Path(path)
    return {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}


def direct_reference(path, uid, arm, record_id=None):
    return {"path": str(path), "kind": "qa", "id": uid, "arm": arm,
            "repeat": 0, "cap": NATURAL_CAP, "record_id": record_id}


def check_reference(row, score, item, native_geometry, arm):
    uid = item["id"]
    values = (row["text"], row["output_token_ids"], row["actual_keep_tokens"], row["image_grid_thw"], row["truncated"])
    summary = (score["predictions"][arm], score["output_ids"][arm], score["visual_tokens"][arm],
               score["grids"][arm], score["truncated"][arm])
    if (values != summary or row["image_path"] != item["image_path"] or row["prompt"] != item["prompt"]
            or row["force_length"] or row["truncated"] or len(row["output_token_ids"]) != row["generated_tokens"]
            or score["id"] != uid or score["parent"] != item["parent"] or score["dataset"] != item["dataset"]):
        raise ValueError(f"Historic native record differs from frozen source and score: {uid}/{arm}")
    if arm != "hawk20":
        geometry = native_geometry[arm]
        if (row["image_grid_thw"] != [geometry["grid"]] or row["actual_keep_tokens"] != geometry["tokens"]
                or row["min_pixels"] != row["max_pixels"] or row["min_pixels"] != geometry["pixels"]
                or row["actual_keep_tokens"] != row["initial_visual_tokens"]):
            raise ValueError(f"Historic stock grid differs from frozen input geometry: {uid}/{arm}")


def load_sources():
    night_panel = read(NIGHT / "panel.json")
    night_freeze = NIGHT / "freeze.json"
    independent_path = NIGHT / "independent_audit/completion.json"
    independent = read(independent_path)
    if (not independent["complete"] or independent["score_disagreements"] or independent["timing_disagreements"]
            or independent["raw_counts"]["qa"] != 2 * sum(COUNTS.values())
            or independent["freeze_sha256"] != sha(night_freeze)):
        raise ValueError("Prior full stock run does not have a complete passing independent audit")
    dependencies = {r["path"]: r for r in read(night_freeze)["files"]}
    path_manifest = Path(night_panel["items_manifest"])
    path_targets = Path(night_panel["targets"])
    path_history = NIGHT / "data/history.json"
    path_geometry = NIGHT / "data/geometry.json"
    path_scores = NIGHT / "analysis/scores.jsonl"
    path_db = NIGHT / "requests.sqlite"
    if (path_manifest != HAWK / "data/manifest.json" or path_targets != HAWK / "data/targets_private.json"
            or path_db.with_name(path_db.name + "-wal").stat().st_size):
        raise ValueError("Unexpected official corpus source or active stock ledger")
    frozen = [source_record(p) for p in (path_manifest, path_targets, path_history, path_geometry, NIGHT / "panel.json")]
    if any(dependencies[row["path"]]["sha256"] != row["sha256"] for row in frozen):
        raise ValueError("Official inventory or historical stock references differ from the prior freeze")
    db_source = source_record(path_db)
    if db_source["sha256"] != independent["request_db_sha256"]:
        raise ValueError("Raw stock ledger differs from its independent audit")
    source_inventory = source_record(HAWK / "data/inventory.json")
    if dependencies[source_inventory["path"]]["sha256"] != source_inventory["sha256"]:
        raise ValueError("Frozen source image identities changed")

    manifest = read(path_manifest)["items"]
    targets = read(path_targets)["targets"]
    history = read(path_history)
    geometry = read(path_geometry)
    with path_scores.open(encoding="utf-8") as handle:
        scores = {row["id"]: row for row in map(json.loads, handle)}
    ids = {item["id"] for item in manifest}
    inventory_keys = {uid for dataset in COUNTS for uid in night_panel["main"][dataset]}
    if (len(ids) != len(manifest) or ids != inventory_keys or ids != set(targets) or ids != set(history)
            or ids != set(scores) or ids != set(geometry) or Counter(r["dataset"] for r in manifest) != COUNTS):
        raise ValueError("Official main questions, ground truth and historical responses differ")
    for dataset, count in COUNTS.items():
        roster = night_panel["main"][dataset]
        if len(roster) != count or set(roster) != {r["id"] for r in manifest if r["dataset"] == dataset}:
            raise ValueError(f"Prior domain roster differs from its official inventory: {dataset}")
    result = {
        "inputs": manifest, "targets": targets, "history": history, "geometry": geometry, "scores": scores,
        "uniform_ledger": path_db, "old_ledger": HAWK / "results.sqlite3", "night_panel": night_panel,
        "sources": [*frozen, db_source, source_inventory, source_record(path_scores), source_record(night_freeze),
                    source_record(independent_path)],
    }
    return result


def inventory(sources):
    rows = {}
    for item in sources["inputs"]:
        uid, dataset = item["id"], item["dataset"]
        previous = sources["history"][uid]
        score = sources["scores"][uid]
        planned = sources["geometry"][uid]
        if sources["targets"][uid]["dataset"] != dataset or set(previous) != {"rres20", "hawk20"}:
            raise ValueError(f"Unexpected historical question dataset or arms: {uid}")
        for arm, reference in previous.items():
            check_reference(reference, score, item, planned, arm)
            if reference["score"] != score["scores"][arm]:
                raise ValueError(f"Historical independently rescored reference differs: {uid}/{arm}")
            reference["raw_record"] = direct_reference(sources["old_ledger"], uid, arm)
        rows[uid] = {key: item[key] for key in PUBLIC_FIELDS}
        rows[uid].update(source_wh=previous["rres20"]["source_image_size"], role=ROLES[dataset])
    return rows


def add_uniform(sources, rows):
    db_path = sources["uniform_ledger"]
    seen = set()
    arm = "uniform106"
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        query = ("SELECT record_id,id,dataset,parent,repeat,cap,payload_json FROM records "
                 "WHERE kind='qa' AND arm=?")
        for record_id, uid, dataset, parent, repeat, cap, payload in db.execute(query, (arm,)):
            item, native = rows[uid], json.loads(payload)
            score, planned = sources["scores"][uid], sources["geometry"][uid]
            if (uid in seen or dataset != item["dataset"] or parent != item["parent"] or repeat != 0
                    or cap != NATURAL_CAP or native["source_image_size"] != item["source_wh"]
                    or native["status"] != "complete" or not all(native["runtime_integrity"].values())):
                raise ValueError(f"Uniform106 recorded request incomplete or changed: {uid}")
            check_reference(native, score, item, planned, arm)
            compact = {key: native[key] for key in NATIVE_FIELDS}
            compact.update(score=score["scores"][arm], raw_record=direct_reference(db_path, uid, arm, record_id))
            sources["history"][uid][arm] = compact
            seen.add(uid)
    if seen != set(rows):
        raise ValueError("Uniform106 raw request coverage differs from official question inventory")


def verify(run):
    data = Path(run) / "data"
    lineage = read(data / "lineage.json")
    if set(lineage["files"]) != set(PREPARED):
        raise ValueError("Unexpected prepared content")
    for name, expected in lineage["files"].items():
        if sha(data / name) != expected:
            raise ValueError(f"Prepared data changed: {name}")
    return {"complete": True, "counts": lineage["counts"], "parents": lineage["parents"],
            "unique_image_paths": lineage["unique_image_paths"], "paired_historical_arms": list(ARMS),
            "manifest_sha256": lineage["files"]["manifest.json"]}


def build(run=RUN):
    data = Path(run).resolve() / "data"
    if (data / "lineage.json").exists():
        return verify(data.parent)
    print("Verifying full official scope and completed stock run references", flush=True)
    sources = load_sources()
    rows = inventory(sources)
    print(f"Joining {len(rows)} official questions to immutable stock result records", flush=True)
    add_uniform(sources, rows)
    save(data / "manifest.json", list(rows.values()))
    save(data / "targets_private.json", sources["targets"])
    save(data / "historical.json", sources["history"])
    save(data / "lineage.json", {
        "schema": 1, "counts": COUNTS,
        "parents": len({r["parent"] for r in rows.values()}),
        "unique_image_paths": len({r["image_path"] for r in rows.values()}),
        "files": {name: sha(data / name) for name in PREPARED}, "sources": sources["sources"],
        "question_scope": "Every official frozen HAWK/NightUniform item in original manifest order. Existing exposed official panels retain original scores and require no sampling.",
        "source_images": "Public manifest references untouched original source paths and prior frozen byte identities; no source photo copies.",
        "historical_scope": "Copied NightUniform's frozen independently rescored HAWK/R-res output fields; checked all IDs, raw answers, token sequences, scores and geometry against the completed NightUniform analysis, and every Uniform106 output directly against its immutable request ledger. Raw HAWK references resolve by their unique request keys.",
    })
    return verify(data.parent)


def plan_summary(items, plans):
    def summarize(pairs):
        return {
            "items": len(pairs),
            "detected": sum(p["trim"]["detected"] for p in pairs),
            "adaptive_eligible": sum(p["adaptive_eligible"] for p in pairs),
            "matched_trim106": sum(p["actions"]["trim106"]["trim_applied"] for p in pairs),
            "matched_trim85": sum(p["actions"]["trim85"]["trim_applied"] for p in pairs),
            "detector_reasons": dict(Counter(p["trim"]["reason"] for p in pairs)),
            "adaptive_actions": dict(Counter(p["adaptive_action"] for p in pairs)),
        }

    result = {}
    for dataset in COUNTS:
        rows = [item for item in items if item["dataset"] == dataset]
        result[dataset] = {"question": summarize([plans[item["id"]] for item in rows]), "parent": summarize(list({
            item["parent"]: plans[item["id"]] for item in rows
        }.values()))}
    return result


def plan_full_geometry(run=RUN, workers=4):
    """Verify source pixels and freeze label-independent plans for every question."""
    data = Path(run).resolve() / "data"
    path_plans, path_coverage = data / "plans.json", data / "geometry_coverage.json"
    if path_coverage.exists():
        coverage = read(path_coverage)
        if sha(path_plans) != coverage["plans_sha256"]:
            raise ValueError("Previously published geometry changed")
        return coverage
    from PIL import Image
    from . import geometry

    runtime = UPSTREAM / ".runtime/python"
    sys.path.insert(0, str(runtime))
    from qwen_vl_utils import vision_process

    vision_path = Path(vision_process.__file__).resolve()
    if runtime not in vision_path.parents:
        raise ValueError("Use the exact frozen Qwen vision utilities for geometry")
    upstream_freeze = {v["path"]: v for v in read(NIGHT / "freeze.json")["files"]}
    vision_source = source_record(vision_path)
    if upstream_freeze[str(vision_path)]["sha256"] != vision_source["sha256"]:
        raise ValueError("Stock vision geometry dependency changed")
    items = read(data / "manifest.json")
    expected = {item["image_path"]: item["image_sha256"] for item in read(HAWK / "data/manifest.json")["items"]}
    unique = {item["image_path"]: item for item in items}

    def plan_image(item):
        path = item["image_path"]
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected[path]:
            raise ValueError(f"Source image bytes differ from the frozen photo: {path}")
        with Image.open(BytesIO(raw)) as original:
            if list(original.size) != item["source_wh"]:
                raise ValueError(f"Source image geometry changed: {path}")
            rgb = vision_process.to_rgb(original)
        return path, geometry.plan_geometry(vision_process.smart_resize, rgb)

    print(f"Detecting label-free blank margins on {len(unique)} verified source images", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as group:
        by_image = dict(group.map(plan_image, unique.values()))
    plans = {item["id"]: by_image[item["image_path"]] for item in items}
    references = read(NIGHT / "data/geometry.json")
    for uid, plan in plans.items():
        for arm in ("rres20", "uniform106"):
            width, height = plan["actions"][arm]["wh"]
            if ([1, height // 14, width // 14] != references[uid][arm]["grid"] or
                    plan["actions"][arm]["pixels"] != references[uid][arm]["pixels"]):
                raise ValueError(f"Geometry plan differs from historical stock input: {uid}/{arm}")
    save(path_plans, plans)
    coverage = {"schema": 1, "questions": len(items), "unique_images_sha_verified": len(unique),
                "by_dataset": plan_summary(items, plans), "stock_qwen_vision_source": vision_source,
                "blank_geometry_source": source_record(Path(geometry.__file__).resolve()),
                "plans_sha256": sha(path_plans), "scope": "Raw source pixels and frozen stock grids only."}
    save(path_coverage, coverage)
    return coverage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--plans", action="store_true", help="Materialize the full label-free geometry table")
    args = parser.parse_args()
    result = verify(args.run_dir) if args.verify_only else build(args.run_dir)
    if args.plans:
        result["geometry"] = plan_full_geometry(args.run_dir)
    print(json.dumps(result, ensure_ascii=False), flush=True)
