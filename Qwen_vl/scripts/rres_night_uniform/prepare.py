"""Verify pinned legacy rows, prepare fixed geometry and freeze the runtime."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import sys

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import read, save, sha, verify_freeze

from .common import (ARMS, COUNTS, DOC, GATE_SAVED, HARD_SECONDS, HAWK, HAWK_FREEZE_SHA, HAWK_SCORES, HAWK_SCORES_SHA,
                     HISTORICAL_ARMS, MODEL, NATURAL_CAP, NEW, POST_LOAD_SECONDS, PRIOR, REPAIR, REPAIR_FREEZE_SHA,
                     ROOT, RUN, TIMING_N_PER_DOMAIN, TIMING_REPEATS, UPSTREAM, plan_geometry, stable_order)


REFERENCE_FIELDS = ("text", "output_token_ids", "generated_tokens", "original_prompt_tokens", "actual_keep_tokens",
                    "initial_visual_tokens", "input_ids_sha256", "image_grid_thw", "source_image_size", "min_pixels",
                    "max_pixels", "truncated", "image_path", "seed", "prompt", "variant", "force_length")


def read_historical(items, targets):
    if sha(HAWK_SCORES) != HAWK_SCORES_SHA:
        raise ValueError("Historical official score record changed")
    scored = {}
    with HAWK_SCORES.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["arm"] in HISTORICAL_ARMS:
                scored[row["id"], row["arm"]] = row
    metrics = official_metrics()
    compact = defaultdict(dict)
    uri = (HAWK / "results.sqlite3").as_uri() + "?mode=ro"
    saved_gates = []
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Historical raw journal failed SQLite quick check")
        rows = db.execute(
            "SELECT id,dataset,parent,arm,repeat,cap,payload_json FROM records "
            "WHERE kind='qa' AND arm IN ('rres20','hawk20')")
        for uid, dataset, parent, arm, repeat, cap, payload in rows:
            row = json.loads(payload)
            item = items[uid]
            stored = scored.pop((uid, arm))
            score = metrics.score(dataset, row["text"], targets[uid])["raw_score"]
            if (parent != item["parent"] or dataset != item["dataset"] or
                    stored["parent"] != parent or stored["score"] != score or arm in compact[uid] or
                    row["image_path"] != item["image_path"] or row["prompt"] != item["prompt"] or
                    repeat != 0 or cap != NATURAL_CAP or row["status"] != "complete" or row["force_length"] or
                    not all(row["runtime_integrity"].values()) or row["seed"] != 20261118):
                raise ValueError(f"Historical QA identity or score mismatch: {uid}/{arm}")
            compact[uid][arm] = {key: row[key] for key in REFERENCE_FIELDS}
            compact[uid][arm]["score"] = score
        for uid, repeat in GATE_SAVED:
            cap, payload = db.execute(
                "SELECT cap,payload_json FROM records WHERE kind='gate' AND arm='rres20' AND id=? AND repeat=?",
                (uid, repeat)).fetchone()
            row = json.loads(payload)
            if sha(row["image_path"]) != items[uid]["image_sha256"] or not row.get("first_logits_path"):
                raise ValueError(f"Historical logits gate missing or stale: {uid}")
            saved_gates.append({"id": uid, "cap": cap, "reference": row})
    if scored or set(compact) != set(items) or any(set(v) != set(HISTORICAL_ARMS) for v in compact.values()):
        raise ValueError("Historical action set is incomplete")
    return compact, saved_gates


def timing_roster(items):
    old = read(HAWK / "data/timing_manifest.json")["items"]
    ids = [row["id"] for row in old]
    if Counter(items[uid]["dataset"] for uid in ids) != {dataset: 8 for dataset in COUNTS}:
        raise ValueError("Unexpected prior timing roster")
    chosen = list(ids)
    for dataset in COUNTS:
        parents = {items[uid]["parent"] for uid in ids if items[uid]["dataset"] == dataset}
        options = {uid for uid, item in items.items() if item["dataset"] == dataset}
        for uid in stable_order(options, "timing-" + dataset):
            if len(parents) == TIMING_N_PER_DOMAIN:
                break
            parent = items[uid]["parent"]
            if parent not in parents:
                chosen.append(uid)
                parents.add(parent)
        if len(parents) != TIMING_N_PER_DOMAIN:
            raise ValueError(f"Too few timing parents for {dataset}")
    return chosen


def verify_native_inputs(items, compact):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    import torch
    from PIL import Image
    from qwen_vl_utils import process_vision_info, smart_resize
    from transformers import AutoProcessor

    torch.set_num_threads(4)
    unique_images, geometry = {}, {}
    for uid, item in items.items():
        path = item["image_path"]
        if path not in unique_images:
            with Image.open(path) as image:
                unique_images[path] = image.size
        wh = unique_images[path]
        native, planned = plan_geometry(smart_resize, wh)
        base = compact[uid]["rres20"]
        if (native != item["native_visual_tokens"] or list(wh) != base["source_image_size"] or
                [planned["rres20"]["grid"]] != base["image_grid_thw"] or
                planned["rres20"]["tokens"] != base["actual_keep_tokens"] or
                planned["rres20"]["pixels"] != base["min_pixels"]):
            raise ValueError(f"Native CPU geometry differs from baseline: {uid}")
        geometry[uid] = planned

    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    sample = timing_roster(items)
    sample = [next(uid for uid in sample if items[uid]["dataset"] == domain) for domain in COUNTS]
    sample.extend(uid for uid, _ in GATE_SAVED)
    for uid in sample:
        item = items[uid]
        for arm, plan in geometry[uid].items():
            messages = [{"role": "user", "content": [
                {"type": "image", "image": "file://" + item["image_path"], "min_pixels": plan["pixels"],
                 "max_pixels": plan["pixels"]},
                {"type": "text", "text": item["prompt"]},
            ]}]
            text = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
            images, videos = process_vision_info([messages])
            packet = processor(text=text, images=images, videos=videos, padding=True, return_tensors="pt")
            if (packet.image_grid_thw.tolist() != [plan["grid"]] or
                    int((packet.input_ids == processor.image_token_id).sum()) != plan["tokens"]):
                raise ValueError(f"Pinned processor geometry failed: {uid}/{arm}")
    return geometry, {"unique_images": len(unique_images), "geometry_rows": len(geometry), "processor_messages": len(sample)*3}


def snapshot_bundle(run, data, gate_sources):
    repair_freeze = REPAIR / "freeze.json"
    hawk_freeze = HAWK / "freeze_v1.json"
    if sha(repair_freeze) != REPAIR_FREEZE_SHA or sha(hawk_freeze) != HAWK_FREEZE_SHA:
        raise ValueError("Pinned runtime lineage was modified")
    inherited = {row["path"]: row for row in read(repair_freeze)["files"]}
    included = {name: entry for name, entry in inherited.items()
                if (Path(name).is_relative_to(UPSTREAM) or Path(name).is_relative_to(MODEL)
                    or Path(name).is_relative_to(HAWK / "data") or
                    ("site-packages" in name and not Path(name).is_relative_to(ROOT)))}
    scripts = ROOT / "Qwen_vl/scripts/rres_night_uniform"
    sources = {path: path.relative_to(ROOT) for path in scripts.glob("*.py")}
    baseline = ["Qwen_vl/model/pruner.py", "Qwen_vl/scripts/rres_repair/common.py",
                "Qwen_vl/scripts/rres_repair/telemetry.py"]
    baseline.extend("Qwen_vl/scripts/hawk_full/" + name for name in
                    ("engine.py", "analyze_full.py", "resources.py", "variants.py", "storage.py"))
    for rel in baseline:
        src = REPAIR / "snapshot" / rel
        if sha(src) != inherited[str(src)]["sha256"]:
            raise ValueError(f"Frozen execution dependency changed: {src}")
        sources[src] = Path(rel)
    for src in (DOC, ROOT / "docs/RESEARCH_CURRENT.md", ROOT / "AGENTS.md"):
        sources[src] = Path("navigation") / src.relative_to(ROOT)
    files = [run/"panel.json", run/"cpu_gates.json", repair_freeze, hawk_freeze, HAWK_SCORES]
    files += list(data.glob("*.json")) + [Path(g["reference"]["first_logits_path"]) for g in gate_sources]
    for src, rel in sources.items():
        dst = run / "snapshot" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            raise FileExistsError(f"Snapshot already exists: {dst}")
        shutil.copyfile(src, dst)
        files.append(dst)
    for path in files:
        included[str(path)] = {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
    save(run/"freeze.json", {"schema": 1, "files": [included[k] for k in sorted(included)],
                             "historical_refs": "Raw immutable matched reference extraction saved as data/history.json",
                             "navigation": "Snapshot only"})
    result = verify_freeze(run)
    print(f"Verified {len(included)} frozen dependencies: {result}", flush=True)


def prepare(run):
    run = run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    if read(HAWK / "status.json")["stage"] != "complete":
        raise ValueError("Full historical HAWK run is not complete")
    data = run/"data"
    items = {item["id"]: item for item in read(HAWK/"data/manifest.json")["items"]}
    if Counter(item["dataset"] for item in items.values()) != COUNTS:
        raise ValueError("Full official dataset inventory differs")
    targets = read(HAWK/"data/targets_private.json")["targets"]
    compact, gate_sources = read_historical(items, targets)
    save(data/"history.json", compact)
    save(data/"historical_gates.json", gate_sources)
    print(f"Independently re-scored and matched {2*len(compact)} historical raw answers", flush=True)
    geometry, cpu = verify_native_inputs(items, compact)
    timing = timing_roster(items)
    real_gate = next(uid for uid in timing if items[uid]["dataset"] == "RealWorldQA")
    gates = [g["id"] for g in gate_sources] + [real_gate]
    save(data/"geometry.json", geometry)
    save(run/"cpu_gates.json", cpu | {"historical_rows_independently_rescored":2*len(compact)})
    expected = {"qa": len(items)*len(NEW), "timing": len(timing)*len(ARMS)*TIMING_REPEATS,
                "warmup":len(ARMS), "gate":len(gates)*(1 + 2*len(NEW))}
    save(run/"panel.json", {
        "items_manifest": str(HAWK/"data/manifest.json"), "targets": str(HAWK/"data/targets_private.json"),
        "main": {domain:stable_order([item["id"] for item in items.values() if item["dataset"] == domain], "main-"+domain)
                 for domain in COUNTS},
        "timing": timing, "gates": gates, "prior": str(PRIOR), "expected": expected,
        "post_load_seconds": POST_LOAD_SECONDS, "hard_seconds": HARD_SECONDS,
    })
    snapshot_bundle(run, data, gate_sources)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    prepare(parser.parse_args().run)
