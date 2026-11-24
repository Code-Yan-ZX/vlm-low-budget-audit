"""Freeze an outcome-blind breadth panel, its labels, and its execution sources."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import shutil

from scripts.hawk_full.analyze_full import DEFAULT_KIT
from scripts.rres_repair.common import MODEL, OLD_RUN, ROOT, UPSTREAM, read, save, sha, verify_freeze

PACKAGE = Path("scripts/rres_breadth_20261124")
OUTPUT = ROOT / "Qwen_vl/outputs/rres_breadth_20261124"
SAME = ROOT / "Qwen_vl/outputs/hawk_same_pixel/run_20261123/data"
SHALLOW = ROOT / "Qwen_vl/outputs/rres_shallow_supplement/run_20261124_v2"
SOURCES = {
    "scripts/hawk_full/analyze_full.py", "scripts/hawk_full/engine.py",
    "scripts/hawk_full/resources.py", "scripts/hawk_full/storage.py",
    "scripts/hawk_full/variants.py", "scripts/rres_repair/common.py",
    "scripts/rres_repair/telemetry.py", "scripts/rres_shallow_dense/runtime.py", "model/pruner.py",
}
NAVIGATION = (
    "docs/rres_breadth_prereg_20261124.md", "docs/RESEARCH_CURRENT.md", "AGENTS.md",
)


def ordered(values, role):
    import hashlib

    return sorted(values, key=lambda value: hashlib.sha256(
        f"rres-breadth-v1/{role}/{value}".encode()).digest())


def pick(pool, count, role, excluded=None):
    by_parent = defaultdict(dict)
    for item in pool:
        if item["native_visual_tokens"] <= 1600 and item["parent"] not in (excluded or ()):
            by_parent[item["parent"]][item["id"]] = item
    parents = ordered(by_parent, role + "/parent")[:count]
    if len(parents) != count:
        raise ValueError(f"Only {len(parents)} parents for {role}")
    return [by_parent[parent][ordered(by_parent[parent], role + "/question")[0]] for parent in parents]


def make_panel(addendum=False):
    old_manifest = OLD_RUN / "data/manifest.json"
    old_labels = OLD_RUN / "data/targets_private.json"
    source_paths = [old_manifest, old_labels, SAME / "manifest.json", SAME / "targets_private.json",
                    SHALLOW / "panel.json"]
    baseline = read(old_manifest)["items"]
    same = read(SAME / "manifest.json")["items"]
    official_targets = read(old_labels)["targets"]
    extra_targets = read(SAME / "targets_private.json")["targets"]
    color_ids = set(read(SHALLOW / "panel.json")["groups"]["chart_color"])
    pools = {
        "text_train": ([r for r in same if r["group"] == "fresh"], 24),
        "text_val": ([r for r in baseline if r["dataset"] == "TextVQA_VAL"], 24),
        "chart_color": ([r for r in baseline if r["id"] in color_ids], 24),
        "chart_general": ([r for r in baseline if r["dataset"] == "ChartQA_TEST" and r["id"] not in color_ids], 12),
        "real": ([r for r in baseline if r["dataset"] == "RealWorldQA"], 16),
    }
    # The edited photos share three variants per parent and are diagnostic.
    families = defaultdict(list)
    for item in same:
        if item["group"] == "edit":
            families[item["family_id"]].append(item)
    eligible = [key for key, rows in families.items()
                if len(rows) == 3 and max(r["C_grid"][1] * r["C_grid"][2] // 4 for r in rows) <= 1600]
    chosen = ordered(eligible, "counterfactual")[:4]
    if len(chosen) != 4:
        raise ValueError("Insufficient complete edited families")
    edits = [r for key in chosen for r in families[key]]
    used = {r["parent"] for r in edits}
    groups = {}
    for group, (pool, count) in pools.items():
        if group == "text_train":
            pool = [{**r, "native_visual_tokens": r["C_grid"][1] * r["C_grid"][2] // 4} for r in pool]
        groups[group] = pick(pool, count, group, used)
        used.update(r["parent"] for r in groups[group])
    if addendum:
        limits = {"text_train": 12, "text_val": 12, "chart_color": 12, "chart_general": 4, "real": 8}
        groups = {group: roster[:limits[group]] for group, roster in groups.items()}
    groups["edit"] = edits
    items = {}
    targets = {}
    images = {}
    for group, roster in groups.items():
        for item in roster:
            uid = item["id"]
            path = Path(item["image_path"])
            if path not in images:
                images[path] = sha(path)
            if images[path] != item["image_sha256"]:
                raise ValueError(f"Input bytes changed: {uid}")
            items[uid] = {**item, "group": group}
            targets[uid] = official_targets.get(uid, extra_targets.get(uid))
            if targets[uid] is None or any(k in items[uid] for k in ("answers", "training_answer")):
                raise ValueError(f"Unexpected target split: {uid}")
    gates = [groups[k][0]["id"] for k in ("text_val", "chart_color")]
    timings = [r["id"] for k in ("text_train", "text_val", "chart_color", "real")
               for r in groups[k][1:3]]
    manifest = {
        "items": list(items.values()),
        "groups": {k: [i["id"] for i in v] for k, v in groups.items()},
        "gates": gates, "timing": timings,
    }
    return manifest, targets, images, source_paths


def prepare(run, data_only=False, addendum=False):
    run.mkdir(parents=True, exist_ok=True)
    if (run / "freeze.json").exists():
        return verify_freeze(run)
    manifest, targets, images, sources = make_panel(addendum)
    save(run / "panel.json", manifest)
    save(run / "targets_private.json", targets)
    if data_only:
        return {k: len(v) for k, v in manifest["groups"].items()}

    live = ROOT / "Qwen_vl"
    snapshot = run / "snapshot"
    frozen = dict(images)
    inference = {"prepare.py", "worker.py", "connector.py", "decoder.py", "sfpruner.py"}
    if addendum:
        inference.update(("vrh.py", "addendum.py"))
    local = sorted(SOURCES | {str(PACKAGE / name) for name in inference})
    for name in local:
        destination = snapshot / "Qwen_vl" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(live / name, destination)
        frozen[destination] = sha(destination)
    navigation = (*NAVIGATION, "docs/rres_breadth_addendum_prereg_20261124.md") if addendum else NAVIGATION
    for name in navigation:
        destination = snapshot / "navigation" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
        frozen[destination] = sha(destination)
    runtime = UPSTREAM / ".runtime/python/transformers"
    minimum_runtime = (
        UPSTREAM / "src/hawk/pruning.py", UPSTREAM / "src/hawk/config.py",
        runtime / "models/qwen2_5_vl/modeling_qwen2_5_vl.py", runtime / "generation/utils.py",
        Path(DEFAULT_KIT) / "dataset/utils/vqa_eval.py",
        Path(DEFAULT_KIT) / "smp/misc.py",
        Path(DEFAULT_KIT) / "dataset/utils/multiple_choice.py",
        Path(DEFAULT_KIT) / "utils/matching_util.py",
        Path(DEFAULT_KIT) / "dataset/image_mcq.py",
        Path(DEFAULT_KIT) / "dataset/image_vqa.py",
    )
    for path in [run / "panel.json", run / "targets_private.json", *sources, *minimum_runtime,
                 *(p for p in MODEL.iterdir() if p.is_file() and p.suffix != ".safetensors")]:
        frozen[path] = sha(path)
    weights = sorted(MODEL.glob("*.safetensors"))
    if len(weights) != 5:
        raise ValueError(f"Unexpected model shard count: {len(weights)}")
    rows = [{"path": str(path), "sha256": value} for path, value in sorted(frozen.items())]
    for path in weights:
        stat = path.stat()
        rows.append({"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                     "verified_weight_stat": True})
    save(run / "freeze.json", {"files": rows})
    return verify_freeze(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--addendum", action="store_true")
    args = parser.parse_args()
    print(prepare(args.run.resolve(), args.data_only, args.addendum))
