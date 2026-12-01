"""Freeze fresh TextVQA questions, natural same-image pairs, and ChartQA guardrails."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from scripts.rres_field_readout.data import text_rosters
from scripts.rres_region_retrieval.prepare_data import PUBLIC_KEYS, publish_item, read_json
from scripts.rres_repair.prepare import (
    FULL_RUN, RESERVED, ROOT, TEXT_REVISION, Registry, identity_rows, image_metadata,
    image_payloads, load_history, order, save, sha256, write_new,
)


HISTORY = ROOT / "Qwen_vl/outputs"
RUN = HISTORY / "rres_resolution_routing/run_20261120"
FIELD = HISTORY / "rres_field_readout/run_20261120/data"
REGION = HISTORY / "rres_region_retrieval/run_20261120/data"
MERGE = HISTORY / "rres_merge_boundary/run_20261120/data"
PRIMARY, DEV, PAIR_LIMIT, PAIR_MIN, CHART = 320, 24, 48, 40, 64
SEED = 202611203
READER = re.compile(
    r"\b(?:read|reads|reading|say|says|saying|written|write|word|words|text|letter|letters|"
    r"spell|spelled|writing|name|named|brand|logo|number|numbers|year|date|digit|digits|phone|"
    r"price|website|address|labelled|labeled|time|initials|manufacturer|company|title|stamp|"
    r"cost|signage|marked)\b", re.I,
)
DIRECT = re.compile(r"^\s*(?:what|which|who|how)\b", re.I)
COLOR = re.compile(
    r"^\s*(?:what|which)\s+(?:(?:is|are|was|were)\s+)?(?:the\s+)?"
    r"(?:(?:main|background|primary|predominant)\s+)?(?:colou?r|shade|hue)\b", re.I,
)
LAYOUT = re.compile(
    r"^\s*(?:what|which)\s+(?:(?:is|are)\s+)?(?:the\s+)?(?:shape|direction|position)\b|"
    r"^\s*what\s+(?:is|are)\s+(?:located|standing|sitting|placed|positioned)\s+"
    r"(?:above|below|behind|next to|to (?:the )?(?:left|right))\b|"
    r"^\s*where\s+in\s+the\s+(?:image|picture|photo)\b", re.I,
)


def parent_rank(item, panel):
    return order(SEED, panel, "parent", item["parent"])


def question_rank(item, panel):
    return order(SEED, panel, "question", item["id"])


def source_key(item):
    return item["source_parquet"], item["source_row"]


def natural_pairs(groups):
    result = []
    for questions in groups.values():
        readers, visuals = [], []
        for row in questions:
            q = row["question"]
            if READER.search(q):
                if DIRECT.search(q):
                    readers.append(row)
            elif COLOR.search(q) or LAYOUT.search(q):
                visuals.append(row)
        if readers and visuals:
            reader = min(readers, key=lambda row: question_rank(row, "pair_reader"))
            visual = min(visuals, key=lambda row: (
                not bool(LAYOUT.search(row["question"])), question_rank(row, "pair_layout"),
            ))
            result.append((reader, visual))
    # Cover the few explicit layout/shape candidates as well as color questions.
    return sorted(result, key=lambda pair: (not bool(LAYOUT.search(pair[1]["question"])),
                                           parent_rank(pair[0], "pair")))


def source_registries(run):
    sources = (FULL_RUN / "data/manifest.json", FULL_RUN / "data/inventory.json", RESERVED,
               FIELD / "manifest.json", FIELD / "preparation_audit.json", REGION / "manifest.json",
               REGION / "preparation_audit.json", MERGE / "manifest.json", MERGE / "selection_audit.json")
    hard = Registry()
    for path in sources:
        for row in identity_rows(read_json(path)):
            hard.add(row, str(path), resolve_missing=True)
    reserved = read_json(RESERVED)["confirmation_identity_only"]
    if len(reserved) != 240 or any(set(x) - {"dataset", "item_id", "parent_id", "image_sha256", "pixel_sha256"}
                                  for x in reserved):
        raise ValueError("Reserved confirmation identities changed")
    history, history_audit = load_history(HISTORY, [run, FULL_RUN])
    return hard, history, history_audit, sources


def materialize_parent_rows(primary, paired, hard, history):
    """Use original bytes for exclusion and check both annotations share one RGB raster."""
    used, rejected, singles, pairs = Registry(), [], [], []
    for start in range(0, len(primary), 512):
        batch = primary[start:start + 512]
        needed = {row["id"]: row for row in batch}
        if start == 0:
            needed.update((row["id"], row) for pair in paired for row in pair)
        payloads = image_payloads(list(needed.values()))
        if start == 0:
            pair_payloads = {source_key(row): payloads[source_key(row)] for pair in paired for row in pair}
        for row in batch:
            raw = payloads[source_key(row)]
            metadata = image_metadata(raw)
            identity = dict(row, **metadata)
            match = hard.matches(identity) or history.matches(identity) or used.matches(identity)
            if match:
                rejected.append({"id": row["id"], "panel": "primary_or_dev", "match": match})
                continue
            used.add(identity, row["id"])
            singles.append((row, metadata, raw))
            if len(singles) == PRIMARY + DEV:
                break
        if len(singles) == PRIMARY + DEV:
            break
    if len(singles) != PRIMARY + DEV:
        raise ValueError(f"Insufficient fresh primary/dev parents: {len(singles)}")
    for reader, layout in paired:
        raw_reader = pair_payloads[source_key(reader)]
        raw_layout = pair_payloads[source_key(layout)]
        metadata = image_metadata(raw_reader)
        metadata_layout = metadata if raw_reader == raw_layout else image_metadata(raw_layout)
        rgb_keys = ("image_size", "pixel_sha256", "qwen_rgb_pixel_sha256")
        if any(metadata[k] != metadata_layout[k] for k in rgb_keys):
            rejected.append({"id": reader["id"], "panel": "pair", "match": "different_question_image_raster"})
            continue
        identity = dict(reader, **metadata)
        image_layout = dict(layout, **metadata_layout)
        match = (hard.matches(identity) or history.matches(identity) or used.matches(identity)
                 or hard.matches(image_layout) or history.matches(image_layout) or used.matches(image_layout))
        if match:
            rejected.append({"id": reader["id"], "panel": "pair", "match": match})
            continue
        used.add(identity, reader["id"])
        used.add(image_layout, layout["id"])
        pairs.append((reader, layout, metadata, raw_reader, metadata_layout["image_sha256"]))
        if len(pairs) == PAIR_LIMIT:
            break
    if len(pairs) < PAIR_MIN:
        raise ValueError(f"Insufficient fresh same-image pairs: {len(pairs)}/{PAIR_MIN}")
    return singles, pairs, rejected


def publish(data, singles, pairs):
    manifest, records, targets, pair_strata = [], {}, {}, {}
    chart_rows = [r for r in read_json(FIELD / "manifest.json") if r["role"] == "transfer"]
    chart_audit = read_json(FIELD / "preparation_audit.json")
    if len(chart_rows) != CHART or Counter(v["official_split"] for v in chart_audit["transfer"].values()) != {
        "test_human": 32, "test_augmented": 32,
    }:
        raise ValueError("Existing exposed ChartQA panel changed")
    sources = {row["source_parquet"] for row, _, _ in singles}
    sources.update(row["source_parquet"] for reader, layout, *_ in pairs for row in (reader, layout))
    # Read labels only after all parent and question assignments are fixed.
    votes = {path: pq.ParquetFile(path).read(columns=["answers"])["answers"] for path in sorted(sources)}

    def append(row, role, metadata, path, annotation_image_sha=None):
        manifest.append(publish_item(row, role, path, metadata["image_size"], metadata["pixel_sha256"]))
        uid, source, pos = row["id"], row["source_parquet"], row["source_row"]
        answer = votes[source][pos].as_py()
        if not isinstance(answer, list) or len(answer) != 10 or any(not isinstance(a, str) for a in answer):
            raise ValueError(f"Invalid official ten-vote annotation: {uid}")
        targets[uid] = {"dataset": row["dataset"], "answers": answer, "answer_raw": repr(answer), "options": {}}
        records[uid] = {**metadata, "parent_id": row["parent"], "source_row": pos, "source_parquet": source,
                        "source_image_id": row["source_image_id"],
                        "annotation_image_sha256": annotation_image_sha or metadata["image_sha256"]}

    for rank, (row, metadata, raw) in enumerate(singles):
        path = data / "train_images" / (metadata["image_sha256"] + metadata["suffix"])
        write_new(path, raw)
        append(row, "confirm" if rank < PRIMARY else "dev", metadata, path)
    for reader, layout, metadata, raw, layout_sha in pairs:
        path = data / "train_images" / (metadata["image_sha256"] + metadata["suffix"])
        write_new(path, raw)
        append(reader, "pair_reader", metadata, path)
        append(layout, "pair_layout", metadata, path, layout_sha)
        pair_strata[manifest[-1]["parent"]] = {"reader_id": reader["id"], "layout_id": layout["id"],
                                                "layout_kind": "layout" if LAYOUT.search(layout["question"]) else "color"}
    chart_targets = read_json(FIELD / "targets_private.json")
    for row in chart_rows:
        manifest.append(row)
        uid = row["id"]
        targets[uid] = chart_targets[uid]
        records[uid] = chart_audit["image_records"][uid]
    return manifest, targets, records, pair_strata, chart_audit["transfer"]


def verify(run):
    data = Path(run) / "data"
    lineage = read_json(data / "lineage.json")
    for name, expected in lineage["files"].items():
        if sha256(data / name) != expected:
            raise ValueError(f"Prepared metadata changed: {name}")
    rows = read_json(data / "manifest.json")
    targets, audit = read_json(data / "targets_private.json"), read_json(data / "preparation_audit.json")
    expected_counts = {"confirm": PRIMARY, "dev": DEV, "pair_reader": len(audit["pairs"]),
                       "pair_layout": len(audit["pairs"]), "transfer": CHART}
    if not PAIR_MIN <= len(audit["pairs"]) <= PAIR_LIMIT or Counter(x["role"] for x in rows) != expected_counts:
        raise ValueError("Prepared panel sizes disagree with selection contract")
    ids = {x["id"] for x in rows}
    if len(ids) != len(rows) or set(targets) != ids or set(audit["image_records"]) != ids:
        raise ValueError("Duplicate question identity or incomplete question coverage")
    parent_roles, checked_paths = defaultdict(list), {}
    for row in rows:
        uid, parent = row["id"], row["parent"]
        dataset = "ChartQA_TEST" if row["role"] == "transfer" else "TextVQA_TRAIN"
        if set(row) != PUBLIC_KEYS or row["dataset"] != dataset or targets[uid]["dataset"] != dataset:
            raise ValueError(f"Expected a public manifest isolated from scoring labels: {uid}")
        parent_roles[parent].append((row["role"], uid, row["image_path"]))
        if row["image_path"] not in checked_paths:
            checked_paths[row["image_path"]] = image_metadata(Path(row["image_path"]).read_bytes())
        actual, expected = checked_paths[row["image_path"]], audit["image_records"][uid]
        if any(actual[key] != expected[key] for key in actual) or row["source_wh"] != actual["image_size"]:
            raise ValueError(f"Image bytes or decoded RGB changed: {uid}")
    repeated = {p: v for p, v in parent_roles.items() if len(v) != 1}
    if set(repeated) != set(audit["pairs"]):
        raise ValueError("Unexpected parent overlap outside natural matched pairs")
    for parent, values in repeated.items():
        pair = audit["pairs"][parent]
        if {v[:2] for v in values} != {("pair_reader", pair["reader_id"]), ("pair_layout", pair["layout_id"])} or len(
            {v[2] for v in values}) != 1 or len(values) != 2:
            raise ValueError(f"Invalid same-image pair: {parent}")
    return {"roles": expected_counts, "unique_parents": len(parent_roles), "verified_images": len(checked_paths),
            "pair_strata": dict(Counter(x["layout_kind"] for x in audit["pairs"].values())),
            "manifest_sha256": lineage["files"]["manifest.json"]}


def build(run):
    data = Path(run).resolve() / "data"
    run = data.parent
    if (data / "lineage.json").exists():
        return verify(run)
    print("Preparing answer-independent question and parent rosters", flush=True)
    groups, _, shard_rows, held_sources, held_parent_count = text_rosters()
    primary = [min(row, key=lambda q: question_rank(q, "primary")) for row in groups.values()]
    primary.sort(key=lambda row: parent_rank(row, "primary"))
    paired = natural_pairs(groups)
    print(f"Checking historical identities for {len(primary)} primary and {len(paired)} pair candidates", flush=True)
    hard, history, history_audit, identity_sources = source_registries(run)
    print("Selecting fresh identities against hard exclusions and history", flush=True)
    singles, pairs, rejected = materialize_parent_rows(primary, paired, hard, history)
    manifest, targets, records, pair_strata, chart_strata = publish(data, singles, pairs)
    save(data / "manifest.json", manifest)
    save(data / "targets_private.json", targets)
    save(data / "preparation_audit.json", {
        "schema": 1, "seed": SEED, "image_records": records, "pairs": pair_strata, "transfer": chart_strata,
        "primary_policy": "Rank declared TRAIN source parents by hash and select one original question per parent by separate hash. First 320 eligible parents are confirm, next 24 dev. Selection does not use OCR, answers, or model outcomes.",
        "pairs_policy": "Choose natural annotated question pairs on a fresh shared image using disjoint question-text cues, with explicit spatial/shape questions before color questions. Both original questions are retained with the same image and scored on original votes. Cue strata are heuristic and can include visual-text mixtures.",
        "chart_policy": "Exact 64 disclosed exposed source questions/images reused from the field readout transfer panel, 32 human and 32 augmented.",
        "reader_pattern": READER.pattern, "direct_pattern": DIRECT.pattern, "color_pattern": COLOR.pattern,
        "layout_pattern": LAYOUT.pattern, "rankable_primary_parents": len(primary), "rankable_pairs": len(paired),
        "train_shard_question_counts": {str(k): v for k, v in shard_rows.items()},
        "excluded_source_parent_count": held_parent_count, "rejected": rejected,
        "hard_exclusions": hard.summary(), "history": history_audit,
        "history_limit": "All available exact source parent, encoded image and decoded RGB identities; unrecorded exposures and near duplicates remain possible.",
    })
    sources = read_json(FIELD / "lineage.json")
    declared_shards = sources["eligible_train_shards"] + sources["source_parent_exclusion_shards"]
    if {str(p.resolve()) for p in (*shard_rows, *held_sources)} != {r["path"] for r in declared_shards}:
        raise ValueError("TextVQA snapshot shards differ from those previously hashed")
    dependency_paths = (*identity_sources, FIELD / "lineage.json", FIELD / "targets_private.json")
    save(data / "lineage.json", {
        "schema": 1, "source_revision": TEXT_REVISION,
        "files": {fn: sha256(data / fn) for fn in ("manifest.json", "targets_private.json", "preparation_audit.json")},
        "shards": declared_shards,
        "shard_hash_policy": "Inherited prior field-preparation hashes for identical pinned Hugging Face blob paths; all selected image bytes and RGB rasters independently verified in this run.",
        "previous_sources": [{"path": str(p.resolve()), "sha256": sha256(p)} for p in dependency_paths],
    })
    return verify(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.run_dir) if args.verify_only else build(args.run_dir), ensure_ascii=False), flush=True)
