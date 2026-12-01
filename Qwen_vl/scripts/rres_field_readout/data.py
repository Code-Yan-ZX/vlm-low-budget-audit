"""Prepare a deterministic, label-isolated panel for local field readout."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import re
from pathlib import Path

import pyarrow.parquet as pq

from scripts.rres_region_retrieval.prepare_data import (
    PUBLIC_KEYS, fingerprint, publish_item, publish_transfer, ranked_questions, read_json,
)
from scripts.rres_repair.prepare import (
    FULL_RUN, PROMPT_SUFFIX, RESERVED, ROOT, TEXT_REVISION, TEXT_SOURCE,
    Registry, identity_rows, image_metadata, image_payloads, load_history, order, save,
    sha256, write_new,
)


RUN = ROOT / "Qwen_vl/outputs/rres_field_readout/run_20261120"
HISTORY = ROOT / "Qwen_vl/outputs"
REGION_AUDIT = HISTORY / "rres_region_retrieval/run_20261120/data/preparation_audit.json"
TEXT_DATASET = "TextVQA_TRAIN"
CHART_DATASET = "ChartQA_TEST"
SEED = 202611201
TEXT_COUNTS = {"confirm": 320, "dev": 24}
CHALLENGE_MIN, CHALLENGE_MAX = 24, 32
CHART_COUNTS = {"human_color": 16, "human_other": 16, "augmented": 32}
YEAR_TOKEN = re.compile(r"(?<!\d)(?:17\d{2}|18\d{2}|19\d{2}|20\d{2})(?!\d)")
ASKS_YEAR = re.compile(r"\b(?:what|which)\b.{0,30}\b(?:year|date)\b", re.I)
YEAR_RANGE = re.compile(r"\b(?:range|latest|earliest|first year|last year|anniversary)\b", re.I)
LOCATION = re.compile(r"\b(?:left|right|top|bottom|middle|center|centre|corner)\b", re.I)
COLOR = re.compile(
    r"\b(?:colou?rs?|colou?red|red|green|blue|yellow|orange|purple|pink|black|white|"
    r"gray|grey|brown|violet|cyan|magenta|teal)\b", re.I,
)


def text_rosters():
    """Identify the primary pool without reading OCR or annotations for scoring."""
    base = TEXT_SOURCE.parent
    shards = [base / f"train-{i:05d}-of-00020.parquet" for i in range(20)]
    reserved_shard = shards[18]
    held_parent_sources = [reserved_shard, *sorted(base.glob("validation-*.parquet")),
                           *sorted(base.glob("test-*.parquet"))]
    if len(held_parent_sources) != 8:
        raise ValueError("Pinned TextVQA validation/test shard inventory changed")
    held_parents = set()
    for path in held_parent_sources:
        held_parents.update(pq.ParquetFile(path).read(columns=["image_id"])["image_id"].to_pylist())

    groups, shard_rows, qids = defaultdict(list), {}, set()
    for path in shards:
        if path == reserved_shard:
            continue
        data = pq.ParquetFile(path).read(columns=["image_id", "question_id", "question", "set_name"])
        shard_rows[path] = len(data)
        for pos, row in enumerate(data.to_pylist()):
            image_id, qid, question = row["image_id"], row["question_id"], row["question"]
            if row["set_name"] != "train" or not image_id or not isinstance(qid, int) or not question:
                raise ValueError(f"Invalid primary TextVQA source question: {path}:{pos}")
            if qid in qids:
                raise ValueError(f"Duplicate TextVQA source question: {qid}")
            qids.add(qid)
            if image_id in held_parents:
                continue
            groups[image_id].append({
                "id": f"{TEXT_DATASET}_{qid}", "parent": f"{TEXT_DATASET}:image:{image_id}",
                "source_image_id": image_id, "source_parquet": str(path), "source_row": pos,
                "dataset": TEXT_DATASET, "question": question, "prompt": question + PROMPT_SUFFIX,
            })
    primary = ranked_questions(groups, f"field-primary-{SEED}")
    return groups, primary, shard_rows, held_parent_sources, len(held_parents)


def challenge_roster(groups, shard_rows):
    """Use public OCR only to enrich a separate, naturally multi-year panel."""
    ocr = {str(path): pq.ParquetFile(path).read(columns=["ocr_tokens"])["ocr_tokens"] for path in shard_rows}
    chosen = []
    for questions in groups.values():
        candidates = []
        for item in questions:
            question = item["question"]
            if not ASKS_YEAR.search(question) or YEAR_RANGE.search(question):
                continue
            words = ocr[item["source_parquet"]][item["source_row"]].as_py() or []
            years = sorted(set(YEAR_TOKEN.findall(" ".join(words))))
            if len(years) >= 2:
                candidates.append((item, years))
        if candidates:
            chosen.append(min(candidates, key=lambda row: (
                not bool(LOCATION.search(row[0]["question"])), order(SEED, "challenge_question", row[0]["id"]),
            )))
    chosen.sort(key=lambda row: (not bool(LOCATION.search(row[0]["question"])),
                                 order(SEED, "challenge_parent", row[0]["parent"])))
    return chosen


def select(candidates, count, hard, history, used, rejected, role, minimum=None):
    result = []
    for start in range(0, len(candidates), 512):
        chunk = candidates[start:start + 512]
        payloads = image_payloads(chunk)
        for item in chunk:
            raw = payloads[(item["source_parquet"], item["source_row"])]
            metadata = image_metadata(raw)
            identity = dict(item, **metadata)
            match = hard.matches(identity) or history.matches(identity) or used.matches(identity)
            if match:
                rejected.append({"id": item["id"], "role": role, "match": match})
                continue
            used.add(identity, item["id"])
            result.append((item, metadata, raw))
            if len(result) == count:
                return result
    if len(result) < (count if minimum is None else minimum):
        raise ValueError(f"Insufficient disjoint parents for {role}: {len(result)}/{count}")
    return result


def chart_roster(official_items, inventory, used, reserved):
    """Read publisher's split markers with existing verified source identities."""
    chart = inventory["datasets"][CHART_DATASET]
    tsv = Path(chart["source_tsv"])
    source = fingerprint(tsv)
    if source["sha256"] != chart["source_tsv_sha256"]:
        raise ValueError("ChartQA source does not match the frozen official inventory")
    csv.field_size_limit(2**31 - 1)
    with tsv.open(encoding="utf-8", newline="") as stream:
        splits = {row["index"]: row["split"] for row in csv.DictReader(stream, delimiter="\t")}
    if Counter(splits.values()) != {"test_human": 1250, "test_augmented": 1250}:
        raise ValueError("ChartQA split inventory changed")
    groups = defaultdict(lambda: defaultdict(list))
    for item in official_items:
        if item["dataset"] != CHART_DATASET:
            continue
        split = splits[item["source_id"]]
        group = "augmented" if split == "test_augmented" else (
            "human_color" if COLOR.search(item["question"]) else "human_other"
        )
        groups[group][item["parent"]].append(item)

    selected, strata = [], {}
    for group, count in CHART_COUNTS.items():
        chosen = []
        for item in ranked_questions(groups[group], f"field-transfer-{SEED}-{group}"):
            if reserved.matches(item) or used.matches(item):
                continue
            used.add(item, item["id"])
            chosen.append(item)
            strata[item["id"]] = {"chart_group": group, "official_split": splits[item["source_id"]]}
            if len(chosen) == count:
                break
        if len(chosen) != count:
            raise ValueError(f"Insufficient distinct ChartQA parents for {group}")
        selected.extend(chosen)
    return selected, strata, source


def publish_text(selected, data):
    items, records, answers, tokens = [], {}, {}, {}
    used_shards = {item["source_parquet"] for rows in selected.values() for item, _, _ in rows}
    labels = {path: pq.ParquetFile(path).read(columns=["answers", "ocr_tokens"]) for path in sorted(used_shards)}
    for role, selection in selected.items():
        for item, metadata, raw in selection:
            path = data / "train_images" / (metadata["image_sha256"] + metadata["suffix"])
            write_new(path, raw)
            row = publish_item(item, role, path, metadata["image_size"], metadata["pixel_sha256"])
            items.append(row)
            uid, parquet, position = row["id"], item["source_parquet"], item["source_row"]
            records[uid] = {**metadata, "parent_id": item["parent"], "source_row": position,
                            "source_parquet": parquet, "source_image_id": item["source_image_id"]}
            votes = labels[parquet]["answers"][position].as_py()
            if not isinstance(votes, list) or len(votes) != 10 or any(not isinstance(a, str) for a in votes):
                raise ValueError(f"TextVQA annotation is not ten original votes: {uid}")
            answers[uid] = {"dataset": TEXT_DATASET, "answers": votes, "answer_raw": repr(votes), "options": {}}
            tokens[uid] = labels[parquet]["ocr_tokens"][position].as_py() or []
    return items, records, answers, tokens


def verify(run):
    data = Path(run) / "data"
    lineage = read_json(data / "lineage.json")
    for name, expected in lineage["files"].items():
        if sha256(data / name) != expected:
            raise ValueError(f"Prepared file changed: {name}")
    items = read_json(data / "manifest.json")
    targets = read_json(data / "targets_private.json")
    tokens = read_json(data / "ocr_tokens.json")
    audit = read_json(data / "preparation_audit.json")
    roles = Counter(x["role"] for x in items)
    if (any(roles[k] != n for k, n in TEXT_COUNTS.items()) or roles["transfer"] != sum(CHART_COUNTS.values())
            or not CHALLENGE_MIN <= roles["challenge"] <= CHALLENGE_MAX or set(roles) != {
                *TEXT_COUNTS, "challenge", "transfer",
            }):
        raise ValueError(f"Unexpected panel role counts: {roles}")
    if any(len({x[k] for x in items}) != len(items) for k in ("id", "parent", "image_path")):
        raise ValueError("Repeated ID, source image, or parent in data manifest")
    ids = {row["id"] for row in items}
    if set(targets) != ids or set(audit["image_records"]) != ids:
        raise ValueError("Target/identity coverage differs from prepared roster")
    if set(tokens) != {row["id"] for row in items if row["dataset"] == TEXT_DATASET}:
        raise ValueError("Optional OCR baseline scope differs from the TextVQA roster")
    for row in items:
        dataset = CHART_DATASET if row["role"] == "transfer" else TEXT_DATASET
        if set(row) != PUBLIC_KEYS or row["dataset"] != dataset or targets[row["id"]]["dataset"] != dataset:
            raise ValueError(f"Invalid public/scoring separation: {row['id']}")
        identity = audit["image_records"][row["id"]]
        decoded = image_metadata(Path(row["image_path"]).read_bytes())
        if decoded != {field: identity[field] for field in decoded} or row["source_wh"] != decoded["image_size"]:
            raise ValueError(f"Selected image identity changed: {row['id']}")
    return {"roles": dict(roles), "chart_strata": dict(Counter(r["chart_group"] for r in audit["transfer"].values())),
            "verified_images": len(items), "manifest_sha256": lineage["files"]["manifest.json"]}


def build(run):
    run = Path(run).resolve()
    data = run / "data"
    if (data / "lineage.json").exists():
        return verify(run)
    print("Indexing scope and private-target-free TextVQA primary roster", flush=True)
    groups, primary, shard_rows, held_sources, held_parent_count = text_rosters()
    manifest_path, inventory_path, targets_path = (
        FULL_RUN / "data" / name for name in ("manifest.json", "inventory.json", "targets_private.json")
    )
    official = read_json(manifest_path)["items"]
    if Counter(x["dataset"] for x in official) != {"TextVQA_VAL": 5000, CHART_DATASET: 2500, "RealWorldQA": 765}:
        raise ValueError("Official evaluation scope changed")
    inventory = read_json(inventory_path)
    reserved_rows = read_json(RESERVED)["confirmation_identity_only"]
    if len(reserved_rows) != 240 or any(set(x) - {"dataset", "item_id", "parent_id", "image_sha256", "pixel_sha256"}
                                       for x in reserved_rows):
        raise ValueError("Reserved confirmation identity roster changed")
    hard, reserved, used = Registry(), Registry(), Registry()
    for row in reserved_rows:
        hard.add(row, f"reserved#{row['item_id']}")
        reserved.add(row, f"reserved#{row['item_id']}")
    for row in official:
        hard.add(row, f"official#{row['id']}")
    for row in identity_rows(inventory):
        hard.add(row, "official_inventory")
    for uid, row in read_json(REGION_AUDIT)["image_records"].items():
        hard.add(row, f"recent_region_readout#{uid}")
    print("Indexing historical project manifests and checking original image identities", flush=True)
    history, history_audit = load_history(HISTORY, [run, FULL_RUN])
    rejected = []
    selected = select(primary, sum(TEXT_COUNTS.values()), hard, history, used, rejected, "primary")
    n_confirm = TEXT_COUNTS["confirm"]
    challenge = challenge_roster(groups, shard_rows)
    challenge_values = {item["id"]: years for item, years in challenge}
    selected_challenge = select([item for item, _ in challenge], CHALLENGE_MAX, hard, history,
                                used, rejected, "challenge", minimum=CHALLENGE_MIN)
    selected_chart, chart_strata, chart_source = chart_roster(official, inventory, used, reserved)
    selected = {"confirm": selected[:n_confirm], "dev": selected[n_confirm:], "challenge": selected_challenge}
    print("Publishing frozen disjoint panels and separate scoring targets", flush=True)
    items, records, targets, ocr_tokens = publish_text(selected, data)
    chart_items, chart_records = publish_transfer(selected_chart)
    records.update(chart_records)
    items.extend(chart_items)
    official_targets = read_json(targets_path)["targets"]
    targets.update({row["id"]: official_targets[row["id"]] for row in chart_items})
    save(data / "manifest.json", items)
    save(data / "targets_private.json", targets)
    save(data / "ocr_tokens.json", ocr_tokens)
    save(data / "preparation_audit.json", {
        "schema": 1, "seed": SEED, "image_records": records, "transfer": chart_strata,
        "source_revision": TEXT_REVISION, "rankable_text_parents": len(primary),
        "train_shard_question_counts": {str(k): v for k, v in shard_rows.items()},
        "excluded_source_parent_count": held_parent_count,
        "primary_policy": "Hash-selected parent and one original question per parent before reading OCR, labels or outcomes. First 320 eligible confirm and next 24 dev.",
        "challenge_policy": "Disjoint official questions asking for a year/date with at least two distinct 1700–2099 year strings in released OCR. Prefer explicit position words, then predetermined hashes. OCR strings may be incidental; selection verifies no bounding regions, transcriptions, or gold answers.",
        "challenge_candidate_parents": len(challenge),
        "challenge_ocr_years": {item["id"]: challenge_values[item["id"]] for item, _, _ in selected_challenge},
        "chart_policy": "Exposed official transfer, 16 human color-cue, 16 other human and 32 augmented questions, each from a different parent. Source split markers and question text only. This is a stratified guardrail panel.",
        "rejected": rejected, "hard_exclusions": hard.summary(), "history": history_audit,
        "history_limit": "Available source-parent IDs, encoded image bytes, and decoded RGB exact identities in readable recorded manifests. Unknown pretraining, unrecorded exposures, and near duplicates remain possible.",
    })
    names = ("manifest.json", "targets_private.json", "ocr_tokens.json", "preparation_audit.json")
    save(data / "lineage.json", {
        "schema": 1, "files": {name: sha256(data / name) for name in names},
        "eligible_train_shards": [fingerprint(path) for path in shard_rows],
        "source_parent_exclusion_shards": [fingerprint(path) for path in held_sources],
        "chart_tsv_source": chart_source,
        "previous_frozen_sources": [fingerprint(p) for p in (manifest_path, inventory_path, targets_path, RESERVED, REGION_AUDIT)],
    })
    return verify(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    print(verify(args.run_dir) if args.verify_only else build(args.run_dir))


if __name__ == "__main__":
    main()
