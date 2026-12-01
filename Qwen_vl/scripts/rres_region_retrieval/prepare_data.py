"""Freeze a question-selected TextVQA TRAIN panel and two official transfer panels."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq

from scripts.rres_repair.prepare import (
    FULL_RUN, PROMPT_SUFFIX, RESERVED, ROOT, TEXT_REVISION, TEXT_SOURCE,
    Registry, identity_rows, image_metadata, image_payloads, load_history,
    order, save, sha256, write_new,
)


RUN = ROOT / "Qwen_vl/outputs/rres_region_retrieval/run_20261120"
HISTORY = ROOT / "Qwen_vl/outputs"
REPAIR_FIT = HISTORY / "rres_repair/run_20261119/data/train_manifest.json"
TRAIN_SOURCE = TEXT_SOURCE.with_name("train-00019-of-00020.parquet")
TRAIN_SOURCE_SHA256 = "7a7355bcf5c30ce12f3dd494577bdc248ed86879aa3d06271ad3f6f781ea3b87"
SEED = 20261120
TRAIN_DATASET = "TextVQA_TRAIN"
TRANSFER_DATASETS = ("ChartQA_TEST", "RealWorldQA")
ROLE_COUNTS = {"fit": 64, "confirm": 160, "transfer": 128}
TRANSFER_PER_DATASET = 64
PUBLIC_KEYS = {"id", "parent", "dataset", "image_path", "source_wh", "prompt", "question", "role"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ranked_questions(groups, dataset):
    def choose(question):
        return order(SEED, dataset, "question", question["id"]), question["id"]

    def rank(question):
        return order(SEED, dataset, "parent", question["parent"]), question["parent"]

    return sorted((min(questions, key=choose) for questions in groups.values()), key=rank)


def train_candidates(source):
    # Do not read the answer, OCR, or image-class columns during selection.
    parquet = pq.ParquetFile(source)
    columns = ["image_id", "question_id", "question", "set_name"]
    groups = defaultdict(list)
    ids = set()
    for pos, row in enumerate(parquet.read(columns=columns).to_pylist()):
        qid, image_id, question = row["question_id"], row["image_id"], row["question"]
        if row["set_name"] != "train" or not image_id or not isinstance(qid, int) or not question:
            raise ValueError(f"Malformed official TRAIN question at row {pos}")
        uid = f"{TRAIN_DATASET}_{qid}"
        if uid in ids:
            raise ValueError(f"Duplicate original TextVQA question ID: {qid}")
        ids.add(uid)
        groups[image_id].append({
            "id": uid, "parent": f"{TRAIN_DATASET}:image:{image_id}", "dataset": TRAIN_DATASET,
            "source_image_id": image_id, "question": question, "prompt": question + PROMPT_SUFFIX,
            "source_parquet": str(source), "source_row": pos,
        })
    return ranked_questions(groups, TRAIN_DATASET), len(ids)


def select_transfer(official_items):
    selected = []
    for dataset in TRANSFER_DATASETS:
        groups = defaultdict(list)
        for row in official_items:
            if row["dataset"] == dataset:
                groups[row["parent"]].append(row)
        if len(groups) < TRANSFER_PER_DATASET:
            raise ValueError(f"Insufficient distinct official source images for {dataset}")
        selected.extend(ranked_questions(groups, dataset)[:TRANSFER_PER_DATASET])
    return selected


def select_train(source, hard, history):
    candidates, n_rows = train_candidates(source)
    selected, rejected, used = [], [], Registry()
    needed = ROLE_COUNTS["fit"] + ROLE_COUNTS["confirm"]
    for offset in range(0, len(candidates), 128):
        chunk = candidates[offset:offset + 128]
        payloads = image_payloads(chunk)
        for candidate in chunk:
            payload = payloads[(candidate["source_parquet"], candidate["source_row"])]
            metadata = image_metadata(payload)
            identity = dict(candidate, **metadata)
            match = hard.matches(identity) or history.matches(identity) or used.matches(identity)
            if match:
                rejected.append({"id": candidate["id"], "parent": candidate["parent"], "match": match})
                continue
            used.add(identity, candidate["id"])
            selected.append((candidate, metadata, payload))
            if len(selected) == needed:
                return selected, rejected, len(candidates), n_rows
    raise ValueError(f"Insufficient eligible TextVQA TRAIN parents: {len(selected)}/{needed}")


def publish_item(candidate, role, image_path, source_wh, pixel_hash):
    return {
        "id": candidate["id"], "parent": f"pixel_{pixel_hash}", "dataset": candidate["dataset"],
        "image_path": str(image_path), "source_wh": list(source_wh), "prompt": candidate["prompt"],
        "question": candidate["question"], "role": role,
    }


def publish_transfer(selected):
    items, image_records = [], {}
    for candidate in selected:
        path = Path(candidate["image_path"]).resolve()
        metadata = image_metadata(path.read_bytes())
        if metadata["image_sha256"] != candidate["image_sha256"] or metadata["pixel_sha256"] != candidate["pixel_sha256"]:
            raise ValueError(f"Official transfer image changed: {candidate['id']}")
        row = publish_item(candidate, "transfer", path, metadata["image_size"], metadata["pixel_sha256"])
        items.append(row)
        image_records[row["id"]] = {**metadata, "parent": candidate["parent"],
                                    "official_source_ordinal": candidate["source_ordinal"]}
    return items, image_records


def publish_train(selected, source, data):
    items, image_records = [], {}
    for rank, (candidate, metadata, payload) in enumerate(selected):
        role = "fit" if rank < ROLE_COUNTS["fit"] else "confirm"
        path = data / "train_images" / (metadata["image_sha256"] + metadata["suffix"])
        write_new(path, payload)
        row = publish_item(candidate, role, path, metadata["image_size"], metadata["pixel_sha256"])
        items.append(row)
        image_records[row["id"]] = {
            **metadata, "parent": candidate["parent"], "source_row": candidate["source_row"],
            "source_parquet": str(source), "source_image_id": candidate["source_image_id"],
        }
    return items, image_records


def train_targets(train_items, source, image_records):
    # Read labels only after the parent and question rosters are fixed.
    all_votes = pq.ParquetFile(source).read(columns=["answers"]).column("answers")
    targets = {}
    for item in train_items:
        answers = all_votes[image_records[item["id"]]["source_row"]].as_py()
        if not isinstance(answers, list) or len(answers) != 10 or any(not isinstance(a, str) for a in answers):
            raise ValueError(f"Invalid ten-vote annotation for preselected question {item['id']}")
        targets[item["id"]] = {
            "dataset": TRAIN_DATASET, "answers": answers, "answer_raw": repr(answers), "options": {},
        }
    return targets


def fingerprint(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": sha256(path)}


def verify(run_dir):
    data = Path(run_dir) / "data"
    lineage = read_json(data / "lineage.json")
    for filename, expected in lineage["files"].items():
        if sha256(data / filename) != expected:
            raise ValueError(f"Prepared data changed: {filename}")
    items = read_json(data / "manifest.json")
    records = read_json(data / "preparation_audit.json")["image_records"]
    fit_targets = read_json(data / "fit_targets_private.json")
    eval_targets = read_json(data / "targets_private.json")
    if Counter(row["role"] for row in items) != ROLE_COUNTS:
        raise ValueError("Prepared panel role counts differ from the contract")
    if any(set(row) != PUBLIC_KEYS for row in items):
        raise ValueError("Unexpected public manifest field")
    for role in ("fit", "confirm"):
        if any(row["dataset"] != TRAIN_DATASET for row in items if row["role"] == role):
            raise ValueError(f"Non-TRAIN primary item in {role}")
    transfer_counts = Counter(row["dataset"] for row in items if row["role"] == "transfer")
    if transfer_counts != {dataset: TRANSFER_PER_DATASET for dataset in TRANSFER_DATASETS}:
        raise ValueError("Prepared transfer data counts differ from the contract")
    if any(len({row[k] for row in items}) != len(items) for k in ("id", "parent", "image_path")):
        raise ValueError("Identity or parent overlap in prepared data")
    ids = {row["id"] for row in items}
    fit_ids = {row["id"] for row in items if row["role"] == "fit"}
    if set(fit_targets) != fit_ids or set(eval_targets) != ids - fit_ids or set(records) != ids:
        raise ValueError("Target or provenance scope differs from the public roster")
    for row in items:
        record = records[row["id"]]
        if sha256(row["image_path"]) != record["image_sha256"]:
            raise ValueError(f"Image bytes changed: {row['id']}")
        with Image.open(row["image_path"]) as image:
            if list(image.size) != row["source_wh"] or row["source_wh"] != record["image_size"]:
                raise ValueError(f"Image size changed: {row['id']}")
        target = (fit_targets if row["role"] == "fit" else eval_targets)[row["id"]]
        if target["dataset"] != row["dataset"]:
            raise ValueError(f"Target dataset mismatch: {row['id']}")
    return {"complete": True, "role_counts": ROLE_COUNTS, "transfer_counts": dict(transfer_counts),
            "verified_images": len(items), "manifest_sha256": lineage["files"]["manifest.json"]}


def build(run_dir=RUN):
    run_dir = Path(run_dir).resolve()
    data = run_dir / "data"
    if (data / "lineage.json").exists():
        return verify(run_dir)
    source = TRAIN_SOURCE
    print("Verifying pinned TextVQA TRAIN source", flush=True)
    source_record = fingerprint(source)
    if source_record["sha256"] != TRAIN_SOURCE_SHA256:
        raise ValueError("Pinned TextVQA TRAIN shard bytes differ from the expected blob")
    official_path, inventory_path, targets_path = (
        FULL_RUN / "data" / name for name in ("manifest.json", "inventory.json", "targets_private.json")
    )
    official_items = read_json(official_path)["items"]
    if Counter(row["dataset"] for row in official_items) != {"TextVQA_VAL": 5000, "ChartQA_TEST": 2500, "RealWorldQA": 765}:
        raise ValueError("Unexpected population in full official evaluation manifest")
    transfer_candidates = select_transfer(official_items)

    hard = Registry()
    for row in official_items:
        hard.add(row, f"official#{row['id']}")
    for row in identity_rows(read_json(inventory_path)):
        hard.add(row, "official_inventory")
    reserved = read_json(RESERVED)["confirmation_identity_only"]
    if len(reserved) != 240 or any(set(row) - {"dataset", "item_id", "parent_id", "image_sha256", "pixel_sha256"} for row in reserved):
        raise ValueError("Unexpected reserved confirmation identity roster")
    for row in reserved:
        hard.add(row, f"reserved#{row['item_id']}")
    repair_train = read_json(REPAIR_FIT)["splits"]
    for split in ("fit", "val", "calibration"):
        for row in repair_train[split]:
            hard.add(row, f"repair_train#{row['id']}")
    print("Indexing historical project manifest identities", flush=True)
    history, history_audit = load_history(HISTORY, [run_dir, FULL_RUN])
    print("Selecting TextVQA TRAIN parents using IDs and image identities", flush=True)
    train_selected, rejected, n_parent, n_rows = select_train(source, hard, history)
    train_items, image_records = publish_train(train_selected, source, data)
    transfer_items, transfer_records = publish_transfer(transfer_candidates)
    image_records.update(transfer_records)
    items = train_items + transfer_items
    text_targets = train_targets(train_items, source, image_records)
    # Transfer target fields are copied unchanged from the selected official rows.
    official_targets = read_json(targets_path)["targets"]
    fit_targets = {row["id"]: text_targets[row["id"]] for row in train_items if row["role"] == "fit"}
    eval_targets = {row["id"]: text_targets[row["id"]] for row in train_items if row["role"] == "confirm"}
    eval_targets.update({row["id"]: official_targets[row["id"]] for row in transfer_items})
    save(data / "manifest.json", items)
    save(data / "fit_targets_private.json", fit_targets)
    save(data / "targets_private.json", eval_targets)
    save(data / "preparation_audit.json", {
        "schema": 1, "seed": SEED, "image_records": image_records,
        "selection": "Hash rank parent identity and then question ID within parent. First 64 eligible TextVQA parents fit, next 160 confirm.",
        "selection_inputs": "Image/question IDs, split and image identities only. No answer, OCR field, region annotation, model prediction, or score used for selection.",
        "train_pool": {"repository": "lmms-lab/TextVQA", "revision": TEXT_REVISION, "source": str(source),
                       "source_sha256": source_record["sha256"], "questions": n_rows,
                       "unique_parent_ids": n_parent, "examined": len(train_selected) + len(rejected),
                       "rejected": rejected},
        "transfer_pool": "Fixed 64 distinct official parent images per ChartQA_TEST and RealWorldQA, one question each. Both domains pre-exposed in the historical completed run.",
        "hard_exclusions": hard.summary(), "history": history_audit,
        "history_limit": "Exact image bytes, decoded RGB raster and available source-parent IDs across readable project manifests. Unrecorded, near-duplicate and pretraining exposures cannot be excluded. The convenience pool is one pinned TRAIN shard.",
    })
    names = ("manifest.json", "fit_targets_private.json", "targets_private.json", "preparation_audit.json")
    save(data / "lineage.json", {
        "schema": 1, "files": {name: sha256(data / name) for name in names},
        "train_source": source_record,
        "transfer_sources": {path.name: fingerprint(path) for path in (official_path, inventory_path, targets_path)},
        "project_holdout_sources": {path.name: fingerprint(path) for path in (REPAIR_FIT, RESERVED)},
    })
    return verify(run_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.run_dir) if args.verify_only else build(args.run_dir), ensure_ascii=False))


if __name__ == "__main__":
    main()
