"""Select independent TextVQA TRAIN parents and freeze the model inputs on CPU."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sqlite3
import sys

from PIL import Image
import pyarrow.parquet as pq

from scripts.rres_repair.common import ROOT, UPSTREAM, read, sha
from scripts.rres_repair.prepare import (
    PROMPT_SUFFIX, TEXT_REVISION, TEXT_SOURCE, Registry, identity_rows, pixel_sha256, save, write_new,
)
from scripts.rres_foveated_canvas.data import geometry_fields
from scripts.student_transfer.data import dhash64


OUTPUTS = ROOT / "Qwen_vl/outputs"
RUN = OUTPUTS / "rres_keep_where/run_20261127"
PRIOR = OUTPUTS / "rres_evidence_full/run_20261126"
THREE = OUTPUTS / "rres_three_probes/run_20261123/data/preparation_audit.json"
RESERVED = OUTPUTS / "research20/run_20261116/manifest.json"
LEGACY = OUTPUTS / "context_substitution/run_20261116/data/history_registry.json"
COUNTS = {"fit": 640, "dev": 160, "test": 768}
TIMING = 48
GATES = 4
SALT = "rres-keep-where-20261127"
TRAIN_ID = re.compile(r"(?:^|[_-])textvqa_train_(\d+)(?:$|__)", re.I)
RAW_PARENT = re.compile(r"[a-f0-9]{16}\Z")
IMAGE_SUFFIXES = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tiff"}


def rank(group, identity):
    return sha256(f"{SALT}/{group}/{identity}".encode()).hexdigest()


def enter_history(inventory, path):
    inventory[str(path)] = sha(path)
    return read(path)


def raw_parent(value):
    tail = Path(str(value).rsplit(":image:", 1)[-1]).stem.lower()
    return tail if RAW_PARENT.fullmatch(tail) else None


class NearIndex:
    """An exact search for dHash Hamming distance <=3, with an aspect guard."""

    def __init__(self):
        self.buckets = defaultdict(set)
        self.records = {}

    def add(self, digest, size, witness):
        if not (isinstance(size, (list, tuple)) and len(size) == 2 and min(size) > 0):
            raise ValueError(f"Invalid perceptual reference size {size!r}")
        value = int(digest, 16)
        if not 0 <= value < (1 << 64):
            raise ValueError(f"Invalid perceptual reference dHash {digest!r}")
        aspect = math.log(size[0] / size[1])
        key = value, aspect
        if key in self.records:
            return
        self.records[key] = witness
        for offset in (0, 16, 32, 48):
            self.buckets[offset, (value >> offset) & 65535].add(key)

    def match(self, digest, size):
        value = int(digest, 16)
        aspect = math.log(size[0] / size[1])
        # Four 16-bit chunks guarantee one exact chunk when at most three bits differ.
        choices = set().union(*(self.buckets.get((offset, (value >> offset) & 65535), ())
                                for offset in (0, 16, 32, 48)))
        matches = []
        for reference, ref_aspect in choices:
            if abs(aspect - ref_aspect) <= math.log(1.03):
                distance = (value ^ reference).bit_count()
                if distance <= 3:
                    matches.append((distance, self.records[reference, ref_aspect]))
        return min(matches) if matches else None


def visual_identity(payload):
    with Image.open(BytesIO(payload)) as source:
        source.load()
        rgb = source.convert("RGB")
        plain = pixel_sha256(rgb)
        native = rgb
        if source.mode == "RGBA":
            native = Image.new("RGB", source.size, (255, 255, 255))
            native.paste(source, mask=source.getchannel("A"))
        return {
            "image_sha256": sha256(payload).hexdigest(), "pixel_sha256": plain,
            "qwen_rgb_pixel_sha256": pixel_sha256(native) if native is not rgb else plain,
            "image_size": list(source.size), "image_mode": source.mode, "image_format": source.format,
            "encoded_bytes": len(payload), "suffix": IMAGE_SUFFIXES.get(source.format, ".img"),
            "dhash64": f"{dhash64(native):016x}",
        }


def known_image(value, owner):
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    if path.is_absolute():
        options = (path,)
    else:
        options = (owner.parent / path, ROOT / path, ROOT / "Qwen_vl" / path)
    for candidate in options:
        if candidate.is_file():
            return candidate.resolve()
    return None


def val_and_train_rows(paths, split):
    rows = {}
    for path in paths:
        table = pq.ParquetFile(path).read(columns=[
            "image_id", "question_id", "question", "image_width", "image_height", "set_name"])
        for position, row in enumerate(table.to_pylist()):
            qid = row["question_id"]
            if row["set_name"] != split or qid in rows or not row["question"].strip():
                raise ValueError(f"Unexpected or duplicate TextVQA question at {path}:{position}")
            rows[qid] = row | {"source_parquet": str(path), "source_row": position}
    return rows


def source_values(rows, columns):
    """Read requested rows only after the label-free parent sampling or for identity checks."""
    by_path = defaultdict(set)
    for row in rows:
        by_path[row["source_parquet"]].add(row["source_row"])
    for path, positions in sorted(by_path.items()):
        parquet = pq.ParquetFile(path)
        offset = 0
        for group in range(parquet.num_row_groups):
            end = offset + parquet.metadata.row_group(group).num_rows
            wanted = sorted(positions.intersection(range(offset, end)))
            if wanted:
                table = parquet.read_row_group(group, columns=columns)
                for position in wanted:
                    record = {name: table[name][position - offset].as_py() for name in columns}
                    yield (path, position), record
            offset = end


def history(val_rows, train_rows):
    registry = Registry()
    near = NearIndex()
    history_paths = {}
    raw_parents = set()
    train_question_ids = set()
    paths_to_decode = set()
    missing_paths = set()
    issues = {}
    recorded_exact = {"bytes": set(), "pixels": set()}
    seen_digest = set()
    paths = set(OUTPUTS.rglob("*manifest*.json")) | set(OUTPUTS.rglob("panel.json"))
    paths |= {
        PRIOR / "items.json",
        PRIOR / "foveated_official/training.json",
        PRIOR / "attwarp_distill_training_snapshot_v2/training_protocol.json",
    }
    essential = {
        RESERVED, PRIOR / "items.json", PRIOR / "foveated_official/training.json",
        PRIOR / "attwarp_distill_training_snapshot_v2/training_protocol.json",
        PRIOR.parent / "assets/glance_textocr_train/manifest.json",
        OUTPUTS / "rres_auto_roi/run_20261126/manifest.json",
        OUTPUTS / "rres_repair/run_20261119/data/train_manifest.json",
        OUTPUTS / "rres_head_transplant/run_20261125/data/manifest.json",
    }
    for path in sorted(paths - {path for path in paths if "rres_keep_where" in path.parts}):
        digest = sha(path)
        history_paths[str(path)] = digest
        if digest in seen_digest:
            continue
        try:
            parsed = read(path)
        except (OSError, ValueError) as error:
            issues[str(path)] = type(error).__name__
            continue
        seen_digest.add(digest)
        if path == RESERVED and len(parsed["confirmation_identity_only"]) != 240:
            raise ValueError("The reserved confirmation roster must contain 240 identity-only rows")
        for row in identity_rows(parsed):
            identity = row.get("id", row.get("item_id", row.get("parent_id", "row")))
            witness = f"{path}#{identity}"
            registry.add(row, witness)
            for key in ("source_image_id", "parent", "parent_id", "image_id", "source_image_path", "imgname"):
                if parent := raw_parent(row.get(key, "")):
                    raw_parents.add(parent)
            if match := TRAIN_ID.search(str(identity)):
                train_question_ids.add(int(match[1]))
            if row.get("dhash64") and row.get("image_size"):
                near.add(row["dhash64"], row["image_size"], witness)
                if row.get("saved_dhash64"):
                    near.add(row["saved_dhash64"], row["image_size"], witness)
            for key in ("image_path", "source_image", "source_image_path", "edit_image_path"):
                value = row.get(key)
                if value and (image := known_image(value, path)) is not None:
                    paths_to_decode.add(image)
                elif isinstance(value, str) and value:
                    missing_paths.add(value)
        if path == PRIOR / "attwarp_distill_training_snapshot_v2/training_protocol.json":
            for uid, digest_image in parsed["image_hashes"].items():
                if match := TRAIN_ID.search(uid):
                    train_question_ids.add(int(match[1]))
                recorded_exact["bytes"].add(digest_image)
    if essential - paths or set(map(str, essential)) & issues.keys():
        raise ValueError(f"Required historical exposure witness unavailable: {essential - paths}, {issues}")
    legacy = enter_history(history_paths, LEGACY)
    for field in ("bytes", "pixels"):
        recorded_exact[field].update(legacy[field])
    for parent in legacy["parents"]:
        if parent := raw_parent(parent):
            raw_parents.add(parent)
    for ref in legacy["refs"]:
        near.add(ref["dhash64"], ref["image_size"], f"legacy:{ref['identity']}")
    for qid in train_question_ids & train_rows.keys():
        raw_parents.add(train_rows[qid]["image_id"])

    def decode(path):
        try:
            return visual_identity(path.read_bytes())
        except (OSError, ValueError, Image.DecompressionBombError):
            return None

    broken_paths = []
    begun = len(paths_to_decode)
    print(f"Indexing {begun} directly resolvable historical/edited rasters", flush=True)
    ordered_paths = sorted(paths_to_decode)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, (path, metadata) in enumerate(zip(ordered_paths, pool.map(decode, ordered_paths)), 1):
            if metadata:
                witness = str(path)
                # Record decoded raster identities and their encoded input bytes as the near-check source.
                registry.add(metadata, witness)
                near.add(metadata["dhash64"], metadata["image_size"], witness)
                history_paths[witness] = metadata["image_sha256"]
            else:
                broken_paths.append(str(path))
            if index % 2000 == 0:
                print(f"Indexed historical rasters {index}/{begun}", flush=True)
    val_heads = {}
    for row in val_rows.values():
        val_heads.setdefault(row["image_id"], row)
    by_position = {(row["source_parquet"], row["source_row"]): parent for parent, row in val_heads.items()}
    for identity, record in source_values(val_heads.values(), ["image"]):
        parent = by_position[identity]
        metadata = visual_identity(record["image"]["bytes"])
        witness = f"Official TextVQA VAL:{parent}"
        registry.add(metadata, witness)
        near.add(metadata["dhash64"], metadata["image_size"], witness)
    raw_parents.update(val_heads)
    return registry, recorded_exact, near, raw_parents, history_paths, {
        "known_raw_parent_ids": len(raw_parents),
        "known_train_question_ids": len(train_question_ids),
        "authoritative_validation_questions": len(val_rows),
        "authoritative_validation_parents": len(val_heads),
        "reserved_confirmation_identities": 240,
        "historical_image_paths_decoded": begun - len(broken_paths),
        "historical_paths_unresolved": len(missing_paths),
        "unresolved_path_examples": sorted(missing_paths)[:40],
        "historical_path_decode_failures": broken_paths,
        "unreadable_manifests": issues,
        "history_registry": registry.summary(),
        "legacy_encoded_ids": len(recorded_exact["bytes"]),
        "legacy_raster_ids": len(recorded_exact["pixels"]),
        "dhash_aspect_references": len(near.records),
    }


def native_geometry(resize, dimensions):
    fields = geometry_fields(resize, dimensions)
    geometry = {}
    for name, letter in (("rres20", "A"), ("uniform118", "C")):
        grid = fields[f"{letter}_grid"]
        geometry[name] = {"pixels": fields[f"{letter}_pixels"], "grid": grid, "tokens": grid[1] * grid[2] // 4}
    return geometry


def historical_replays(val_rows, dependencies):
    items = enter_history(dependencies, PRIOR / "items.json")
    geometry = enter_history(dependencies, PRIOR / "geometry.json")
    ledger = PRIOR / "baselines/requests.sqlite"
    status = enter_history(dependencies, PRIOR / "baselines/status.json")
    audit = enter_history(dependencies, PRIOR / "analysis/full_goal_audit.json")
    if status["stage"] != "inference_complete" or audit["status"] != "verified":
        raise ValueError("The strongest historical baseline has no verified completion")
    dependencies[str(ledger)] = sha(ledger)
    references, replay_items, used_parents = {}, [], set()
    capacities = Counter({"rres20": 2, "uniform118": 2})
    with sqlite3.connect(f"{ledger.as_uri()}?mode=ro&immutable=1", uri=True) as db:
        ids = [uid for uid, in db.execute(
            "SELECT id FROM records WHERE kind='qa' AND dataset='TextVQA_VAL' AND arm='question_uniform118'")]
        if len(ids) != 5000 or len(set(ids)) != len(ids):
            raise ValueError("The strongest historical baseline must have 5,000 unique TextVQA VAL rows")
        for uid in sorted(ids, key=lambda value: rank("history", value)):
            item = items[uid]
            row = val_rows[int(item["source_id"])]
            witness, = db.execute(
                "SELECT payload_json FROM records WHERE id=? AND kind='qa' AND arm='question_uniform118'", (uid,)
            ).fetchone()
            result = json.loads(witness)
            action = result["action"]
            parent = row["image_id"]
            if capacities[action] <= 0 or parent in used_parents:
                continue
            if item["prompt"] != result["prompt"] or item["question"] != row["question"]:
                raise ValueError(f"Historical baseline prompt mismatch for {uid}")
            if (result["status"] != "complete" or not result["output_token_ids"]
                    or result["image_grid_thw"] != [geometry[uid][action]["grid"]]):
                raise ValueError(f"Historical baseline generation witness mismatch for {uid}")
            replay_items.append(item | {
                "role": "historical_replay", "source_wh": result["source_image_size"],
                "source_image_id": parent, "geometry": {name: geometry[uid][name] for name in capacities},
            })
            fields = ("action", "text", "output_token_ids", "input_ids_sha256", "image_grid_thw",
                      "actual_keep_tokens", "seed", "force_length", "truncated")
            references[uid] = {name: result[name] for name in fields}
            capacities[action] -= 1
            used_parents.add(parent)
            if not any(capacities.values()):
                break
    if any(capacities.values()):
        raise ValueError("The historical ledger did not supply four controls for both routing branches")
    return {"items": replay_items, "references": references}


def prepare(run):
    data = run / "data"
    print(f"Preparing a label-free parent sample in {data}", flush=True)
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    source = TEXT_SOURCE.parent
    train_shards = sorted(source.glob("train-*.parquet"))
    val_shards = sorted(source.glob("validation-*.parquet"))
    previous_pin = {row["path"]: row["sha256"] for row in read(THREE)["source_shards"]}
    if len(train_shards) != 20 or len(val_shards) != 3 or set(map(str, train_shards)) != previous_pin.keys():
        raise ValueError("Incomplete or changed split membership in pinned TextVQA releases")
    with ThreadPoolExecutor(max_workers=4) as pool:
        shards = train_shards + val_shards
        pins = dict(zip(map(str, shards), pool.map(sha, shards), strict=True))
    if any(pins[path] != expected for path, expected in previous_pin.items()):
        raise ValueError("Prior official TextVQA TRAIN parquet digest mismatch")
    print("Verified all 23 TRAIN/VAL shard hashes", flush=True)
    train = val_and_train_rows(train_shards, "train")
    val = val_and_train_rows(val_shards, "val")
    if (len(train), len(val)) != (34602, 5000) or train.keys() & val.keys():
        raise ValueError("Unexpected TextVQA release questions or train/validation overlap")
    control_paths = {}
    replays = historical_replays(val, control_paths)
    registry, legacy, near, raw_parents, history_paths, audit = history(val, train)

    questions = defaultdict(list)
    for qid, row in train.items():
        questions[row["image_id"]].append(qid)
    parents = sorted(questions.keys() - raw_parents, key=lambda parent: rank("parent", parent))
    for parent in parents:
        questions[parent] = min(questions[parent], key=lambda qid: rank("question", f"{parent}/{qid}"))
    print(f"{len(parents)} eligible TRAIN parent IDs before raster identity checks", flush=True)
    selected, items, excluded, warnings = [], [], Counter(), []
    roles = [role for role, count in COUNTS.items() for _ in range(count)]
    # Read an initial batch large enough to span the full roster. Ragged batches are
    # only needed if duplicate rejection uses more candidates than anticipated.
    for start in range(0, len(parents), len(roles) + 128):
        shortlist = [train[questions[parent]] for parent in parents[start:start + len(roles) + 128]]
        payloads = {locator: row["image"]["bytes"] for locator, row in source_values(shortlist, ["image"])}
        for row in shortlist:
            payload = payloads.pop((row["source_parquet"], row["source_row"]))
            metadata = visual_identity(payload)
            dimensions = [row["image_width"], row["image_height"]]
            if metadata["image_size"] != dimensions:
                raise ValueError(f"Source image and release annotation dimensions differ for {row['question_id']}")
            uid = f"TextVQA_TRAIN_{row['question_id']}"
            item = {
                "id": uid, "dataset": "TextVQA_TRAIN", "parent": f"TextVQA:image:{row['image_id']}",
                "source_image_id": row["image_id"], "source_parquet": row["source_parquet"],
                "source_row": row["source_row"], "source_wh": dimensions, "role": roles[len(items)],
                "question": row["question"], "prompt": row["question"] + PROMPT_SUFFIX,
            }
            overlap = registry.matches(item | metadata)
            if overlap:
                excluded["exact"] += 1
                warnings.append({"id": uid, "parent": item["parent"], "method": "exact"} | overlap)
                continue
            if (metadata["image_sha256"] in legacy["bytes"]
                    or {metadata["pixel_sha256"], metadata["qwen_rgb_pixel_sha256"]} & legacy["pixels"]):
                excluded["legacy_exact"] += 1
                warnings.append({"id": uid, "parent": item["parent"], "method": "legacy_exact"})
                continue
            close = near.match(metadata["dhash64"], dimensions)
            if close:
                excluded["dhash_suspect"] += 1
                warnings.append({"id": uid, "parent": item["parent"], "method": "dhash_suspect",
                                 "distance": close[0], "witness": close[1]})
                continue
            path = data / "images" / f"{metadata['image_sha256']}{metadata.pop('suffix')}"
            write_new(path, payload)
            item.update(metadata, image_path=str(path), geometry=native_geometry(smart_resize, dimensions))
            selected.append(row)
            items.append(item)
            registry.add(metadata, f"new:{uid}")
            near.add(metadata["dhash64"], dimensions, f"new:{uid}")
            if len(items) == len(roles):
                break
        if len(items) == len(roles):
            break
    if Counter(item["role"] for item in items) != COUNTS:
        raise ValueError("Exhausted unique eligible parents before reaching the frozen quota")
    for key in ("source_image_id", "image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256"):
        if len({item[key] for item in items}) != len(items):
            raise ValueError(f"Manifest uniqueness did not hold for {key}")

    def roster(role, group, count):
        chosen = sorted((row for row in items if row["role"] == role),
                        key=lambda row: rank(group, row["parent"]))
        return [row["id"] for row in chosen[:count]]

    # The first materialization of answer votes happens after all parent, question,
    # role, timing and gate choices are fixed. These files are consumed separately.
    manifest = {"items": items, "counts": COUNTS, "timing": roster("test", "timing", TIMING),
                "gates": roster("fit", "gates", GATES), "sampling_salt": SALT}
    answer_index = {(row["source_parquet"], row["source_row"]): item
                    for row, item in zip(selected, items, strict=True)}
    answer_payloads = {"fit_dev": {}, "test": {}}
    for locator, source_row in source_values(selected, ["answers"]):
        item = answer_index[locator]
        answers = source_row["answers"]
        if len(answers) != 10 or not all(isinstance(answer, str) for answer in answers):
            raise ValueError(f"Expected ten untouched release answer votes for {item['id']}")
        group = "test" if item["role"] == "test" else "fit_dev"
        answer_payloads[group][item["id"]] = {"answers": answers}
    if (len(answer_payloads["fit_dev"]), len(answer_payloads["test"])) != (COUNTS["fit"]+COUNTS["dev"], COUNTS["test"]):
        raise ValueError("Missing separate fit/dev or held-out answer votes")
    for name, targets in answer_payloads.items():
        save(data / f"{name}_targets_private.json", {"targets": targets})
    save(data / "historical_replays.json", replays)
    save(data / "preparation_audit.json", audit | {
        "release_revision": TEXT_REVISION, "source_shards": pins,
        "source_train_questions": len(train), "source_train_parents": len(questions),
        "eligible_after_source_id_exclusions": len(parents), "selected_counts": COUNTS,
        "timing_count": TIMING, "gates_count": GATES, "label_free_raster_rejections": dict(excluded),
        "label_free_raster_rejection_detail": warnings, "exposure_witness_sha256": history_paths | control_paths,
        "selection": "Hash-ranked eligible parent, one hash-ranked original question, sequential role quotas, "
                     "independent hash rankings for timing and interface gates. Answers loaded after these choices.",
        "exposure_scope": "Recorded prior rosters, reserve identities, leaf image inputs addressable locally, "
                          "the previously audited identity index, and complete original TextVQA VAL. "
                          "Unavailable legacy paths and unlogged use leave unknown exposure. "
                          "The dHash check rejects Hamming <=3 and aspect ratio within a factor of 1.03 "
                          "against resolvable historical and cross-role images; this is a near-duplicate heuristic. "
                          "Base-model pretraining exposure is unknown.",
    })
    save(data / "manifest.json", manifest)
    print(f"Frozen {len(items)} fresh parents and {len(replays['items'])} historical replay controls in {data}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    prepare(parser.parse_args().run_dir.resolve())
