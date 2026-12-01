"""Build score-blind TextVQA panels and verify the frozen historical references."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from scripts.rres_repair.common import MAX_PIXELS, MIN_PIXELS, ROOT, read, sha


OUTPUTS = ROOT / "Qwen_vl/outputs"
RUN = OUTPUTS / "hawk_same_pixel/run_20261123"
CROSS = OUTPUTS / "rres_resolution_diagnostic/cpu_20261123_crosscheck/summary.json"
HAWK = OUTPUTS / "hawk_full/run_20261118"
NIGHT = OUTPUTS / "rres_night_uniform/run_20261120"
ABC = OUTPUTS / "rres_resolution_abc/run_20261122"
THREE = OUTPUTS / "rres_three_probes/run_20261123/data"
FIELD = OUTPUTS / "rres_field_distill/run_20261122/data/manifest.json"
RESERVED = OUTPUTS / "research20/run_20261116/manifest.json"
FRESH, CALIBRATION, TIMING, EDIT_FAMILIES = 384, 16, 24, 16
CAP = 2048
SALT = "hawk-same-pixel-20261123-v1"
ARTIFACTS = ("manifest.json", "references.json", "targets_private.json")


def rank(role, key):
    return hashlib.sha256(f"{SALT}/{role}/{key}".encode()).digest()


def index_jsonl(path, dataset_field=False):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if not row["id"].startswith("TextVQA_VAL_"):
                continue
            if row["id"] in rows or (dataset_field and row["dataset"] != "TextVQA_VAL"):
                raise ValueError(f"Duplicate ID or wrong dataset: {path}/{row['id']}")
            rows[row["id"]] = row
    return rows


def reference(db, source, item, arm, score, expected_grid, expected_k, expected_output):
    uid = item["id"]
    row = db.execute(
        "SELECT record_id, payload_json FROM records "
        "WHERE kind='qa' AND repeat=0 AND cap=? AND id=? AND arm=?",
        (CAP, uid, arm),
    ).fetchone()
    if row is None:
        raise ValueError(f"Missing historical request: {uid}/{arm}")
    record_id, raw = row
    payload = json.loads(raw)
    if (
        payload["status"] != "complete" or payload["force_length"]
        or payload["truncated"] or not payload["stopped_on_eos"]
        or payload["parent"] != item["parent"] or payload["image_path"] != item["image_path"]
        or payload["prompt"] != item["prompt"] or payload["image_grid_thw"] != [expected_grid]
        or payload["actual_keep_tokens"] != expected_k
        or payload["output_token_ids"] != expected_output or not payload["text"].strip()
    ):
        raise ValueError(f"Frozen request mismatch: {uid}/{arm}")
    fields = (
        "output_token_ids", "text", "actual_keep_tokens", "initial_visual_tokens",
        "input_ids_sha256", "image_grid_thw", "source_image_size", "rendered_prompt",
        "min_pixels", "max_pixels", "keep_indices_sha256",
    )
    return {key: payload[key] for key in fields if key in payload} | {
        "score": score, "record_id": record_id, "source": str(source), "arm": arm,
        "payload_sha256": hashlib.sha256(raw.encode()).hexdigest(),
    }


def db_readonly(path):
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"Expected finalized ledger: {path}")
    return closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True))


def build_history():
    summary = read(CROSS)
    score_sources = {key: ROOT / row["path"] for key, row in summary["sources"].items()}
    for key, path in score_sources.items():
        if sha(path) != summary["sources"][key]["sha256"]:
            raise ValueError(f"Crosscheck score artifact changed: {path}")
    trim = index_jsonl(score_sources["moderate_and_hawk"], dataset_field=True)
    uniform = index_jsonl(score_sources["other_grid"], dataset_field=True)
    replay = index_jsonl(score_sources["same_pixels"])
    roster = {row["id"]: row for row in summary["strict_hawk_wins_roster"]}
    manifest_path = HAWK / "data/manifest.json"
    labels_path = HAWK / "data/targets_private.json"
    geometry_path = NIGHT / "data/geometry.json"
    items = {row["id"]: row for row in read(manifest_path)["items"] if row["dataset"] == "TextVQA_VAL"}
    labels = read(labels_path)["targets"]
    geometry = read(geometry_path)
    historical_source, low_source = HAWK / "results.sqlite3", NIGHT / "requests.sqlite"
    hawk_status = HAWK / "status.json"
    night_audit = NIGHT / "independent_audit/completion.json"
    abc_audit = ABC / "independent_audit/completion.json"
    abc_check = read(abc_audit)
    if (
        len(items) != 5000 or items.keys() != trim.keys() or items.keys() != uniform.keys()
        or len(replay) != 283 or not replay.keys() <= items.keys() or len(roster) != 315
        or read(hawk_status)["stage"] != "complete" or not read(night_audit)["complete"]
        or not abc_check["passed"]
        or abc_check["per_question_report_sha256"] != summary["sources"]["same_pixels"]["sha256"]
    ):
        raise ValueError("Frozen historical scope or audit changed")
    recalculated = {
        uid for uid, row in trim.items() if row["scores"]["hawk20"] == 1 and row["scores"]["uniform106"] == 0
    }
    if recalculated != roster.keys():
        raise ValueError("The recalculated 315 strict winners differ from the frozen roster")
    for uid, item in items.items():
        a, b = trim[uid], uniform[uid]
        if a["parent"] != item["parent"] or b["parent"] != item["parent"] or any(
            a["scores"][arm] != b["scores"][arm] or a["output_token_ids"][arm] != b["output_ids"][arm]
            for arm in ("hawk20", "uniform106", "rres20")
        ):
            raise ValueError(f"Historical score baseline mismatch: {uid}")

    inputs, targets, refs = [], {}, {}
    with db_readonly(historical_source) as high_db, db_readonly(low_source) as low_db:
        for uid in sorted(roster):
            item, scored = items[uid], trim[uid]
            low = geometry[uid]["uniform106"]
            high_grid = item["image_grid_thw"]
            answers = labels[uid]["answers"]
            if roster[uid]["parent"] != item["parent"] or len(answers) != 10:
                raise ValueError(f"Historical roster/target mismatch: {uid}")
            high = reference(
                high_db, historical_source, item, "hawk20", 1.0, high_grid,
                scored["actual_k"]["hawk20"], scored["output_token_ids"]["hawk20"],
            )
            stock = reference(
                low_db, low_source, item, "uniform106", 0.0, low["grid"],
                low["tokens"], scored["output_token_ids"]["uniform106"],
            )
            if (
                high["source_image_size"] != stock["source_image_size"]
                or high["rendered_prompt"] != stock["rendered_prompt"]
                or high["min_pixels"] != MIN_PIXELS or high["max_pixels"] != MAX_PIXELS
                or stock["min_pixels"] != low["pixels"] or stock["max_pixels"] != low["pixels"]
                or high["initial_visual_tokens"] != item["native_visual_tokens"]
            ):
                raise ValueError(f"Historical input geometry mismatch: {uid}")
            dense = None
            if uid in replay:
                row = replay[uid]
                dense = row["arms"]["B"]
                if (
                    row["parent"] != item["parent"] or row["answers"] != answers
                    or row["arms"]["A"]["output_token_ids"] != stock["output_token_ids"]
                    or dense["score"] != roster[uid]["up_replay_score"]
                    or dense["grid"] != [high_grid] or dense["visual_tokens"] != item["native_visual_tokens"]
                ):
                    raise ValueError(f"Prior same-pixel replay mismatch: {uid}")
            elif roster[uid]["up_replay_score"] is not None:
                raise ValueError(f"Missing same-pixel replay: {uid}")
            inputs.append(item | {
                "group": "historical", "A_grid": low["grid"], "C_grid": high_grid,
                "A_pixels": low["pixels"], "source_wh": high["source_image_size"],
            })
            targets[uid] = {"answers": answers, "historical": {
                "hawk_hd_score": 1.0, "rres106_score": 0.0,
                "dense_up_score": None if dense is None else dense["score"],
                "dense_up_cohort": roster[uid]["historical_replay_group"],
            }}
            refs[uid] = {"hawk_hd": high, "rres106": stock, "dense_up": dense}
    measured = [value["dense_up"] for value in refs.values() if value["dense_up"] is not None]
    if len(measured) != 132 or sum(row["score"] == 1 for row in measured) != 98:
        raise ValueError("Frozen dense same-pixel endpoint counts changed")
    paths = [CROSS, *score_sources.values(), manifest_path, labels_path, geometry_path,
             historical_source, low_source, hawk_status, night_audit, abc_audit]
    return inputs, targets, refs, paths


def geometry_fields(wh):
    from qwen_vl_utils import smart_resize
    from scripts.rres_night_uniform.common import plan_geometry

    width, height = wh
    high_h, high_w = smart_resize(height, width, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    native, planned = plan_geometry(smart_resize, wh)
    low = planned["uniform106"]
    high = [1, high_h // 14, high_w // 14]
    if not 0 < low["tokens"] < native:
        raise ValueError(f"Expected a smaller +6% grid: {wh}/{low}")
    return {"source_wh": wh, "A_grid": low["grid"], "C_grid": high, "A_pixels": low["pixels"],
            "native_visual_tokens": native}


def build_fresh(run):
    from scripts.rres_field_distill.data import TEXT, parent_row, persist, source_payloads, text_candidates
    from scripts.rres_repair.prepare import image_metadata, load_history

    pinned_audit = THREE / "preparation_audit.json"
    shards = sorted(TEXT.glob("train-*.parquet"))
    previous_shards = {Path(row["path"]): row["sha256"] for row in read(pinned_audit)["source_shards"]}
    if len(shards) != 20 or set(shards) != previous_shards.keys():
        raise ValueError("Expected all 20 pinned official TRAIN shards")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path, digest in zip(shards, pool.map(sha, shards)):
            if digest != previous_shards[path]:
                raise ValueError(f"Frozen TRAIN shard changed: {path}")
    groups = text_candidates(shards)
    history, audit = load_history(OUTPUTS, [run])
    sources = {row["path"] for row in audit["files"]}
    required = {str(RESERVED), str(THREE / "manifest.json"), str(FIELD)}
    if not required <= sources:
        raise ValueError(f"Required history identity sources missing: {required - sources}")
    print(f"Historical identities indexed: {history.summary()}", flush=True)
    candidates = [
        min(rows, key=lambda row: rank("question", row["question_id"])) for rows in groups.values()
    ]
    candidates.sort(key=lambda row: rank("train-parent", row["image_id"]))
    picked, targets, excluded = [], {}, Counter()
    used_bytes, used_rgb = set(), set()
    for start in range(0, len(candidates), 192):
        batch = candidates[start:start + 192]
        payloads = source_payloads(batch)
        for source in batch:
            payload = payloads[(source["source_parquet"], source["source_row"])]
            meta = image_metadata(payload)
            item = parent_row(source)
            if history.matches(item | meta):
                excluded["historical_identity"] += 1
                continue
            byte_hash, pixel_hash = meta["image_sha256"], meta["pixel_sha256"]
            if byte_hash in used_bytes or pixel_hash in used_rgb:
                excluded["selected_identity"] += 1
                continue
            current = geometry_fields(meta["image_size"])
            uid = item["id"]
            targets[uid] = {"answers": item.pop("answers")}
            del item["training_answer"]
            group = "fresh" if len(picked) < FRESH else "calibration"
            picked.append(persist(run / "data", item | current | {"group": group}, payload, meta))
            used_bytes.add(byte_hash)
            used_rgb.add(pixel_hash)
            if len(picked) == FRESH + CALIBRATION:
                audit.update({"source_shards": {str(path): digest for path, digest in previous_shards.items()},
                              "eligible_annotation_parents": len(groups), "excluded": dict(excluded)})
                return picked, targets, audit, [pinned_audit, *shards]
    raise ValueError(f"Too few disjoint official TRAIN parents: {len(picked)}")


def build_edits():
    # All gate families were established by the original photo-edit preparation.
    # Choose by source parent hash before examining any inference outcomes.
    panel = read(FIELD)["gate"]
    families = sorted(panel, key=lambda row: rank("edit-family", row["parent"]))[:EDIT_FAMILIES]
    if len(panel) != 32 or len({row["parent"] for row in families}) != EDIT_FAMILIES:
        raise ValueError("Unexpected real-photograph field-edit cohort")
    items, targets = [], {}
    for family in families:
        editions = family["variants"]
        base = editions["base"]
        distractor = editions["distractor_edit"]
        target = editions["target_edit"]
        if (
            base["answers"] != distractor["answers"] or len(base["answers"]) != 10
            or len(target["answers"]) != 1 or target["training_answer"] == base["training_answer"]
            or any(row["image_size"] != base["image_size"] or row["prompt"] != base["prompt"]
                   or row["parent"] != base["parent"] for row in editions.values())
        ):
            raise ValueError(f"Invalid target/distractor trio: {family['id']}")
        current = geometry_fields(base["image_size"])
        for variant, row in (("base", base), ("target", target), ("distractor", distractor)):
            uid = row["id"]
            item = {key: row[key] for key in (
                "id", "parent", "dataset", "image_path", "image_sha256", "pixel_sha256", "question", "prompt",
            )}
            items.append(item | current | {"group": "edit", "family_id": family["id"], "variant": variant})
            targets[uid] = {"answers": row["answers"], "exact_answer": row["training_answer"],
                            "family_id": family["id"], "variant": variant,
                            "target_original": base["training_answer"], "target_edited": target["training_answer"]}
    return items, targets


def verify(run):
    data = run / "data"
    audit = read(data / "preparation_audit.json")
    for name in ARTIFACTS:
        if sha(data / name) != audit["artifacts"][name]:
            raise ValueError(f"Prepared artifact changed: {data / name}")
    return audit


def prepare(run):
    from scripts.rres_repair.prepare import save

    run = Path(run).resolve()
    data = run / "data"
    if (data / "preparation_audit.json").exists():
        return verify(run)
    historical, targets, refs, sources = build_history()
    print(f"Historical joins completed: {len(historical)}", flush=True)
    for row in historical:
        current = geometry_fields(row["source_wh"])
        if any(row[key] != value for key, value in current.items()):
            raise ValueError(f"Historical geometry cannot be reconstructed: {row['id']}")
    fresh, fresh_targets, audit, fresh_sources = build_fresh(run)
    edits, edit_targets = build_edits()
    targets.update(fresh_targets)
    targets.update(edit_targets)
    items = historical + fresh + edits
    if len(items) != len(targets):
        raise ValueError("Overlapping question IDs across panels")
    unique_images = {row["image_path"]: row["image_sha256"] for row in items}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path, digest in zip(unique_images, pool.map(sha, unique_images)):
            if unique_images[path] != digest:
                raise ValueError(f"Frozen/selected source image changed: {path}")
    timing = sorted(fresh[:FRESH], key=lambda row: rank("timing-parent", row["parent"]))[:TIMING]
    race = "TextVQA_VAL_36674"
    largest = max(historical, key=lambda row: (row["native_visual_tokens"], row["id"]))["id"]
    non_overlap = min(
        (row["id"] for row in historical
         if row["id"] not in {race, largest} and refs[row["id"]]["dense_up"] is None),
        key=lambda uid: rank("gate-non-overlap", uid),
    )
    gates = [race, largest, non_overlap, fresh[0]["id"]]
    paths = list(dict.fromkeys([*sources, *fresh_sources, FIELD, RESERVED, THREE / "manifest.json"]))
    manifest = {"items": items, "timing_ids": [row["id"] for row in timing],
                "gate_ids": list(dict.fromkeys(gates)), "dependency_paths": [str(path) for path in paths]}
    save(data / "manifest.json", manifest)
    save(data / "targets_private.json", {"targets": targets})
    save(data / "references.json", refs)
    with ThreadPoolExecutor(max_workers=4) as pool:
        source_digests = dict(zip(map(str, paths), pool.map(sha, paths)))
    save(data / "preparation_audit.json", {
        "counts": dict(Counter(item["group"] for item in items)),
        "distinct_parents": {group: len({row["parent"] for row in items if row["group"] == group})
                             for group in ("historical", "fresh", "calibration", "edit")},
        "timing_parents": len(timing), "unique_source_images": len(unique_images),
        "sampling_salt": SALT, "sources": source_digests, "history": audit,
        "artifacts": {name: sha(data / name) for name in ARTIFACTS},
        "sampling_scope": "TRAIN question and parent hashes, exact byte/raster/source-parent exclusion against "
                          "recorded project manifests, disjoint confirmation and calibration parents.",
        "edit_scope": "Score-blind hash subset of 32 previously evaluated TextOCR-derived real-photo trios. "
                      "Only the target edition changes the expected exact field answer. "
                      "Variants remain diagnostic and outside the confirmation panel.",
    })
    return verify(run)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    result = prepare(parser.parse_args().run_dir)
    print(json.dumps(result["counts"], sort_keys=True), flush=True)
