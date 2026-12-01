"""Prepare the parent-disjoint same-pixel head transplant panels on CPU."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import sqlite3

from PIL import Image

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_field_distill.data import TEXT, persist, source_payloads
from scripts.rres_night_uniform.common import plan_geometry
from scripts.rres_repair.common import ROOT, read, sha
from scripts.rres_repair.prepare import (
    PROMPT_SUFFIX, identity_rows, image_metadata, load_history, save, source_candidates,
)


OUTPUTS = ROOT / "Qwen_vl/outputs"
RUN = OUTPUTS / "rres_head_transplant/run_20261125"
REPLAY = OUTPUTS / "rres_uniform18_same_pixel/run_20261124"
TRAIN_PIN = OUTPUTS / "rres_three_probes/run_20261123/data/preparation_audit.json"
RESERVED = OUTPUTS / "research20/run_20261116/manifest.json"
ROSEBUD = "TextVQA_VAL_34766"
DISCOVERY = {"repair": 24, "reverse": 6, "preserve": 6}
CONFIRMATION = 640
SEED = 20261125
ARTIFACTS = ("manifest.json", "references.json", "targets_private.json")
REPLAY_PINS = {
    "status.json": "3df71232499ea9bf604df661902e7664055c3a420358e3b17da5bc9c79a7688a",
    "freeze.json": "90f139223415c6ae4b75661f497b49e9a79a438708573ea984d5b12782f618d7",
    "requests.sqlite": "9e0bf8ff568c3d6b53d060e920ee40b9cd1ca6643d362ea329be7d76d0e9f3f1",
    "data/manifest.json": "870d12446243ca210e722bc719d9db1a5e4bd844eee2fb78d0d66c0a333a6fe5",
    "data/targets_private.json": "dad099afc5ce97f4c420deed71e04159ca136ff4043ca5d63df4fcfd2823a906",
    "data/references.json": "6eba0235b99f911620035ed8bc5e37f0511d2502c8c6e0bf22ba444e105c1505",
    "analysis/scores.jsonl": "834b7ced9b133ce8f3f4c4d2b34b6d8c473b64abcbc41a815eba1661266f90b4",
}
REFERENCES = (
    "text", "output_token_ids", "raw_generated_ids", "image_grid_thw",
    "input_ids_sha256", "rendered_prompt", "actual_keep_tokens",
)


def rank(label, key):
    return sha256(f"rres-head-transplant-{SEED}/{label}/{key}".encode()).hexdigest()


def same_pixel_views(payload, item):
    """Reconstruct actual RGB once, then derive the teacher only from that raster."""
    with Image.open(BytesIO(payload)) as source:
        if list(source.size) != item["source_wh"]:
            raise ValueError(f"Unexpected source image size: {item['id']}")
        if source.mode == "RGBA":
            rgb = Image.new("RGB", source.size, (255, 255, 255))
            rgb.paste(source, mask=source.getchannel("A"))
        else:
            rgb = source.convert("RGB")
    _, low_h, low_w = item["A_grid"]
    _, high_h, high_w = item["C_grid"]
    low = rgb.resize((low_w * 14, low_h * 14), Image.Resampling.BICUBIC)
    high = low.resize((high_w * 14, high_h * 14), Image.Resampling.BICUBIC)
    return {arm: sha256(image.tobytes()).hexdigest()
            for arm, image in (("A", low), ("B", high))}


def geometry_fields(resize, size):
    _, plan = plan_geometry(resize, size)
    low = plan["rres20"]
    high_pixels = math.ceil((low["pixels"] // 784) * 1.18) * 784
    width, height = size
    high_h, high_w = resize(height, width, factor=28, min_pixels=high_pixels, max_pixels=high_pixels)
    return {"A_grid": low["grid"], "C_grid": [1, high_h // 14, high_w // 14],
            "A_pixels": low["pixels"], "C_pixels": high_pixels}


def historical_panel():
    paths = {str(REPLAY / name): digest for name, digest in REPLAY_PINS.items()}
    for path, digest in paths.items():
        if sha(path) != digest:
            raise ValueError(f"Pinned same-pixel evidence changed: {path}")
    if read(REPLAY / "status.json")["stage"] != "complete":
        raise ValueError("The historical replay is incomplete")
    items = {item["id"]: item for item in read(REPLAY / "data/manifest.json")["items"]}
    targets = read(REPLAY / "data/targets_private.json")["targets"]
    references = read(REPLAY / "data/references.json")
    scores = {}
    with (REPLAY / "analysis/scores.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if "B" in row["scores"]:
                scores[row["id"]] = row
    ledger = REPLAY / "requests.sqlite"
    wal = ledger.with_name(ledger.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("The historical replay ledger has a pending WAL")
    with closing(sqlite3.connect(f"{ledger.as_uri()}?mode=ro&immutable=1", uri=True)) as db:
        rows = {
            uid: (record_id, json.loads(payload), sha256(payload.encode()).hexdigest())
            for record_id, uid, payload in db.execute(
                "SELECT record_id, id, payload_json FROM records "
                "WHERE kind='qa' AND arm='B' AND repeat=0 AND cap=2048"
            )
        }
    if scores.keys() != rows.keys():
        raise ValueError("Historical bicubic roster differs from its raw ledger")
    kinds = {(0, 1): "repair", (1, 0): "reverse", (1, 1): "preserve"}
    pools = {stratum: [] for stratum in DISCOVERY}
    for uid, row in scores.items():
        a, b = (row["scores"][arm] for arm in ("A", "B"))
        stratum = kinds.get((a, b))
        # A shared answer with no divergence has no defined intervention site.
        if stratum and references[uid]["A"]["output_token_ids"] != rows[uid][1]["output_token_ids"]:
            pools[stratum].append(uid)

    if ROSEBUD not in pools["repair"]:
        raise ValueError("ROSEBUD historical repair has no token divergence")
    roster = [(ROSEBUD, "smoke", "repair")]
    used = set()

    def identity(uid):
        item = items[uid]
        return {item["parent"], item["image_sha256"], item["pixel_sha256"]}

    used.update(identity(ROSEBUD))
    def shares_initial_token(uid):
        low = references[uid]["A"]["output_token_ids"]
        high = rows[uid][1]["output_token_ids"]
        return bool(low and high and low[0] == high[0])

    for stratum, capacity in DISCOVERY.items():
        chosen = []
        ordered = sorted(pools[stratum], key=lambda uid: rank(stratum, uid))
        for uid in ordered:
            current = identity(uid)
            if used.isdisjoint(current):
                used.update(current)
                chosen.append((uid, "discovery", stratum))
                if len(chosen) == capacity:
                    break
        if len(chosen) != capacity:
            raise ValueError(f"Too few distinct discovery parents in {stratum}: {len(chosen)}")
        if stratum == "repair" and not any(shares_initial_token(uid) for uid, _, _ in chosen):
            used.difference_update(identity(chosen[-1][0]))
            later = next((uid for uid in ordered if shares_initial_token(uid) and used.isdisjoint(identity(uid))), None)
            if later is None:
                raise ValueError("No disjoint repair with a nonempty shared answer prefix")
            used.update(identity(later))
            chosen[-1] = (later, "discovery", stratum)
        roster.extend(chosen)

    selected, selected_targets, prior = [], {}, {}
    metrics = official_metrics()
    for uid, role, stratum in roster:
        item = items[uid] | {"role": role}
        score = scores[uid]
        old = references[uid]
        record_id, b, payload_digest = rows[uid]
        payload = Path(item["image_path"]).read_bytes()
        expected = {arm: old["expected_rgb_sha256"][arm] for arm in ("A", "B")}
        if (sha256(payload).hexdigest() != item["image_sha256"]
                or same_pixel_views(payload, item) != expected
                or b["view"]["low_rgb_sha256"] != expected["A"]
                or b["view"]["delivered_rgb_sha256"] != expected["B"]
                or b["status"] != "complete" or not b["stopped_on_eos"] or b["truncated"]
                or b["parent"] != item["parent"] or b["image_path"] != item["image_path"]
                or b["prompt"] != item["prompt"] or b["image_grid_thw"] != [item["C_grid"]]
                or b["min_pixels"] != item["C_pixels"] or b["max_pixels"] != item["C_pixels"]
                or not all(b["runtime_integrity"].values())):
            raise ValueError(f"Historical same-pixel evidence failed replay audit: {uid}")
        if len(targets[uid]["answers"]) != 10:
            raise ValueError(f"Missing original TextVQA votes: {uid}")
        prior[uid] = {"stratum": stratum}
        for arm, witness in (("A", old["A"]), ("B", b)):
            recomputed = metrics.score("TextVQA_VAL", witness["text"], targets[uid])["raw_score"]
            if witness["text"] != score["predictions"][arm] or abs(recomputed - score["scores"][arm]) > 1e-9:
                raise ValueError(f"Historical score changed: {uid}/{arm}")
            ledger_id = witness["record_id"] if arm == "A" else record_id
            digest = witness["payload_sha256"] if arm == "A" else payload_digest
            prior[uid][arm] = {field: witness[field] for field in REFERENCES} | {
                "score": recomputed, "record_id": ledger_id, "payload_sha256": digest,
            }
        selected.append(item | {"expected_rgb_sha256": expected})
        selected_targets[uid] = {"answers": targets[uid]["answers"]}
    coverage = {stratum: len(pool) for stratum, pool in pools.items()}
    return selected, selected_targets, prior, paths, coverage


def confirmation_panel(run, historical):
    from qwen_vl_utils import smart_resize

    shards = sorted(TEXT.glob("train-*.parquet"))
    pinned = {row["path"]: row["sha256"] for row in read(TRAIN_PIN)["source_shards"]}
    if (sha(TRAIN_PIN) != "60530ca5c04e1d08918fec9ec42933e69e1d41c6bd51a2aed6bbba76e655109d"
            or len(shards) != 20 or set(map(str, shards)) != pinned.keys()):
        raise ValueError("Expected all previously pinned official TextVQA TRAIN shards")
    candidates, scope = source_candidates(shards, "TextVQA_TRAIN", SEED)
    if {row["path"]: row["sha256"] for row in scope["files"]} != pinned:
        raise ValueError("An official TextVQA TRAIN shard changed from its prior byte hash")

    history, audit = load_history(OUTPUTS, [run])
    sources = {row["path"]: row["sha256"] for row in audit["files"]}
    extra_panels = sorted(path for path in OUTPUTS.glob("*/run_*/panel.json")
                          if run not in path.parents)
    for path in extra_panels:
        rows = list(identity_rows(read(path)))
        for row in rows:
            history.add(row, str(path) + "#" + str(row.get("id", "row")), resolve_missing=True)
        digest = sha(path)
        sources[str(path)] = digest
        audit["files"].append({"path": str(path), "sha256": digest, "identity_rows": len(rows)})
    audit["registry_after_run_panels"] = history.summary()
    required = {str(path) for path in (
        RESERVED, REPLAY / "data/manifest.json", OUTPUTS / "rres_field_distill/run_20261122/data/manifest.json",
        OUTPUTS / "hawk_same_pixel/run_20261123/data/manifest.json",
        OUTPUTS / "rres_breadth_20261124/run_20261124/panel.json",
        OUTPUTS / "rres_late_relocalization/run_20261124/panel.json",
    )}
    if not required <= sources.keys():
        raise ValueError(f"Required historical identity rosters missing: {required - sources.keys()}")
    print(f"Historical identity inventory: {audit['registry']}", flush=True)
    for item in historical:
        history.add(item, "new-study-exposed-panel")
    selected, targets, excluded, remaining = [], {}, Counter(), []
    used_bytes, used_rgb = set(), set()
    for row in candidates:
        if history.matches(row):
            excluded["known_source_parent"] += 1
        else:
            remaining.append(row)

    for start in range(0, len(remaining), 832):
        batch = remaining[start:start + 832]
        payloads = source_payloads(batch)
        for row in batch:
            payload = payloads[(row["source_parquet"], row["source_row"])]
            metadata = image_metadata(payload)
            views = {metadata["pixel_sha256"], metadata["qwen_rgb_pixel_sha256"]}
            if history.matches(row | metadata):
                excluded["known_bytes_or_rgb"] += 1
                continue
            if metadata["image_sha256"] in used_bytes or not used_rgb.isdisjoint(views):
                excluded["duplicate_candidate_rgb_or_bytes"] += 1
                continue
            uid = f"TextVQA_TRAIN_{row['question_id']}"
            answers = row["answers"]
            item = {key: value for key, value in row.items() if key != "answers"}
            item.update(
                id=uid, role="confirmation", parent=f"TextVQA:image:{row['source_image_id']}",
                prompt=row["question"] + PROMPT_SUFFIX, source_wh=metadata["image_size"],
                **geometry_fields(smart_resize, metadata["image_size"]),
            )
            item["expected_rgb_sha256"] = same_pixel_views(payload, item)
            selected.append(persist(run / "data", item, payload, metadata))
            targets[uid] = {"answers": answers}
            used_bytes.add(metadata["image_sha256"])
            used_rgb.update(views)
            if len(selected) == CONFIRMATION:
                audit.update(scope=scope, excluded=dict(excluded),
                             count_not_preexcluded=len(remaining))
                return selected, targets, audit, sources | pinned | {str(TRAIN_PIN): sha(TRAIN_PIN)}
    raise ValueError(f"Only {len(selected)} eligible distinct confirmation parents")


def verify(run):
    data = Path(run) / "data"
    audit = read(data / "preparation_audit.json")
    if any(sha(data / name) != audit["artifacts"][name] for name in ARTIFACTS):
        raise ValueError("Prepared panel artifacts changed")
    return audit


def prepare(run=RUN):
    run = Path(run).resolve()
    data = run / "data"
    if (data / "preparation_audit.json").exists():
        return verify(run)
    history, targets, references, dependencies, coverage = historical_panel()
    print(f"Historical panel ready: {len(history)} cases, candidate pools {coverage}", flush=True)
    fresh, fresh_targets, history_audit, sources = confirmation_panel(run, history)
    items = history + fresh
    targets.update(fresh_targets)
    for key in ("id", "parent", "image_sha256", "pixel_sha256"):
        if len({row[key] for row in items}) != len(items):
            raise ValueError(f"Exposed and prospective panels overlap by {key}")
    counts = Counter(row["role"] for row in items)
    if counts != {"smoke": 1, "discovery": sum(DISCOVERY.values()), "confirmation": CONFIRMATION}:
        raise ValueError(f"Unexpected experimental panel sizes: {counts}")
    image_paths = {row["image_path"]: row["image_sha256"] for row in items}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path, digest in zip(image_paths, pool.map(sha, image_paths)):
            if digest != image_paths[path]:
                raise ValueError(f"Materialized input changed: {path}")
    save(data / "manifest.json", {"items": items})
    save(data / "references.json", references)
    save(data / "targets_private.json", {"targets": targets})
    save(data / "preparation_audit.json", {
        "counts": dict(counts), "seed": SEED, "historical_pools_with_divergence": coverage,
        "discovery_strata": DISCOVERY, "teacher": "bicubic from actual R-res RGB to the +18% requested-area grid",
        "later_decode_gate_ids": [item["id"] for item in history
                                  if item["role"] == "discovery"
                                  and references[item["id"]]["stratum"] == "repair"
                                  and references[item["id"]]["A"]["output_token_ids"][0]
                                  == references[item["id"]]["B"]["output_token_ids"][0]],
        "later_decode_gate_roster_rule": "If the initial 24 repair parents have no shared initial answer token, "
                                         "replace the last repair with the first disjoint qualifying hash-ranked case.",
        "confirmation_selection": "Hash-ranked question and parent IDs after exact historical identity exclusion. "
                                  "All retained questions have ten original human answers and one row per image. "
                                  "Membership is independent of model answers. Exact identities in available project "
                                  "manifests do not establish novelty relative to pretraining or unrecorded exposure.",
        "dependencies": dependencies | sources, "history": history_audit,
        "artifacts": {name: sha(data / name) for name in ARTIFACTS}, "materialized_image_count": len(image_paths),
    })
    return verify(run)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    print(json.dumps(prepare(parser.parse_args().run_dir)["counts"], sort_keys=True), flush=True)
