"""Freeze prospectively selected TextOCR fields and matched full TextVQA controls."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import unicodedata

from PIL import Image

from scripts.rres_field_distill.data import (
    FIELD_EXCLUDE, FIELD_QUERY, TEXT, parent_row, persist, source_payloads, text_candidates,
)
from scripts.rres_foveated_canvas.data import geometry_fields
from scripts.rres_repair.common import ROOT, read, sha
from scripts.rres_repair.prepare import (
    PIXEL_KEYS, Registry, identity_rows, image_metadata, save,
)


OUTPUTS = ROOT / "Qwen_vl/outputs"
RUN = OUTPUTS / "rres_auto_roi/run_20261126"
REPLAY = OUTPUTS / "rres_uniform18_same_pixel/run_20261124"
SHALLOW = OUTPUTS / "rres_shallow_dense/run_20261124"
TRAIN_PIN = OUTPUTS / "rres_three_probes/run_20261123/data/preparation_audit.json"
OCR = OUTPUTS / "rres_field_distill/run_20261122/data/source_cache/TextOCR_0.1_train.json"
OCR_SOURCE = "https://textvqa.org/textocr/dataset/"
RESERVED = OUTPUTS / "research20/run_20261116/manifest.json"
HEAD = OUTPUTS / "rres_head_transplant/run_20261125/data/manifest.json"
COUNTS = {"fresh": 256, "val": 5000}
TIMING = {"fresh": 16, "val": 24}
GATES = {"fresh": 2, "val": 2}
SALT = "rres-auto-roi-20261126"
MIN_VOTES = 8
PINS = {
    REPLAY / "freeze.json": "90f139223415c6ae4b75661f497b49e9a79a438708573ea984d5b12782f618d7",
    REPLAY / "status.json": "3df71232499ea9bf604df661902e7664055c3a420358e3b17da5bc9c79a7688a",
    REPLAY / "data/manifest.json": "870d12446243ca210e722bc719d9db1a5e4bd844eee2fb78d0d66c0a333a6fe5",
    REPLAY / "data/targets_private.json": "dad099afc5ce97f4c420deed71e04159ca136ff4043ca5d63df4fcfd2823a906",
    REPLAY / "data/references.json": "6eba0235b99f911620035ed8bc5e37f0511d2502c8c6e0bf22ba444e105c1505",
    REPLAY / "analysis/scores.jsonl": "834b7ced9b133ce8f3f4c4d2b34b6d8c473b64abcbc41a815eba1661266f90b4",
    TRAIN_PIN: "60530ca5c04e1d08918fec9ec42933e69e1d41c6bd51a2aed6bbba76e655109d",
    OCR: "5bac8303c5999a3ddf630efde8ac9743b4461be6022b193a1075df90fbd2ce0c",
}
NON_READING = re.compile(
    r"\b(?:what colou?r|what kind|which kind|how many|how much|what is the sum|"
    r"before|after|add|minus|subtract|difference|multiply|divide|"
    r"begins? with|starts? with|ends? with|first letter|last letter|contains the letter)\b",
    re.IGNORECASE,
)
SINGLE_FIELD = re.compile(r"[\w]+(?:[-./:&+'’][\w]+)*\Z", re.UNICODE)


def rank(label, key):
    return sha256(f"{SALT}/{label}/{key}".encode()).hexdigest()


def norm(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def loose(value):
    return norm(value).strip(".,!?;:\"'()[]{}“”‘’")


def check_digest(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Source byte hash changed: {path}")


def question_candidate(row, annotations, dims, rejected):
    query = norm(row["question"])
    if (not query.startswith(("what ", "which ")) or not FIELD_QUERY.search(query)
            or FIELD_EXCLUDE.search(query) or NON_READING.search(query)):
        rejected["not_literal_field_question"] += 1
        return None
    votes = Counter(norm(answer) for answer in row["answers"])
    answer = min(votes, key=lambda value: (-votes[value], value))
    if (votes[answer] < MIN_VOTES or len(answer) > 32 or not SINGLE_FIELD.fullmatch(answer)
            or answer in {"yes", "no", "none", "unknown", "unreadable"}
            or re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", query)):
        rejected["no_high_consensus_single_literal"] += 1
        return None
    alias = loose(answer)
    exact = [ann for ann in annotations if norm(ann["utf8_string"]) == answer]
    plausible = [ann for ann in annotations if loose(ann["utf8_string"]) == alias]
    if len(exact) != 1 or len(plausible) != 1:
        rejected["absent_or_nonunique_field"] += 1
        return None
    vote_aliases = {loose(value) for value in votes} - {alias, ""}
    if any(loose(ann["utf8_string"]) in vote_aliases for ann in annotations):
        rejected["visible_competing_voted_field"] += 1
        return None
    ann, = exact
    w, h = dims
    x0, y0, bw, bh = (float(value) for value in ann["bbox"])
    x1, y1 = x0 + bw, y0 + bh
    if (not all(math.isfinite(value) for value in (x0, y0, x1, y1))
            or not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)):
        rejected["invalid_raw_word_box"] += 1
        return None
    return {
        "gold_text": ann["utf8_string"], "matched_answer": answer, "matched_votes": votes[answer],
        "known_roi": [x0 / w, y0 / h, x1 / w, y1 / h], "ocr_bbox_xywh": ann["bbox"],
        "ocr_polygon_xy": ann["points"], "ocr_annotation_id": ann["id"],
        "ocr_image_id": ann["image_id"], "ocr_dims_wh": dims,
    }


def field_candidates(shards):
    groups = text_candidates(shards)
    ocr = read(OCR)
    found, rejected = [], Counter()
    for image_id, rows in groups.items():
        ids = ocr["imgToAnns"].get(image_id)
        if not ids:
            rejected["parent_without_textocr_annotation"] += 1
            continue
        image = ocr["imgs"][image_id]
        dims = [image["width"], image["height"]]
        annotations = [ocr["anns"][uid] for uid in ids]
        eligible = []
        for row in rows:
            if [row["image_width"], row["image_height"]] != dims:
                rejected["annotation_frame_mismatch"] += 1
                continue
            field = question_candidate(row, annotations, dims, rejected)
            if field is not None:
                eligible.append((row, field))
        if eligible:
            found.append(min(eligible, key=lambda pair: rank("fresh-question", pair[0]["question_id"])))
    found.sort(key=lambda pair: rank("fresh-parent", pair[0]["image_id"]))
    print(f"{len(found)} eligible TextOCR/TextVQA literal parents before historical exclusions", flush=True)
    return found, dict(rejected), len(groups)


def historical_index(run):
    """Index old identities, decoding each path-only raster once."""
    registry = Registry()
    paths = set(OUTPUTS.rglob("*manifest*.json")) | set(OUTPUTS.glob("*/run_*/panel.json"))
    paths = [path for path in sorted(paths) if run.parent not in path.parents]
    required = {RESERVED, HEAD, REPLAY / "data/manifest.json",
                OUTPUTS / "rres_late_relocalization/run_20261124/panel.json",
                OUTPUTS / "rres_breadth_20261124/run_20261124/panel.json",
                OUTPUTS / "rres_foveated_canvas/run_20261126/manifest.json"}
    if not required.issubset(paths):
        raise ValueError(f"Required historical exclusion rosters missing: {sorted(required - set(paths))}")
    manifests, seen, unresolved, missing_paths = {}, set(), {}, set()
    for path in paths:
        digest = sha(path)
        manifests[str(path)] = digest
        if digest in seen:
            continue
        seen.add(digest)
        try:
            obj = read(path)
        except (OSError, ValueError) as error:
            unresolved[str(path)] = type(error).__name__
            continue
        if path == HEAD:
            head_count = sum(row.get("role") == "confirmation" for row in obj["items"])
            if head_count != 640:
                raise ValueError(f"Expected 640 previously evaluated head-study parents, got {head_count}")
        for row in identity_rows(obj):
            reference = str(path) + "#" + str(row.get("id", "row"))
            registry.add(row, reference)
            if isinstance(row.get("image_path"), str) and not any(row.get(key) for key in PIXEL_KEYS):
                missing_paths.add(Path(row["image_path"]))
    if any(str(path) in unresolved for path in required):
        raise ValueError("An essential historical identity roster was unreadable")

    def resolve(path):
        try:
            return image_metadata(path.read_bytes()) if path.is_file() else None
        except (OSError, ValueError):
            return None

    ordered = sorted(missing_paths)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for path, metadata in zip(ordered, pool.map(resolve, ordered)):
            if metadata is not None:
                registry.add(metadata, str(path))
                registry.resolved_from_image_path += 1
    counts = registry.summary() | {"path_only_images_unresolved": len(ordered) - registry.resolved_from_image_path}
    print(f"Historical identity index: {counts}", flush=True)
    return registry, manifests, {"registry": counts, "unreadable_manifests": unresolved,
                                 "historical_manifest_count": len(manifests), "head_confirmation_parents": 640}


def raster_hashes(payload, item):
    with Image.open(BytesIO(payload)) as source:
        if source.mode == "RGBA":
            rgb = Image.new("RGB", source.size, (255, 255, 255))
            rgb.paste(source, mask=source.getchannel("A"))
        else:
            rgb = source.convert("RGB")
    result = {}
    for arm in ("A", "C"):
        _, h, w = item[f"{arm}_grid"]
        view = rgb.resize((w * 14, h * 14), Image.Resampling.BICUBIC)
        result[arm] = sha256(view.tobytes()).hexdigest()
    return result


def fresh_panel(run):
    from qwen_vl_utils import smart_resize

    shards = sorted(TEXT.glob("train-*.parquet"))
    train_pin = {row["path"]: row["sha256"] for row in read(TRAIN_PIN)["source_shards"]}
    if len(shards) != 20 or set(map(str, shards)) != train_pin.keys():
        raise ValueError("Missing one of the 20 pinned official TextVQA TRAIN shards")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path, digest in zip(shards, pool.map(sha, shards)):
            if digest != train_pin[str(path)]:
                raise ValueError(f"Frozen official TRAIN shard changed: {path}")
    matched, annotation_rejected, source_parents = field_candidates(shards)
    registry, history_paths, history_audit = historical_index(run)
    candidates = [(row, field) for row, field in matched if not registry.matches(parent_row(row))]
    print(f"{len(candidates)} literal parents outside known historical source IDs before RGB filtering", flush=True)
    seen_rgb, seen_bytes = set(), set()
    items, targets, excluded = [], {}, Counter()
    for start in range(0, len(candidates), 384):
        batch = candidates[start:start + 384]
        payloads = source_payloads([row for row, _ in batch])
        for row, field in batch:
            payload = payloads[(row["source_parquet"], row["source_row"])]
            metadata = image_metadata(payload)
            item = parent_row(row)
            if metadata["image_size"] != field["ocr_dims_wh"]:
                excluded["decoded_image_and_ocr_frames_differ"] += 1
                continue
            if registry.matches(item | metadata):
                excluded["historical_rgb_or_encoded_bytes"] += 1
                continue
            rgbs = {metadata["pixel_sha256"], metadata["qwen_rgb_pixel_sha256"]}
            if seen_rgb & rgbs or metadata["image_sha256"] in seen_bytes:
                excluded["duplicate_fresh_rgb_or_encoded_bytes"] += 1
                continue
            uid = item["id"]
            answers = item.pop("answers")
            item.pop("training_answer")
            item.update(role="fresh", source_wh=metadata["image_size"], known_roi=field["known_roi"],
                        **geometry_fields(smart_resize, metadata["image_size"]))
            for arm in ("A", "C"):
                _, h, w = item[f"{arm}_grid"]
                item[f"{arm}_tokens"] = h * w // 4
            item["expected_rgb_sha256"] = raster_hashes(payload, item)
            targets[uid] = {"answers": answers, "ocr_source": OCR_SOURCE, **field}
            items.append(persist(run / "data", item, payload, metadata))
            seen_rgb.update(rgbs)
            seen_bytes.add(metadata["image_sha256"])
            if len(items) == COUNTS["fresh"]:
                break
        if len(items) == COUNTS["fresh"]:
            break
    audit = history_audit | {
        "source_parents": source_parents, "literal_candidate_parents": len(matched),
        "eligible_after_source_history": len(candidates), "annotation_rejected": annotation_rejected,
        "decoded_rejected_before_quota": dict(excluded), "minimum_consensus_votes": MIN_VOTES,
    }
    if len(items) != COUNTS["fresh"]:
        raise ValueError(f"Only {len(items)} eligible fresh parents without lowering the frozen gates: {audit}")
    return items, targets, history_paths | train_pin, audit


def full_panel():
    status = read(REPLAY / "status.json")
    if status["stage"] != "complete" or status["exit_code"] != 0:
        raise ValueError("The historical 5,000-question matched pair is incomplete")
    source = read(REPLAY / "data/manifest.json")["items"]
    labels = read(REPLAY / "data/targets_private.json")["targets"]
    witnesses = read(REPLAY / "data/references.json")
    with (REPLAY / "analysis/scores.jsonl").open(encoding="utf-8") as stream:
        scores = {row["id"]: row for row in map(json.loads, stream)}
    index = SHALLOW / "data/reference_index.json"
    ledger_a, ledger_c = (Path(read(index)["raw_ledgers"]["rres20"]), SHALLOW / "requests.sqlite")
    items, refs = [], {}
    names = ("text", "output_token_ids", "raw_generated_ids", "score", "input_ids_sha256",
             "image_grid_thw", "actual_keep_tokens", "rendered_prompt", "record_id", "payload_sha256")
    for item in source:
        uid = item["id"]
        if item["dataset"] != "TextVQA_VAL" or len(labels[uid]["answers"]) != 10:
            raise ValueError(f"Invalid official TextVQA case {uid}")
        row_score, pair = scores[uid], witnesses[uid]
        if row_score["parent"] != item["parent"] or row_score["question"] != item["question"]:
            raise ValueError(f"Official score and source case do not align for {uid}")
        views = {}
        refs[uid] = {}
        item.update(role="val")
        for arm, ledger in (("A", ledger_a), ("C", ledger_c)):
            witness = pair[arm]
            grid = item[f"{arm}_grid"]
            k = grid[1] * grid[2] // 4
            if (witness["image_grid_thw"] != [grid] or witness["actual_keep_tokens"] != k
                    or witness["source_image_size"] != item["source_wh"] or witness["prompt"] != item["prompt"]
                    or witness["min_pixels"] != item[f"{arm}_pixels"]
                    or witness["max_pixels"] != item[f"{arm}_pixels"]
                    or not witness["output_token_ids"] or witness["truncated"]
                    or witness["text"] != row_score["predictions"][arm]
                    or abs(witness["score"] - row_score["scores"][arm]) > 1e-9
                    or witness["rgb_sha256"] != row_score["rgb"][arm]["delivered_sha256"]):
                raise ValueError(f"Matched historical native/+18% witness mismatch for {uid}/{arm}")
            item[f"{arm}_tokens"] = k
            views[arm] = witness["rgb_sha256"]
            refs[uid][arm] = {name: witness[name] for name in names} | {
                "rgb_sha256": views[arm], "source_ledger": str(ledger),
            }
        item["expected_rgb_sha256"] = views
        items.append(item)
    ids = {item["id"] for item in items}
    if (len(items) != COUNTS["val"] or ids != labels.keys() or ids != refs.keys()
            or ids != scores.keys() or len({item["parent"] for item in items}) != 3166):
        raise ValueError("Historical pair does not cover exactly 5,000 original questions and 3,166 parents")
    ancestors = read(SHALLOW / "freeze.json")
    frozen = {row["path"]: row.get("sha256") for row in ancestors["files"]}
    # The replay froze the selected ancestor files and retained every record locator/payload hash.
    ledgers = {str(ledger_a): frozen[str(ledger_a)], str(ledger_c): sha(ledger_c)}
    print("Full TextVQA_VAL paired historical RGB and generation witnesses checked: 5,000 questions", flush=True)
    return items, labels, refs, ledgers | {str(index): sha(index)}


def choose_subset(items, role, use, count, exclude=()):
    candidates = sorted((item for item in items if item["parent"] not in exclude),
                        key=lambda item: rank(f"{role}/{use}", item["parent"] + "/" + item["id"]))
    selected = {}
    for item in candidates:
        selected.setdefault(item["parent"], item["id"])
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Too few independent {role}/{use} parents")
    return selected


def prepare(run=RUN):
    run = Path(run).resolve()
    for path, expected in PINS.items():
        check_digest(path, expected)
    with ThreadPoolExecutor(max_workers=2) as pool:
        val_job = pool.submit(full_panel)
        fresh_job = pool.submit(fresh_panel, run)
        val, val_targets, refs, val_dependencies = val_job.result()
        fresh, fresh_targets, fresh_dependencies, audit = fresh_job.result()
    items = fresh + val
    for key in ("parent", "image_sha256", "pixel_sha256"):
        if {row[key] for row in fresh} & {row[key] for row in val}:
            raise ValueError(f"Fresh parents overlap with full VAL by {key}")
    gates, timing = {}, {}
    for role, group in (("fresh", fresh), ("val", val)):
        gate = choose_subset(group, role, "gates", GATES[role])
        gates[role] = list(gate.values())
        timing[role] = list(choose_subset(group, role, "timing", TIMING[role], gate).values())
    manifest = {"items": items, "gates": gates, "timing": timing, "counts": COUNTS,
                "dependencies": {str(path): digest for path, digest in PINS.items()}
                | val_dependencies | fresh_dependencies}
    audit.update(
        counts=COUNTS, gate_counts=GATES, timing_counts=TIMING,
        historical_val_control_pairs=len(refs), val_parent_count=3166,
        field_scope="Raw TextOCR single-word rectangles, unique under normalized word matching, "
                    "at least 8/10 identical normalized TextVQA votes, no alternate voted word visible. "
                    "Source parents and questions are hash-ordered, with no model outputs used to select fresh cases.",
        val_scope="TextOCR publishes human word rectangles for validation images, but the official 5,000-question "
                  "TextVQA release lacks per-question grounded field boxes. Full VAL has no known-box condition.",
        exposure_scope="All known exact parents, encoded bytes and RGB identities from available historical "
                       "manifests/panels were excluded. Near duplicates, unresolvable history and base pretraining "
                       "exposure are unknown.",
    )
    for name, payload in (("manifest.json", manifest), ("targets_private.json", {"targets": fresh_targets | val_targets}),
                          ("references.json", refs), ("cpu_data_audit.json", audit)):
        save(run / name, payload)
    return audit


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    print(json.dumps(prepare(parser.parse_args().run_dir)["counts"], sort_keys=True), flush=True)
