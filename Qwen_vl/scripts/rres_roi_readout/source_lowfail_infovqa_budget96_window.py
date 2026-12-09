"""Freeze the outcome-unseen InfographicVQA budget-96 candidate metadata."""

from argparse import ArgumentParser
import ast
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from math import ceil
from pathlib import Path
from runpy import run_path
from shutil import copy2
import sys
import unicodedata

from PIL import Image
import pyarrow.parquet as pq

from scripts.rres_auto_roi import locator
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_budget96_intake as stock
from scripts.rres_roi_readout import stroke_ring_fresh as fresh
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure


RESEARCH = fresh.ROOT.parents[3]
OLD = RESEARCH / "EADP/Qwen_vl/outputs"
INNOVATION = RESEARCH / "EADP-Innovation/Qwen_vl/outputs"
ANCHOR = OLD / "anchorzip_icdar/run_20261201"
ANCHOR_BUILDER = ANCHOR / "data/build_manifest.py"
OUTPUT = fresh.ROOT / "cpu_source_lowfail_infovqa_budget96_window_20261202"
REVISION = "539088ef8a8ada01ac8e2e6d4e372586748a265e"
SHARD_PARENTS = (OLD / "native_detail_sources/infographicvqa",
                 OLD / "context_substitution/run_20261116/data/sources/InfographicVQA", ANCHOR / "data/sources")
REQUEST_K = 96
EXPECTED = {"cached_parents": 1533, "historical_match": 1173, "remaining": 360,
            "single_answer": 333, "unique_exact": 230, "high_conf": 212, "clean_closure": 119,
            "legal_k96": 76, "strict_geometry": 39}


def nested_identities(node):
    if isinstance(node, dict):
        if any(key in node for key in ("source_image_id", "parent_id")):
            yield node
        for child in node.values():
            if isinstance(child, (dict, list)):
                yield from nested_identities(child)
    elif isinstance(node, list):
        for child in node:
            if isinstance(child, (dict, list)):
                yield from nested_identities(child)


def history():
    anchor = run_path(str(ANCHOR_BUILDER))
    registry = anchor["Exclusions"]()
    inherited_audit = anchor["load_history"](registry)
    manifests = {}
    for root in (OLD, INNOVATION, fresh.ROOT.parent):
        for path in sorted(root.rglob("*manifest*.json")):
            if (len(path.relative_to(root).parts) > 6 or path.stat().st_size > 24 * 1024 * 1024
                    or {"hf_cache", "source_snapshot", "research_archive"}.intersection(path.parts)):
                continue
            raw = path.read_bytes()
            if b"InfoVQA_TRAIN" not in raw:
                continue
            count = 0
            for row in nested_identities(json.loads(raw)):
                info_parent = "InfoVQA_TRAIN" in str(row.get("parent_id", ""))
                if row.get("dataset") == "InfoVQA_TRAIN" or info_parent or "InfoVQA_TRAIN" in str(row.get("id", "")):
                    registry.add(row)
                    count += 1
                if info_parent and row.get("source_image_path"):
                    registry.parents.add(str(row["source_image_path"]))
            if count:
                manifests[path] = {"identity_rows": count, "sha256": sha256(raw).hexdigest()}
    pins = {ANCHOR_BUILDER, anchor["REGISTRY_PATH"], *anchor["HISTORY"], *manifests.keys()}
    return registry, manifests, pins, inherited_audit


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def word_annotations(payload, ocr):
    # Read the encoded header for coordinate conversion without decoding or displaying pixels.
    with Image.open(BytesIO(payload)) as header:
        wh = header.size
    try:
        blocks = json.loads(ast.literal_eval(ocr)[0])["WORD"]
    except (ValueError, SyntaxError, TypeError, KeyError, IndexError):
        return wh, []
    words = []
    for block in blocks:
        if not block.get("Text"):
            continue
        geometry = block["Geometry"]
        bbox = geometry["BoundingBox"]
        fields = ("Left", "Top", "Width", "Height")
        words.append({"id": block["Id"], "text": block["Text"], "normalized": normalize(block["Text"]),
                      "confidence": block["Confidence"], "bbox_normalized_xywh": [bbox[field] for field in fields],
                      "bbox": [bbox[field] * wh[index % 2] for index, field in enumerate(fields)],
                      "polygon_normalized_xy": [[point["X"], point["Y"]] for point in geometry["Polygon"]]})
    return wh, words


def fixed_layout(target, words, frame):
    geo = fresh.actual.previous
    word = geo.box_from_xywh(target["bbox"])
    others = [row for row in words if row["id"] != target["id"]]
    for extent in fresh.actual.STRICT_SHAPES:
        for offset in fresh.actual.LAYOUTS:
            source = fresh.actual.physical_box(word, frame, offset, extent)
            size = (source[2] - source[0], source[3] - source[1])
            fit = tuple(max(1, round(side * 112 / max(size))) for side in size)
            origin = tuple((112 - side) // 2 for side in fit)
            bounds = (*origin, origin[0] + fit[0], origin[1] + fit[1])
            projected = geo.project_box(word, source, fit, origin)
            side = min(projected[2] - projected[0], projected[3] - projected[1])
            guard = geo.integer_box(projected, margin=4)
            if side < 8 or geo.clip_box(guard, bounds) != guard or guard == bounds:
                continue
            _, protected = geo.protected_mask(others, source, fit, origin, bounds)
            if any(geo.intersection_area(guard, row["protected_roi_xyxy"]) for row in protected):
                continue
            full_closure = lattice_closure(guard, 28)
            closure = geo.clip_box(full_closure, bounds)
            if closure == bounds or any(geo.intersection_area(closure, row["protected_roi_xyxy"]) for row in protected):
                return None
            return {"source_box": source, "fit_wh": fit, "origin_xy": origin, "content_bounds_xyxy": bounds,
                    "target_xyxy": geo.integer_box(projected), "expanded_target_xyxy": guard,
                    "merge_lattice_closure_xyxy": full_closure, "target_closure_xyxy": closure,
                    "offset_word_wh": offset, "extent_word_wh": extent,
                    "projected_neighbors": protected, "short_side_px": side}
    return None


def geometry(frame, bbox, smart_resize, renderer):
    w, h = frame
    sizes, comparator = {}, {}
    for arm, k in (("A", REQUEST_K), ("C", ceil(1.18 * REQUEST_K))):
        pixels = 784 * k
        ah, aw = smart_resize(h, w, factor=28, min_pixels=pixels, max_pixels=pixels)
        grid = [1, ah // 14, aw // 14]
        sizes.update({f"{arm}_grid": grid, f"{arm}_pixels": pixels})
        comparator[arm] = {"grid_thw": grid, "requested_pixels": pixels, "actual_visual_k": ah * aw // 784}
    allocation = renderer.context_grid(sizes["A_grid"])
    if allocation is None or comparator["C"]["actual_visual_k"] <= comparator["A"]["actual_visual_k"]:
        return None
    slack, distortion, _, rows, cols = allocation
    fit_w, fit_h = renderer.fitted_size(w, h, (28 * cols, 28 * rows))
    scale_x, scale_y = w / fit_w, h / fit_h
    context_height = bbox[3] * fit_h / h
    native_height = bbox[3] * sizes["A_grid"][1] * 14 / h
    return {"geometry": sizes, "native": comparator["A"], "uniform118": comparator["C"],
            "context_grid_hw": [rows, cols], "context_slack": slack, "context_aspect_distortion": distortion,
            "glyph_height_native": native_height, "glyph_height_context": context_height,
            "raw_to_context_scale_xy": [scale_x, scale_y],
            "strict_geometry_flag": 4 <= context_height <= 10 and scale_y >= 2}


def scan(paths, registry, smart_resize, renderer):
    parents_by_stage = defaultdict(set)
    candidates, ocr_cache, layouts, seen_questions = {}, {}, {}, set()
    identities, exclusions = {}, {}
    for shard in paths:
        index = 0
        columns = ["image", "ocr", "answers", "questionId", "image_url", "question", "data_split"]
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=16, columns=columns):
            for row in batch.to_pylist():
                row_index = index
                index += 1
                image, question_id = row["image"], row["questionId"]
                parent, encoded = image["path"], sha256(image["bytes"]).hexdigest()
                if question_id in seen_questions or row["data_split"] != "train" or not row["question"].strip():
                    raise ValueError(f"Unexpected original TRAIN annotation at {shard.name}/{row_index}")
                seen_questions.add(question_id)
                if identities.setdefault(parent, encoded) != encoded:
                    raise ValueError(f"Conflicting source image identity at {parent}")
                parents_by_stage["cached_parents"].add(parent)
                parent_key = f"InfoVQA_TRAIN:image:{parent}"
                reasons = []
                if parent in registry.parents or parent_key in registry.parents:
                    reasons.append("parent")
                if encoded in registry.byte:
                    reasons.append("encoded_sha256")
                if row["image_url"] and row["image_url"] in registry.urls:
                    reasons.append("known_source_url")
                if reasons:
                    exclusions[parent] = reasons
                    parents_by_stage["historical_match"].add(parent)
                    continue
                parents_by_stage["remaining"].add(parent)
                answers = {normalize(alias) for alias in row["answers"] if normalize(alias)}
                if len(answers) != 1:
                    continue
                answer = next(iter(answers))
                if len(answer.split()) != 1 or not any(char.isalnum() for char in answer):
                    continue
                parents_by_stage["single_answer"].add(parent)
                if parent not in ocr_cache:
                    ocr_cache[parent] = word_annotations(image["bytes"], row["ocr"])
                frame, words = ocr_cache[parent]
                targets = [word for word in words if word["normalized"] == answer]
                if len(targets) != 1:
                    continue
                parents_by_stage["unique_exact"].add(parent)
                target = targets[0]
                bbox = target["bbox"]
                if min(bbox[2:]) <= 0 or target["confidence"] < 95:
                    continue
                parents_by_stage["high_conf"].add(parent)
                key = (parent, target["id"])
                if key not in layouts:
                    layouts[key] = fixed_layout(target, words, frame)
                if (layout := layouts[key]) is None:
                    continue
                parents_by_stage["clean_closure"].add(parent)
                if (sizes := geometry(frame, bbox, smart_resize, renderer)) is None:
                    continue
                parents_by_stage["legal_k96"].add(parent)
                if sizes["strict_geometry_flag"]:
                    parents_by_stage["strict_geometry"].add(parent)
                rank = sha256(f"infovqa-native-crop-original-v1|{parent}|{question_id}".encode()).hexdigest()
                if parent in candidates:
                    prior = candidates[parent]
                    choice = (not sizes["strict_geometry_flag"], rank)
                    if (not prior["strict_geometry_flag"], prior["rank_sha256"]) <= choice:
                        continue
                candidates[parent] = {"id": f"InfoVQA_TRAIN_{question_id}", "parent": parent_key, "question_id": question_id,
                    "dataset": "InfographicVQA", "source_wh": frame, "source_image_id": parent, "source_url": row["image_url"],
                    "source_parquet": str(shard), "source_row": row_index, "source_encoded_sha256": encoded,
                    "question": row["question"], "answers": row["answers"], "gold": row["answers"][0],
                    "original_answer_aliases": row["answers"], "answer_normalized": answer,
                    "ocr_annotation_id": target["id"], "ocr_bbox_xywh": bbox, "ocr_target_evidence": target,
                    "layout": layout, "rank_sha256": rank, **sizes,
                    "topic_upsampled": bool(locator.question_hints(row["question"])["text_readout"]),
                    "historical_fingerprint_scan_known": int(shard.name[6:11]) in range(4, 8)}
    ordered = sorted(candidates.values(), key=lambda row: row["rank_sha256"])
    counts = {stage: len(parents) for stage, parents in parents_by_stage.items()}
    counts["strict_geometry_before_parent_rank"] = counts["strict_geometry"]
    counts["strict_geometry"] = sum(row["strict_geometry_flag"] for row in ordered)
    if any(counts[key] != expected for key, expected in EXPECTED.items()):
        raise ValueError(f"Registered metadata census changed: {counts}")
    if len(ordered) != EXPECTED["legal_k96"] or set(candidates) & exclusions.keys():
        raise ValueError("Candidate parent identities do not match the original fixed enrollment")
    return ordered, counts, exclusions


def prepare(out):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    registry, manifests, history_paths, inherited = history()
    found = {path.name: path for parent in SHARD_PARENTS for path in sorted(parent.rglob("train-*.parquet"))}
    paths = [found[f"train-{index:05d}-of-00024.parquet"] for index in range(8)]
    items, counts, exclusions = scan(paths, registry, smart_resize, stock.TOOLS.frozen_renderer())
    for rank, row in enumerate(items, 1):
        row["rank"] = rank
    out.mkdir(exist_ok=False)
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    metadata, audit = out / "window.json", out / "exclusion_audit.json"
    save(metadata, {"scope": "cached official InfographicVQA TRAIN questions with exact unique Textract words",
                    "source_repository": "lmms-lab/DocVQA", "source_revision": REVISION, "source_subset": "InfographicVQA",
                    "candidate_rank": "SHA-256 of fixed salt, original image path and question ID. Per parent, keep the minimum hash within the strict geometry flag when present, otherwise the minimum eligible hash.",
                    "placement": "first fixed four-pixel guard then clean complete 28-pixel closure against all Textract WORD boxes",
                    "nominal_whole_k": REQUEST_K, "nominal_topic_whole_k": ceil(1.18 * REQUEST_K),
                    "local_k": 16, "context_slack_range": [0, 3], "eligible_all": len(items),
                    "strict_geometry_count": counts["strict_geometry"],
                    "strict_geometry": "Previously inspected tuning marker, 4 to 10 px projected context glyph and raw/context y scale at least 2",
                    "outcome_exposure": "No inventoried project question-answer outcome or enrolled image match",
                    "source_exposure": "Encoded bytes and header dimensions only in this audit. Prior automated fingerprint scan known for the AnchorZip shards.",
                    "pending_identity": "RGB and perceptual near-duplicate checks, blinded referent review",
                    "vlm_requests": 0, "training": False, "items": items})
    save(audit, {"counts": counts, "historical_manifests": {str(path): doc for path, doc in manifests.items()},
                 "inherited_exclusion_audit": inherited, "excluded_parents": exclusions,
                 "source_shards": [stock.TOOLS.entry(path) for path in paths],
                 "remaining_by_shard": Counter(Path(item["source_parquet"]).name for item in items),
                 "strict_by_shard": Counter(Path(item["source_parquet"]).name for item in items if item["strict_geometry_flag"]),
                 "selected_historical_fingerprint_scan": sum(item["historical_fingerprint_scan_known"] for item in items),
                 "decoded_original_pixels": 0, "historical_predictions_consulted": 0, "vlm_requests": 0})
    dependencies = {snapshot, metadata, audit, stock.TOOLS.RENDERER, Path(locator.__file__),
                    Path(fresh.__file__), Path(fresh.actual.__file__), Path(fresh.actual.previous.__file__),
                    Path(sys.modules[smart_resize.__module__].__file__), Path(sys.modules[lattice_closure.__module__].__file__),
                    *history_paths, *paths}
    save(out / "freeze.json", {"files": [stock.TOOLS.entry(path) for path in sorted(dependencies)]})
    print(verify_freeze(out), counts, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    prepare(parser.parse_args().output.resolve())
