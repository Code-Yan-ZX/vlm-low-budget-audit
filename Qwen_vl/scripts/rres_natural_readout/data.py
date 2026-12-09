"""Freeze a natural TextVQA/TextOCR readout pilot without accessing model outcomes."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.rres_auto_roi.data import OCR, PINS, TEXT, TRAIN_PIN, question_candidate, text_candidates
from scripts.rres_axis_confirm.data import RUN as AXIS_CONFIRM, checked_roster, historical_registry
from scripts.rres_axis_sampling.data import extend_registry
from scripts.rres_counterfactual_train.data import valid_frame
from scripts.rres_foveated_canvas.data import geometry_fields
from scripts.rres_keep_where.data import TRAIN_ID, known_image, raw_parent, source_values, visual_identity
from scripts.rres_patch_alignment.exposure import RUN as PATCH
from scripts.rres_repair.common import ROOT as ARCHIVE, UPSTREAM, read, sha
from scripts.rres_repair.prepare import BYTE_KEYS, PIXEL_KEYS, PROMPT_SUFFIX, identity_rows, save


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "Qwen_vl/outputs/rres_natural_readout/run_20261202"
SALT = "rres-natural-readout-20261202"
COUNTS = {"small": 96, "guard": 32}
SIZE_RANGES = {"small": (0, 12), "guard": (24, 64)}
SCALES = ("native", "same_pixels", "source")
PARENT_FIELDS = ("source_image_id", "parent", "parent_id", "image_id", "source_image_path", "imgname")
PATH_FIELDS = ("image_path", "source_image", "source_image_path", "edit_image_path")


def rank(role, value):
    return sha256(f"{SALT}/{role}/{value}".encode()).hexdigest()


def prepare_inputs():
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    shards = sorted(TEXT.glob("train-*.parquet"))
    for p in (TRAIN_PIN, OCR):
        if sha(p) != PINS[p]:
            raise ValueError(f"Pinned annotation reference changed: {p}")
    pins = {entry["path"]: entry["sha256"] for entry in read(TRAIN_PIN)["source_shards"]}
    if len(shards) != 20 or {str(path) for path in shards} != pins.keys():
        raise ValueError("Local TextVQA TRAIN shards differ from the pinned release")
    if any(sha(path) != pins[str(path)] for path in shards):
        raise ValueError("Pinned TextVQA TRAIN shard bytes changed")
    return smart_resize, shards, pins


def supplement_history(registry, inherited, uid_to_parent):
    """Check post-index and checkout-local rosters, indexing fingerprints where documented."""
    index = read(PATCH / "data/exposure.json")
    previous = index["witness_sha256"]
    digests = set(previous.values())
    for block in ("earlier_rosters", "recent_rosters"):
        digests.update(entry.get("sha256", entry.get("manifest_sha256"))
                       for entry in inherited[block].values())
    candidates = set()
    for output in {base / "Qwen_vl/outputs" for base in (ROOT, ARCHIVE)}:
        for pattern in ("*manifest*.json", "panel.json", "*roster*.json", "items.json"):
            candidates.update(output.rglob(pattern))
    candidates = {path for path in candidates if "rres_natural_readout" not in path.parts}
    new_rosters, unresolved, seen_rasters = {}, {}, set()
    duplicate_rosters = 0
    for path in sorted(candidates):
        if str(path) in previous:
            continue
        digest = sha(path)
        if digest in digests:
            duplicate_rosters += 1
            continue
        digests.add(digest)
        try:
            source = read(path)
        except (OSError, ValueError) as error:
            unresolved[str(path)] = type(error).__name__
            continue
        unsupported_rows = unresolved_paths = hashes = 0
        for row in identity_rows(source):
            reference = f"{path}#{row.get('id', row.get('item_id', 'row'))}"
            parents = {parent for key in PARENT_FIELDS if (parent := raw_parent(row.get(key, "")))}
            for key in ("id", "item_id", "question_id"):
                match = TRAIN_ID.search(str(row.get(key, "")))
                if match and int(match[1]) in uid_to_parent:
                    parents.add(uid_to_parent[int(match[1])])
            registry.parents.update(parents)
            fingerprints = {value for key in BYTE_KEYS if isinstance(value := row.get(key), str)}
            rasters = {value for key in PIXEL_KEYS if isinstance(value := row.get(key), str)}
            registry.encoded.update(fingerprints)
            registry.pixels.update(rasters)
            near = row.get("source_dhash64", row.get("dhash64"))
            size = row.get("original_wh", row.get("source_wh", row.get("image_size")))
            if near and size:
                registry.near.add(near, size, reference)
            resolved_image = False
            for key in PATH_FIELDS:
                if not isinstance(value := row.get(key), str) or not value:
                    continue
                source_image = known_image(value, path)
                if source_image is None:
                    unresolved_paths += 1
                    continue
                resolved_image = True
                if source_image in seen_rasters:
                    continue
                seen_rasters.add(source_image)
                try:
                    info = visual_identity(source_image.read_bytes())
                except (OSError, ValueError, Image.DecompressionBombError):
                    unresolved_paths += 1
                    continue
                registry.encoded.add(info["image_sha256"])
                registry.pixels.update((info["pixel_sha256"], info["qwen_rgb_pixel_sha256"]))
                registry.near.add(info["dhash64"], info["image_size"], reference)
                hashes += 1
            if not parents and not fingerprints and not rasters and not near and not resolved_image:
                unsupported_rows += 1
        new_rosters[str(path)] = {"sha256": digest, "decoded_rasters": hashes,
                                  "rows_without_identity": unsupported_rows,
                                  "unresolved_path_references": unresolved_paths}
    return {
        "rosters": new_rosters,
        "duplicate_manifest_contents_skipped": duplicate_rosters,
        "unreadable_rosters": unresolved,
        "inherited_uncertainty": index["audit"],
    }


def metadata_candidates(groups, registry, resize):
    ocr = read(OCR)
    rejected = Counter()
    candidates = {name: [] for name in COUNTS}
    for uid, rows in groups.items():
        if registry.reason(uid):
            rejected["known_parent"] += 1
            continue
        if not (ocr_ids := ocr["imgToAnns"].get(uid)):
            rejected["no_textocr"] += 1
            continue
        info = ocr["imgs"][uid]
        dims = [info["width"], info["height"]]
        if min(dims) < 56:
            rejected["input_smaller_than_56"] += 1
            continue
        annotations = [ocr["anns"][ident] for ident in ocr_ids]
        eligible = []
        for row in rows:
            if dims != [row["image_width"], row["image_height"]]:
                rejected["annotation_frame_mismatch"] += 1
                continue
            if field := question_candidate(row, annotations, dims, rejected):
                eligible.append((row, field))
        if not eligible:
            continue
        # Fix the question per parent before deriving or stratifying by its box height.
        row, field = min(eligible, key=lambda pair: rank("question", f"{uid}/{pair[0]['question_id']}"))
        geometry = geometry_fields(resize, dims)
        _, native_rows, native_cols = geometry["A_grid"]
        _, high_rows, high_cols = geometry["C_grid"]
        if high_rows * high_cols <= native_rows * native_cols:
            rejected["stock_higher_token_budget_not_larger"] += 1
            continue
        native_h = native_rows * 14
        glyph_height = float(field["ocr_bbox_xywh"][3]) * native_h / dims[1]
        for stratum, (lower, upper) in SIZE_RANGES.items():
            if lower <= glyph_height < upper:
                candidates[stratum].append((row, field, geometry, glyph_height))
                break
        else:
            rejected["outside_height_bands"] += 1
    print("Fixed pre-raster height pools:", {k: len(v) for k, v in candidates.items()}, flush=True)
    return candidates, dict(rejected)


def save_view(data, relative, image, geometry, arm):
    path = data / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    wh = list(image.size)
    if image.mode != "RGB" or geometry[f"{arm}_grid"] != [1, wh[1] // 14, wh[0] // 14]:
        raise ValueError(f"Image materialization changed the planned worker grid: {path}")
    return {"path": str(relative), "wh": wh, "grid": geometry[f"{arm}_grid"],
            "requested_pixels": geometry[f"{arm}_pixels"], "sha256": sha(path),
            "rgb_sha256": sha256(image.tobytes()).hexdigest()}


def materialize(data, payload, info, row, field, geometry, glyph_height, stratum):
    uid = f"TextVQA_TRAIN_{row['question_id']}"
    subdir = Path("images") / uid
    source_path = subdir / f"raw{info['suffix']}"
    (data / subdir).mkdir(parents=True)
    (data / source_path).write_bytes(payload)
    with Image.open(BytesIO(payload)) as raw_input:
        original = raw_input.convert("RGB")
    wh = {key: (geometry[f"{key}_grid"][2] * 14, geometry[f"{key}_grid"][1] * 14) for key in ("A", "C")}
    native = original.resize(wh["A"], Image.Resampling.BICUBIC)
    sources = {"native": (native, "A"),
               "same_pixels": (native.resize(wh["C"], Image.Resampling.BICUBIC), "C"),
               "source": (original.resize(wh["C"], Image.Resampling.BICUBIC), "C")}
    views = {kind: save_view(data, subdir / f"{kind}.png", image, geometry, arm)
             for kind, (image, arm) in sources.items()}
    bbox = [coordinate * native.size[i % 2] for i, coordinate in enumerate(field["known_roi"])]
    if not math.isclose(bbox[3] - bbox[1], glyph_height, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Native-height definition disagrees with the projected box: {uid}")
    return {
        "id": uid, "dataset": "TextVQA_TRAIN", "parent": f"TextVQA:image:{row['image_id']}",
        "source_image_id": row["image_id"], "source_parquet": row["source_parquet"], "source_row": row["source_row"],
        "question": row["question"], "prompt": row["question"] + PROMPT_SUFFIX, "answers": row["answers"],
        "gold": field["gold_text"], "matched_answer": field["matched_answer"], "matched_votes": field["matched_votes"],
        "ocr_annotation_id": field["ocr_annotation_id"], "ocr_bbox_xywh": field["ocr_bbox_xywh"],
        "stratum": stratum, "bbox_native": bbox, "bbox_normalized_xyxy": field["known_roi"],
        "glyph_height_native": glyph_height, "source_raster_sha256": info["pixel_sha256"],
        "source_dhash64": info["dhash64"], "views": views,
        "raw": {"path": str(source_path), "wh": info["image_size"], "sha256": info["image_sha256"],
                "rgb_sha256": sha256(original.tobytes()).hexdigest()},
    }


def selected_items(data, candidates, registry):
    items, rejected = [], {}
    for stratum, limit in COUNTS.items():
        cohort = sorted(candidates[stratum], key=lambda case: rank(f"enroll/{stratum}", case[0]["image_id"]))
        selected = 0
        misses = Counter()
        for start in range(0, len(cohort), 128):
            block = cohort[start:start+128]
            payloads = {locator: record["image"]["bytes"] for locator, record in
                        source_values([case[0] for case in block], ["image"])}
            for row, field, geometry, glyph_height in block:
                locator = (row["source_parquet"], row["source_row"])
                payload = payloads.pop(locator)
                try:
                    info = visual_identity(payload)
                except (OSError, ValueError, Image.DecompressionBombError):
                    misses["unreadable_frame"] += 1
                    continue
                if reason := registry.reason(row["image_id"], info):
                    misses[reason] += 1
                    continue
                if not valid_frame(row, info):
                    misses["invalid_source_frame"] += 1
                    continue
                item = materialize(data, payload, info, row, field, geometry, glyph_height, stratum)
                items.append(item)
                registry.add(row["image_id"], info, item["parent"])
                selected += 1
                if selected == limit:
                    break
            if selected == limit:
                break
        print(f"Enrolled {selected}/{limit} {stratum} parents; image checks rejected {dict(misses)}", flush=True)
        rejected[stratum] = dict(misses)
        if selected != limit:
            raise ValueError(f"Fixed {stratum} height pool was exhausted before {limit} eligible parents")
    return items, rejected


def blinded_crops(data, items):
    roster = []
    for stratum, count in (("small", 24), ("guard", 8)):
        eligible = [row for row in items if row["stratum"] == stratum]
        sampled = sorted(eligible, key=lambda row: rank("crop_parent", row["parent"]))[:count]
        roster.extend((row, arm) for row in sampled for arm in SCALES)
    roster.sort(key=lambda pair: rank("crop_presentation", f"{pair[0]['parent']}/{pair[1]}"))
    visible, private = [], []
    for index, (row, arm) in enumerate(roster, 1):
        crop_id = f"word_{index:03d}"
        rel = Path("blind_crops") / "pixels" / f"{crop_id}.png"
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        with Image.open(data / row["views"][arm]["path"]) as image:
            bounds = [coordinate * image.size[i % 2] for i, coordinate in enumerate(row["bbox_normalized_xyxy"])]
            box = tuple((math.floor if i < 2 else math.ceil)(value) for i, value in enumerate(bounds))
            crop = image.crop(box)
            crop.save(data / rel)
        visible.append({"id": crop_id, "path": str(rel), "sha256": sha(data / rel)})
        private.append({"id": crop_id, "parent": row["parent"], "question_id": row["id"], "arm": arm,
                        "gold": row["gold"], "crop_bbox_xyxy": box})
    save(data / "blind_crops/stimuli.json", {"items": visible,
        "instructions": "Transcribe the visible word from image pixels without options; record unreadable where needed."})
    save(data / "blind_crops/key_private.json", {"items": private})
    return {"parents": 32, "stimuli": len(visible), "stimuli_path": "blind_crops/stimuli.json",
            "key_private_path": "blind_crops/key_private.json", "operator_transcriptions": 0,
            "limitation": "The condition is not named and crop sizes may give scale cues."}


def prepare(run):
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    if (run / "data").exists():
        raise FileExistsError(f"Preserving existing data: {run / 'data'}")
    resize, shards, pins = prepare_inputs()
    groups = text_candidates(shards)
    uid_to_parent = {row["question_id"]: image_id for image_id, rows in groups.items() for row in rows}
    registry, history = historical_registry()
    axis, axis_witness = checked_roster(AXIS_CONFIRM, 2048)
    extend_registry(registry, axis, axis_witness["manifest"])
    history["recent_rosters"]["rres_axis_confirm"] = axis_witness
    history["supplement"] = supplement_history(registry, history, uid_to_parent)
    before = registry.snapshot_counts()
    print("Historical exclusion identities:", before, flush=True)
    candidates, metadata_rejected = metadata_candidates(groups, registry, resize)
    with TemporaryDirectory(dir=run, prefix=".data-stage-") as scratch:
        data = Path(scratch) / "data"
        data.mkdir()
        items, raster_rejected = selected_items(data, candidates, registry)
        if len(items) != 128 or any(len({row[key] for row in items}) != len(items)
                                    for key in ("id", "parent", "source_raster_sha256")):
            raise ValueError("Expected 128 distinct natural pilot parents")
        config = {
            "salt": SALT, "counts": COUNTS, "height_bands_native_pixels_half_open": SIZE_RANGES,
            "height_definition": "human TextOCR axis-aligned word box height projected to actual stock R-res RGB",
            "question_selection": "one valid literal field question per parent by SHA-256 before height stratification",
            "parent_selection": "SHA-256 parent order within height band, excluding historical and panel duplicates",
            "known_duplicate_checks": "official raw parent, encoded file, exact RGB with image shape, dHash Hamming <=3 with aspect guard",
            "qa_prediction_access": False, "ensemble_or_model_based_sampling": False,
            "pooled_panel": "enriched TextVQA TRAIN diagnostic; dataset-wide and pretraining exposure are unknown",
        }
        crop_package = blinded_crops(data, items)
        audit = {
            "before": before, "after": registry.snapshot_counts(),
            "selection": config, "historical_exposures": history, "metadata_rejected": metadata_rejected,
            "raster_rejected": raster_rejected, "pre_raster_band_counts": {k: len(v) for k, v in candidates.items()},
            "source_train_shards": pins, "annotation_sha256": {str(OCR): sha(OCR), str(TRAIN_PIN): sha(TRAIN_PIN)},
            "historical_limit": "Strong exact and perceptual coverage of known rosters; unresolved paths, "
                                "unrecorded project inputs, and model pretraining cannot be excluded.",
        }
        save(data / "preparation_audit.json", audit)
        save(data / "manifest.json", {"schema": 1, "items": items, "selection": config,
                                      "blind_crops": crop_package, "preparation_audit": "preparation_audit.json",
                                      "generator_source_sha256": sha(Path(__file__))})
        data.rename(run / "data")
    return run / "data/manifest.json"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    print(prepare(parser.parse_args().run_dir), flush=True)
