"""Freeze the outcome-blind natural TextVQA candidate roster on CPU."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from scripts.rres_auto_roi.data import norm
from scripts.rres_natural_readout import data as pilot
from scripts.rres_repair.common import read, save, sha


RUN = pilot.ROOT / "Qwen_vl/outputs/rres_natural_boundary/run_20261202"
SALT = "rres-natural-boundary-20261202"
LIMITS = {"small": 768, "shoulder": 512, "guard": 64}
BANDS = {"small": (0, 12), "shoulder": (12, 24), "guard": (24, 64)}
POSITION = re.compile(
    r"\b(?:left(?:most|[ -]?hand)?|right(?:most|[ -]?hand)?|top(?:most)?|bottom(?:most)?|"
    r"upper|lower|middle|cent(?:er|re)(?:ed)?|above|below|beneath|underneath|"
    r"next to|beside|in the (?:foreground|background)|(?:at|in) the (?:corner|edge)|"
    r"(?:first|last|second|third) (?:row|column))\b"
)
CELLS = tuple((r, c) for r in range(3) for c in range(3))


def rank(purpose, value):
    return sha256(f"{SALT}/{purpose}/{value}".encode()).hexdigest()


def cell_name(cell):
    row, col = cell
    return f"{('upper', 'middle', 'lower')[row]} {('left', 'center', 'right')[col]}"


def true_location(box):
    x0, y0, x1, y1 = box
    col = min(2, int(3 * (x0 + x1) / 2))
    row = min(2, int(3 * (y0 + y1) / 2))
    margin = min(x0 - col / 3, (col + 1) / 3 - x1, y0 - row / 3, (row + 1) / 3 - y1)
    return ((row, col), margin) if margin >= 0 else (None, margin)


def exclude_pilot(registry, uid_to_parent):
    manifest = (pilot.RUN / "data/manifest.json").resolve(strict=True)
    freeze = pilot.RUN / "freeze.json"
    pin = {entry["path"]: entry["sha256"] for entry in read(freeze)["files"]}
    digest = sha(manifest)
    if pin.get(str(manifest)) != digest:
        raise ValueError("The earlier 128-parent manifest differs from its frozen identity")
    previous = read(manifest)["items"]
    if len(previous) != 128 or any(len({row[key] for row in previous}) != 128
                                   for key in ("id", "parent", "source_image_id")):
        raise ValueError("The frozen natural pilot does not have 128 distinct parent and question IDs")
    for row in previous:
        source_id = row["source_image_id"]
        question_id = int(row["id"].removeprefix("TextVQA_TRAIN_"))
        if uid_to_parent.get(question_id) != source_id:
            raise ValueError(f"Historical question no longer resolves to its source: {row['id']}")
        entry = row["raw"]
        raw = (manifest.parent / entry["path"]).resolve(strict=True)
        if not raw.is_relative_to(manifest.parent):
            raise ValueError(f"Historical raw path is outside the frozen dataset: {raw}")
        payload = raw.read_bytes()
        info = pilot.visual_identity(payload)
        with Image.open(BytesIO(payload)) as source:
            rgb_digest = sha256(source.convert("RGB").tobytes()).hexdigest()
        if (info["image_sha256"] != entry["sha256"] or rgb_digest != entry["rgb_sha256"]
                or info["pixel_sha256"] != row["source_raster_sha256"]
                or info["dhash64"] != row["source_dhash64"] or info["image_size"] != entry["wh"]):
            raise ValueError(f"Historical source identities changed: {row['id']}")
        registry.add(source_id, info, f"{manifest}#{row['id']}")
    return {"manifest": str(manifest), "manifest_sha256": digest, "freeze_sha256": sha(freeze), "parents": 128}


def metadata_candidates(groups, registry, resize):
    candidates = {name: [] for name in BANDS}
    ocr = read(pilot.OCR)
    rejected = Counter()
    for parent, rows in groups.items():
        if registry.reason(parent):
            rejected["known_parent"] += 1
            continue
        if not (annotation_ids := ocr["imgToAnns"].get(parent)):
            rejected["no_textocr"] += 1
            continue
        image = ocr["imgs"][parent]
        dims = [image["width"], image["height"]]
        if min(dims) < 56:
            rejected["input_smaller_than_56"] += 1
            continue
        annotations = [ocr["anns"][key] for key in annotation_ids]
        eligible = []
        for row in rows:
            if dims != [row["image_width"], row["image_height"]]:
                rejected["annotation_frame_mismatch"] += 1
                continue
            field = pilot.question_candidate(row, annotations, dims, rejected)
            if field is None:
                continue
            if POSITION.search(norm(row["question"])):
                rejected["explicit_position_in_question"] += 1
                continue
            cell, margin = true_location(field["known_roi"])
            if cell is None:
                rejected["target_box_crosses_3x3_boundary"] += 1
                continue
            eligible.append((row, field, cell, margin))
        if not eligible:
            continue
        row, field, cell, margin = min(eligible, key=lambda case: rank("question", f"{parent}/{case[0]['question_id']}"))
        geometry = pilot.geometry_fields(resize, dims)
        _, native_h, native_w = geometry["A_grid"]
        _, high_h, high_w = geometry["C_grid"]
        if high_h * high_w <= native_h * native_w:
            rejected["stock_higher_token_budget_not_larger"] += 1
            continue
        height = float(field["ocr_bbox_xywh"][3]) * native_h * 14 / dims[1]
        for band, (low, high) in BANDS.items():
            if low <= height < high:
                candidates[band].append((row, field, geometry, height, cell, margin))
                break
        else:
            rejected["outside_height_bands"] += 1
    for band, cases in candidates.items():
        cases.sort(key=lambda case: rank(f"parent/{band}", case[0]["image_id"]))
    return candidates, dict(rejected)


def remote_location(source, target, parent):
    def distance(cell):
        return sum(abs(a - b) for a, b in zip(cell, target))

    remote = sorted((cell for cell in CELLS if distance(cell) >= 2),
                    key=lambda cell: (-distance(cell), rank("remote", f"{parent}/{cell[0]}/{cell[1]}")))
    w, h = source.size
    for row, col in remote:
        box = (math.ceil(col * w / 3), math.ceil(row * h / 3), (col + 1) * w // 3, (row + 1) * h // 3)
        sample = np.asarray(source.crop(box).resize((64, 64), Image.Resampling.BILINEAR), dtype=np.int16)
        median = np.median(sample, axis=(0, 1))
        activity = float(np.mean(np.max(np.abs(sample - median), axis=2) >= 8))
        if activity >= 0.08:
            return (row, col), activity
    return None, None


def materialize(data, candidates, registry):
    items, rejected = [], {}
    for band, cases in candidates.items():
        misses = Counter()
        enrolled = 0
        for start in range(0, len(cases), 128):
            block = cases[start:start + 128]
            payloads = {locator: record["image"]["bytes"] for locator, record in
                        pilot.source_values([case[0] for case in block], ["image"])}
            for candidate_rank, (row, field, geometry, height, true, margin) in enumerate(block, start + 1):
                payload = payloads.pop((row["source_parquet"], row["source_row"]))
                try:
                    info = pilot.visual_identity(payload)
                except (OSError, ValueError, Image.DecompressionBombError):
                    misses["unreadable_frame"] += 1
                    continue
                parent = row["image_id"]
                if reason := registry.reason(parent, info):
                    misses[reason] += 1
                    continue
                if not pilot.valid_frame(row, info):
                    misses["invalid_source_frame"] += 1
                    continue
                with Image.open(BytesIO(payload)) as source:
                    wrong, activity = remote_location(source, true, parent)
                if wrong is None:
                    misses["no_nonuniform_remote_cell"] += 1
                    continue
                item = pilot.materialize(data, payload, info, row, field, geometry, height, band)
                item.update(cue_true=cell_name(true), cue_wrong=cell_name(wrong),
                            cue_true_cell=true, cue_wrong_cell=wrong, cue_true_box_margin=margin,
                            cue_wrong_cell_activity=activity, candidate_rank=candidate_rank)
                items.append(item)
                registry.add(parent, info, item["parent"])
                enrolled += 1
                if enrolled == LIMITS[band]:
                    break
            if enrolled == LIMITS[band]:
                break
        rejected[band] = dict(misses)
        print(f"{band}: {enrolled} enrolled out of {len(cases)} pre-raster, rejections {dict(misses)}", flush=True)
    return items, rejected


def prepare(run, inventory_only=False):
    run = run.resolve()
    if not inventory_only and (run / "data").exists():
        raise FileExistsError(f"Preserving existing data at {run / 'data'}")
    resize, shards, pins = pilot.prepare_inputs()
    groups = pilot.text_candidates(shards)
    uid_to_parent = {row["question_id"]: parent for parent, rows in groups.items() for row in rows}
    registry, history = pilot.historical_registry()
    axis, axis_witness = pilot.checked_roster(pilot.AXIS_CONFIRM, 2048)
    pilot.extend_registry(registry, axis, axis_witness["manifest"])
    history["recent_rosters"]["rres_axis_confirm"] = axis_witness
    history["supplement"] = pilot.supplement_history(registry, history, uid_to_parent)
    history["recent_rosters"]["rres_natural_readout"] = exclude_pilot(registry, uid_to_parent)
    before = registry.snapshot_counts()
    print("Historical exclusion identities", before, flush=True)
    candidates, metadata_rejected = metadata_candidates(groups, registry, resize)
    pools = {k: len(v) for k, v in candidates.items()}
    strict_margin = {k: sum(case[-1] >= 0.02 for case in v) for k, v in candidates.items()}
    print("Pre-raster strata", pools, "with >=0.02 margin", strict_margin, flush=True)
    print("Metadata exclusions", metadata_rejected, flush=True)
    if inventory_only:
        return None

    selection = {
        "salt": SALT, "candidate_caps": LIMITS, "height_bands_native_pixels_half_open": BANDS,
        "pre_raster_band_counts": pools, "pre_raster_0_02_containment_counts": strict_margin,
        "height_definition": "human TextOCR axis-aligned word box height projected to actual stock R-res RGB",
        "question_selection": "one literal question with no explicit position and one contained word box, by hash before height stratification",
        "candidate_rank_definition": "1-based SHA-256 parent rank within each stratum before raster checks",
        "position_exclusion_pattern": POSITION.pattern,
        "cue_grid": "row-major 0-based 3x3. Remote cell chosen by farthest Manhattan distance >=2, hash tie-break, excluding near-uniform cells",
        "remote_cell_activity": "64x64 bilinear RGB; fraction at least 8 channel values from the cell median must reach 0.08",
        "qa_prediction_access": False, "ocr_prediction_access": False,
    }
    run.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run, prefix=".data-stage-") as scratch:
        data = Path(scratch) / "data"
        data.mkdir()
        items, rejected = materialize(data, candidates, registry)
        if any(len({item[key] for item in items}) != len(items)
               for key in ("id", "parent", "source_raster_sha256")):
            raise ValueError("Confirmed duplicate candidate row identity")
        count = Counter(item["stratum"] for item in items)
        selection["counts"] = {band: count[band] for band in BANDS}
        audit = {
            "selection": selection, "historical_exposures": history, "before": before,
            "after": registry.snapshot_counts(), "metadata_rejected": metadata_rejected,
            "raster_rejected": rejected, "source_train_shards": pins,
            "annotation_sha256": {str(pilot.OCR): sha(pilot.OCR), str(pilot.TRAIN_PIN): sha(pilot.TRAIN_PIN)},
            "historical_limit": "Known roster coverage only; unresolved references and checkpoint pretraining are not auditable here.",
        }
        save(data / "preparation_audit.json", audit)
        save(data / "manifest.json", {"schema": 1, "items": items, "selection": selection,
                                      "preparation_audit": "preparation_audit.json",
                                      "generator_source_sha256": sha(Path(__file__)),
                                      "reused_pilot_source_sha256": sha(Path(pilot.__file__))})
        data.rename(run / "data")
    return run / "data/manifest.json"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    if result := prepare(args.run_dir, args.inventory_only):
        print(result, flush=True)
