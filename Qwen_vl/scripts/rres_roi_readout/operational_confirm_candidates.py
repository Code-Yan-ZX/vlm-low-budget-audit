"""Freeze outcome-blind TextVQA/TextOCR metadata for the four-arm confirmation."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from runpy import run_path
import sys

from scripts.rres_auto_roi import data as literal
from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_merger_crossover import fresh_data as fresh
from scripts.rres_natural_readout import data as pilot
from scripts.rres_repair.common import read, save, sha, verify_freeze

OUTPUTS = pilot.ROOT / "Qwen_vl/outputs"
RUN = OUTPUTS / "rres_roi_readout/cpu_operational_confirm_candidates_20261202"
REFERENCE_GEOMETRY = OUTPUTS / "rres_roi_readout/cpu_operational_oracle_20261202/prepare.py"
REFERENCE_GEOMETRY_SHA = "27d55f4384f84e0fe20068b41363366b5996f05ae128fdb65cff6117b54f0939"
DESIGN = pilot.ROOT / "docs/rres_roi_operational_confirm_design_20261202.md"
FRESH_AUDIT = fresh.RUN / "data/preparation_audit.json"
FRESH_AUDIT_SHA = "cec85f9c8af32718ee1bec3a76a473b26c8ced78af11590ed645a4fb52375446"
FIXED_ROSTERS = {
    pilot.RUN / "data/manifest.json": (128, "4012dcb40c5dca8735fad4a02342e90adde8ff51d0405e48339f76d7ffef00fa"),
    OUTPUTS / "rres_natural_boundary/run_20261202/data/manifest.json": (305, fresh.DEVELOPMENT_SHA256),
    fresh.RUN / "data/manifest.json": (240, "1b783b3fb72ab738732ccaf1c288ce359b1d6a82af853aa84c6f484ad6aa87dc"),
}
BANDS = {"h00_06": (0, 6), "h06_09": (6, 9), "h09_12": (9, 12), "h12_24": (12, 24), "h24_64": (24, 64)}
TARGETS = dict(zip(BANDS, (4, 12, 20, 60, 64), strict=True))
SALT = "rres-operational-confirm-20261202"
MIN_VOTES = 6


def digest(value):
    return sha256(f"{SALT}/{value}".encode()).hexdigest()


def metadata_paths():
    if sha(FRESH_AUDIT) != FRESH_AUDIT_SHA:
        raise ValueError("Prior held-out preparation receipt has changed")
    archived = read(FRESH_AUDIT)["historical_exposures"]["supplement"]["rosters"]
    candidates = {Path(path) for path in archived}
    for pattern in ("*manifest*.json", "panel.json", "*roster*.json", "items.json"):
        candidates.update(OUTPUTS.rglob(pattern))
    return sorted(path for path in candidates
                  if not any(part.startswith(("cpu_operational_confirm", "operational_confirm")) for part in path.parts))


def index_row(registry, row, question_parent, label):
    for key in pilot.PARENT_FIELDS:
        if parent := pilot.raw_parent(row.get(key, "")):
            registry.parents.add(parent)
    for key in ("id", "item_id", "question_id"):
        match = pilot.TRAIN_ID.search(str(row.get(key, "")))
        if match and (parent := question_parent.get(int(match[1]))):
            registry.parents.add(parent)
    registry.encoded.update(value for key in pilot.BYTE_KEYS if isinstance(value := row.get(key), str))
    registry.pixels.update(value for key in (*pilot.PIXEL_KEYS, "source_raster_sha256")
                           if isinstance(value := row.get(key), str))
    raw = row.get("raw")
    raw = raw if isinstance(raw, dict) else {}
    if isinstance(raw.get("sha256"), str):
        registry.encoded.add(raw["sha256"])
    dhash = row.get("source_dhash64", row.get("dhash64"))
    size = row.get("original_wh") or row.get("source_wh") or row.get("image_size") or raw.get("wh")
    if dhash and size and len(size) == 2:
        registry.near.add(dhash, size, label)


def exclusion_registry(groups):
    """Build the roster and archived fingerprints without opening source images."""
    question_parent = {row["question_id"]: parent for parent, rows in groups.items() for row in rows}
    registry, history = pilot.historical_registry()
    axis, axis_witness = pilot.checked_roster(pilot.AXIS_CONFIRM, 2048)
    pilot.extend_registry(registry, axis, axis_witness["manifest"])
    history["recent_rosters"]["rres_axis_confirm"] = axis_witness

    seen, fixed = set(), {}
    for path, (size, pin) in FIXED_ROSTERS.items():
        actual_pin = sha(path)
        rows = read(path)["items"]
        if (actual_pin != pin or len(rows) != size
                or len({row["source_image_id"] for row in rows}) != size):
            raise ValueError(f"Frozen exclusion roster changed: {path}")
        for row in rows:
            qid = int(row["id"].removeprefix("TextVQA_TRAIN_"))
            if question_parent.get(qid) != row["source_image_id"]:
                raise ValueError(f"Question no longer maps to its frozen parent: {row['id']}")
            index_row(registry, row, question_parent, f"{path}#{row['id']}")
        seen.add(actual_pin)
        fixed[str(path)] = {"parents": size, "sha256": actual_pin}
    supplemental = {}
    unavailable = []
    for path in metadata_paths():
        if not path.is_file():
            unavailable.append(str(path))
            continue
        pin = sha(path)
        if pin in seen:
            continue
        seen.add(pin)
        rows = 0
        for row in pilot.identity_rows(read(path)):
            index_row(registry, row, question_parent, f"{path}#{row.get('id', rows)}")
            rows += 1
        supplemental[str(path)] = {"sha256": pin, "identity_rows": rows}
    history.update({"mandatory_exclusions": fixed, "supplemental_metadata": supplemental,
                    "unavailable_previous_metadata": unavailable, "registry_counts": registry.snapshot_counts()})
    return registry, history


def load_metadata():
    sys.path.insert(0, str(pilot.UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    for path in (pilot.OCR, pilot.TRAIN_PIN):
        if sha(path) != pilot.PINS[path]:
            raise ValueError(f"Pinned metadata changed: {path}")
    shards = sorted(pilot.TEXT.glob("train-*.parquet"))
    shard_pins = {record["path"]: record["sha256"] for record in read(pilot.TRAIN_PIN)["source_shards"]}
    if len(shards) != 20 or {str(path) for path in shards} != shard_pins.keys():
        raise ValueError("Expected the 20 pinned TextVQA TRAIN Parquet shards")
    # Only the named question and geometry columns are consumed here.
    return smart_resize, pilot.text_candidates(shards), shard_pins, read(pilot.OCR)


def candidate(row, field, geometry, height, band, context, dims):
    slack, distortion, _, rows, cols = context
    box = field["known_roi"]
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) / 8, (y1 - y0) / 8
    _, native_h, native_w = geometry["A_grid"]
    crop = [max(0, x0 - dx), max(0, y0 - dy), min(1, x1 + dx), min(1, y1 + dy)]
    parent = row["image_id"]
    return {**row, "id": f"TextVQA_TRAIN_{row['question_id']}", "dataset": "TextVQA_TRAIN",
            "parent": f"TextVQA:image:{parent}", "source_image_id": parent, "source_wh": dims,
            "prompt": row["question"] + pilot.PROMPT_SUFFIX,
            "gold": field["gold_text"], "matched_answer": field["matched_answer"], "matched_votes": field["matched_votes"],
            "ocr_annotation_id": field["ocr_annotation_id"], "ocr_bbox_xywh": field["ocr_bbox_xywh"],
            "ocr_polygon_xy": field["ocr_polygon_xy"], "bbox_normalized_xyxy": box,
            "bbox_native": [x0 * 14 * native_w, y0 * 14 * native_h, x1 * 14 * native_w, y1 * 14 * native_h],
            "glyph_height_native": height, "height_band": band,
            "stratum": "small" if height < 12 else "shoulder" if height < 24 else "guard",
            "topic_upsampled": question_hints(row["question"])["text_readout"],
            "geometry": geometry, "context_grid_hw": [rows, cols], "context_slack": slack,
            "context_aspect_distortion": distortion, "crop_normalized_xyxy": crop,
            "selection_sha256": digest(f"parent/{band}/{parent}")}


def collect(groups, registry, resize, ocr, context_grid):
    eligible = {band: [] for band in BANDS}
    rejected = Counter()
    for parent, questions in groups.items():
        if registry.reason(parent):
            rejected["prior_parent"] += 1
            continue
        if not (annotation_ids := ocr["imgToAnns"].get(parent)):
            rejected["no_textocr"] += 1
            continue
        dims = [ocr["imgs"][parent][axis] for axis in ("width", "height")]
        if min(dims) < 56:
            rejected["invalid_dimensions"] += 1
            continue
        geometry = pilot.geometry_fields(resize, dims)
        _, h, w = geometry["A_grid"]
        _, high_h, high_w = geometry["C_grid"]
        context = context_grid(geometry["A_grid"])
        if context is None or high_h * high_w <= h * w:
            rejected["grid_infeasible"] += 1
            continue
        annotations = [ocr["anns"][key] for key in annotation_ids]
        matched = []
        for row in questions:
            if [row["image_width"], row["image_height"]] != dims:
                rejected["frame_metadata_disagrees"] += 1
            elif field := literal.question_candidate(row, annotations, dims, rejected):
                matched.append((row, field))
        if not matched:
            continue
        row, field = min(matched, key=lambda item: digest(f"{parent}/{item[0]['question_id']}"))
        height = field["ocr_bbox_xywh"][3] * 14 * h / dims[1]
        for band, (lower, upper) in BANDS.items():
            if lower <= height < upper:
                eligible[band].append(candidate(row, field, geometry, height, band, context, dims))
                break
        else:
            rejected["outside_frozen_height_bands"] += 1
    return eligible, dict(rejected)


def main(out):
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f"Preserving previously frozen candidate path: {out}")
    if sha(REFERENCE_GEOMETRY) != REFERENCE_GEOMETRY_SHA:
        raise ValueError("Pilot context-grid source changed")
    context_grid = run_path(str(REFERENCE_GEOMETRY))["context_grid"]
    resize, groups, shard_pins, ocr = load_metadata()
    registry, history = exclusion_registry(groups)
    previous_min_votes = literal.MIN_VOTES
    literal.MIN_VOTES = MIN_VOTES
    try:
        eligible, rejected = collect(groups, registry, resize, ocr, context_grid)
    finally:
        literal.MIN_VOTES = previous_min_votes
    counts = {band: len(rows) for band, rows in eligible.items()}
    items = []
    for band, rows in eligible.items():
        ordered = sorted(rows, key=lambda row: (row["selection_sha256"], row["id"]))
        items.extend({**row, "selection_rank": rank} for rank, row in enumerate(ordered, 1))
    if len({row["source_image_id"] for row in items}) != len(items) or any(
            row["matched_votes"] < MIN_VOTES or registry.reason(row["source_image_id"]) for row in items):
        raise ValueError("Candidate identity or official-vote check failed")
    shortages = {band: TARGETS[band] - count for band, count in counts.items() if count < TARGETS[band]}
    locator_path = Path(sys.modules[question_hints.__module__].__file__).resolve()
    manifest = {"schema": 1, "study_kind": "operational_oracle_independent_candidates",
                "design": {"path": str(DESIGN), "sha256": sha(DESIGN)}, "rank_salt": SALT,
                "minimum_official_votes": MIN_VOTES, "targets_by_band": TARGETS,
                "available_by_band": counts, "height_bands_native_pixels_half_open": BANDS,
                "candidate_shortages": shortages, "topic_rule": {"path": str(locator_path), "sha256": sha(locator_path)},
                "selection": {"parent_rule": "one fixed question before assigning height band",
                              "rank_rule": "SHA256 salt/parent/BAND/official-image-id, ascending within band",
                              "frozen_reserves": "all eligible rows, fill quotas in rank order after raster and blind match review",
                              "model_outputs_accessed": False, "source_image_bodies_accessed": False},
                "items": items}
    out.mkdir(parents=True, exist_ok=False)
    manifest_path, audit_path = out / "manifest.json", out / "metadata_audit.json"
    save(manifest_path, manifest)
    save(audit_path, {"source_train_shards": shard_pins, "parquet_metadata_only": True,
                      "annotation_pins": {str(path): pilot.PINS[path] for path in (pilot.OCR, pilot.TRAIN_PIN)},
                      "excluded_history": history, "metadata_rejected": rejected, "counts_by_band": counts,
                      "topic_upsampled_counts": dict(Counter(row["height_band"] for row in items if row["topic_upsampled"])),
                      "next_checks": ["exact and near-repeat raster registry", "blinded original-question-to-box validation"]})
    paths = {manifest_path, audit_path, Path(__file__).resolve(), REFERENCE_GEOMETRY, locator_path,
             Path(literal.__file__), pilot.OCR, pilot.TRAIN_PIN, FRESH_AUDIT, *FIXED_ROSTERS}
    save(out / "freeze.json", {"schema": 1, "files": [
        {"path": str(path.resolve()), "sha256": sha(path), "size": path.stat().st_size}
        for path in sorted(paths)]})
    freeze_sha = verify_freeze(out)
    save(out / "stage.json", {"stage": "candidates_frozen" if not shortages else "metadata_shortage",
                             "manifest_sha256": sha(manifest_path), "freeze_sha256": freeze_sha,
                             "candidate_counts": counts, "candidate_shortages": shortages, "gpu_requests": 0})
    print(counts, shortages, manifest_path, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RUN)
    main(parser.parse_args().out_dir)
