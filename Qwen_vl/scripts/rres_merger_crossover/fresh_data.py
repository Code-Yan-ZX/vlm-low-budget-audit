"""Reserve the independent natural-photo crossover confirmation roster on CPU."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.rres_merger_crossover import transport
from scripts.rres_natural_boundary import data as boundary
from scripts.rres_natural_readout import data as pilot
from scripts.rres_repair.common import read, save, sha


RUN = pilot.ROOT / "Qwen_vl/outputs/rres_merger_crossover/fresh_candidates_20261202"
SALT = "crossover-natural-confirm-20261202"
DEVELOPMENT_SHA256 = "3d8feacb1b87969c338b5dd6ca63dc01222977aff1541267be0e73d30e035cd4"
BANDS = {"tiny": (0, 6), "small": (6, 12), "lower_shoulder": (12, 18),
         "upper_shoulder": (18, 24), "guard": (24, 64)}
LABELS = {"tiny": "small", "small": "small", "lower_shoulder": "shoulder", "upper_shoulder": "shoulder", "guard": "guard"}
EXPECTED = {"tiny": 3, "small": 12, "lower_shoulder": 87, "upper_shoulder": 74, "guard": 64}


def rank(purpose, key):
    return sha256(f"{SALT}/{purpose}/{key}".encode()).digest()


def development_exposure(registry, question_parent):
    manifest = (boundary.RUN / "data/manifest.json").resolve(strict=True)
    items = read(manifest)["items"]
    if (sha(manifest) != DEVELOPMENT_SHA256 or len(items) != 305
            or len({row["source_image_id"] for row in items}) != 305 or len({row["id"] for row in items}) != 305):
        raise ValueError("Expected the 305 frozen development parent and question IDs")
    for row in items:
        parent = row["source_image_id"]
        uid = int(row["id"].removeprefix("TextVQA_TRAIN_"))
        if question_parent.get(uid) != parent:
            raise ValueError(f"Development question no longer resolves to its frozen parent: {row['id']}")
        raw = row["raw"]
        registry.add(parent, {"image_sha256": raw["sha256"], "pixel_sha256": row["source_raster_sha256"],
                              "qwen_rgb_pixel_sha256": None, "dhash64": row["source_dhash64"], "image_size": raw["wh"]},
                     f"{manifest}#{row['id']}")
    return {"parents": 305, "manifest": str(manifest), "manifest_sha256": DEVELOPMENT_SHA256}


def metadata(groups, registry, resize):
    ocr = read(pilot.OCR)
    candidates = {band: [] for band in BANDS}
    rejected = Counter()
    for parent, questions in groups.items():
        if registry.reason(parent):
            rejected["previous_parent"] += 1
            continue
        if not (annotation_ids := ocr["imgToAnns"].get(parent)):
            rejected["no_textocr"] += 1
            continue
        image = ocr["imgs"][parent]
        dims = [image["width"], image["height"]]
        if min(dims) < 56:
            rejected["invalid_dimensions"] += 1
            continue
        annotations = [ocr["anns"][key] for key in annotation_ids]
        valid = []
        for row in questions:
            if dims != [row["image_width"], row["image_height"]]:
                rejected["frame_disagrees"] += 1
                continue
            if field := pilot.question_candidate(row, annotations, dims, rejected):
                valid.append((row, field))
        if not valid:
            continue
        geometry = pilot.geometry_fields(resize, dims)
        if not all(new > old for old, new in zip(geometry["A_grid"][1:], geometry["C_grid"][1:], strict=True)):
            rejected["actual_axis_not_strictly_larger"] += 1
            continue
        row, field = min(valid, key=lambda item: rank("question", f"{parent}/{item[0]['question_id']}"))
        height = field["ocr_bbox_xywh"][3] * 14 * geometry["A_grid"][1] / dims[1]
        for band, (lo, hi) in BANDS.items():
            if lo <= height < hi:
                candidates[band].append((row, field, geometry, height))
                break
        else:
            rejected["outside_height_bands"] += 1
    return candidates, dict(rejected)


def materialize(data, candidates, registry):
    items, selected, rejections = [], {}, {}
    for band, cases in candidates.items():
        cases.sort(key=lambda item: rank(f"parent/{band}", item[0]["image_id"]))
        if band == "guard":
            cases = cases[:128]
        misses = Counter()
        count = 0
        for start in range(0, len(cases), 140):
            segment = cases[start:start + 140]
            raw = {locator: record["image"]["bytes"] for locator, record in
                   pilot.source_values([case[0] for case in segment], ["image"])}
            for index, (row, field, geometry, height) in enumerate(segment, start + 1):
                payload = raw.pop((row["source_parquet"], row["source_row"]))
                try:
                    info = pilot.visual_identity(payload)
                except (OSError, ValueError, Image.DecompressionBombError):
                    misses["unreadable"] += 1
                    continue
                parent = row["image_id"]
                if reason := registry.reason(parent, info):
                    misses[reason] += 1
                    continue
                if not pilot.valid_frame(row, info):
                    misses["frame"] += 1
                    continue
                item = pilot.materialize(data, payload, info, row, field, geometry, height, LABELS[band])
                item.update(selection_band=band, selection_rank=index)
                items.append(item)
                registry.add(parent, info, f"reserved_crossover/{item['id']}")
                count += 1
                if band == "guard" and count == EXPECTED[band]:
                    break
            if band == "guard" and count == EXPECTED[band]:
                break
        selected[band] = count
        rejections[band] = dict(misses)
        print(f"{band}: {count} reserved, rejections {dict(misses)}", flush=True)
    if selected != EXPECTED:
        raise ValueError(f"Independent reservation supply changed after the audit: {selected} vs {EXPECTED}")
    if any(len({row[key] for row in items}) != len(items) for key in ("id", "parent", "source_raster_sha256")):
        raise ValueError("Reservation contains a duplicate question, parent or raster")
    return items, rejections


def prepare(run):
    run = run.resolve()
    if run.exists():
        raise FileExistsError(f"Preserving existing confirmation data: {run}")
    resize, shards, pins = pilot.prepare_inputs()
    groups = pilot.text_candidates(shards)
    question_parent = {row["question_id"]: parent for parent, rows in groups.items() for row in rows}
    registry, history = pilot.historical_registry()
    axis, axis_witness = pilot.checked_roster(pilot.AXIS_CONFIRM, 2048)
    pilot.extend_registry(registry, axis, axis_witness["manifest"])
    history["recent_rosters"]["rres_axis_confirm"] = axis_witness
    history["supplement"] = pilot.supplement_history(registry, history, question_parent)
    history["recent_rosters"]["natural_pilot_128"] = boundary.exclude_pilot(registry, question_parent)
    history["recent_rosters"]["natural_development_305"] = development_exposure(registry, question_parent)
    before = registry.snapshot_counts()
    candidates, rejected = metadata(groups, registry, resize)
    pre_raster = {key: len(cases) for key, cases in candidates.items()}
    print("Pre-raster independent band counts", pre_raster, flush=True)
    selection = {
        "salt": SALT, "bands_native_pixels_half_open": BANDS, "counts_by_band": EXPECTED,
        "counts": {"small": 15, "shoulder": 161, "guard": 64},
        "stratum_height_native_pixels_half_open": {"small": [0, 12], "shoulder": [12, 24], "guard": [24, 64]},
        "original_question": True, "minimum_official_votes": 8, "unique_human_word_match": True,
        "subset": "Every eligible parent below 24 pixels; first 64 eligible guard parents by fixed hash",
        "filters": "Both actual +18% raster axes strictly increase; no position cue or 3x3 validation",
        "predictions_used": False, "roster_role": "independent_confirmation_reserved",
    }
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run.parent, prefix=f".{run.name}-") as scratch:
        temporary = Path(scratch) / "prepared"
        data = temporary / "data"
        data.mkdir(parents=True)
        items, raster_rejected = materialize(data, candidates, registry)
        source = Path(__file__).resolve()
        manifest, geometry = data / "manifest.json", temporary / "geometry.json"
        save(data / "preparation_audit.json", {
            "selection": selection, "pre_raster_band_counts": pre_raster, "metadata_rejected": rejected,
            "raster_rejected": raster_rejected, "historical_exposures": history,
            "before": before, "after": registry.snapshot_counts(), "source_train_shards": pins,
            "annotation_sha256": {str(pilot.OCR): pilot.PINS[pilot.OCR], str(pilot.TRAIN_PIN): pilot.PINS[pilot.TRAIN_PIN]},
        })
        save(manifest, {"schema": 1, "items": items, "selection": selection,
                        "preparation_audit": "preparation_audit.json", "generator_source_sha256": sha(source)})
        transport.audit(manifest, geometry)
        save(temporary / "stage.json", {
            "stage": "reserved_for_confirmation", "parents": len(items), "gpu_requests": 0,
            "manifest": "data/manifest.json", "manifest_sha256": sha(manifest),
            "geometry": "geometry.json", "geometry_sha256": sha(geometry),
            "entry_condition": "The preceding development crossover must pass its registered gate before these questions enter model evaluation",
        })
        pinned = [{"path": str(run / path.relative_to(temporary)), "sha256": sha(path), "size": path.stat().st_size}
                  for path in sorted(temporary.rglob("*")) if path.is_file()]
        pinned.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
                      for path in (source, Path(pilot.__file__), Path(boundary.__file__), Path(transport.__file__)))
        save(temporary / "freeze.json", {"scope": "CPU confirmation reservation only", "files": pinned})
        if run.exists():
            raise FileExistsError(f"Preserving existing confirmation data: {run}")
        temporary.rename(run)
    return run / "data/manifest.json"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RUN)
    print(prepare(parser.parse_args().out_dir), flush=True)
