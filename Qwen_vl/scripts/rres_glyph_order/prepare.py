"""Freeze original HierText words and identical low-resolution inputs for the output-order pilot."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.rres_natural_readout import data as history
from scripts.rres_natural_roi.prepare import COLORS, box_on_raster, output_layout
from scripts.rres_repair.common import ROOT as ARCHIVE, UPSTREAM, read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
RUN = OUTPUTS / "rres_glyph_order/cpu_hiertext_order_20261203"
BOUNDARY = OUTPUTS / "rres_budget_boundary"
SEED = BOUNDARY / "cpu_hiertext_seed_20261202"
FORMAL = BOUNDARY / "cpu_hiertext_formal_20261202"
PREGATE = BOUNDARY / "cpu_hiertext_pregate_20261202"
FRESH = OUTPUTS / "rres_natural_roi/cpu_hiertext_fresh_20261202"
CONFIRM = OUTPUTS / "rres_roi_readout/cpu_confirm_fresh_20261202"
EXTERNAL = OUTPUTS / "rres_same_pixel_external/fresh_20261202/data/manifest.json"
ANNOTATIONS = SEED / "validation.jsonl.gz"
ANNOTATION_SHA = "ce7085d8bf24c2f13df852715c34494e6748cafcabb4bfc7a6e2bb320f58d23a"
SALT = "rres-hiertext-val-glyph-order-20261203-v1"
FILE_ID = re.compile(r"/(?:HierText_VALID_)?([a-f0-9]{16})(?:/raw)?\.(?:jpg|jpeg)$", re.I)
WORD = re.compile(r"[A-Za-z0-9]{5,12}\Z")
BANDS = {"4_7": (4, 7), "7_12": (7, 12), "8_14_gate": (8, 14)}
QUOTAS = {"4_7": 16, "7_12": 16, "8_14_gate": 4}
PIXELS = 200704


def load_source(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rank(key):
    return sha256(f"{SALT}/{key}".encode()).hexdigest()


def local_named_parents(official):
    paths = subprocess.run(["rg", "--files", "--hidden", "--no-ignore", str(ROOT.parents[1]),
                            "-g", "*.jpg", "-g", "*.jpeg"], check=True, capture_output=True, text=True).stdout.splitlines()
    identities, owners = set(), Counter()
    for path in paths:
        match = FILE_ID.search(path)
        if match and match[1].lower() in official:
            identities.add(match[1].lower())
            owner = Path(path).relative_to(ROOT.parents[1]).parts[:4]
            owners["/".join(owner)] += 1
    return identities, owners


def historical(physical, official):
    registry, previous = history.historical_registry()
    axis, receipt = history.checked_roster(history.AXIS_CONFIRM, 2048)
    history.extend_registry(registry, axis, receipt["manifest"])
    before = registry.snapshot_counts()
    manifests = [p / "manifest.json" for p in (PREGATE, FORMAL, FRESH, CONFIRM)] + [EXTERNAL]
    all_native = set()
    inputs = {ANNOTATIONS, SEED / "manifest.json", SEED / "freeze.json", Path(physical.__file__)}
    for path in manifests:
        folder = path.parent.parent if path == EXTERNAL else path.parent
        verify_freeze(folder)
        items = read(path)["items"]
        physical.register_manifest(registry, path, items)
        all_native.update(row["views"]["native"]["rgb_sha256"] for row in items)
        inputs.update((path, folder / "freeze.json"))
    for value in (*previous["earlier_rosters"].values(), *previous["recent_rosters"].values(), receipt):
        if isinstance(value, dict):
            inputs.update(Path(value[key]) for key in ("manifest", "freeze") if key in value and Path(value[key]).is_file())
    inputs.update(Path(path) for path in previous["earlier_exposure_index"])
    names, owners = local_named_parents(official)
    seed = {row["image_id"] for row in read(SEED / "manifest.json")["items"]}
    ids = (registry.parents & official) | names | seed
    audit = {"earlier_reference_rosters": previous, "axis_exposure": receipt, "identity_counts_before_hiertext": before,
             "physical_history_manifests": [str(path) for path in manifests], "locally_named_official_parents": len(names),
             "locally_named_jpeg_sources": dict(owners), "previous_reserved_parents": len(seed),
             "distinct_official_parent_ids_excluded": len(ids),
             "local_source_policy": "Matching originals found by official filename occur in previous study or overlapping dataset directories. Exclude them conservatively before sampling; fetch only frozen, otherwise-unavailable candidates from the publisher."}
    return registry, all_native, ids, inputs, audit


def candidates(official, previous, resize, excluded):
    previous.SALT, previous.WORD = SALT, WORD
    groups = {band: [] for band in BANDS}
    rejects, word_rejects = Counter(), Counter()
    for source_id, page in official.items():
        if source_id in excluded:
            continue
        width, height = page["image_width"], page["image_height"]
        nh, nw = resize(height, width, factor=28, min_pixels=PIXELS, max_pixels=PIXELS)
        if (nw, nh) not in ((532, 364), (364, 532)):
            rejects["not_in_fixed_247_token_raster"] += 1
            continue
        # A single eligible official word per parent is selected before the parent hash order.
        for role, bands in (("formal", {key: BANDS[key] for key in ("4_7", "7_12")}), ("gate", {"8_14_gate": BANDS["8_14_gate"]})):
            previous.BINS = bands
            fields = previous.choose_word(page, (nw, nh), word_rejects)
            if not fields:
                continue
            native_box = fields["word_bbox_native_xyxy"]
            if (native_box[2] - native_box[0]) / len(fields["word"]) < 1.5:
                rejects["below_1_5_native_pixels_per_character"] += 1
                continue
            band = fields["stratum"]
            fields.update(role=role, id=f"HierText_VALID_{source_id}", parent=f"HierText:image:{source_id}",
                          image_id=source_id, source_image_id=source_id, source_wh=[width, height],
                          actual_wh=[nw, nh], grid_thw=[1, nh // 14, nw // 14], visual_k=247,
                          requested_pixels=PIXELS, image_url=f"https://open-images-dataset.s3.amazonaws.com/ocr/validation/{source_id}.jpg",
                          parent_rank=rank(f"{band}/{source_id}"))
            groups[band].append(fields)
    for band, rows in groups.items():
        rows.sort(key=lambda row: row["parent_rank"])
        if len(rows) < QUOTAS[band]:
            raise ValueError(f"The eligible official metadata only supplies {len(rows)} candidates in {band}")
    return groups, rejects, word_rejects


def publish(stage, row, raster, identity, rgb_digest, download):
    directory = Path("images") / row["id"]
    (stage / directory).mkdir(parents=True)
    orig = directory / "raw.jpg"
    (stage / orig).write_bytes(download["payload"])
    norm = row["roi_source_normalized_xyxy"]
    layout = output_layout(norm, tuple(row["source_wh"]))[16]
    low_box = box_on_raster(norm, raster.size)
    pixels = raster.resize(tuple(layout["content_wh"]), Image.Resampling.BICUBIC, box=low_box)
    canvas = Image.new("RGB", (112, 112), COLORS)
    canvas.paste(pixels, tuple(layout["offset_xy"]))
    path = directory / "low16.png"
    canvas.save(stage / path)
    view = {"path": str(path), "wh": [112, 112], "grid": [1, 8, 8], "requested_pixels": 12544,
            "sha256": sha(stage / path), "rgb_sha256": sha256(canvas.tobytes()).hexdigest(), "source_box_xyxy": list(low_box)}
    return {**row, "native_height": row["native_height_px"], "roi_normalized_xyxy": norm,
            "source_bbox_xyxy": row["word_bbox_source_xyxy"], "views": {"low16": view}, "letterbox": {"16": layout},
            "source_raster_sha256": identity["pixel_sha256"], "source_dhash64": identity["dhash64"],
            "raw": {"path": str(orig), "wh": row["source_wh"], "sha256": identity["image_sha256"],
                    "rgb_sha256": rgb_digest, "http": download["headers"], "encoded_bytes": len(download["payload"]),
                    "official_etag_md5_match": True}, "whole_low_rgb_sha256": sha256(raster.tobytes()).hexdigest()}


def materialize(stage, groups, registry, known_native, physical, fetch_image):
    enrolled, rejected, retained = set(), [], {band: [] for band in BANDS}
    downloads = 0
    with ThreadPoolExecutor(max_workers=8) as readers:
        for band, rows in groups.items():
            rows = [row for row in rows if row["image_id"] not in enrolled]
            goal = QUOTAS[band]
            pending = {row["id"]: readers.submit(physical.fetch, row) for row in rows[:goal]}
            for row in rows[:goal + 8]:
                if len(retained[band]) == goal:
                    break
                job = pending.get(row["id"])
                received, failed = job.result() if job else physical.fetch(row)
                if failed:
                    rejected.append({"id": row["id"], "band": band, "reason": failed})
                    continue
                downloads += 1
                try:
                    raster, identity, digest = physical.inspect_raster(row, received["payload"], fetch_image)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    rejected.append({"id": row["id"], "band": band, "reason": str(error)})
                    continue
                known = registry.reason(row["image_id"], identity)
                native_sha = sha256(raster.tobytes()).hexdigest()
                if known or native_sha in known_native:
                    rejected.append({"id": row["id"], "band": band, "reason": known or "native_rgb_duplicate"})
                    continue
                item = publish(stage, row, raster, identity, digest, received)
                enrolled.add(row["image_id"])
                registry.add(row["image_id"], identity, item["id"])
                known_native.add(native_sha)
                retained[band].append(item)
            print(f"{band}: {len(retained[band])}/{goal} physical sources", flush=True)
    return retained, {"downloaded_complete_jpegs": downloads, "rejected": rejected}


def prepare(run):
    if run.exists():
        raise FileExistsError(run)
    import gzip
    import json

    if sha(ANNOTATIONS) != ANNOTATION_SHA:
        raise ValueError("The local publisher annotation release changed")
    physical = load_source(FORMAL / "prepare.py", "previous_hiertext_physical")
    previous = load_source(FRESH / "prepare.py", "previous_hiertext_geometry")
    with gzip.open(ANNOTATIONS, "rt", encoding="utf-8") as stream:
        official = {entry["image_id"]: entry for entry in json.load(stream)["annotations"]}
    if len(official) != 1724:
        raise ValueError("The author validation census changed")
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import fetch_image, smart_resize

    registry, known_native, excluded, sources, audit = historical(physical, set(official))
    groups, rejected, words = candidates(official, previous, smart_resize, excluded)
    group_sizes = {band: len(rows) for band, rows in groups.items()}
    print(f"Metadata pools: {group_sizes}; excluded official parents: {len(excluded)}", flush=True)
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".glyph-order-", dir=run.parent) as holding:
        stage = Path(holding) / "panel"
        stage.mkdir()
        candidates_path = stage / "metadata_candidates.json"
        save(candidates_path, {"salt": SALT, "bands": BANDS, "quotas": QUOTAS, "candidate_counts": group_sizes,
                               "excluded_official_ids": sorted(excluded), "candidates_by_stratum": groups,
                               "rejected_parents": dict(rejected), "rejected_words": dict(words), "model_outputs_read": 0})
        rows, physical_audit = materialize(stage, groups, registry, known_native, physical, fetch_image)
        formal, gate = [*rows["4_7"], *rows["7_12"]], rows["8_14_gate"]
        if len({row["parent"] for row in (*formal, *gate)}) != len(formal) + len(gate):
            raise ValueError("Formal and gate parents must be disjoint")
        complete = len(formal) == 32 and len(gate) == 4
        manifest = {"schema": 1, "dataset": "HierText validation", "split": "validation", "items": formal, "fixtures": gate,
                    "selection_frozen_before_model": True, "annotation_sha256": ANNOTATION_SHA,
                    "registered_counts": {"formal": 32, "gate": 4}, "visual_k": 16,
                    "geometry": {"letterbox_rgb": COLORS, "padding_fraction_each_side": .125, "fixed_source_resize_tokens": 247},
                    "metadata_candidates_sha256": sha(candidates_path), "model_requests": 0}
        save(stage / "manifest.json", manifest)
        save(stage / "preparation_audit.json", {**audit, **physical_audit, "selected_counts": {band: len(v) for band, v in rows.items()},
             "source_registry_after_enrollment": registry.snapshot_counts(), "read_model_outcomes": False, "ocr_calls": 0,
             "exposure_scope": "Project-known source, byte, decoded pixel, and perceptual identity checks. Unrecorded source use and checkpoint pretraining remain unknown."})
        save(stage / "status.json", {"stage": "cpu_prepared" if complete else "bounded_source_census_incomplete", "formal": len(formal),
                                     "gate": len(gate), "gpu_requests": 0, "training": False})
        notes = stage / "snapshot"
        notes.mkdir()
        for path in (Path(__file__), ROOT.parent / "docs/RESEARCH_CURRENT.md"):
            shutil.copy2(path, notes / path.name)
        sources.add(Path(previous.__file__))
        sources.add(Path(sys.modules[output_layout.__module__].__file__))
        files = [{"path": str(run / f.relative_to(stage)), "sha256": sha(f), "size": f.stat().st_size}
                 for f in sorted(stage.rglob("*")) if f.is_file()]
        files.extend({"path": str(f), "sha256": sha(f), "size": f.stat().st_size} for f in sorted(sources))
        save(stage / "freeze.json", {"files": files})
        stage.rename(run)
    digest = verify_freeze(run)
    print(f"{len(formal)} formal + {len(gate)} gate, freeze {digest}", flush=True)
    if not complete:
        raise RuntimeError("The bounded source pool could not supply the registered parent counts")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUN)
    prepare(parser.parse_args().out.resolve())
