"""Project reviewed R-res field boxes and freeze one experiment snapshot."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
from itertools import product
from math import ceil, floor
from pathlib import Path
import shutil

from PIL import Image

from scripts.hawk_full.analyze_full import DEFAULT_KIT, PINNED_SOURCES
from scripts.rres_breadth_20261124.prepare import SOURCES as BREADTH_SOURCES
from scripts.rres_repair.common import MAX_PIXELS, MIN_PIXELS, MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze

from .operator import ARMS, NATURAL_CAP, ODDS, TIMING_CAP, TIMING_REPEATS
from .worker import order


PACKAGE = Path("scripts/rres_late_relocalization")
PREREG = "docs/rres_late_relocalization_prereg_20261124.md"
NAVIGATION = (PREREG, "docs/RESEARCH_CURRENT.md", "AGENTS.md")
INPUT_FIELDS = ("id", "parent", "dataset", "image_path", "prompt", "rres_rgb_sha256",
                "image_grid_thw", "visual_tokens", "min_pixels", "max_pixels", "target_slots",
                "control_slots", "input_ids_sha256")


def grid_box(box, height, width):
    if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError(f"Expected a normalized, nonempty xyxy field box, got {box}")
    # Round near-integer boundaries before flooring/ceiling to avoid including
    # a cell which touches the field box only because of float roundoff.
    x0, y0, x1, y1 = (round(value * size, 10)
                      for value, size in zip(box, (width, height, width, height)))
    return floor(x0), floor(y0), ceil(x1), ceil(y1)


def spatial_slots(box, width):
    x0, y0, x1, y1 = box
    return [y * width + x for y, x in product(range(y0, y1), range(x0, x1))]


def matching_box(target, foil, height, width):
    x0, y0, x1, y1 = target
    w, h = x1 - x0, y1 - y0
    fx0, fy0, fx1, fy1 = foil
    candidates = []
    for y, x in product(range(height - h + 1), range(width - w + 1)):
        if x < x1 and x + w > x0 and y < y1 and y + h > y0:
            continue
        overlap = max(0, min(x + w, fx1) - max(x, fx0)) * max(0, min(y + h, fy1) - max(y, fy0))
        distance = (2 * x + w - fx0 - fx1) ** 2 + (2 * y + h - fy0 - fy1) ** 2
        candidates.append((-overlap, distance, y, x))
    if not candidates or min(candidates)[0] == 0:
        raise ValueError(f"No disjoint equal-shape rectangle covers the proposed foil: {target}, {foil}")
    negative_overlap, _, y, x = min(candidates)
    return (x, y, x + w, y + h), -negative_overlap


def qualify_case(row):
    uid = row["case_id"]
    item = row | {"id": uid, "image_path": str(Path(row["image"]).resolve()), "dataset": "text",
                  "input_ids_sha256": row["baseline_input_ids_sha256"]}
    item.setdefault("prompt", row["question"].rstrip() + "\nAnswer the question using a single word or phrase.")
    grid = row["image_grid_thw"]
    if len(grid) == 3:
        grid = [grid]
    (t, native_h, native_w), = grid
    height, width = native_h // 2, native_w // 2
    with Image.open(row["rres_image"]) as rgb:
        if (t != 1 or native_h % 2 or native_w % 2 or rgb.mode != "RGB"
                or rgb.size != (native_w * 14, native_h * 14)
                or hashlib.sha256(rgb.tobytes()).hexdigest() != row["rres_rgb_sha256"]
                or width * height != row["visual_tokens"]):
            raise ValueError(f"Reviewed raster and native token grid disagree for {uid}")
    target = grid_box(row["target_box"], height, width)
    foil = grid_box(row["control_box"], height, width)
    control, overlap = matching_box(target, foil, height, width)
    item.update(image_grid_thw=grid, target_grid_box=target, intended_control_grid_box=foil,
                control_grid_box=control, control_overlap_cells=overlap,
                target_slots=spatial_slots(target, width), control_slots=spatial_slots(control, width))
    if (len(item["target_slots"]) != len(item["control_slots"])
            or set(item["target_slots"]) & set(item["control_slots"])):
        raise ValueError(f"Regional weights must cover disjoint, equal-size fields for {uid}")
    if (not item["prompt"].strip() or not row["gold_text"].strip() or len(row["answers"]) != 10
            or row["stratum"] not in {"visible_error", "protection"}):
        raise ValueError(f"Invalid annotated case {uid}")
    return item


def snapshot_path(source, destination, frozen):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    frozen[destination] = sha(destination)


def preflight(rows):
    from qwen_vl_utils import process_vision_info, smart_resize

    checks = []
    for row in rows:
        path = Path(row["image_path"])
        with Image.open(path) as source:
            h, w = smart_resize(source.height, source.width, factor=28,
                                min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        pixels = ceil(0.2 * (h * w // 784)) * 784
        request = {"type": "image", "image": path.as_uri(), "min_pixels": pixels, "max_pixels": pixels}
        images, videos = process_vision_info([[{"role": "user", "content": [request]}]])
        rgb, = images
        rgb_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        if (videos or rgb.mode != "RGB" or pixels != row["min_pixels"] or pixels != row["max_pixels"]
                or [[1, rgb.height // 14, rgb.width // 14]] != row["image_grid_thw"]
                or rgb_sha != row["rres_rgb_sha256"]):
            raise ValueError(f"Historical and live native preprocessing differ for {row['id']}")
        checks.append({"id": row["id"], "rgb_sha256": rgb_sha, "raster_wh": list(rgb.size),
                       "k": row["visual_tokens"], "target_grid_box": row["target_grid_box"],
                       "control_grid_box": row["control_grid_box"], "matched_slots": len(row["target_slots"])})
    return checks


def prepare(source, run):
    run.mkdir(parents=True, exist_ok=True)
    if (run / "freeze.json").exists():
        return verify_freeze(run)
    rows = [qualify_case(row) for row in read(source)]
    counts = Counter(row["stratum"] for row in rows)
    if len({row["id"] for row in rows}) != len(rows) or len({row["parent"] for row in rows}) != len(rows):
        raise ValueError("The experiment requires one unique QA per parent image")
    save(run / "cpu_preflight.json", preflight(rows))
    error_ids = [row["id"] for row in rows if row["stratum"] == "visible_error"]
    protection_ids = [row["id"] for row in rows if row["stratum"] == "protection"]
    gates = [order(group, "gate")[0] for group in (error_ids, protection_ids)]
    timing = order(error_ids, "timing_error")[:4] + order(protection_ids, "timing_protection")[:4]
    settings = {"gates": gates, "timing": timing, "arms": ARMS, "strata": dict(counts),
                "natural_cap": NATURAL_CAP, "timing_cap": TIMING_CAP,
                "gate_cap": TIMING_CAP, "timing_repeats": TIMING_REPEATS, "odds_gain": ODDS}
    save(run / "panel.json", settings | {"items": rows})
    save(run / "inputs.json", settings | {"items": [
        {key: row[key] for key in INPUT_FIELDS if key in row} for row in rows]})
    frozen = {}
    snapshot = run / "snapshot"
    repo = ROOT / "Qwen_vl"
    local = BREADTH_SOURCES | {
        f"scripts/rres_breadth_20261124/{name}.py"
        for name in ("worker", "prepare", "decoder", "connector", "sfpruner", "audit", "report")
    } | {str(PACKAGE / name) for name in ("operator.py", "worker.py", "prepare.py", "analysis.py")}
    for name in sorted(local):
        snapshot_path(repo / name, snapshot / "Qwen_vl" / name, frozen)
    for name in NAVIGATION:
        snapshot_path(ROOT / name, snapshot / "navigation" / name, frozen)
    snapshot_path(source, snapshot / "navigation" / "reviewed_panel.json", frozen)
    runtime = UPSTREAM / ".runtime/python/transformers"
    runtime_paths = [runtime / "models/qwen2_5_vl/modeling_qwen2_5_vl.py", runtime / "generation/utils.py",
                     UPSTREAM / "src/hawk/pruning.py", UPSTREAM / "src/hawk/config.py"]
    metric_metadata = DEFAULT_KIT.parent / "ms_vlmeval-0.0.18.dist-info/METADATA"
    for path in [run / "panel.json", run / "inputs.json", run / "cpu_preflight.json", *runtime_paths, metric_metadata,
                 *(DEFAULT_KIT / name for name in PINNED_SOURCES),
                 *(Path(row[key]) for row in rows for key in ("image_path", "rres_image")),
                 *(path for path in MODEL.iterdir() if path.is_file() and path.suffix != ".safetensors")]:
        frozen[path] = sha(path)
    weights = sorted(MODEL.glob("*.safetensors"))
    if len(weights) != 5:
        raise ValueError(f"Unexpected number of base checkpoint shards: {len(weights)}")
    files = [{"path": str(path), "sha256": value} for path, value in sorted(frozen.items())]
    for path in weights:
        stat = path.stat()
        files.append({"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                      "verified_weight_stat": True})
    save(run / "freeze.json", {"files": files})
    return verify_freeze(run)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    print(prepare(args.source.resolve(), args.run.resolve()))
