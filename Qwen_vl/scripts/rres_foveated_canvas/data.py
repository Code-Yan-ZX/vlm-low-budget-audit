"""Prepare the frozen paired field boxes and raster witnesses on CPU."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3

from PIL import Image

from scripts.rres_repair.common import MAX_PIXELS, MIN_PIXELS, ROOT, read, save, sha


OUTPUTS = ROOT / "Qwen_vl/outputs"
RUN = OUTPUTS / "rres_foveated_canvas/run_20261126"
PRIOR = OUTPUTS / "rres_late_relocalization/run_20261124"
PINS = {
    "freeze.json": "f7b3ff9c90ce8b91c2090aa599060013393ff82b5469138beb325924f78a23e9",
    "panel.json": "7479b742c8503e1ea844ca84ef7192c84206967af2105b79f239f0c1cf649100",
    "requests.sqlite": "d4253b3884dba856dbcc086468c28f45d1d655fc42ba6f0fee9ffa31bba32002",
    "status.json": "fe74bb84160140d309fc0ea4e10762fdad51a966cdc906a0d7b18a45ca15e9f4",
}
STRATA = {"visible_error": 19, "protection": 11}


def geometry_fields(resize, source_wh):
    width, height = source_wh
    native_h, native_w = resize(height, width, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    # Retain the R-res and +18% historical order of requested-area rounding.
    a_cells = math.ceil(0.2 * (native_h * native_w // 784))
    c_cells = math.ceil(1.18 * a_cells)
    result = {}
    for arm, cells in (("A", a_cells), ("C", c_cells)):
        pixels = cells * 784
        grid_h, grid_w = resize(height, width, factor=28, min_pixels=pixels, max_pixels=pixels)
        result.update({f"{arm}_grid": [1, grid_h // 14, grid_w // 14], f"{arm}_pixels": pixels})
    return result


def roi(box, height, width):
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Region is outside the frozen token canvas: {box}")
    return [x0 / width, y0 / height, x1 / width, y1 / height]


def region_fields(row, height, width):
    x0, y0, x1, y1 = row["target_grid_box"]
    cx0, cy0, cx1, cy1 = row["control_grid_box"]
    shape = (x1 - x0, y1 - y0)
    overlap = x0 < cx1 and cx0 < x1 and y0 < cy1 and cy0 < y1
    if overlap or shape != (cx1 - cx0, cy1 - cy0):
        raise ValueError(f"Target/control must be disjoint and equal-shape: {row['id']}")
    fields = {}
    for arm in ("target", "control"):
        box = row[f"{arm}_grid_box"]
        left, top, right, bottom = box
        slots = [y * width + x for y in range(top, bottom) for x in range(left, right)]
        if slots != row[f"{arm}_slots"]:
            raise ValueError(f"Historical {arm} rectangle differs from its slot witness for {row['id']}")
        fields.update({f"{arm}_grid_box": box, f"{arm}_roi": roi(box, height, width)})
    return fields, shape


def prior_stock():
    ledger = PRIOR / "requests.sqlite"
    wal = ledger.with_name(ledger.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Historical SQLite WAL is nonempty")
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        raw = db.execute(
            "SELECT record_id, id, payload_json FROM records "
            "WHERE kind='qa' AND arm='rres20' AND repeat=0 AND cap=64"
        ).fetchall()
    if len(raw) != sum(STRATA.values()):
        raise ValueError("Historical stock ledger does not have one natural answer per case")
    return {uid: (record_id, json.loads(payload), sha256(payload.encode()).hexdigest())
            for record_id, uid, payload in raw}


def check_case(row, stock, frozen):
    from qwen_vl_utils import fetch_image, smart_resize

    uid = row["id"]
    path = Path(row["image_path"])
    prior_raster = Path(row["rres_image"])
    dependencies = {str(source): sha(source) for source in (path, prior_raster)}
    if (dependencies[str(path)] != row["source_image_sha256"]
            or any(frozen.get(name) != digest for name, digest in dependencies.items())):
        raise ValueError(f"Historical image byte hash changed for {uid}")
    with Image.open(path) as source:
        source_wh = list(source.size)
    geometry = geometry_fields(smart_resize, source_wh)
    _, h, w = geometry["A_grid"]
    regions, shape = region_fields(row, h // 2, w // 2)
    views = {}
    for arm in ("A", "C"):
        pixels = geometry[f"{arm}_pixels"]
        image = fetch_image({"type": "image", "image": path.as_uri(),
                             "min_pixels": pixels, "max_pixels": pixels})
        _, grid_h, grid_w = geometry[f"{arm}_grid"]
        if image.mode != "RGB" or image.size != (grid_w * 14, grid_h * 14):
            raise ValueError(f"Raster dimensions do not match the native processor for {uid}/{arm}")
        views[arm] = sha256(image.tobytes()).hexdigest()
    record_id, witness, payload_sha = stock
    with Image.open(prior_raster) as raster:
        prior_rgb_sha = sha256(raster.tobytes()).hexdigest()
    k = h * w // 4
    if (geometry["A_pixels"] != row["min_pixels"] or row["min_pixels"] != row["max_pixels"]
            or [geometry["A_grid"]] != row["image_grid_thw"] or views["A"] != row["rres_rgb_sha256"]
            or views["A"] != prior_rgb_sha or k != row["visual_tokens"]
            or witness["status"] != "complete" or witness["truncated"] or not witness["stopped_on_eos"]
            or witness["force_length"] or witness["text"] != row["baseline_answer"]
            or witness["output_token_ids"] != row["baseline_output_token_ids"]
            or witness["prompt"] != row["prompt"] or witness["id"] != uid
            or witness["parent"] != row["parent"] or witness["image_path"] != str(path)
            or witness["input_ids_sha256"] != row["baseline_input_ids_sha256"]
            or witness["vision_rgb_sha256"] != views["A"] or witness["vision_forward_calls"] != 1
            or witness["image_grid_thw"] != [geometry["A_grid"]] or witness["actual_keep_tokens"] != k):
        raise ValueError(f"Historical native answer or vision interface disagrees for {uid}")
    if not row["gold_text"].strip() or len(row["answers"]) != 10:
        raise ValueError(f"Missing annotated field or consensus votes for {uid}")
    item = {name: row[name] for name in ("id", "parent", "dataset", "image_path", "question", "prompt", "stratum")}
    item.update(source_wh=source_wh, image_sha256=dependencies[str(path)], A_tokens=k,
                C_tokens=geometry["C_grid"][1] * geometry["C_grid"][2] // 4,
                input_ids_sha256=witness["input_ids_sha256"], expected_rgb_sha256=views,
                **geometry, **regions)
    target = {name: row[name] for name in ("gold_text", "control_text", "answers", "baseline_answer",
                                         "baseline_output_token_ids", "baseline_score", "target_box",
                                         "control_box", "provenance", "intended_control_grid_box")}
    target.update(historical_prompt=witness["prompt"], historical_rendered_prompt=witness["rendered_prompt"],
                  historical_input_ids_sha256=witness["input_ids_sha256"],
                  historical_stock_ledger=str(PRIOR / "requests.sqlite"),
                  historical_stock_record_id=record_id, historical_stock_payload_sha256=payload_sha)
    return item, target, dependencies, shape


def prepare(run=RUN):
    run = Path(run).resolve()
    paths = {str(PRIOR / name): digest for name, digest in PINS.items()}
    if any(sha(path) != digest for path, digest in paths.items()):
        raise ValueError("Pinned historical panel, provenance, or baseline ledger changed")
    status = read(PRIOR / "status.json")
    if status["stage"] != "inference_complete" or status["exit_code"] != 0 or status["interrupted_arms"]:
        raise ValueError("Historical run did not complete")
    panel = read(PRIOR / "panel.json")
    frozen = {row["path"]: row.get("sha256") for row in read(PRIOR / "freeze.json")["files"]}
    raw = prior_stock()
    items, targets, shapes, areas = [], {}, Counter(), []
    if {row["id"] for row in panel["items"]} != raw.keys():
        raise ValueError("The historical panel and stock ledger differ")
    for row in panel["items"]:
        item, target, dependencies, shape = check_case(row, raw[row["id"]], frozen)
        items.append(item)
        targets[item["id"]] = target
        paths.update(dependencies)
        shapes[f"{shape[0]}x{shape[1]}"] += 1
        areas.append(shape[0] * shape[1] / item["A_tokens"])
    strata = {item["id"]: item["stratum"] for item in items}
    if (Counter(strata.values()) != STRATA or len(items) != len(strata)
            or len({item["parent"] for item in items}) != len(items)):
        raise ValueError("Expected the historical 19/11 split on disjoint parents")
    for role, counts in (("gates", {"visible_error": 1, "protection": 1}),
                         ("timing", {"visible_error": 4, "protection": 4})):
        ids = panel[role]
        if len(set(ids)) != len(ids) or Counter(strata[uid] for uid in ids) != counts:
            raise ValueError(f"Invalid prior {role} roster")
    manifest = {"items": items, "gates": panel["gates"], "timing": panel["timing"],
                "strata": STRATA, "dependencies": paths}
    summary = {"passed": True, "stock_replay_matches": len(items), "strata": STRATA,
               "paired_roi_shape_counts": dict(shapes), "roi_area_fraction_range": [min(areas), max(areas)],
               "native_visual_tokens": dict(Counter(str(item["A_tokens"]) for item in items)),
               "uniform18_visual_tokens": dict(Counter(str(item["C_tokens"]) for item in items))}
    for name, payload in (("manifest.json", manifest), ("targets_private.json", {"targets": targets}),
                          ("cpu_data_audit.json", summary)):
        path = run / name
        if not path.exists():
            save(path, payload)
        elif read(path) != payload:
            raise ValueError(f"Existing prepared artifact differs: {path}")
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    print(json.dumps(prepare(parser.parse_args().run_dir), sort_keys=True))
