"""Materialize matched crops of unedited HierText fields on the stock low raster."""

from argparse import ArgumentParser
from pathlib import Path
import math
import re
import shutil
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.rres_natural_readout.worker import load_input
from scripts.rres_patch_alignment.worker import budget, rgb_sha
from scripts.rres_repair.common import read, save, sha, verify_freeze


PROMPT = "Transcribe the word in the image. Return only the word."
RECEIVERS = {16: 112, 64: 224}
COLORS = (127, 127, 127)
PAD = .125
WORD = re.compile(r"[A-Za-z0-9]{3,12}\Z")


def bbox(points):
    xs, ys = zip(*points, strict=True)
    return min(xs), min(ys), max(xs), max(ys)


def roi_for(box, wh):
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    if width <= 0 or height <= 0 or max(width / height, height / width) > 8:
        return None
    dw, dh = PAD * width, PAD * height
    padded = [x0 - dw, y0 - dh, x1 + dw, y1 + dh]
    if not (0 <= padded[0] < padded[2] <= wh[0] and 0 <= padded[1] < padded[3] <= wh[1]):
        return None
    return padded


def fixture_rows(previous, used):
    used_ids = {item["id"] for item in read(used)["items"]}
    reserve = []
    for row in read(previous)["items"]:
        if row["id"] in used_ids or not WORD.fullmatch(row["word"]):
            continue
        top = bbox(row["word_polygon_source"])
        rectangle = roi_for(top, row["raw"]["wh"])
        if rectangle is None:
            continue
        w, h = row["raw"]["wh"]
        reserve.append({**row, "word_bbox_source_xyxy": top, "roi_source_normalized_xyxy":
                        [rectangle[0]/w, rectangle[1]/h, rectangle[2]/w, rectangle[3]/h],
                        "stratum": "preflight"})
        if len(reserve) == 4:
            return reserve
    raise ValueError("Expected four reserved fixture words with valid crop geometry")


def box_on_raster(normalized, wh):
    return tuple(x * wh[i % 2] for i, x in enumerate(normalized))


def output_layout(normalized, source_wh):
    x0, y0, x1, y1 = box_on_raster(normalized, source_wh)
    extents = [x1 - x0, y1 - y0]
    inner = tuple(max(1, round(112 * length / max(extents))) for length in extents)
    return {k: {"canvas": n, "content_wh": [x * (n // 112) for x in inner],
                "offset_xy": [(112 - x) // 2 * (n // 112) for x in inner]}
            for k, n in RECEIVERS.items()}


def materialize(row, root, destination):
    raw, source = load_input(root, row["raw"], materialized=False)
    a, native = load_input(root, row["views"]["native"], materialized=True)
    grid, tokens, area = budget(a)
    if (tokens != 247 or area != 193648 or a["grid"] != grid or a["requested_pixels"] != 200704
            or rgb_sha(source.resize(native.size, Image.Resampling.BICUBIC)) != a["rgb_sha256"]):
        raise ValueError(f"The stock whole-image low raster did not replay: {row['id']}")
    normalized = row["roi_source_normalized_xyxy"]
    box = row["word_bbox_source_xyxy"]
    expected = roi_for(box, source.size)
    actual = box_on_raster(normalized, source.size)
    if (expected is None or len(normalized) != 4 or not all(math.isfinite(x) for x in normalized)
            or not all(math.isclose(x, y, abs_tol=1e-9) for x, y in zip(expected, actual, strict=True))
            or not WORD.fullmatch(row["word"])):
        raise ValueError(f"Invalid source annotation or physical crop: {row['id']}")
    measured = (box[3] - box[1]) * native.height / source.height
    if not math.isclose(measured, row["word_bbox_height_native"], abs_tol=1e-7):
        raise ValueError(f"Projected word height differs from the frozen geometry: {row['id']}")
    out = destination / "images" / row["id"]
    out.mkdir(parents=True)
    layout = output_layout(normalized, source.size)
    views = {}
    for k, side in RECEIVERS.items():
        for label, raster in (("low", native), ("source", source)):
            name = f"{label}{k}"
            region = box_on_raster(normalized, raster.size)
            crop = raster.resize(tuple(layout[k]["content_wh"]), Image.Resampling.BICUBIC, box=region)
            canvas = Image.new("RGB", (side, side), COLORS)
            canvas.paste(crop, tuple(layout[k]["offset_xy"]))
            path = out / f"{name}.png"
            canvas.save(path)
            views[name] = {"path": str(path.relative_to(destination)), "wh": [side, side], "grid": [1, side//14, side//14],
                           "requested_pixels": side**2, "sha256": sha(path), "rgb_sha256": rgb_sha(canvas),
                           "source_box_xyxy": list(region)}
    return ({"id": row["id"], "parent": row["parent"], "word": row["word"], "prompt": PROMPT,
             "native_height": measured, "stratum": row["stratum"], "roi_normalized_xyxy": normalized,
             "source_bbox_xyxy": box, "indices_zero_based": row["indices_zero_based"], "views": views,
             "letterbox": layout, "original_source_wh": list(source.size), "source_path": str(raw["path"]),
             "source_sha256": raw["sha256"], "whole_low_path": str(a["path"]), "whole_low_sha256": a["sha256"],
             "whole_low_grid": grid}, (raw["path"], a["path"]))


def build(source, previous, marked, output):
    if output.exists():
        raise FileExistsError(f"Preserving {output}")
    upstream = [previous, marked] + ([source] if source else [])
    for path in upstream:
        verify_freeze(path.parent)
    main = read(source)["items"] if source else []
    fixtures = fixture_rows(previous, marked)
    if len({row["parent"] for row in main + fixtures}) != len(main) + len(fixtures) or len(main) > 64:
        raise ValueError("Formal and fixture parents must be unique and disjoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".roi-", dir=output.parent) as temporary:
        stage = Path(temporary)
        path_inputs = set(upstream + [path.parent / "freeze.json" for path in upstream])
        rendered = {}
        for key, provenance, rows in (("items", source, main), ("fixtures", previous, fixtures)):
            rendered[key] = []
            for row in rows:
                item, files = materialize(row, provenance.parent, stage)
                rendered[key].append(item)
                path_inputs.update(files)
        save(stage / "manifest.json", {"schema": 1, "dataset": "HierText validation", "selection_frozen_before_model": True,
                                       **rendered, "geometry": {"padding_fraction_each_side": PAD, "letterbox_rgb": COLORS},
                                       "source_panel": str(source) if source else None})
        local = Path(shutil.copy2(Path(__file__).resolve(), stage / "prepare.py"))
        assert local.is_file()
        rows = [{"path": str(output / path.relative_to(stage)), "sha256": sha(path), "size": path.stat().st_size}
                for path in sorted(stage.rglob("*")) if path.is_file()]
        rows.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in sorted(path_inputs))
        save(stage / "freeze.json", {"files": rows})
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print(f"Frozen {len(main)} unedited formal photos and {len(fixtures)} disjoint fixture photos", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    for key in ("previous", "marked", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    build(args.source.resolve(strict=True) if args.source else None, args.previous.resolve(strict=True),
          args.marked.resolve(strict=True), args.output.resolve())
