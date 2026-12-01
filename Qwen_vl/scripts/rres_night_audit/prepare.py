"""Build masked original and stock-view packets from two completed TextVQA panels."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import sys
import textwrap

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from scripts.rres_repair.common import ROOT, UPSTREAM, save, sha as sha256


OUTPUTS = ROOT / "Qwen_vl/outputs"
RUN = OUTPUTS / "rres_night_audit/run_20261120"
PANELS = {
    "field": (OUTPUTS / "rres_field_readout/run_20261120_v3", "analysis_v2",
              "rres+local_hr+local_lr+ordinary_ocr", "uniform_106"),
    "routing": (OUTPUTS / "rres_resolution_routing/run_20261120", "analysis", "rres", "uniform"),
}
ACTIONS = ("rres", "uniform")
CONTROL_PER_PANEL, SHEET_ROWS, ORIGINAL_SIDE = 8, 3, 700
SALT = "rres-night-audit-20261120-v1"
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def order(domain, key):
    return hashlib.sha256(f"{SALT}|{domain}|{key}".encode("utf-8")).hexdigest()


def identity(path):
    return {"path": str(path), "sha256": sha256(path)}


def panel_rows(label, root, analysis, low_arm, high_arm):
    scores_path = root / analysis / "scores.jsonl"
    manifest_path = root / "data/manifest.json"
    target_path = root / "data/targets_private.json"
    image_audit_path = root / "data/preparation_audit.json"
    database = root / "requests.sqlite"
    if database.with_name(database.name + "-wal").stat().st_size:
        raise ValueError(f"Expected a closed stock request ledger: {database}")
    manifest = {r["id"]: r for r in read(manifest_path) if r["role"] == "confirm"}
    targets = read(target_path)
    image_audit = read(image_audit_path)["image_records"]
    with scores_path.open(encoding="utf-8") as handle:
        score_rows = {r["id"]: r for r in map(json.loads, handle) if r["role"] == "confirm"}
    if len(manifest) != 320 or set(manifest) != set(score_rows):
        raise ValueError(f"Unexpected confirm panel: {label}")

    delta = {uid: round(score_rows[uid]["scores"]["uniform"] - score_rows[uid]["scores"]["rres"], 10)
             for uid in manifest}
    changed = [uid for uid, value in delta.items() if value]
    ties = sorted((uid for uid, value in delta.items() if not value),
                  key=lambda uid: order("unchanged-control", f"{label}|{uid}"))
    selected = {*changed, *ties[:CONTROL_PER_PANEL]}
    stock = {}
    names = {low_arm: "rres", high_arm: "uniform"}
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for rowid, uid, arm, payload in db.execute(
            "SELECT record_id,id,arm,payload_json FROM records WHERE kind='qa' AND arm IN (?,?)",
            (low_arm, high_arm),
        ):
            if uid not in selected:
                continue
            native = json.loads(payload)["native"]
            action = names[arm]
            response = score_rows[uid]["predictions"][action]
            if (native["text"] != response or native["status"] != "complete" or native["truncated"]
                    or not all(native["runtime_integrity"].values())):
                raise ValueError(f"Database/source score disagreement: {label}/{uid}/{arm}")
            (time, height, width), = native["image_grid_thw"]
            if time != 1 or native["actual_keep_tokens"] != height * width // 4:
                raise ValueError(f"Non-stock image grid: {label}/{uid}/{arm}")
            item = manifest[uid]
            if (list(native["source_image_size"]) != item["source_wh"]
                    or Path(native["image_path"]).resolve() != Path(item["image_path"]).resolve()
                    or native["prompt"] != item["prompt"]):
                raise ValueError(f"Database/public manifest disagreement: {label}/{uid}/{arm}")
            key = (uid, action)
            if key in stock:
                raise ValueError(f"Duplicate stock result: {label}/{uid}/{action}")
            stock[key] = {
                "ledger": str(database), "record_id": rowid, "arm": arm, "variant": native["variant"],
                "image_grid_thw": native["image_grid_thw"], "visual_tokens": native["actual_keep_tokens"],
                "actual_wh": [width * 14, height * 14], "min_pixels": native["min_pixels"],
                "max_pixels": native["max_pixels"], "output_token_ids": native["output_token_ids"],
            }
    if len(stock) != len(selected) * len(ACTIONS):
        raise ValueError(f"Incomplete raw stock inputs: {label}")
    rows = []
    for uid in sorted(selected):
        item = manifest[uid]
        raw_votes = targets[uid]["answers"]
        if len(raw_votes) != 10 or item["parent"] != score_rows[uid]["parent"]:
            raise ValueError(f"Invalid scoring source: {label}/{uid}")
        records = {action: stock[uid, action] for action in ACTIONS}
        rows.append({
            "panel": label, "item_id": uid, "parent": item["parent"], "question": item["question"],
            "source_image_path": item["image_path"], "source_image_sha256": image_audit[uid]["image_sha256"],
            "source_wh": item["source_wh"], "answers": raw_votes,
            "scores": {a: score_rows[uid]["scores"][a] for a in ACTIONS},
            "predictions": {a: score_rows[uid]["predictions"][a] for a in ACTIONS},
            "delta_pp": delta[uid] * 100, "actual_wh": {a: records[a]["actual_wh"] for a in ACTIONS},
            "native_records": records,
        })
    return rows, [identity(p) for p in (scores_path, manifest_path, target_path, image_audit_path, database)]


class StockViews:
    """Exact runtime fetch and processor resize check without model weights."""

    def __init__(self):
        runtime = UPSTREAM / ".runtime/python"
        sys.path.insert(0, str(runtime))
        from qwen_vl_utils import vision_process
        from transformers.models.qwen2_vl import image_processing_qwen2_vl as processing

        self.fetch, self.to_rgb = vision_process.fetch_image, vision_process.to_rgb
        self.processing = processing
        self.config = self.source_config()
        self.evidence = [identity(Path(m.__file__).resolve()) for m in (vision_process, processing)]
        if any(runtime not in Path(row["path"]).parents for row in self.evidence):
            raise ValueError("Stock vision sources were imported from the wrong runtime")

    @staticmethod
    def source_config():
        values = []
        fields = ("min_pixels", "max_pixels", "size", "do_resize", "patch_size", "merge_size", "resample")
        for root, *_ in PANELS.values():
            processor = read(root / "runtime.json")["processor_config"]["image_processor"]
            values.append({key: processor[key] for key in fields})
        if values[0] != values[1]:
            raise ValueError("Paired stock runs use different processor resize settings")
        return values[0]

    def images(self, row):
        source = Path(row["source_image_path"])
        if sha256(source) != row["source_image_sha256"]:
            raise ValueError(f"Source image bytes changed: {source}")
        with Image.open(source) as opened:
            if list(opened.size) != row["source_wh"]:
                raise ValueError(f"Source dimensions changed: {source}")
            original = self.to_rgb(opened)
        original.thumbnail((ORIGINAL_SIDE, ORIGINAL_SIDE), Image.Resampling.LANCZOS)
        return {"original": original, **{
            action: self.view(source, row["native_records"][action]) for action in ACTIONS}}

    def view(self, source, request):
        image = self.fetch({"image": "file://" + str(source), "min_pixels": request["min_pixels"],
                            "max_pixels": request["max_pixels"]})
        if list(image.size) != request["actual_wh"] or image.mode != "RGB":
            raise ValueError(f"Stock fetch failed to recreate recorded grid: {source}")
        pixels = np.asarray(image)
        if self.config["do_resize"]:
            size = self.config["size"]
            after_hw = self.processing.smart_resize(image.height, image.width,
                                                     factor=self.config["patch_size"] * self.config["merge_size"],
                                                     min_pixels=size["shortest_edge"], max_pixels=size["longest_edge"])
            if tuple(after_hw) != (image.height, image.width):
                raise ValueError(f"Processor applies a second size change: {source}")
            after = self.processing.resize(pixels, size=after_hw, resample=self.config["resample"],
                                           input_data_format=self.processing.ChannelDimension.LAST)
            if not np.array_equal(pixels, after):
                raise ValueError(f"Processor changes same-size RGB pixels: {source}")
        return image


def save_png(path, image):
    stream = BytesIO()
    image.save(stream, format="PNG", compress_level=3)
    payload = stream.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Existing blinded image has different bytes: {path}")
        return
    with path.open("xb") as handle:
        handle.write(payload)


def build_images(run, rows, views):
    rows.sort(key=lambda row: order("masked-case-id", f"{row['panel']}|{row['item_id']}"))
    first = {row["item_id"] for row in sorted(rows, key=lambda row: order(
        "balanced-anonymous-sides", f"{row['panel']}|{row['item_id']}"))[:len(rows) // 2]}
    cases, links, sheets = [], {}, []
    for offset, row in enumerate(rows):
        case_id = f"V{offset + 1:03d}"
        sheet_no = offset // SHEET_ROWS + 1
        sheet_path = f"blind/sheets/sheet_{sheet_no:02d}.png"
        side_a, side_b = ACTIONS if row["item_id"] in first else tuple(reversed(ACTIONS))
        image_map = views.images(row)
        paths = {
            "original_path": f"blind/cases/{case_id}/original.png",
            "view_a_path": f"blind/cases/{case_id}/A.png",
            "view_b_path": f"blind/cases/{case_id}/B.png",
        }
        for key, action in zip(paths, ("original", side_a, side_b)):
            save_png(run / paths[key], image_map[action])
        cases.append({"case_id": case_id, "question": row["question"], **paths, "sheet": sheet_path})
        links[case_id] = {**row, "view_map": {"A": side_a, "B": side_b},
                          "packet_sha256": {key: sha256(run / p) for key, p in paths.items()}}
        if len(sheets) < sheet_no:
            sheets.append({"path": sheet_path, "case_ids": []})
        sheets[-1]["case_ids"].append(case_id)
    return cases, links, sheets


def make_sheet(run, sheet, cases):
    font = ImageFont.truetype(str(FONT), 22)
    heading = ImageFont.truetype(str(FONT), 19)
    margin, gap = 14, 12
    table = []
    for case_id in sheet["case_ids"]:
        case = cases[case_id]
        question = textwrap.wrap(case["question"], width=110) or [""]
        header = [case_id + "  " + question[0], *question[1:]]
        paths = [run / case[key] for key in ("original_path", "view_a_path", "view_b_path")]
        pictures = []
        for path in paths:
            with Image.open(path) as image:
                pictures.append(image.copy())
        table.append((header, pictures))
    original_width = max(image[0].width for _, image in table)
    view_width = max(im.width for _, images in table for im in images[1:])
    widths = (original_width, view_width, view_width)
    width = max(1000, sum(widths) + 2 * gap + 2 * margin)
    heights = [28 * len(header) + 32 + max(im.height for im in images) + gap for header, images in table]
    sheet_image = Image.new("RGB", (width, sum(heights) + 2 * margin), "#ffffff")
    draw = ImageDraw.Draw(sheet_image)
    y = margin
    for (header, images), height in zip(table, heights):
        draw.line((margin, y, width - margin, y), fill="#aaaeb5", width=1)
        for line in header:
            draw.text((margin, y + 4), line, font=font, fill="#171717")
            y += 28
        x = margin
        for label, space, picture in zip(("Original", "A", "B"), widths, images):
            draw.text((x, y + 2), label, font=heading, fill="#171717")
            sheet_image.paste(picture, (x + (space - picture.width) // 2, y + 32))
            x += space + gap
        y += height - 28 * len(header)
    save_png(run / sheet["path"], sheet_image)
    return {"path": sheet["path"], "size": list(sheet_image.size), "sha256": sha256(run / sheet["path"])}


def build(run):
    run = Path(run).resolve()
    rows, source_hashes = [], []
    for panel, setting in PANELS.items():
        selection, sources = panel_rows(panel, *setting)
        rows.extend(selection)
        source_hashes.extend(sources)
    if len(rows) != 82 or len({row["parent"] for row in rows}) != len(rows):
        raise ValueError("Expected 66 changed-score parents and 16 hash-selected unchanged controls")
    print(f"Selected {len(rows)} masked packets across two stock ledgers", flush=True)
    views = StockViews()
    cases, mapping, sheets = build_images(run, rows, views)
    save(run / "private/join.json", mapping)
    save(run / "blind/manifest.json", {"cases": cases, "sheets": sheets})
    print(f"Released {len(cases)} blinded case packets, composing {len(sheets)} sheets", flush=True)
    case_index = {case["case_id"]: case for case in cases}
    # Some released images carry large embedded ICC profiles. Read them only
    # from the bounded local packets just rendered above, without changing pixels.
    text_limit = PngImagePlugin.MAX_TEXT_CHUNK
    try:
        PngImagePlugin.MAX_TEXT_CHUNK = 32 * 1024 * 1024
        sheet_metadata = [make_sheet(run, sheet, case_index) for sheet in sheets]
    finally:
        PngImagePlugin.MAX_TEXT_CHUNK = text_limit
    sources = [*source_hashes, *views.evidence, identity(FONT), identity(Path(__file__).resolve())]
    categories = {panel: dict(Counter(
        "gain" if row["delta_pp"] > 0 else "harm" if row["delta_pp"] < 0 else "control"
        for row in rows if row["panel"] == panel)) for panel in PANELS}
    save(run / "private/provenance.json", {
        "selection": "All nonzero absolute score differences. Eight unique zero-score-difference controls per panel use a fixed SHA-256 ordering irrespective of raw answer text, level of score, or metadata.",
        "masking": "Independent hash order for anonymous IDs with a balanced random map of stock arms to A/B. Reviewers receive only question and original/A/B views. Natural raster dimensions remain visible.",
        "rendering": "Original thumbnail uses stock RGB conversion and Lanczos downsample up to 700 px on the long edge. A/B files are exact stock fetch_image RGB outputs verified against recorded native grids. Processor checked size-preserving and uint8 RGB-identical on every frame before rescale/normalize and patchification. Sheets paste A/B at exact raster size without resizing.",
        "pillow_version": PIL.__version__, "counts": categories, "processor_config": views.config,
        "source_hashes": sources, "sheets": sheet_metadata,
        "index_sha256": sha256(run / "blind/manifest.json"), "private_join_sha256": sha256(run / "private/join.json"),
    })
    return {"cases": len(cases), "sheets": len(sheets), "panel_counts": categories}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    print(json.dumps(build(parser.parse_args().run_dir), ensure_ascii=False), flush=True)
