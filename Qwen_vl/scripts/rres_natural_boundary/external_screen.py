"""Screen frozen, independent sources under the existing two-reader evidence protocol."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
from pathlib import Path
from shutil import copy2
import sys

import numpy as np
from PIL import Image
from qwen_vl_utils.vision_process import to_rgb

from scripts.rres_natural_boundary import data, panel, readers
from scripts.rres_natural_readout import pixel_probe
from scripts.rres_repair.common import UPSTREAM, read, save, sha, status, verify_freeze


ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / "docs/rres_external_source_boundary_prereg_20261203.md"
ASSETS = ROOT / "Qwen_vl/outputs/rres_natural_boundary/cpu_reader_assets"
BUDGETS = ("plus18", "area2x")


def image_record(path, image, root, pixels=None):
    record = {"path": str(path.relative_to(root)), "wh": list(image.size), "sha256": sha(path),
              "rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest()}
    if pixels is not None:
        w, h = image.size
        record.update(grid=[1, h // 14, w // 14], requested_pixels=pixels, k=w * h // 784)
    return record


def decode_source(path):
    with Image.open(path) as opened:
        return to_rgb(opened).copy()


def write_raster(root, token, arm, image, pixels):
    path = root / f"{arm}/{token}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    return image_record(path, image, root, pixels)


def prepare_row(root, row, resize, fetch_image, stock_geometry, require_cues):
    source_path = Path(row["image_path"])
    if sha(source_path) != row["image_sha256"]:
        raise ValueError(f"Input source changed: {row['id']}")
    image = decode_source(source_path)
    if list(image.size) != row["source_wh"]:
        raise ValueError(f"Input dimensions changed: {row['id']}")
    width, height = image.size
    rect = row["bbox_xyxy"]
    if len(rect) != 4 or not (0 <= rect[0] < rect[2] <= width and 0 <= rect[1] < rect[3] <= height):
        return {}, "bbox_outside_source"
    norm = [coord / image.size[index % 2] for index, coord in enumerate(rect)]
    true, margin = data.true_location(norm)
    wrong, activity = data.remote_location(image, true, row["parent"]) if true is not None else (None, None)
    cue_blocker = "target_crosses_grid_cell" if true is None else "no_nonuniform_remote_cell" if wrong is None else None
    if require_cues and cue_blocker:
        return {}, cue_blocker

    config = stock_geometry(image.size, resize)
    low = config["rres20"]
    a = fetch_image({"image": image, "min_pixels": low["pixels"], "max_pixels": low["pixels"]})
    if list(a.size) != [low["grid"][2] * 14, low["grid"][1] * 14]:
        raise ValueError(f"Actual stock renderer grid mismatch: {row['id']}")
    if any(n >= p for n, p in zip(a.size, image.size, strict=True)):
        return {}, "original_not_larger_on_both_axes"
    glyph_height = (norm[3] - norm[1]) * a.height
    if glyph_height >= 64:
        return {}, "target_height_at_least_64_native_pixels"
    band = "small" if glyph_height < 12 else "shoulder" if glyph_height < 24 else "guard"
    token = hashlib.sha256(row["id"].encode()).hexdigest()[:18]
    raw_path = root / f"raw/{token}{source_path.suffix}"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    copy2(source_path, raw_path)
    native = write_raster(root, token, "native", a, low["pixels"])
    base = {**row, "answers": [row["gold"]], "raw": image_record(raw_path, image, root),
            "bbox_normalized_xyxy": norm, "bbox_native": [n * a.size[i % 2] for i, n in enumerate(norm)],
            "glyph_height_native": glyph_height, "stratum": band, "cue_true_cell": true,
            "cue_wrong_cell": wrong, "cue_true": data.cell_name(true) if true else None,
            "cue_wrong": data.cell_name(wrong) if wrong else None, "cue_blocker": cue_blocker,
            "cue_true_box_margin": margin, "cue_wrong_cell_activity": activity}

    items = {}
    for dose, pixels in (("plus18", config["uniform118"]["pixels"]), ("area2x", 2 * low["pixels"])):
        h, w = resize(height, width, factor=28, min_pixels=pixels, max_pixels=pixels)
        b = a.resize((w, h), Image.Resampling.BICUBIC)
        c = fetch_image({"image": image, "min_pixels": pixels, "max_pixels": pixels})
        if c.size != b.size:
            raise ValueError(f"High source and re-encoded raster grid mismatch: {row['id']}/{dose}")
        views = {"native": native, "same_pixels": write_raster(root, token, f"{dose}_same", b, pixels),
                 "source": write_raster(root, token, f"{dose}_source", c, pixels)}
        item = {**base, "views": views}
        crop = pixel_probe.crop_coordinates(item, "source")
        difference = np.asarray(c.crop(crop), dtype=np.float32) - np.asarray(b.crop(crop), dtype=np.float32)
        item["input_contrast"] = {"expanded_grid": views["source"]["k"] > native["k"],
                                  "target_crop_xyxy": crop, "target_rgb_equal": not bool(difference.any()),
                                  "target_rms_rgb_255": float(np.sqrt(np.mean(difference ** 2)))}
        items[dose] = item
    return items, None


def match_sites(manifest, receipt, output, require_cues):
    roster = {item["id"]: item for item in read(manifest)["items"]}
    labels = panel.reader_index(manifest, roster, receipt)
    matchable = {uid: row for uid, row in roster.items() if row["input_contrast"]["expanded_grid"]}
    summary = {}
    full, full_stats = panel.pairs_for(matchable, labels)
    for site in sorted({row["site"] for row in roster.values()}):
        subset = {uid: row for uid, row in roster.items() if row["site"] == site}
        paired, stats = panel.pairs_for({uid: matchable[uid] for uid in subset.keys() & matchable.keys()}, labels)
        summary[site] = {"parents": len(subset), "labels": dict(Counter(labels[uid] for uid in subset)),
                         "pairs": len(paired), "diagnostics": stats, "paired": paired,
                         "templates": dict(Counter(row.get("template_id") or "unregistered" for row in subset.values()))}
    pairs = sum(site["pairs"] for site in summary.values())
    sites = sum(bool(site["pairs"]) for site in summary.values())
    result = {"roster_sha256": sha(manifest), "readers_sha256": sha(receipt), "sites": summary,
              "all_site_maximum": len(full), "all_site_diagnostics": full_stats, "within_site_pairs": pairs,
              "not_expanded_excluded_from_matching": len(roster) - len(matchable),
              "site_buckets_with_pairs": sites, "passes_cpu_gate": require_cues and pairs >= panel.PILOT_MINIMUM}
    save(output, result)
    return {key: value for key, value in result.items() if key != "sites"}


def raw_readers(cases, root, assets, output):
    v4 = pixel_probe.load_recognizer()
    alphabet = [""] + v4.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    pp = (v4, v4.get_inputs()[0].name, alphabet)
    easy = readers.EasyReader(assets)
    rows = {}
    for item in cases:
        record = item["raw"]
        path = root / record["path"]
        image = decode_source(path)
        if image_record(path, image, root) != record:
            raise ValueError(f"Raw reference raster changed: {item['id']}")
        box = pixel_probe.crop_coordinates({**item, "views": {**item["views"], "raw": record}}, "raw")
        rows[item["id"]] = readers.score_view(pp, easy.transcribe, image.crop(box), list(box),
                                              pixel_probe.exact(item["gold"]))
    save(output, rows)
    return rows


def raw_funnel(receipt, raw):
    counts = Counter()
    for row in read(receipt)["rows"]:
        a, b, c = (row["views"][key] for key in readers.ARMS)
        if a["neither_exact"] and b["neither_exact"]:
            counts["both_readers_missed_a_and_b"] += 1
            counts["both_readers_read_raw"] += raw[row["id"]]["both_exact"]
            counts["both_readers_missed_raw"] += raw[row["id"]]["neither_exact"]
            counts["both_readers_read_raw_but_not_both_c"] += raw[row["id"]]["both_exact"] and not c["both_exact"]
    return dict(counts)


def run(source, output, protocol, assets, optics_only=False):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import fetch_image, smart_resize
    from scripts.rres_keep_where.runner import geometry
    import torch

    source_freeze = verify_freeze(source.parent)
    frozen_source = read(source.parent / "freeze.json")
    if not any(Path(entry["path"]).resolve() == source and entry["sha256"] == sha(source)
               for entry in frozen_source["files"]):
        raise ValueError("Author intake must freeze the candidate manifest and source receipts before screening")
    roster = read(source)["items"]
    if len({r["id"] for r in roster}) != len(roster) or len({r["parent"] for r in roster}) != len(roster):
        raise ValueError("Use one question for each frozen independent source parent")
    output.mkdir(parents=True)
    runtime = output / "runtime"
    runtime.mkdir()
    input_copy = Path(copy2(source, runtime))
    script_copy = Path(copy2(__file__, runtime))
    protocol_copy = Path(copy2(protocol, runtime))
    status(output, "rendering", expected=len(roster))
    frame_dir = output / "data"
    frame_dir.mkdir()
    rejected, prepared = [], {name: [] for name in BUDGETS}
    for row in roster:
        views, reason = prepare_row(frame_dir, row, smart_resize, fetch_image, geometry, not optics_only)
        if reason:
            rejected.append({"id": row["id"], "site": row["site"], "reason": reason})
        for dose, case in views.items():
            prepared[dose].append(case)

    if prepared["plus18"]:
        status(output, "reading_raw", parents=len(prepared["plus18"]))
        raw = raw_readers(prepared["plus18"], frame_dir, assets, output / "raw_readers.json")
    results = {}
    for dose, cases in prepared.items():
        if not cases:
            break
        manifest = frame_dir / f"{dose}.json"
        score_path = output / f"{dose}_readers.json"
        save(manifest, {"source_sha256": sha(input_copy), "source_freeze_sha256": source_freeze, "items": cases})
        status(output, "reading", dose=dose, parents=len(cases))
        result = readers.run(manifest, score_path, secondary="easyocr", assets=assets)
        matches = match_sites(manifest, score_path, output / f"{dose}_matches.json", not optics_only)
        results[dose] = {"readers": result, "matching": matches, "raw_ceiling_funnel": raw_funnel(score_path, raw)}
        if matches["passes_cpu_gate"]:
            break

    if torch.cuda.is_initialized():
        raise RuntimeError("This experiment is CPU only")
    report = output / "report.json"
    scope = "cue-agnostic sensitivity only" if optics_only else "original location-cue eligibility"
    save(report, {"scope": f"{scope}, known-box CPU, no VLM responses", "n_input": len(roster),
                  "n_rendered": len(prepared["plus18"]), "rejections": rejected, "results": results,
                  "cue_blockers": dict(Counter(row["cue_blocker"] for row in prepared["plus18"] if row["cue_blocker"])),
                  "status": ("sensitivity_complete" if optics_only else "passes_cpu_gate"
                             if any(r["matching"]["passes_cpu_gate"] for r in results.values()) else "insufficient_matched_support")})
    tracked = {input_copy, script_copy, protocol_copy, source.parent / "freeze.json", report,
               *(p for p in frame_dir.rglob("*") if p.is_file()), *output.glob("*_matches.json"),
               *output.glob("*_readers.json"), *(assets / name for name in readers.EASY_PINS),
               Path(data.__file__), Path(readers.__file__), Path(panel.__file__), Path(pixel_probe.__file__),
               Path(geometry.__code__.co_filename), Path(fetch_image.__code__.co_filename)}
    save(output / "freeze.json", {"files": [{"path": str(p), "sha256": sha(p)} for p in sorted(tracked)]})
    status(output, "complete", n_input=len(roster), n_rendered=len(prepared["plus18"]),
           within_site_pairs={dose: result["matching"]["within_site_pairs"] for dose, result in results.items()})
    print(f"{output} {verify_freeze(output)}", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--protocol", type=Path, default=PROTOCOL)
    cli.add_argument("--easyocr-assets", type=Path, default=ASSETS)
    cli.add_argument("--optics-only", action="store_true")
    args = cli.parse_args()
    run(args.source.resolve(strict=True), args.output.resolve(), args.protocol.resolve(strict=True),
        args.easyocr_assets.resolve(strict=True), args.optics_only)
