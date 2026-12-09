"""Verify four fixed-rank public VizWiz JPEGs without model inference."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from zlib import crc32, decompressobj

from PIL import Image

from scripts.rres_natural_readout import data as pilot
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import operational_confirm_prepare as local_render
from scripts.rres_roi_readout.operational_confirm_candidates import exclusion_registry, index_row
from scripts.rres_roi_readout.vizwiz_transfer_candidates import (
    IMAGE_ETAG, IMAGE_SIZE, IMAGE_URL, OUTPUT as METADATA, PublisherIndex, load_functions,
)


OUTPUT = METADATA.parent / "cpu_vizwiz_transfer_pregate_20261202"
COUNT = 4
HEADER = struct.Struct("<4s5H3I2H")


def download(candidate):
    entry = candidate["source_image_zip_member"]
    offset = entry["local_header_offset"]
    compressed_bytes, size = entry["compressed_bytes"], entry["bytes"]
    if not 0 <= offset < IMAGE_SIZE or not 0 < compressed_bytes <= size <= 5_000_000:
        raise ValueError(f"Unexpected ZIP transfer bound for {candidate['id']}")
    stream = PublisherIndex()
    stream.seek(offset)
    raw_header = stream.read(HEADER.size)
    signature, version, flags, method, _, _, checksum, compressed, decoded, names, extra = HEADER.unpack(raw_header)
    if (signature != b"PK\x03\x04" or version != 20 or flags not in (0, 0x0800) or method != entry["compression"]
            or method != 8 or checksum != int(entry["crc32"], 16) or compressed != compressed_bytes or decoded != size
            or names != len(entry["name"].encode()) or extra > 4096):
        raise ValueError(f"Publisher local ZIP header differs from its central entry: {candidate['id']}")
    body = stream.read(names + extra + compressed)
    if body[:names].decode("utf-8") != entry["name"]:
        raise ValueError(f"ZIP name mismatch for {candidate['id']}")
    inflater = decompressobj(-15)
    payload = inflater.decompress(body[names + extra:], size + 1)
    if (not inflater.eof or inflater.unused_data or inflater.unconsumed_tail or len(payload) != size
            or crc32(payload) != checksum):
        raise ValueError(f"Publisher member size or CRC32 differs for {candidate['id']}")
    return payload, {"offset": offset, "header_bytes": HEADER.size, "member_body_bytes": len(body),
                     "total_http_payload_bytes": stream.bytes_read, "crc32": entry["crc32"],
                     "encoded_sha256": sha256(payload).hexdigest(), "compressed_sha256": sha256(body[names + extra:]).hexdigest()}


def historical_registry():
    shards = sorted(pilot.TEXT.glob("train-*.parquet"))
    registry, history = exclusion_registry(pilot.text_candidates(shards))
    confirmed = METADATA.parent / "cpu_operational_confirm_20261202" / "manifest.json"
    if confirmed.is_file():
        for row in read(confirmed)["items"]:
            index_row(registry, row, {}, f"{confirmed}#{row['id']}")
        history["recent_TextVQA_confirm_physical_only"] = {"sha256": sha(confirmed), "parents": len(read(confirmed)["items"])}
    return registry, history


def mockups(stage, item, payload, renderer, functions):
    raw_path = Path("images") / item["id"] / item["source_image_id"]
    (stage / raw_path).parent.mkdir(parents=True)
    (stage / raw_path).write_bytes(payload)
    with Image.open(BytesIO(payload)) as decoded:
        source_mode = decoded.mode
        orientation = decoded.getexif().get(274, 1)
        source = decoded.convert("RGB")
    if list(source.size) != item["image_wh"]:
        raise ValueError(f"Publisher JPEG and human box frames disagree: {item['id']}")
    native, uniform = (item[key]["grid_thw"] for key in ("native", "uniform118"))
    stock = functions["geometry_fields"](functions["smart_resize"], source.size)
    shape = renderer.context_grid(native)
    slack, distortion, _, rows, cols = shape
    context_grid = [1, rows * 2, cols * 2]
    pair = item["matched_pair"]
    if ((native, uniform) != (stock["A_grid"], stock["C_grid"]) or context_grid != pair["context_grid_thw"]
            or (pair["slots_below_native"], pair["context_aspect_distortion"]) != (slack, distortion)
            or [stock["A_pixels"], stock["C_pixels"]] != [item[key]["requested_pixels"] for key in ("native", "uniform118")]):
        raise ValueError(f"The verified source geometry no longer matches the frozen roster: {item['id']}")
    context_wh = (cols * 28, rows * 28)
    fit = renderer.fitted_size(*source.size, context_wh)
    context, origin = renderer.canvas(source, context_wh, fit)
    crop = item["crop_normalized_xyxy"]
    source_box, low_box = renderer.xyxy(crop, source.size), renderer.xyxy(crop, fit, origin)
    letterbox = renderer.fitted_size(source_box[2] - source_box[0], source_box[3] - source_box[1], (112, 112))
    low, _ = renderer.canvas(context, (112, 112), letterbox, low_box)
    original, _ = renderer.canvas(source, (112, 112), letterbox, source_box)
    layout = {"whole_context": context, "crop_low": low, "crop_source": original}
    views = {}
    for name, raster in layout.items():
        path = raw_path.with_name(f"{name}.png")
        raster.save(stage / path)
        views[name] = {"path": str(path), "wh": list(raster.size), "sha256": sha(stage / path),
                       "rgb_sha256": sha256(raster.tobytes()).hexdigest()}
    actual_k = {"native": math.prod(native) // 4, "uniform118": math.prod(uniform) // 4,
                "matched_low_and_source": math.prod(context_grid) // 4 + 16}
    if (actual_k["native"] - actual_k["matched_low_and_source"] != slack or not 0 <= slack <= 3
            or views["crop_low"]["rgb_sha256"] == views["crop_source"]["rgb_sha256"]):
        raise ValueError(f"The crop mockups did not preserve a source-pixel intervention within budget: {item['id']}")
    return {"raw": {"path": str(raw_path), "wh": list(source.size), "source_mode": source_mode, "exif_orientation": orientation,
                    "sha256": sha(stage / raw_path), "rgb_sha256": sha256(source.tobytes()).hexdigest()},
            "mockups": views, "actual_grid_visual_k": actual_k, "source_box_xyxy": source_box, "low_box_xyxy": low_box}


def prepare(output):
    if output.exists():
        raise FileExistsError(f"Preserving the original four-member preflight: {output}")
    pin = verify_freeze(METADATA)
    metadata_path = METADATA / "candidates.json"
    metadata = read(metadata_path)
    archive = metadata["image_archive"]
    if (archive["url"], archive["bytes"], archive["etag"]) != (IMAGE_URL, IMAGE_SIZE, IMAGE_ETAG):
        raise ValueError("Publisher archive parameters differ from the frozen metadata")
    panel = metadata["items"][:COUNT]
    if [row["selection_rank"] for row in panel] != list(range(1, COUNT + 1)):
        raise ValueError("The preflight is restricted to first four exact outcome-blind ranks")
    with ThreadPoolExecutor(max_workers=COUNT) as pool:
        payloads = list(pool.map(download, panel))
    registry, historical = historical_registry()
    before = registry.snapshot_counts()
    renderer, functions = local_render.frozen_renderer(), load_functions()
    with TemporaryDirectory(dir=output.parent, prefix=".vizwiz-pregate-") as scratch:
        stage = Path(scratch) / output.name
        stage.mkdir()
        rows = []
        for item, (payload, receipt) in zip(panel, payloads, strict=True):
            info = pilot.visual_identity(payload)
            matches = registry.reason(item["parent"], info)
            if info["image_format"] != "JPEG" or info["image_size"] != item["image_wh"]:
                raise ValueError(f"Decoded JPEG framing differs from official grounding: {item['id']}")
            rendered = mockups(stage, item, payload, renderer, functions)
            if not matches:
                registry.add(item["parent"], info, item["id"])
            rows.append({"id": item["id"], "parent": item["parent"], "selection_rank": item["selection_rank"],
                         "question": item["question"], "native_grounding_height_px": item["native_grounding_height_px"],
                         "previous_question_rule_triggers": item["previous_question_rule_triggers"], "http": receipt,
                         "identity": info, "known_duplicate_check": matches, **rendered})
        save(stage / "manifest.json", {"cohort": metadata["cohort"], "source_manifest_sha256": sha(metadata_path),
             "source_manifest_freeze_sha256": pin, "scope": "Four fixed-rank member CPU preflight", "items": rows})
        save(stage / "preparation_audit.json", {"metadata_source": str(metadata_path), "metadata_freeze_sha256": pin,
             "archive_url": IMAGE_URL, "archive_bytes": IMAGE_SIZE, "archive_etag": IMAGE_ETAG,
             "member_crc_and_exact_ranges": COUNT, "historical_registry": historical, "before": before,
             "after": registry.snapshot_counts(), "matched_registered_history": sum(bool(row["known_duplicate_check"]) for row in rows),
             "downloaded_http_payload_bytes": sum(row["http"]["total_http_payload_bytes"] for row in rows),
             "qualified_mockups": len(rows), "gpu_requests": 0, "qa_model_outcomes_accessed": False})
        pinned = [local_render.entry(path, output / path.relative_to(stage)) for path in sorted(stage.rglob("*")) if path.is_file()]
        pinned += [local_render.entry(metadata_path), local_render.entry(METADATA / "freeze.json"),
                   local_render.entry(Path(__file__).resolve()), local_render.entry(local_render.RENDERER)]
        save(stage / "freeze.json", {"files": pinned})
        stage.rename(output)
    return verify_freeze(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(prepare(args.output.resolve()), flush=True)
