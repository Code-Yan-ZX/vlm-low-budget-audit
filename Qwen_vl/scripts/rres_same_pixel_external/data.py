"""Freeze outcome-blind ZoomGainBench same-pixel inputs with capped member ranges."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPException
from io import BytesIO
import json
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.error import URLError
from urllib.request import Request, urlopen
from zlib import crc32

from PIL import Image

from scripts.rres_merger_crossover import fresh_data, transport
from scripts.rres_natural_boundary import data as boundary
from scripts.rres_natural_readout import data as pilot
from scripts.rres_repair.common import read, save, sha


BASE = pilot.ROOT / "Qwen_vl/outputs/rres_same_pixel_external"
RUN = BASE / "fresh_20261202"
INVENTORY = BASE / "cpu_inventory_20261202"
REPOSITORY = "inclusionAI/ZoomGainBench"
REVISION = "cf77d2f028920a3cac51a7931e88688b1df52bf6"
URL = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}"
ANNOTATION_SHA256 = "0b5ac41029b2a7d7548e335b5390054503438416228b9050897af2452ae755f9"
INDEX_SHA256 = "fcbba699e8a00fd52b974392bd8776d8702541fef6eaf34d147cda8611f2672e"
PREVIOUS_FRESH_SHA256 = "1b783b3fb72ab738732ccaf1c288ce359b1d6a82af853aa84c6f484ad6aa87dc"
ARCHIVE_SIZE = 1_178_772_385
MAX_SPAN, MAX_CLAIMED_BYTES, MAX_REQUESTS = 16_000_000, 320_000_000, 280
PARALLEL, TARGET = 8, 128
SALT = "rres-zoomgain-external-20261202"
SUFFIX = "\nPut only the transcription in <answer>...</answer>. Preserve capitalization, spacing, punctuation, and symbols."
FIELD = re.compile(r"[A-Za-z0-9]+(?:[-./:&_'+][A-Za-z0-9]+)*\Z")
MEMBER = re.compile(r"images/image_[0-9]{6}\.(?:jpg|jpeg|png)\Z")
QUESTION_ID = re.compile(r"item_[0-9]{6}\Z")


class RangeError(Exception):
    """A bounded public archive read failed or did not match its receipt."""


class Archive:
    def __init__(self, index):
        if index["archive_url"] != f"{URL}/images.zip" or index["archive_bytes"] != ARCHIVE_SIZE:
            raise ValueError("The local archive index does not identify the pinned public release")
        self.lock = Lock()
        self.requests = self.requested_bytes = self.received_bytes = 0
        end = self.fetch(ARCHIVE_SIZE - 22, ARCHIVE_SIZE - 1)
        signature, disk, directory_disk, disk_count, total, size, start, comment = struct.unpack("<4s4H2IH", end)
        if (signature != b"PK\x05\x06" or disk or directory_disk or comment or total != disk_count
                or total != len(index["entries"]) or size != index["central_directory_bytes"]
                or start + size != ARCHIVE_SIZE - 22):
            raise RangeError("The remote ZIP footer differs from the pinned index")
        if sha256(self.fetch(start, start + size - 1)).hexdigest() != index["central_directory_sha256"]:
            raise RangeError("The remote central directory differs from the pinned index")
        entries = sorted(index["entries"].items(), key=lambda item: item[1]["offset"])
        self.entries = {}
        next_offsets = [entry["offset"] for _, entry in entries[1:]] + [start]
        for (name, entry), end_offset in zip(entries, next_offsets, strict=True):
            span = end_offset - entry["offset"]
            if (not MEMBER.fullmatch(name) or entry["compression"] != 0
                    or entry["compressed_bytes"] != entry["uncompressed_bytes"]
                    or not 30 + len(name) + entry["compressed_bytes"] <= span <= MAX_SPAN):
                raise ValueError(f"Invalid stored member in pinned ZIP index: {name}")
            self.entries[name] = (entry, end_offset)

    def fetch(self, start, end):
        size = end - start + 1
        if not 0 <= start <= end < ARCHIVE_SIZE or size > MAX_SPAN:
            raise RangeError("Invalid bounded range")
        expected = f"bytes {start}-{end}/{ARCHIVE_SIZE}"
        request = Request(f"{URL}/images.zip", headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                                                         "User-Agent": "ZoomGainBench-range-evaluation/1.0"})
        for attempt in range(2):
            with self.lock:
                if self.requests >= MAX_REQUESTS or self.requested_bytes + size > MAX_CLAIMED_BYTES:
                    raise RangeError("The public range request bound was reached")
                self.requests += 1
                self.requested_bytes += size
            try:
                with urlopen(request, timeout=15) as response:
                    if (response.status != 206 or response.headers.get("Content-Range") != expected
                            or response.headers.get("Content-Encoding", "identity").lower() != "identity"):
                        raise RangeError("The public endpoint no longer honors the exact byte range")
                    data = response.read(size + 1)
                with self.lock:
                    self.received_bytes += len(data)
                if len(data) != size:
                    raise RangeError("Incomplete public archive range")
                return data
            except (OSError, URLError, HTTPException) as error:
                if attempt == 1:
                    raise RangeError(f"Public range unavailable after retry ({type(error).__name__})") from error

    def member(self, name):
        entry, end = self.entries[name]
        offset = entry["offset"]
        data = self.fetch(offset, end - 1)
        sig, _, flags, method, _, _, checksum, compressed, size, name_len, extra_len = struct.unpack("<4s5H3I2H", data[:30])
        body = 30 + name_len + extra_len
        if (sig != b"PK\x03\x04" or flags & ~0x0800 or method != 0 or data[30:30 + name_len] != name.encode()
                or checksum != int(entry["crc32"], 16) or compressed != entry["compressed_bytes"]
                or size != entry["uncompressed_bytes"] or body + size != len(data)):
            raise RangeError(f"Local ZIP header failed validation for {name}")
        payload = data[body:]
        if crc32(payload) != checksum:
            raise RangeError(f"ZIP CRC32 failed for {name}")
        return payload


def rank(group, key):
    return sha256(f"{SALT}/{group}/{key}".encode()).digest()


def annotation_candidates(path, index):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if (len(rows) != 1000 or len({item["id"] for item in rows}) != len(rows)
            or {item["image_path"] for item in rows} != set(index["entries"])):
        raise ValueError("The official annotation and ZIP identities differ from the frozen inventory")
    parents = {}
    rejected = Counter()
    for row in rows:
        if row["question_type"] != "ocr" or row["answer_format"] != "open_ended":
            rejected["not_open_ocr"] += 1
            continue
        answer, question, uid = row["answer"], row["question"], row["id"]
        if (not isinstance(answer, str) or answer != row["answer_text"] or not FIELD.fullmatch(answer)
                or not isinstance(question, str) or not question.strip() or not QUESTION_ID.fullmatch(uid)):
            rejected["not_single_ascii_lexical_answer"] += 1
            continue
        if row["scoring"] != {"metric": "thresholded_anls", "similarity_threshold": 0.7, "threshold_inclusive": True,
                              "case_sensitive": True, "space_sensitive": False}:
            raise ValueError(f"Official OCR score identity differs: {uid}")
        name = row["image_path"]
        if name not in parents or rank("question", uid) < rank("question", parents[name]["id"]):
            parents[name] = row
    return sorted(parents.values(), key=lambda row: rank("parent", row["image_path"])), dict(rejected)


def historical_exposure():
    resize, shards, _ = pilot.prepare_inputs()
    groups = pilot.text_candidates(shards)
    question_parent = {row["question_id"]: uid for uid, questions in groups.items() for row in questions}
    registry, history = pilot.historical_registry()
    axis, record = pilot.checked_roster(pilot.AXIS_CONFIRM, 2048)
    pilot.extend_registry(registry, axis, record["manifest"])
    history["recent_rosters"]["rres_axis_confirm"] = record
    history["supplement"] = pilot.supplement_history(registry, history, question_parent)
    history["recent_rosters"]["natural_pilot_128"] = boundary.exclude_pilot(registry, question_parent)
    history["recent_rosters"]["natural_development_305"] = fresh_data.development_exposure(registry, question_parent)
    manifest = fresh_data.RUN / "data/manifest.json"
    rows = read(manifest)["items"]
    if sha(manifest) != PREVIOUS_FRESH_SHA256 or len({row["source_image_id"] for row in rows}) != len(rows) or len(rows) != 240:
        raise ValueError("The preceding 240-parent confirmation reservation changed")
    for row in rows:
        raw = row["raw"]
        registry.add(row["source_image_id"], {"image_sha256": raw["sha256"], "pixel_sha256": row["source_raster_sha256"],
                                            "qwen_rgb_pixel_sha256": None, "dhash64": row["source_dhash64"], "image_size": raw["wh"]},
                     f"{manifest}#{row['id']}")
    history["recent_rosters"]["reserved_crossover_240"] = {"parents": 240, "manifest": str(manifest),
                                                          "manifest_sha256": PREVIOUS_FRESH_SHA256}
    return registry, history, resize


def materialize(data, row, payload, registry, resize, candidate_rank):
    source_id = Path(row["image_path"]).stem
    parent = f"ZoomGainBench:image:{source_id}"
    try:
        info = pilot.visual_identity(payload)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None, "unreadable_frame"
    if reason := registry.reason(parent, info):
        return None, reason
    width, height = info["image_size"]
    x0, y0, x1, y1 = row["evidence_bbox"]
    suffix = Path(row["image_path"]).suffix
    expected_format = "PNG" if suffix == ".png" else "JPEG"
    if info["image_format"] != expected_format or not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height) or min(width, height) < 56:
        return None, "invalid_source_frame_or_bbox"
    geometry = pilot.geometry_fields(resize, (width, height))
    if not all(new > old for old, new in zip(geometry["A_grid"][1:], geometry["C_grid"][1:], strict=True)):
        return None, "both_axes_not_enlarged"
    with Image.open(BytesIO(payload)) as source:
        if source.mode == "RGBA":
            original = Image.new("RGB", source.size, (255, 255, 255))
            original.paste(source, mask=source.getchannel("A"))
        else:
            original = source.convert("RGB")
    raster = {arm: (geometry[f"{arm}_grid"][2] * 14, geometry[f"{arm}_grid"][1] * 14) for arm in ("A", "C")}
    a = original.resize(raster["A"], Image.Resampling.BICUBIC)
    b = a.resize(raster["C"], Image.Resampling.BICUBIC)
    folder = Path("images") / row["id"]
    raw = folder / f"raw{suffix}"
    (data / folder).mkdir(parents=True)
    (data / raw).write_bytes(payload)
    views = {name: pilot.save_view(data, folder / f"{name}.png", image, geometry, arm)
             for name, image, arm in (("native", a, "A"), ("same_pixels", b, "C"))}
    item = {key: row[key] for key in ("id", "question", "answer", "answer_text", "answer_format", "question_type", "scoring", "evidence_bbox", "image_path")}
    item.update(dataset="ZoomGainBench", language="en", parent=parent, source_image_id=source_id, stratum="external_ocr",
                gold=row["answer"], prompt=row["question"] + SUFFIX, candidate_rank=candidate_rank, views=views,
                source_dhash64=info["dhash64"], source_raster_sha256=info["pixel_sha256"],
                raw={"path": str(raw), "wh": [width, height], "sha256": info["image_sha256"],
                     "rgb_sha256": sha256(original.tobytes()).hexdigest()})
    registry.add(parent, info, parent)
    return item, None


def prepare(run):
    run = run.resolve()
    if run.exists():
        raise FileExistsError(f"Preserving existing external roster: {run}")
    annotations = INVENTORY / "annotations.jsonl"
    index_path = INVENTORY / "zip_index.json"
    if sha(annotations) != ANNOTATION_SHA256 or sha(index_path) != INDEX_SHA256:
        raise ValueError("The downloaded official annotations or ZIP index changed")
    index = read(index_path)
    candidates, metadata_rejected = annotation_candidates(annotations, index)
    print(f"Official stored archive, {len(candidates)} eligible unique candidate paths", flush=True)
    archive = Archive(index)
    registry, history, resize = historical_exposure()
    before = registry.snapshot_counts()
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run.parent, prefix=f".{run.name}-") as scratch:
        stage = Path(scratch) / "prepared"
        data = stage / "data"
        data.mkdir(parents=True)
        items, rejected = [], Counter()
        verified = 0
        stopped = None
        with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
            for start in range(0, len(candidates), PARALLEL):
                batch = candidates[start:start + PARALLEL]
                futures = [pool.submit(archive.member, row["image_path"]) for row in batch]
                for candidate_rank, (row, future) in enumerate(zip(batch, futures, strict=True), start + 1):
                    try:
                        payload = future.result()
                    except RangeError as error:
                        stopped = {"candidate_rank": candidate_rank, "reason": str(error)}
                        break
                    verified += 1
                    item, reason = materialize(data, row, payload, registry, resize, candidate_rank)
                    if reason:
                        rejected[reason] += 1
                    else:
                        items.append(item)
                    if len(items) == TARGET:
                        break
                print(f"{len(items)} retained / {verified} checked archive members", flush=True)
                if stopped or len(items) == TARGET:
                    break
        if any(len({row[k] for row in items}) != len(items) for k in ("id", "parent", "source_raster_sha256")):
            raise ValueError("Repeated source identity after screening")
        selection = {"salt": SALT, "requested_parents": TARGET, "retained_parents": len(items), "candidate_paths": len(candidates),
                     "one_query_per_parent": True, "qa_predictions_used": False, "eligible_answer": FIELD.pattern,
                     "prompt_suffix": SUFFIX, "grid_definition": "stock R-res20, then stock +18% requested area with both actual axes increasing"}
        release = {"dataset_repo": REPOSITORY, "revision": REVISION, "annotation_sha256": ANNOTATION_SHA256,
                   "zip_index_sha256": INDEX_SHA256, "archive_url": f"{URL}/images.zip", "archive_size": ARCHIVE_SIZE,
                   "official_code_revision": "925ad1295c3ac0e25463339dcf89e20ff5125f64",
                   "dataset_license_status": "No dataset-specific license stated in the pinned card; Apache-2.0 is declared for project code only",
                   "dataset_card_url": f"{URL}/README.md",
                   "dataset_card_sha256": "c68bd35ca21af3c15c52615d3fb1ac42db043cb8f83098ad4003f5d11ade4ae0"}
        manifest, geometry = data / "manifest.json", stage / "geometry.json"
        save(data / "preparation_audit.json", {
            "release": release, "selection": selection, "verified_prefix_members": verified,
            "historical_exposures": history, "registry_before": before, "registry_after": registry.snapshot_counts(),
            "metadata_rejected": metadata_rejected, "raster_rejected": dict(rejected), "stopped": stopped,
            "range_requests": archive.requests, "requested_range_bytes_including_retries": archive.requested_bytes,
            "received_range_bytes": archive.received_bytes,
        })
        save(manifest, {"schema": 1, "dataset": "ZoomGainBench", "dataset_revision": REVISION,
                        "items": items, "selection": selection, "release": release, "preparation_audit": "preparation_audit.json"})
        transport.audit(manifest, geometry)
        save(stage / "stage.json", {"stage": "prepared" if len(items) == TARGET else "partial_prepared",
                                    "parents": len(items), "gpu_requests": 0, "stopped": stopped,
                                    "manifest_sha256": sha(manifest), "geometry_sha256": sha(geometry)})
        pins = [{"path": str(run / path.relative_to(stage)), "sha256": sha(path), "size": path.stat().st_size}
                for path in sorted(stage.rglob("*")) if path.is_file()]
        pins.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
                    for path in (Path(__file__).resolve(), Path(transport.__file__), annotations, index_path))
        save(stage / "freeze.json", {"scope": "outcome-blind CPU data preparation", "files": pins})
        if run.exists():
            raise FileExistsError(f"Preserving existing external roster: {run}")
        stage.rename(run)
    return run / "data/manifest.json"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RUN)
    print(prepare(parser.parse_args().out_dir), flush=True)
