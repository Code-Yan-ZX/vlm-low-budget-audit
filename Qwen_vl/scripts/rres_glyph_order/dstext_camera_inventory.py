"""Freeze an annotation-only inventory of additional DSText V2 camera video candidates."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
import json
from pathlib import Path
from shutil import copy2, copyfileobj
import subprocess
from threading import Lock
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import requests

from scripts.rres_glyph_order import dstext_track_inventory as previous
from scripts.rres_repair.common import read, save, sha, verify_freeze


OUT = previous.ROOT / "cpu_dstext_v2_camera_inventory_20261203"
OLD = previous.ROOT / "cpu_dstext_v2_track_inventory_motion_20261203"
RECORD = "https://zenodo.org/records/10010840"
FILES_API = "https://zenodo.org/api/records/10010840/files"
PAPER = "https://arxiv.org/html/2312.01938#S3.SS1"
MAX_MEDIA_TRANSFER = 119_000_000
XML_NAME = "V2_Ann_Train.zip"
CATEGORY = {1: "Activity", 3: "Activity", 7: "Activity", 8: "Driving", 11: "Driving"}
ARCHIVES = {
    "split_1.zip": (15208802, "6e28ef613872084da304c66847cbf142"),
    "split_3.zip": (32226880, "66d64b95eb4f2ddecaac2d8d65b4f9cc"),
    "split_7.zip": (20178093, "2077eb86f266986eda62e63a5973dd17"),
    "split_8.zip": (15778874, "6ef462c1590f812c168095c75b95d021"),
    "split_11.zip": (17396091, "2db74b948798f5513cbb89e4598bb367"),
}
EXPECTED_CLIPS = {
    "split_1.zip": {"173_7_3", "170_7_0"},
    "split_3.zip": {"188_8_8", "177_7_7", "187_8_7"},
    "split_7.zip": {"179_7_9", "181_8_1"},
    "split_8.zip": {"227_2_7", "234_3_4", "240_4_0"},
    "split_11.zip": {"241_4_1", "226_2_6", "229_2_9"},
}
PRIMARY = "strict"
SENSITIVITY = "stable_window"
UNKNOWN_LABELS = {"", "#", "##", "###", "####", "ignore", "ignored"}


class TransferBudget:
    def __init__(self):
        self.lock = Lock()
        self.bytes = 0

    def charge(self, size):
        with self.lock:
            self.bytes += size
            if self.bytes > MAX_MEDIA_TRANSFER:
                raise ValueError("Compressed media transfer exceeded the registered budget")


def file_md5(path):
    digest = md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require_archive(path, size, checksum):
    if path.stat().st_size != size or file_md5(path) != checksum:
        raise ValueError(f"Publisher archive mismatch: {path}")


def acquire(archive_dir, name, entry, budget):
    size, checksum = ARCHIVES[name]
    url = f"{FILES_API}/{name}/content"
    if (entry["size"], entry["checksum"], entry["links"]["content"]) != (size, f"md5:{checksum}", url):
        raise ValueError(f"Zenodo publisher index changed: {name}")
    target = archive_dir / name
    if not target.exists():
        temporary = target.with_suffix(".download")
        with requests.get(url, headers={"Range": f"bytes=0-{size - 1}"}, stream=True, timeout=(15, 60)) as reply:
            reply.raise_for_status()
            if reply.status_code == 206 and reply.headers.get("Content-Range") != f"bytes 0-{size - 1}/{size}":
                raise ValueError(f"Server returned a different byte range for {name}")
            received = 0
            with temporary.open("wb") as handle:
                for block in reply.iter_content(chunk_size=1 << 18):
                    budget.charge(len(block))
                    received += len(block)
                    if received > size:
                        raise ValueError(f"Server returned too many bytes for {name}")
                    handle.write(block)
        require_archive(temporary, size, checksum)
        temporary.replace(target)
    require_archive(target, size, checksum)
    return {"name": name, "url": url, "size": size, "md5": checksum, "sha256": sha(target)}


def stable_window_annotations(root):
    """Permit explicit unknown labels outside the window, preserving original frame keys."""
    known = defaultdict(set)
    for frame in root:
        for obj in frame:
            if obj.get("category") == "scene":
                label = obj.get("Transcription", "").strip().lower()
                if label not in UNKNOWN_LABELS:
                    known[obj.get("ID")].add(label)
    revised = ET.Element(root.tag, root.attrib)
    for frame in root:
        new_frame = ET.SubElement(revised, frame.tag, frame.attrib)
        for obj in frame:
            label = obj.get("Transcription", "").strip().lower()
            if obj.get("category") != "scene" or label in UNKNOWN_LABELS:
                continue
            if len(known[obj.get("ID")]) == 1:
                new_frame.append(obj)
    return revised


def inspect(media, labels):
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=width,height,nb_frames,r_frame_rate,avg_frame_rate,codec_name,pix_fmt,time_base,start_time",
               "-of", "json", str(media)]
    video, = json.loads(subprocess.run(command, check=True, capture_output=True, text=True, timeout=30).stdout)["streams"]
    root = ET.parse(labels).getroot()
    width, height = video["width"], video["height"]
    strict, total, annotations = previous.geometry(root, width, height, prefer_moderate=True)
    declared = int(video["nb_frames"])
    record = {"media": video, "annotated_frames": annotations, "all_scene_track_ids": total,
              "registered_small_tracks": len(strict), "tracks": []}
    if not annotations <= declared <= annotations + 2:
        return {**record, "eligibility": "annotation_container_count_disagreement",
                "tracks_with_moderate_annotated_motion": 0, "stable_window_only_tracks": 0}
    strict_ids = {row["track_id"] for row in strict}
    strict = [{**row, "rule_stratum": PRIMARY} for row in strict if row["moderate_approx_projected_motion"]]
    windows, _, _ = previous.geometry(stable_window_annotations(root), width, height, prefer_moderate=True)
    extra = [{**row, "rule_stratum": SENSITIVITY} for row in windows
             if row["moderate_approx_projected_motion"] and row["track_id"] not in strict_ids]
    return {**record, "eligibility": "annotation_and_container_matched",
            "tracks_with_moderate_annotated_motion": len(strict), "stable_window_only_tracks": len(extra),
            "tracks": sorted(strict + extra, key=lambda row: int(row["track_id"]))}


def extract(archive, member, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member) as source, target.open("wb") as handle:
        copyfileobj(source, handle)


def census(clips):
    totals = Counter(track["rule_stratum"] for row in clips for track in row["tracks"])
    parents = Counter(stratum for row in clips for stratum in {track["rule_stratum"] for track in row["tracks"]})
    return {"tracks": dict(totals), "qualifying_clips": dict(parents),
            "any_qualifying_clips": sum(bool(row["tracks"]) for row in clips)}


def make_inventory(source, out):
    if (out / "freeze.json").exists():
        print(verify_freeze(out), read(out / "inventory.json")["census_by_source"], flush=True)
        return
    old_digest = verify_freeze(OLD)
    old_clips = read(OLD / "inventory.json")["clips"]
    old_names = {row["clip"] for row in old_clips}
    receipt = source / "source_receipt.json"
    old_files = {row["file"]: row for row in read(receipt)["files"]}
    xml_archive = source / XML_NAME
    xml_pin = old_files[XML_NAME]
    require_archive(xml_archive, xml_pin["bytes"], xml_pin["md5"])
    if sha(xml_archive) != xml_pin["sha256"]:
        raise ValueError("Local official train XML differs from the previous custody record")

    archive_dir = out / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    reply = requests.get(FILES_API, timeout=(15, 20))
    reply.raise_for_status()
    publisher_entries = {row["key"]: row for row in reply.json()["entries"]}
    budget = TransferBudget()
    with ThreadPoolExecutor(max_workers=4) as workers:
        acquired = [workers.submit(acquire, archive_dir, name, publisher_entries[name], budget) for name in ARCHIVES]
        sources = [future.result() for future in acquired]
    print(f"Publisher MD5 verified for {len(sources)} archives; {budget.bytes} media bytes transferred", flush=True)

    clips = []
    hashes = set()
    with ZipFile(source / "split_10.zip") as old_video, ZipFile(xml_archive) as gold:
        for name in old_video.namelist():
            if name.endswith(".mp4"):
                import hashlib

                hashes.add(hashlib.sha256(old_video.read(name)).hexdigest())
        for name in ARCHIVES:
            category = CATEGORY[int(name.split("_")[1].split(".")[0])]
            expected = {f"{category}/Video_{identifier}.mp4" for identifier in EXPECTED_CLIPS[name]}
            with ZipFile(archive_dir / name) as video:
                members = [path for path in video.namelist() if path.endswith(".mp4")]
                if set(members) != expected or len(members) != len(expected) or old_names & set(members):
                    raise ValueError(f"Unexpected archive members or previous clip overlap: {name}")
                for member in sorted(members):
                    xml_member = member.removesuffix(".mp4") + "_GT.xml"
                    media_path = out / "source" / member
                    labels_path = out / "source" / xml_member
                    extract(video, member, media_path)
                    extract(gold, xml_member, labels_path)
                    media_hash = sha(media_path)
                    if media_hash in hashes:
                        raise ValueError(f"Repeated physical media bytes: {member}")
                    hashes.add(media_hash)
                    observed = inspect(media_path, labels_path)
                    clips.append({"archive": name, "clip": member, "labels": xml_member, "source_stratum": category,
                                  "media_path": str(media_path), "labels_path": str(labels_path),
                                  "media_sha256": media_hash, "labels_sha256": sha(labels_path), **observed})
                    print(member, observed["eligibility"], observed["tracks_with_moderate_annotated_motion"],
                          observed["stable_window_only_tracks"], flush=True)

    report = out / "inventory.json"
    save(report, {"protocol_version": 1, "publisher": RECORD, "publisher_paper": PAPER, "official_split": "TRAIN",
                  "camera_provenance": ("Driving or Activity release category plus track category scene. Clip bytes are "
                                        "distinct. Same upstream recording and physical capture are not yet visually audited."),
                  "scope": "Annotation geometry and exact source custody. No frame decoding, OCR, or model outcomes.",
                  "archive_selection": "Five compact author splits with exact XML joins, Driving and Activity only. "
                                       "Prospective archive choice used archive ranges and XML metadata without pixel inspection.",
                  "new_archives": sources, "previous_inventory_freeze_sha256": old_digest,
                  "full_media_archive_bytes": sum(row["size"] for row in sources),
                  "media_bytes_transferred_this_invocation": budget.bytes,
                  "max_media_transfer_bytes": MAX_MEDIA_TRANSFER,
                  "frames_per_track": previous.FRAMES, "annotation_frame_origin": 1,
                  "width_height_projection": "Area-only approximation to a 247-token canvas, preserving aspect ratio.",
                  "track_rules": {PRIMARY: "Legacy whole-track known label (ASCII alnum 4–14, lowercase), earliest "
                                             "continuous eight-frame window at nominal median height [4,12) and centroid "
                                             "excursion [0.4,8] px with in-frame boxes.",
                                  SENSITIVITY: "Identical window geometry, with explicit unknown or ignored label rows "
                                               "allowed outside the window. Reject any conflicting non-placeholder "
                                               "transcription across the original scene track. No overlap with strict track IDs."},
                  "video_parents": len(clips), "previous_panels_excluded": sorted(old_names),
                  "gpu_requests": 0, "training": False,
                  "census_all_new": census(clips),
                  "census_by_source": {group: census([r for r in clips if r["source_stratum"] == group])
                                       for group in sorted(set(CATEGORY.values()))}, "clips": clips})
    executable = Path(copy2(__file__, out))
    geometry = Path(copy2(previous.__file__, out))
    validated = [report, executable, geometry, xml_archive, receipt, OLD / "freeze.json", OLD / "inventory.json"]
    validated.extend(archive_dir / name for name in ARCHIVES)
    validated.extend(Path(row[key]) for row in clips for key in ("media_path", "labels_path"))
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in validated]})
    print(verify_freeze(out), read(report)["census_by_source"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=previous.SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    options = parser.parse_args()
    make_inventory(options.source.resolve(), options.out.resolve())
