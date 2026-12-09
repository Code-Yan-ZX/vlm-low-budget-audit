"""Inventory source-matched, small, stable text tracks in five DSText v2 clips."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import md5
import json
import math
from pathlib import Path
import re
from shutil import copy2
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

from scripts.rres_repair.common import read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_glyph_order"
SOURCE = ROOT / "cpu_dstext_v2_temporal_source_20261203"
OUT = ROOT / "cpu_dstext_v2_track_inventory_20261203"
WORD = re.compile(r"[a-zA-Z0-9]{4,14}\Z")
FRAMES = 8


def geometry(xml, width, height, prefer_moderate):
    density = math.sqrt((247 * 28**2) / (width * height))
    tracks = defaultdict(list)
    ids = []
    for source_frame in xml:
        index = int(source_frame.get("ID"))
        ids.append(index)
        if len({obj.get("ID") for obj in source_frame}) != len(source_frame):
            raise ValueError(f"Repeated official track ID in annotation frame {index}")
        for obj in source_frame:
            if obj.get("category") != "scene":
                continue
            word = obj.get("Transcription", "").strip()
            quad = [(int(point.get("x")), int(point.get("y"))) for point in obj]
            if len(quad) != 4:
                raise ValueError("Author polygons must contain four corners")
            x, y = zip(*quad, strict=True)
            bounds = [min(x), min(y), max(x), max(y)]
            tracks[obj.get("ID")].append({"label": word.lower() if WORD.fullmatch(word) else None,
                                         "frame": index, "bounds": bounds, "polygon": quad})
    if ids != list(range(1, len(ids) + 1)):
        raise ValueError("Frame annotation keys are not contiguous 1-based indices")

    registered = []
    for key, instances in tracks.items():
        labels = {row["label"] for row in instances}
        if len(labels) != 1 or None in labels:
            continue
        first = None
        for start in range(len(instances) - FRAMES + 1):
            window = instances[start:start + FRAMES]
            frames = [row["frame"] for row in window]
            if frames != list(range(frames[0], frames[0] + FRAMES)):
                continue
            heights, centers = [], []
            for row in window:
                l, t, r, b = row["bounds"]
                if not (0 <= l < r < width and 0 <= t < b < height):
                    break
                heights.append(b - t)
                centers.append(((l + r) / 2, (t + b) / 2))
            if len(centers) != FRAMES or not 4 <= density * median(heights) < 12:
                continue
            excursion = max(math.hypot(x - centers[0][0], y - centers[0][1]) for x, y in centers)
            projected = excursion * density
            motion = 0.4 <= projected <= 8
            if first is None or motion:
                first = {"track_id": key, "label": window[0]["label"], "first_frame": frames[0],
                         "frames": [{k: r[k] for k in ("frame", "bounds", "polygon")} for r in window],
                         "median_approx_projected_height_247": density * median(heights),
                         "approx_projected_max_centroid_excursion": projected, "moderate_approx_projected_motion": motion}
            if not prefer_moderate or motion:
                break
        if first is not None:
            registered.append(first)
    return registered, len(tracks), len(ids)


def inspect_clip(clip, xml, directory, prefer_moderate):
    path = directory / "video.mp4"
    path.write_bytes(clip)
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=width,height,nb_frames,r_frame_rate", "-of", "json", str(path)]
    video, = json.loads(subprocess.run(command, check=True, capture_output=True, text=True, timeout=15).stdout)["streams"]
    rows, tracks, annotated = geometry(ElementTree.fromstring(xml), video["width"], video["height"], prefer_moderate)
    declared = int(video["nb_frames"])
    if not annotated <= declared <= annotated + 2:
        raise ValueError("Published annotation and original container frame counts disagree beyond the known end tolerance")
    return {"media": video, "annotated_frames": annotated, "all_scene_track_ids": tracks, "registered_small_tracks": len(rows),
            "tracks_with_moderate_annotated_motion": sum(row["moderate_approx_projected_motion"] for row in rows),
            "tracks": rows}


def inventory(source, out, prefer_moderate):
    receipt = source / "source_receipt.json"
    files = {row["file"]: row for row in read(receipt)["files"]}
    if set(files) != {"V2_Ann_Train.zip", "split_10.zip", "split_12.zip"}:
        raise ValueError("Expected only the author annotations and the two size-selected media archives")
    for name, asset in files.items():
        path = source / name
        if sha(path) != asset["sha256"] or md5(path.read_bytes()).hexdigest() != asset["md5"]:
            raise ValueError("An official archive differs from the captured publisher bytes")
    out.mkdir(parents=True, exist_ok=False)
    observed = []
    with ZipFile(source / "V2_Ann_Train.zip") as gold, TemporaryDirectory() as temporary:
        for name in ("split_10.zip", "split_12.zip"):
            with ZipFile(source / name) as media:
                for clip in media.namelist():
                    if not clip.endswith(".mp4"):
                        continue
                    label = clip.removesuffix(".mp4") + "_GT.xml"
                    observed.append({"archive": name, "clip": clip, "labels": label,
                                     **inspect_clip(media.read(clip), gold.read(label), Path(temporary), prefer_moderate)})
    if len(observed) != 5:
        raise ValueError("Expected five physically distinct source clips")
    census = Counter()
    for item in observed:
        census[item["clip"].split("/")[0]] += item["tracks_with_moderate_annotated_motion"]
    report = out / "inventory.json"
    save(report, {"scope": ("Source geometry only. No frame pixel decoding or OCR. Annotation motion and nominal projected "
                             "word height do not certify independent optical information across frames."),
                  "width_height_projection": "Area-only approximation to a 247-token canvas, preserving aspect ratio.",
                  "prefer_first_moderately_moving_window_if_present": prefer_moderate,
                  "frames_per_track": FRAMES, "video_parents": len(observed), "gpu_requests": 0, "training": False,
                  "moderate_track_census_by_source": dict(census), "clips": observed})
    paths = [report, receipt, *(source / name for name in files), Path(copy2(__file__, out))]
    save(out / "freeze.json", {"files": [{"path": str(p), "sha256": sha(p)} for p in paths]})
    print(verify_freeze(out), dict(census), flush=True)


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("--source", type=Path, default=SOURCE)
    args.add_argument("--out", type=Path, default=OUT)
    args.add_argument("--prefer-moderate", action="store_true")
    options = args.parse_args()
    inventory(options.source.resolve(), options.out.resolve(), options.prefer_moderate)
