"""Audit whether correctly registered low-grid video samples recover a word."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import re
from shutil import copy2, which
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.rres_auto_roi import locator
from scripts.rres_glyph_order import dstext_track_inventory as source
from scripts.rres_natural_roi.report import edit_distance
from scripts.rres_natural_readout.launch import PYTHON
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import stvqa_receiver_ocr_witness as witness
from scripts.rres_roi_readout.low_crop_stability_replay import READER, recognizer


INVENTORY = source.ROOT / "cpu_dstext_v2_track_inventory_motion_20261203"
OUT = source.ROOT / "cpu_dstext_v2_temporal_fusion_camera_smoke_20261203"
PROTOCOL = Path(__file__).resolve().parents[3] / "docs/rres_dstext_temporal_optics_prereg_20261203.md"
RECOGNIZER = READER / "en_PP-OCRv4_rec_mobile.onnx"
STOCK = UPSTREAM / ".runtime/python/qwen_vl_utils/vision_process.py"
ARMS = ("sharpest_low", "oracle_any_single_low", "aligned_mean", "phase_fusion", "wrong_phase",
        "repeated_anchor_splat", "native_on_sharpest_frame")
PIXELS, READER_SIDE, PAD, PHASE_SPACING = 247 * 28**2, 112, .125, 2.0


def digest(data):
    return sha256(data).hexdigest()


def command(args):
    result = subprocess.run(args, capture_output=True, timeout=180)
    if result.returncode != 0:
        raise ValueError(f"{Path(args[0]).name} failed: {result.stderr.decode(errors='replace')[:2048]}")
    return result.stdout


def low_shapes(shapes):
    snippet = ("import json,sys; sys.path.insert(0,sys.argv[1]); import torch; "
               "from qwen_vl_utils import smart_resize; assert not torch.cuda.is_initialized(); "
               "print(json.dumps([smart_resize(h,w,factor=28,min_pixels=int(sys.argv[3]),max_pixels=int(sys.argv[3])) "
               "for w,h in json.loads(sys.argv[2])]))")
    sizes = sorted(shapes)
    result = subprocess.run([str(PYTHON), "-B", "-c", snippet, str(STOCK.parents[1]), json.dumps(sizes), str(PIXELS)],
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True, capture_output=True, timeout=30)
    return {wh: (w, h) for wh, (h, w) in zip(sizes, json.loads(result.stdout), strict=True)}


def probe(path, clip):
    raw = json.loads(command(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_frames",
                              "-show_entries", "frame=best_effort_timestamp,pkt_duration,width,height:stream",
                              "-of", "json", str(path)]))
    stream, = raw["streams"]
    ann_count, video_count = clip["annotated_frames"], int(clip["media"]["nb_frames"])
    wh = (stream["width"], stream["height"])
    if (wh != (clip["media"]["width"], clip["media"]["height"]) or video_count != len(raw["frames"])
            or int(stream["nb_frames"]) != video_count or not ann_count <= video_count <= ann_count + 2
            or stream["r_frame_rate"] != clip["media"]["r_frame_rate"]
            or stream.get("sample_aspect_ratio", "1:1") not in ("1:1", "0:1", "N/A")
            or int(stream.get("tags", {}).get("rotate", 0)) or any(e.get("rotation", 0) for e in stream.get("side_data_list", ()))):
        raise ValueError("Published dimensions, timestamps, aspect, rotation or annotation-to-frame count disagree")
    pts = [int(row["best_effort_timestamp"]) for row in raw["frames"]]
    if any((row["width"], row["height"]) != wh for row in raw["frames"]) or any(a >= b for a, b in zip(pts, pts[1:])):
        raise ValueError("Presentation PTS must be strictly increasing and keep the original frame raster")
    return wh, Fraction(stream["time_base"]), pts


def decode(path, wanted, wh, time_base, all_pts, transform):
    if not wanted or sorted(set(wanted)) != wanted or wanted[0] < 1 or wanted[-1] > len(all_pts):
        raise ValueError("Requested author 1-based presentation index is missing or repeated")
    # showinfo is placed immediately after the frame selector, before RGB packing.
    choose = "+".join(f"eq(n,{i - 1})" for i in wanted)
    args = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "info", "-xerror", "-threads", "2", "-copyts", "-noautorotate", "-i", str(path),
            "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", f"select='{choose}',showinfo", "-vsync", "0",
            "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    expected_bytes = wh[0] * wh[1] * 3
    rows = {}
    started = perf_counter()
    with TemporaryDirectory() as tmp:
        evidence = Path(tmp) / "ffmpeg.log"
        with evidence.open("wb") as diagnostic, subprocess.Popen(args, stdout=subprocess.PIPE, stderr=diagnostic) as p:
            try:
                for i in wanted:
                    raw = p.stdout.read(expected_bytes)
                    if len(raw) != expected_bytes:
                        raise ValueError(f"A mapped official frame is absent or truncated at index {i}")
                    t0 = perf_counter()
                    image = Image.frombytes("RGB", wh, raw)
                    rows[i] = (transform(i, image), digest(raw), perf_counter() - t0)
                if p.stdout.read(1) or p.wait(timeout=120):
                    raise ValueError("Decode returned unexpected frames or failed")
            finally:
                if p.poll() is None:
                    p.kill()
        report = evidence.read_text(errors="replace")
    base = re.search(r"config in time_base: (\d+/\d+)", report)
    observed = [(int(n), int(pts)) for n, pts in re.findall(r"n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:", report)]
    expected = [(k, all_pts[i - 1]) for k, i in enumerate(wanted)]
    if base is None or Fraction(base[1]) != time_base or observed != expected:
        raise ValueError(f"Independent decoded PTS disagree at official indices: expected {expected}, observed {observed}")
    return rows, perf_counter() - started


def validate_annotations(xml, clip, tracks):
    frames = list(ElementTree.fromstring(xml))
    if [int(frame.get("ID")) for frame in frames] != list(range(1, clip["annotated_frames"] + 1)):
        raise ValueError("Source XML no longer has consecutive 1-based official indices")
    for track in tracks:
        planned = [frame["frame"] for frame in track["frames"]]
        if planned != list(range(track["first_frame"], track["first_frame"] + 8)) or planned[-1] > len(frames):
            raise ValueError("Frozen record must contain exactly eight valid consecutive frames")
        for item in track["frames"]:
            candidates = [obj for obj in frames[item["frame"] - 1] if obj.get("ID") == track["track_id"]]
            if len(candidates) != 1:
                raise ValueError(f"Released XML does not uniquely assign this track at frame {item['frame']}")
            obj, = candidates
            points = [[int(point.get("x")), int(point.get("y"))] for point in obj]
            if (obj.get("category") != "scene" or obj.get("Transcription", "").strip().casefold() != track["label"].casefold()
                    or points != item["polygon"]):
                raise ValueError(f"Original track transcription or quadrilateral differs at {item['frame']}")


def transform_points(cv2, points, matrix):
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float64).reshape(1, -1, 2), matrix)[0]


def geometry(cv2, native_wh, low_wh, track):
    quad = np.asarray([frame["polygon"] for frame in track["frames"]], dtype=np.float64)
    if quad.shape != (8, 4, 2) or np.any(quad < 0) or np.any(quad >= native_wh):
        raise ValueError("A registered text polygon is missing or outside its exact source raster")
    if any(not cv2.isContourConvex(q.astype(np.float32)) or cv2.contourArea(q.astype(np.float32), oriented=True) <= 0 for q in quad):
        raise ValueError("A registered text polygon is crossed, degenerate, or reversed")
    # XML sometimes changes its first vertex without changing the polygon or winding.
    # Keep the author's first-frame anchor and transport the corner numbering by shape.
    rolls = [0]
    for index in range(1, len(quad)):
        previous = quad[index - 1] - quad[index - 1].mean(axis=0)
        current = quad[index] - quad[index].mean(axis=0)
        old_shape, new_shape = (a / np.linalg.norm(a) for a in (previous, current))
        rotation = min(range(4), key=lambda k: np.square(old_shape - np.roll(new_shape, k, axis=0)).sum())
        quad[index] = np.roll(quad[index], rotation, axis=0)
        rolls.append(rotation)
        a, b = quad[index - 1, 1] - quad[index - 1, 0], quad[index, 1] - quad[index, 0]
        similarity = np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
        if similarity < np.cos(np.deg2rad(35)):
            raise ValueError("Consecutive text contours have an unresolved pose rotation greater than 35 degrees")
    low = (quad + .5) * (np.asarray(low_wh) / native_wh) - .5
    horizontal = (np.linalg.norm(low[:, 1] - low[:, 0], axis=1) + np.linalg.norm(low[:, 2] - low[:, 3], axis=1)) / 2
    vertical = (np.linalg.norm(low[:, 3] - low[:, 0], axis=1) + np.linalg.norm(low[:, 2] - low[:, 1], axis=1)) / 2
    median = np.array([np.median(horizontal), np.median(vertical)])
    wh = tuple(max(5, ceil(size * PHASE_SPACING * (1 + 2 * PAD))) for size in median)
    fit = tuple(max(1, round(n / max(wh) * READER_SIDE)) for n in wh)
    offset = tuple((READER_SIDE - n) // 2 for n in fit)
    return low, quad, wh, fit, offset, median, rolls


def rectification(cv2, quad, wh):
    margin = PAD / (1 + 2 * PAD)
    unit = np.array([[margin, margin], [1 - margin, margin], [1 - margin, 1 - margin], [margin, 1 - margin]])
    dest = (unit * (np.asarray(wh) - 1)).astype(np.float32)
    return cv2.getPerspectiveTransform(quad.astype(np.float32), dest)


def aligned(cv2, image, matrix, wh):
    return cv2.warpPerspective(np.asarray(image), matrix, wh, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))


def samples(cv2, frame, matrix, wh):
    w, h = wh
    region = transform_points(cv2, [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)], np.linalg.inv(matrix))
    lo = np.maximum(0, np.floor(region.min(axis=0)).astype(int))
    hi = np.minimum((frame.width, frame.height), np.ceil(region.max(axis=0)).astype(int) + 1)
    y, x = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
    xy = transform_points(cv2, np.stack([x.ravel(), y.ravel()], axis=1), matrix)
    keep = ((xy >= 0) & (xy <= (w - 1, h - 1))).all(axis=1)
    if not keep.any():
        raise ValueError("No exact low-grid samples intersect an authored quadrilateral")
    return xy[keep], np.asarray(frame)[y.ravel()[keep], x.ravel()[keep]]


def splat(xy, colors, wh):
    w, h = wh
    counts, sums = np.zeros(w * h), np.zeros((w * h, 3))
    base = np.floor(xy).astype(int)
    frac = xy - base
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        neighbor = base + (dx, dy)
        weight = np.where((dx, dy), frac, 1 - frac).prod(axis=1)
        keep = ((neighbor >= 0) & (neighbor < (w, h))).all(axis=1) & (weight > 1e-8)
        index = neighbor[keep, 0] + neighbor[keep, 1] * w
        np.add.at(counts, index, weight[keep])
        np.add.at(sums, index, weight[keep, None] * colors[keep])
    return (sums / np.maximum(counts[:, None], 1e-8)).reshape(h, w, 3), counts.reshape(h, w)


def canvas(data, fit, offset):
    source = Image.fromarray(np.uint8(np.clip(np.rint(data), 0, 255)), "RGB")
    fitted = source.resize(fit, Image.Resampling.BICUBIC)
    output = Image.new("RGB", (READER_SIDE, READER_SIDE), (128, 128, 128))
    output.paste(fitted, offset)
    return output


def fuse(cv2, readers, track, frames, native_wh, low_wh, time_base, pts):
    started = perf_counter()
    read_times = []
    low, source_quad, wh, fit, offset, medians, rolls = geometry(cv2, native_wh, low_wh, track)
    maps = [rectification(cv2, q, wh) for q in low]
    images = [frames[row["frame"]][0] for row in track["frames"]]
    warped = [aligned(cv2, im, mat, wh) for im, mat in zip(images, maps, strict=True)]
    single = [canvas(im, fit, offset) for im in warped]
    sharpness = [float(cv2.Laplacian(im.mean(axis=2), cv2.CV_64F)[1:-1, 1:-1].var()) for im in warped]
    best = int(np.argmax(sharpness))
    mean = np.mean(warped, axis=0)
    grids = [samples(cv2, im, mat, wh) for im, mat in zip(images, maps, strict=True)]
    phases = np.array([transform_points(cv2, [q.mean(axis=0).round()], mat)[0] for q, mat in zip(low, maps, strict=True)])
    phase_error = (np.roll(phases, -3, axis=0) - phases + PHASE_SPACING / 2) % PHASE_SPACING - PHASE_SPACING / 2
    xy, rgb = (np.concatenate(parts) for parts in zip(*grids, strict=True))
    wrong_xy = np.concatenate([p + shift for (p, _), shift in zip(grids, phase_error, strict=True)])
    true, true_weight = splat(xy, rgb, wh)
    wrong, wrong_weight = splat(wrong_xy, rgb, wh)
    anchor, anchor_weight = splat(*grids[best], wh)
    common = (true_weight > 1e-8) & (wrong_weight > 1e-8)
    im_outputs = {"sharpest_low": single[best], "aligned_mean": canvas(mean, fit, offset),
                  "phase_fusion": canvas(np.where(common[..., None], true, mean), fit, offset),
                  "wrong_phase": canvas(np.where(common[..., None], wrong, mean), fit, offset),
                  "repeated_anchor_splat": canvas(np.where(anchor_weight[..., None] > 1e-8, anchor, warped[best]), fit, offset)}
    compute = perf_counter() - started

    def learnless(im):
        t0 = perf_counter()
        response = witness.transcribe(*readers, im)
        read_times.append(perf_counter() - t0)
        return response | {"reader_rgb_sha256": digest(im.tobytes())}

    reads = [learnless(im) for im in single]
    output = {name: (reads[best] if name == "sharpest_low" else learnless(im)) for name, im in im_outputs.items()}
    frame_index = [entry["frame"] for entry in track["frames"]]
    selected = [pts[i - 1] for i in frame_index]
    frame_rows = [{"author_frame_index": i, "decoded_index_zero_based": i - 1, "pts": t,
                   "timestamp_seconds": float(time_base * t), "source_rgb_sha256": frames[i][1],
                   "low_rgb_sha256": digest(frames[i][0].tobytes()), "sharpness": s, "ocr": recognition}
                  for i, t, s, recognition in zip(frame_index, selected, sharpness, reads, strict=True)]
    return {"frames": frame_rows, "optical_latency_seconds": float((selected[-1] - selected[0]) * time_base),
            "time_base": str(time_base), "selected_sharpest_author_frame": frame_index[best],
            "rectified_wh": list(wh), "registered_median_low_width_height": medians.tolist(),
            "corner_cyclic_rolls_in_author_order": rolls,
            "receiver_fit_wh": list(fit), "receiver_offset_xy": list(offset), "reader": output,
            "same_splat_sample_counts": [len(p) for p, _ in grids], "splat_common_coverage": float(common.mean()),
            "wrong_phase_delta_common_grid": phase_error.tolist(), "wrong_phase_mean_squared_delta": float(np.mean(phase_error**2)),
            "geometric_fusion_cpu_seconds": compute, "ppocr_cpu_seconds_all_reads": sum(read_times)}, im_outputs, source_quad[best]


def score_row(row, label):
    gold = label.casefold().strip()

    def score(reply):
        candidate = reply["text"].casefold().strip()
        return {"exact": candidate == gold, "cer": edit_distance(candidate, gold) / len(gold)}

    values = {k: score(v) for k, v in row["reader"].items()}
    singles = [score(frame["ocr"]) for frame in row["frames"]]
    values["oracle_any_single_low"] = {"exact": any(x["exact"] for x in singles), "cer": min(x["cer"] for x in singles)}
    return values


def aggregate(results, expected):
    comparisons = ("sharpest_low", "oracle_any_single_low", "aligned_mean", "wrong_phase", "repeated_anchor_splat")
    scores = {arm: {"exact": sum(r["scores"][arm]["exact"] for r in results), "denominator_including_failures": expected,
                    "mean_cer_completed": (sum(r["scores"][arm]["cer"] for r in results) / len(results)) if results else None} for arm in ARMS}
    deltas = {}
    for arm in comparisons:
        d = [int(r["scores"]["phase_fusion"]["exact"]) - int(r["scores"][arm]["exact"]) for r in results]
        deltas[arm] = {"rescues": d.count(1), "harms": d.count(-1), "net": sum(d)}
    return {"expected_tracks": expected, "completed_tracks": len(results), "arms": scores, "phase_fusion_minus": deltas}


def locator_keys(clip):
    name = clip["clip"]
    category = clip.get("source_stratum", name.split("/")[0])
    match = re.fullmatch(r"Video_\d+_(\d+)_\d+\.mp4", Path(name).name)
    family = f"{category}:{match[1] if match else 'unresolved_recording'}"
    return category, family


def assets(clip, directory, source_dir, pinned):
    if "media_path" in clip or "labels_path" in clip:
        video, labels = (Path(clip[key]).resolve(strict=True) for key in ("media_path", "labels_path"))
        if video not in pinned or labels not in pinned:
            raise ValueError("Materialized media or XML is outside the registered input freeze")
        return video, labels.read_bytes(), sha(video), sha(labels)
    archives = [source_dir / clip["archive"], source_dir / "V2_Ann_Train.zip"]
    if not set(archives) <= pinned:
        raise ValueError("The original archives are absent from the registered input freeze")
    with ZipFile(archives[0]) as media, ZipFile(archives[1]) as labels:
        payload, xml = media.read(clip["clip"]), labels.read(clip["labels"])
    video = directory / "source.mp4"
    video.write_bytes(payload)
    return video, xml, digest(payload), digest(xml)


def selected_clips(inventory, scope):
    for clip in inventory["clips"]:
        category, family = locator_keys(clip)
        if scope == "camera" and category.casefold() not in ("driving", "activity", "camera"):
            continue
        tracks = [track for track in clip["tracks"] if track["moderate_approx_projected_motion"]]
        ids = [track["track_id"] for track in tracks]
        if len(ids) != len(set(ids)) or any(t.get("rule_stratum", "strict") not in ("strict", "stable_window") for t in tracks):
            raise ValueError("An inventory stream must have one window per track and a known enrollment stratum")
        yield clip, category, family, tracks


def quality_gate(strict, per_clip, per_family, clean):
    oracle = "oracle_any_single_low"
    rescues = [key for key, values in per_family.items()
               if "unresolved_recording" not in key and values["phase_fusion_minus"][oracle]["net"] > 0]
    return {"strict_tracks": strict["expected_tracks"], "strict_clips": len(per_clip),
            "strict_recording_families": len(per_family), "net_oracle_rescue_families": rescues,
            "source_family_interpretation": "Conservative source category and middle index of publisher clip name. Adjacent segments in the same family count once.",
            "passed": clean and strict["expected_tracks"] >= 12 and len(per_clip) >= 4 and len(rescues) >= 3
            and all(strict["phase_fusion_minus"][arm]["net"] > 0 for arm in ("aligned_mean", "wrong_phase"))}


def run(inventory_path, source_dir, out, scope):
    if out.exists():
        raise FileExistsError(out)
    if inventory_path.name != "inventory.json":
        raise ValueError("Expected a frozen publisher-track inventory.json")
    freeze_pin = verify_freeze(inventory_path.parent)
    inventory_freeze = inventory_path.parent / "freeze.json"
    pinned = {Path(row["path"]).resolve() for row in read(inventory_freeze)["files"]}
    if inventory_path not in pinned or sha(RECOGNIZER) != witness.MODEL_SHA:
        raise ValueError("The inventory or OCR checkpoint differs from its freeze")
    inventory = read(inventory_path)
    plans = list(selected_clips(inventory, scope))
    if not plans or not any(tracks for *_, tracks in plans):
        raise ValueError("The frozen inventory contains no registered tracks in the requested scope")
    shapes = low_shapes({(c["media"]["width"], c["media"]["height"]) for c, *_ in plans})
    cv2 = locator._pinned_module("cv2", locator.CV_ROOT, "5.0.0")
    cv2.setNumThreads(1)
    readers = recognizer(RECOGNIZER)
    out.mkdir(parents=True)
    snapshot = Path(copy2(__file__, out))
    protocol = out / PROTOCOL.name
    copy2(PROTOCOL, protocol)
    root_stage = out / "stage.json"
    save(root_stage, {"stage": "running", "inventory_freeze_sha256": freeze_pin, "scope": scope, "gpu_requests": 0})
    results, failures, stream_rows, expected, written = [], [], [], [], []
    for clip, category, family, tracks in plans:
        common = {"clip": clip["clip"], "source_stratum": category, "recording_family": family}
        planned = [{**common, "track_id": t["track_id"], "rule_stratum": t.get("rule_stratum", "strict")} for t in tracks]
        expected.extend(planned)
        if not tracks:
            stream_rows.append({**common, "planned_tracks": 0, "status": "inventory_has_no_eligible_tracks"})
            continue
        with TemporaryDirectory() as tmp:
            try:
                video, xml, video_sha, xml_sha = assets(clip, Path(tmp), source_dir, pinned)
                validate_annotations(xml, clip, tracks)
                wh, time_base, pts = probe(video, clip)
                frame_ids = sorted({f["frame"] for t in tracks for f in t["frames"]})
                low_wh = shapes[wh]
                frames, decode_time = decode(video, frame_ids, wh, time_base, pts,
                                             lambda _, image: image.resize(low_wh, Image.Resampling.BICUBIC))
            except (ValueError, OSError, subprocess.SubprocessError, KeyError) as error:
                stream_rows.append({**common, "planned_tracks": len(tracks), "status": "failed", "error": repr(error)})
                failures.extend(dict(p, phase="clip_decode_or_alignment", error=repr(error)) for p in planned)
                continue
            passed, native_needed = [], defaultdict(list)
            for identity, track in zip(planned, tracks, strict=True):
                try:
                    row, images, source_quad = fuse(cv2, readers, {"frames": track["frames"]}, frames, wh, low_wh, time_base, pts)
                    native_needed[row["selected_sharpest_author_frame"]].append((track["track_id"], source_quad,
                                                                                 row["receiver_fit_wh"], row["receiver_offset_xy"]))
                    passed.append((identity | row, images, track["label"]))
                except (ValueError, RuntimeError, ArithmeticError, cv2.error) as error:
                    failures.append(dict(identity, phase="track_geometry_or_optical_assay", error=repr(error)))
            if passed:
                def native_crop(i, image):
                    return {uid: canvas(aligned(cv2, image, rectification(cv2, q, tuple(fit)), tuple(fit)), tuple(fit), tuple(offset))
                            for uid, q, fit, offset in native_needed[i]}

                try:
                    natives, native_seconds = decode(video, sorted(native_needed), wh, time_base, pts, native_crop)
                    for row, images, label in passed:
                        image = natives[row["selected_sharpest_author_frame"]][0][row["track_id"]]
                        t0 = perf_counter()
                        row["reader"]["native_on_sharpest_frame"] = witness.transcribe(*readers, image) | {"reader_rgb_sha256": digest(image.tobytes())}
                        row["native_ppocr_cpu_seconds"] = perf_counter() - t0
                        images["native_on_sharpest_frame"] = image
                        dst = out / "crops" / Path(clip["clip"]).stem / row["track_id"]
                        dst.mkdir(parents=True, exist_ok=False)
                        for name, crop in images.items():
                            path = dst / f"{name}.png"
                            crop.save(path)
                            written.append(path)
                        row.update({"label": label, "scores": score_row(row, label), "crop_path": str(dst.relative_to(out))})
                        results.append(row)
                except (ValueError, OSError, subprocess.SubprocessError, RuntimeError, cv2.error) as error:
                    native_seconds = None
                    completed_keys = {(v["clip"], v["track_id"]) for v in results}
                    failures.extend({k: row[k] for k in planned[0]} | {"phase": "native_diagnostic", "error": repr(error)} for row, _, _ in passed
                                    if (row["clip"], row["track_id"]) not in completed_keys)
            else:
                native_seconds = None
            stream_rows.append({**common, "planned_tracks": len(tracks), "status": "decoded", "source_wh": list(wh),
                                "source_mp4_sha256": video_sha, "author_xml_sha256": xml_sha, "annotation_frames": clip["annotated_frames"],
                                "decoded_presentation_frame_count": len(pts), "unannotated_tail_count": len(pts) - clip["annotated_frames"],
                                "first_presentation_pts": pts[0], "time_base": str(time_base), "low_wh": list(low_wh),
                                "low_image_grid_thw": [1, low_wh[1] // 14, low_wh[0] // 14], "actual_low_visual_tokens": low_wh[0] * low_wh[1] // 784,
                                "low_decoded_frames": len(frames), "low_decode_resize_cpu_seconds_including_pipe": decode_time,
                                "low_resize_rgb_hash_cpu_seconds": sum(entry[2] for entry in frames.values()),
                                "source_native_diagnostic_decode_cpu_seconds": native_seconds})

    if len(results) + len(failures) != len(expected):
        raise ValueError("Every enrolled word must have a recorded outcome or an explicit failure")

    def by(field, inventory_rows=expected):
        counts = Counter(r[field] for r in inventory_rows)
        return {value: aggregate([r for r in results if r[field] == value and
                                 (inventory_rows is expected or r["rule_stratum"] == "strict")], count)
                for value, count in sorted(counts.items())}

    per_clip, per_family, by_rule = by("clip"), by("recording_family"), by("rule_stratum")
    strict = [row for row in expected if row["rule_stratum"] == "strict"]
    decision = quality_gate(by_rule.get("strict", aggregate([], 0)), by("clip", strict), by("recording_family", strict),
                            scope == "camera" and not failures)
    report = out / "report.json"
    save(report, {"scope": scope, "source_freeze_sha256": freeze_pin, "planned_tracks": len(expected), "completed_tracks": len(results),
                  "gpu_requests": 0, "training": False, "failures": failures, "expected": expected, "stream_details": stream_rows,
                  "per_clip": per_clip, "per_recording_family": per_family, "cohorts": by_rule, "decision": decision,
                  "results": results, "whole": aggregate(results, len(expected)),
                  "optical_time": "Last minus first acquisition PTS. Separate from one machine's CPU decoding, processing and OCR costs.",
                  "scoring": "Exact ASCII word (case and external whitespace ignored). Single-oracle CER is best individual CER. Failures count in every exact denominator. Native source diagnostic rereads only the label-free sharpest low frame separately.",
                  "fusion": "Warp mean is bilinear aligned mean. Phase fusion splats only real integer low-grid samples at their annotated rectified subpixel coordinates. Wrong-phase cyclically reassigns modulo-2 center phase shifts among the same eight frames; it uses identical colors and kernel and an identical common support/fallback mask. Repeating the anchor would produce the same splat ratios, so the anchor control runs it once.",
                  "corner_correspondence": "Keep the first author's polygon order. On later frames cyclically reindex the same four vertices to minimize centered, normalized shape difference to the immediately previous correspondence. Preserve winding and fail a remaining first-edge angle jump over 35 degrees.",
                  "processor": {"ffmpeg_version": command(["ffmpeg", "-version"]).decode().splitlines()[0], "cpu_ocr_backend": readers[0].get_providers(),
                                "recognizer_sha256": witness.MODEL_SHA, "opencv_version": cv2.__version__, "target_area": PIXELS,
                                "crop_wh": [READER_SIDE, READER_SIDE], "crop_visual_tokens": 16}})
    save(root_stage, {"stage": "complete" if not failures else "complete_with_failures", "scope": scope,"planned_tracks": len(expected),
                      "completed_tracks": len(results), "failures": len(failures), "report_sha256": sha(report), "gpu_requests": 0})
    paths = [snapshot, protocol, report, root_stage, inventory_freeze, inventory_path, STOCK, RECOGNIZER,
             Path(witness.__file__), Path(which("ffmpeg")), Path(which("ffprobe")), *written]
    save(out / "freeze.json", {"files": [{"path": str(p), "sha256": sha(p)} for p in paths]})
    print(verify_freeze(out), len(results), len(expected), decision, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--inventory", type=Path, default=INVENTORY / "inventory.json")
    p.add_argument("--source", type=Path, default=source.SOURCE)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--scope", choices=("camera", "all"), default="camera")
    a = p.parse_args()
    run(a.inventory.resolve(strict=True), a.source.resolve(), a.out.resolve(), a.scope)
