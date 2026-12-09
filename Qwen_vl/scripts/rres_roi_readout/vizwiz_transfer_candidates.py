"""Freeze a metadata-only, human-grounded VizWiz transfer candidate panel."""

from argparse import ArgumentParser
import ast
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO, RawIOBase, StringIO
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

from scripts.rres_repair.common import MAX_PIXELS, MIN_PIXELS, ROOT, UPSTREAM, save, sha, verify_freeze
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote


QWEN = Path(__file__).resolve().parents[2]
OUTPUT = QWEN / "outputs/rres_roi_readout/cpu_vizwiz_transfer_candidates_20261202"
PILOT = QWEN / "outputs/rres_roi_readout/cpu_operational_oracle_20261202/prepare.py"
RESIZE = UPSTREAM / ".runtime/python/qwen_vl_utils/vision_process.py"
GEOMETRY = QWEN / "scripts/rres_foveated_canvas/data.py"
TOPIC = QWEN / "scripts/rres_auto_roi/locator.py"
CODE_PINS = {
    PILOT: "27d55f4384f84e0fe20068b41363366b5996f05ae128fdb65cff6117b54f0939",
    RESIZE: "77a14dda7d6f3ddf1a1280c75d14f3424155d409296accdee8fb7ebbe883866e",
    GEOMETRY: "d905a21ab959e7650b8cb5f9b52cab9aef813e357f558c1fc8285f85eee4eb13",
    TOPIC: "af60801c50dcb5f5af14ccaedcf73459c2214e22fb8bb95be480068c64e5ddc5",
}
GROUNDING = "https://vizwiz.cs.colorado.edu/VizWiz_final/VizWiz_grounding/annotations.zip"
SKILLS = "https://raw.githubusercontent.com/chiutaiyin/Vision-Skills/master/csv/vizwiz_skill_typ_train.csv"
SOURCES = {"annotations.zip": (GROUNDING, "9cea4eecd113039c24960480b82dabc7bdfd3003d1d77c18372dbae4c4528c3d"),
           "vizwiz_skill_typ_train.csv": (SKILLS, "8c41fd7146910bef9cc1aa2e9b49c9c55f8c740f1bd29951826b561e3fd932c2")}
IMAGE_URL = "https://vizwiz.cs.colorado.edu/VizWiz_final/images/train.zip"
IMAGE_SIZE = 11298421598
IMAGE_ETAG = '"2a1703b5e-59afdc1e58080"'
SINGLE_FIELD = re.compile(r"[\w]+(?:[-./:&+'’][\w]+)*\Z", re.UNICODE)
PRIOR_ID = re.compile(rb"\bVizWiz[_:/-]train[_:/ -]0*(\d+)\b", re.IGNORECASE)
SALT = "rres-vizwiz-transfer-20261202"


def publisher_bytes(directory):
    data = {}
    directory.mkdir()
    for name, (url, digest) in SOURCES.items():
        with urlopen(url, timeout=30) as response:
            payload = response.read(2_000_001)
        if len(payload) > 2_000_000 or sha256(payload).hexdigest() != digest:
            raise ValueError(f"Publisher annotation pin differs for {url}")
        (directory / name).write_bytes(payload)
        data[name] = payload
    return data


def load_functions():
    """Reuse only the pinned geometry and text-rule functions without the image runtime."""
    names = {PILOT: {"context_grid"}, GEOMETRY: {"geometry_fields"},
             RESIZE: {"smart_resize", "ceil_by_factor", "round_by_factor", "floor_by_factor"},
             TOPIC: {"question_hints", "_READOUT", "_QUANTITY_UNITS", "_LEFT", "_RIGHT", "_TOP", "_BOTTOM",
                     "_CENTER", "_NUMERIC", "_SHORT"}}
    source = {"math": math, "re": re, "IMAGE_FACTOR": 28, "MAX_RATIO": 200,
              "MIN_PIXELS": MIN_PIXELS, "MAX_PIXELS": MAX_PIXELS}
    for path, digest in CODE_PINS.items():
        if sha(path) != digest:
            raise ValueError(f"Pinned geometry dependency changed: {path}")
        syntax = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        syntax.body = [node for node in syntax.body if (
            isinstance(node, ast.FunctionDef) and node.name in names[path]
            or isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names[path])]
        exec(compile(syntax, str(path), "exec"), source)
    return source


def old_identity_rosters():
    ids, hits, checked, oversized = set(), [], 0, 0
    for root in (ROOT / "Qwen_vl/outputs", QWEN / "outputs"):
        for path in root.rglob("*.json"):
            if not (any(word in path.name for word in ("manifest", "roster", "panel")) and path.is_file()
                    and not any(part in path.parts for part in ("snapshot", "attempts", "analysis"))):
                continue
            if path.stat().st_size > 16_000_000:
                oversized += 1
                continue
            checked += 1
            matches = {int(number) for number in PRIOR_ID.findall(path.read_bytes())}
            if matches:
                ids.update(matches)
                hits.append({"path": str(path), "train_image_ids": sorted(matches)})
    return ids, {"identity_metadata_examined": checked, "abovemax_identity_metadata": oversized,
                 "dataset_qualified_id_hits": hits, "raster_deduplication_pending": True}


def source_id(filename):
    match = re.fullmatch(r"VizWiz_train_(\d+)\.jpg", filename)
    if not match:
        raise ValueError(f"Invalid original TRAIN image ID: {filename}")
    return int(match[1])


def catalog(data, prior_ids):
    with ZipFile(BytesIO(data["annotations.zip"])) as archive:
        grounding = json.loads(archive.read("train_grounding.json"))
    skill_rows = csv.DictReader(StringIO(data["vizwiz_skill_typ_train.csv"].decode("utf-8")))
    skills = {source_id(row["IMG"]): row for row in skill_rows}
    functions = load_functions()
    flow, rows = Counter({"grounding_train": len(grounding)}), []
    for image_name, annotation in grounding.items():
        iid = source_id(image_name)
        if (skill := skills.get(iid)) is None:
            continue
        flow["skill_id_join"] += 1
        question = annotation["question"]
        text_votes = int(skill["TXT"])
        if text_votes < 4 or normalized_vote(skill["QSN"]) != normalized_vote(question):
            continue
        flow["four_of_five_text_and_same_question"] += 1
        topic = functions["question_hints"](question)["text_readout"]
        flow["previous_question_rule_triggers"] += topic
        answer = annotation["most_common_answer"]
        alias = normalized_vote(answer)
        answers = annotation["answers"]
        votes = sum(normalized_vote(candidate) == alias for candidate in answers)
        if (len(answers) != 10 or votes < 6 or len(alias) > 32 or not SINGLE_FIELD.fullmatch(alias)
                or alias in {"yes", "no", "none", "unknown", "unreadable", "unanswerable", "unsuitable"}
                or re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", normalized_vote(question))):
            continue
        flow["literal_six_of_ten"] += 1
        w, h = annotation["width"], annotation["height"]
        polygon = annotation["answer_grounding"]
        if not isinstance(polygon, list) or len(polygon) < 3:
            continue
        x = [point["x"] for point in polygon]
        y = [point["y"] for point in polygon]
        x0, y0, x1, y1 = min(x), min(y), max(x), max(y)
        if (any(not math.isfinite(v) for v in x + y) or not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)):
            continue
        flow["finite_in_frame_polygon_bounds"] += 1
        geo = functions["geometry_fields"](functions["smart_resize"], (w, h))
        context = functions["context_grid"](geo["A_grid"])
        if context is None or math.prod(geo["C_grid"]) <= math.prod(geo["A_grid"]):
            continue
        flow["native_budget_and_uniform_gain_geometry"] += 1
        bw, bh = x1 - x0, y1 - y0
        inner = [x0 / w, y0 / h, x1 / w, y1 / h]
        dx, dy = bw / (8 * w), bh / (8 * h)
        crop = [max(0, inner[0] - dx), max(0, inner[1] - dy), min(1, inner[2] + dx), min(1, inner[3] + dy)]
        crop_fraction = (crop[2] - crop[0]) * (crop[3] - crop[1])
        crop_aspect = max(bw / bh, bh / bw)
        if crop_fraction >= 0.06 or crop_aspect > 8:
            continue
        flow["compact_human_grounding"] += 1
        if iid in prior_ids:
            flow["earlier_dataset_qualified_id"] += 1
            continue
        slack, distortion, _, context_h, context_w = context
        rows.append({"id": f"VizWiz_TRAIN_{iid:08d}", "parent": f"VizWiz:image:{iid:08d}",
                     "source_image_id": image_name, "image_wh": [w, h], "source_split": "train",
                     "question": question, "answers": answers, "gold": answer, "matched_votes": votes,
                     "human_text_skill_votes": text_votes, "previous_question_rule_triggers": topic,
                     "human_answer_polygon_xy": polygon, "polygon_bounds_xyxy": [x0, y0, x1, y1],
                     "bbox_normalized_xyxy": inner, "crop_normalized_xyxy": crop, "padded_crop_area_fraction": crop_fraction,
                     "unpadded_box_aspect": crop_aspect, "native_grounding_height_px": 14 * geo["A_grid"][1] * bh / h,
                     "native": {"grid_thw": geo["A_grid"], "requested_pixels": geo["A_pixels"]},
                     "uniform118": {"grid_thw": geo["C_grid"], "requested_pixels": geo["C_pixels"]},
                     "matched_pair": {"context_grid_thw": [1, context_h * 2, context_w * 2], "crop_grid_thw": [1, 8, 8],
                                      "slots_below_native": slack, "context_aspect_distortion": distortion},
                     "rank": sha256(f"{SALT}/{image_name}".encode()).hexdigest()})
    rows.sort(key=lambda row: row["rank"])
    if len(rows) != 89 or len({row["parent"] for row in rows}) != len(rows):
        raise ValueError(f"Expected 89 unique qualifying metadata rows, got {len(rows)}. Census {dict(flow)}")
    return rows, flow


class PublisherIndex(RawIOBase):
    """Seek through publisher ZIP metadata under an exact, bounded byte-range contract."""

    def __init__(self):
        self.position = 0
        self.bytes_read = 0

    def seek(self, offset, whence=0):
        self.position = (0, self.position, IMAGE_SIZE)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, length=-1):
        remainder = IMAGE_SIZE - self.position
        length = remainder if length < 0 else min(length, remainder)
        if not length:
            return b""
        if length < 0 or self.bytes_read + length > 8_000_000:
            raise ValueError("The publisher ZIP directory exceeded its bounded metadata read")
        end = self.position + length - 1
        span = f"{self.position}-{end}"
        request = Request(IMAGE_URL, headers={"Range": f"bytes={span}", "Accept-Encoding": "identity", "If-Range": IMAGE_ETAG})
        with urlopen(request, timeout=30) as response:
            if (response.status != 206 or response.headers.get("Content-Range") != f"bytes {span}/{IMAGE_SIZE}"
                    or response.headers.get("ETag") != IMAGE_ETAG):
                raise ValueError("Pinned publisher ZIP range response changed")
            chunk = response.read(length + 1)
        if len(chunk) != length:
            raise ValueError(f"Short publisher ZIP range {span}")
        self.position += length
        self.bytes_read += length
        return chunk


def bind_members(rows):
    index = PublisherIndex()
    with ZipFile(index) as image_archive:
        total_images = sum(not entry.is_dir() for entry in image_archive.infolist())
        for row in rows:
            name = f"train/{row['source_image_id']}"
            member = image_archive.getinfo(name)
            row["source_image_zip_member"] = {"name": name, "local_header_offset": member.header_offset,
                                               "compressed_bytes": member.compress_size, "bytes": member.file_size,
                                               "compression": member.compress_type, "crc32": f"{member.CRC:08x}"}
    return {"url": IMAGE_URL, "bytes": IMAGE_SIZE, "etag": IMAGE_ETAG, "indexed_image_members": total_images,
            "candidate_member_count": len(rows), "zip_directory_range_bytes": index.bytes_read, "image_members_read": 0}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output.resolve()
    if output.exists():
        raise FileExistsError(f"Preserving the existing transfer roster: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    create_candidates(output)
    print(output / "candidates.json", flush=True)


def create_candidates(output):
    with TemporaryDirectory(dir=output.parent, prefix=".vizwiz-transfer-") as temporary:
        stage = Path(temporary) / "metadata"
        stage.mkdir()
        data = publisher_bytes(stage / "source")
        previous_ids, previous = old_identity_rosters()
        rows, flow = catalog(data, previous_ids)
        image_archive = bind_members(rows)
        for index, row in enumerate(rows, start=1):
            row["selection_rank"] = index
        sources = {name: {"url": url, "sha256": digest, "bytes": len(data[name]), "path": f"source/{name}"}
                   for name, (url, digest) in SOURCES.items()}
        save(stage / "candidates.json", {"schema": 1, "cohort": "VizWiz_VQA_Grounding_TRAIN",
             "scope": "Publisher human answer-grounding region and original ten-answer question. Box height is field height.",
             "sources": sources, "image_archive": image_archive, "registered_target": 64, "selection_rank_salt": SALT,
             "admission": "First 64 in fixed rank after image identity, raster duplicates and outcome-blind referent review.",
             "comparison": ["native_rres", "whole_uniform118", "context_lowcrop16", "context_sourcecrop16"], "items": rows})
        save(stage / "preparation_audit.json", {"phase": "metadata_frozen", "selection_flow": dict(flow),
             "historical_id_check": previous, "rows": len(rows), "candidate_manifest_sha256": sha(stage / "candidates.json"),
             "prior_question_rule_triggers": sum(row["previous_question_rule_triggers"] for row in rows),
             "image_archive": image_archive, "model_outcomes_used": False, "full_source_image_reads": 0, "gpu_requests": 0})
        snapshot = stage / "snapshot"
        snapshot.mkdir()
        for path in (*CODE_PINS.keys(), Path(__file__).resolve(), Path(normalized_vote.__code__.co_filename)):
            destination = snapshot / f"{path.parent.name}_{path.name}"
            shutil.copyfile(path, destination)
        save(stage / "freeze.json", {"files": [{"path": str(output / path.relative_to(stage)), "sha256": sha(path),
                                                "size": path.stat().st_size} for path in sorted(stage.rglob("*")) if path.is_file()]})
        stage.rename(output)
    verify_freeze(output)


if __name__ == "__main__":
    main()
