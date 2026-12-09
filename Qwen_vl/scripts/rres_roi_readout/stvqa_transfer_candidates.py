"""Freeze original ST-VQA questions joined to COCO-Text v2 human word polygons."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import gzip
from io import BytesIO, RawIOBase
import json
import math
from pathlib import Path
import re
from struct import unpack
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen
import unicodedata
from zipfile import ZipFile

from scripts.rres_repair.common import ROOT as ARCHIVE, save, sha, verify_freeze
from scripts.rres_roi_readout.vizwiz_transfer_candidates import CODE_PINS, load_functions

QWEN = Path(__file__).resolve().parents[2]
OUTPUT = QWEN / "outputs/rres_roi_readout"
RUN = OUTPUT / "cpu_stvqa_transfer_candidates_20261202"
TASK1_REVISION = "b291db9969118477a64f81470e5b33a9102b79e2"
TASK1_ROOT = "https://huggingface.co/datasets/danjacobellis/stvqa_task1"
COCO_ANNOTATIONS = "https://github.com/bgshih/cocotext/releases/download/dl/cocotext.v2.zip"
COCO_ANNOTATION_SHA = "1444893ce7dbcd8419b2ec9be6beb0dba9cf8a43bf36cab4293d5ba6cecb7fb1"
COCO_ANNOTATION_BYTES = 12_173_449
COCO_IMAGE_ROOT = "http://images.cocodataset.org/train2014"
SOURCE_PATTERN = re.compile(r"ST-VQA/coco-text/(COCO_train2014_(\d{12})\.jpg)")
PRIOR_PATTERN = re.compile(rb"COCO_train2014_(\d{12})", re.IGNORECASE)
WORD = re.compile(r"[\w]+(?:[-./:&+'’][\w]+)*\Z", re.UNICODE)
SUFFIX = "\nAnswer the question using a single word or phrase."
SALT = "rres-stvqa-cocotext-transfer-20261202"
BANDS = {"h00_06": (0, 6), "h06_09": (6, 9), "h09_12": (9, 12), "h12_24": (12, 24), "h24_64": (24, None)}
TARGETS = dict(zip(BANDS, (12, 12, 12, 12, 16), strict=True))
REVIEW_CAP = 36
QA_COLUMNS = ("path", "question", "answer")


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def rank(label, value):
    return sha256(f"{SALT}/{label}/{value}".encode()).hexdigest()


def shard_url(shard):
    return f"{TASK1_ROOT}/resolve/{TASK1_REVISION}/data/train-{shard:05d}-of-00006.parquet"


def http_range(url, first, last):
    length = last - first + 1
    for attempt in range(3):
        try:
            query = f"{url}?metadata_span={first}-{last}"
            request = Request(query, headers={"Range": f"bytes={first}-{last}"})
            with urlopen(request, timeout=12) as response:
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {first}-{last}/"):
                    raise ValueError(f"Invalid Range response at [{first}, {last}]")
                payload = response.read(length + 1)
            if len(payload) != length:
                raise ValueError(f"Unexpected metadata span size: {len(payload)}/{length}")
            return payload
        except (URLError, OSError):
            if attempt == 2:
                raise


class SparseParquet(RawIOBase):
    """Supply a verified footer and only the selected Parquet column bytes."""

    def __init__(self, size, footer, columns=()):
        self.size = size
        self.footer_start = size - len(footer)
        self.spans = [(0, b"PAR1"), *columns, (self.footer_start, footer)]
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (self.size if whence == 2 else self.position if whence == 1 else 0)
        return self.position

    def read(self, amount=-1):
        position = self.position
        end = self.size if amount < 0 else min(self.size, position + amount)
        self.position = end
        if end == position:
            return b""
        if end == self.size and position <= self.footer_start:
            # PyArrow's footer read advances 64 KiB even when actual metadata is smaller.
            return bytes(self.footer_start - position) + self.spans[-1][1]
        for start, data in self.spans:
            if start <= position and end <= start + len(data):
                return data[position - start:end - start]
        raise ValueError(f"An unregistered Parquet region was requested at [{position}, {end})")


def archive_bytes():
    with urlopen(COCO_ANNOTATIONS, timeout=24) as response:
        payload = response.read(COCO_ANNOTATION_BYTES + 1)
    if len(payload) != COCO_ANNOTATION_BYTES or sha256(payload).hexdigest() != COCO_ANNOTATION_SHA:
        raise ValueError("COCO-Text publisher metadata changed")
    return payload


def footer_spec(shard):
    import pyarrow.parquet as pq

    url = shard_url(shard)
    request = Request(f"{url}?metadata_suffix=8", headers={"Range": "bytes=-8"})
    with urlopen(request, timeout=12) as response:
        size = int(response.headers["Content-Range"].split("/")[-1])
        tail = response.read(9)
        if response.status != 206 or len(tail) != 8 or tail[4:] != b"PAR1":
            raise ValueError(f"Unexpected Parquet footer for shard {shard}")
    footer_length = unpack("<I", tail[:4])[0]
    if not 0 < footer_length <= 1_000_000:
        raise ValueError(f"Unexpected metadata size for shard {shard}: {footer_length}")
    footer = http_range(url, size - 8 - footer_length, size - 9) + tail
    meta = pq.ParquetFile(SparseParquet(size, footer)).metadata
    spans = []
    for index in range(meta.num_row_groups):
        row_group = meta.row_group(index)
        for j in range(row_group.num_columns):
            column = row_group.column(j)
            if column.path_in_schema.split(".")[0] not in QA_COLUMNS:
                continue
            start = min(offset for offset in (column.data_page_offset, column.dictionary_page_offset) if offset is not None)
            spans.append((start, start + column.total_compressed_size - 1))
    grouped = []
    for start, last in sorted(spans):
        if grouped and start <= grouped[-1][1] + 1:
            grouped[-1] = (grouped[-1][0], max(last, grouped[-1][1]))
        else:
            grouped.append((start, last))
    if sum(last - start + 1 for start, last in grouped) > 1_000_000:
        raise ValueError(f"Unexpected QA column transfer budget for shard {shard}")
    return {"shard": shard, "url": url, "size": size, "footer": footer, "spans": grouped, "rows": meta.num_rows}


def scan_qa():
    import pyarrow.parquet as pq

    with ThreadPoolExecutor(max_workers=12) as executor:
        archive = executor.submit(archive_bytes)
        specs = list(executor.map(footer_spec, range(6)))
        requests = {executor.submit(http_range, spec["url"], start, end): (spec["shard"], start)
                    for spec in specs for start, end in spec["spans"]}
        print(f"Pinned six QA shard footers. Retrieving {len(requests)} exact non-image spans.", flush=True)
        grouped = defaultdict(list)
        for future, (shard, start) in requests.items():
            grouped[shard].append((start, future.result()))
        coco_zip = archive.result()
    rows, audit = [], []
    for spec in specs:
        shard = spec["shard"]
        parquet = pq.ParquetFile(SparseParquet(spec["size"], spec["footer"], grouped[shard]), pre_buffer=False)
        values = parquet.read(columns=list(QA_COLUMNS), use_threads=False).to_pylist()
        if len(values) != spec["rows"] or any(set(val) != set(QA_COLUMNS) for val in values):
            raise ValueError(f"Pinned QA columns changed for shard {shard}")
        rows.extend({**value, "source_parquet": spec["url"], "source_row": position}
                    for position, value in enumerate(values) if SOURCE_PATTERN.fullmatch(value["path"]))
        audit.append({"url": spec["url"], "rows": len(values), "footer_sha256": sha256(spec["footer"]).hexdigest(),
                      "selected_column_bytes": sum(len(data) for _, data in grouped[shard]),
                      "range_requests": len(grouped[shard])})
    if (sum(spec["rows"] for spec in specs), len(rows)) != (26074, 8907):
        raise ValueError("The raw public QA census disagrees with the pinned feasibility scan")
    return rows, coco_zip, audit


def historical_ids():
    ids, witnesses, seen = set(), {}, set()
    for root in {OUTPUT.parent, ARCHIVE / "Qwen_vl/outputs"}:
        for path in root.rglob("*.json"):
            if (not any(tag in path.name for tag in ("manifest", "roster", "panel"))
                    or any(part in {"analysis", "snapshot", "attempts"} or part.startswith("cpu_stvqa_")
                           for part in path.parts)
                    or path.stat().st_size > 24_000_000):
                continue
            actual = path.resolve()
            if actual in seen:
                continue
            seen.add(actual)
            found = {int(item) for item in PRIOR_PATTERN.findall(actual.read_bytes())}
            if found:
                ids.update(found)
                witnesses[str(actual)] = {"sha256": sha(actual), "original_coco_image_ids": sorted(found)}
    return ids, witnesses


def valid_field(annotation, size):
    mask = annotation["mask"]
    x, y, width, height = annotation["bbox"]
    w, h = size
    if (len(mask) < 6 or len(mask) % 2 or any(not math.isfinite(n) for n in (*mask, x, y, width, height))
            or not (0 <= x < x + width <= w and 0 <= y < y + height <= h)):
        return False
    points = list(zip(mask[::2], mask[1::2], strict=True))
    if any(not (0 <= u <= w and 0 <= v <= h) for u, v in points):
        return False
    return abs(sum(u1 * v2 - u2 * v1 for (u1, v1), (u2, v2) in zip(points, points[1:] + points[:1]))) > 0


def eligible_record(row, annotations, image, functions, rejected):
    answers, question = row["answer"], row["question"]
    if not isinstance(answers, list) or not 1 <= len(answers) <= 2 or not all(isinstance(x, str) and x.strip() for x in answers):
        rejected["invalid_human_answer_aliases"] += 1
        return None
    aliases = {norm(answer) for answer in answers}
    exact = [word for word in annotations if norm(word.get("utf8_string", "")) in aliases
             and word.get("legibility") == "legible"]
    if len(exact) != 1 or exact[0].get("language") != "english":
        rejected["nonunique_or_missing_english_word"] += 1
        return None
    field, = exact
    gold = field["utf8_string"]
    alias = norm(gold)
    if (not WORD.fullmatch(alias) or len(alias) > 32 or alias in {"yes", "no", "unanswerable", "unreadable"}
            or not question.strip() or re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", norm(question))):
        rejected["not_literal_unprompted_single_field"] += 1
        return None
    w, h = image["width"], image["height"]
    if not valid_field(field, (w, h)):
        rejected["invalid_box_or_polygon"] += 1
        return None
    layout = functions["geometry_fields"](functions["smart_resize"], (w, h))
    n = math.prod(layout["A_grid"]) // 4
    high = math.prod(layout["C_grid"]) // 4
    context = functions["context_grid"](layout["A_grid"])
    if not 0 < n <= 300 or high <= n or context is None:
        rejected["no_matched_grid_or_over_native_300"] += 1
        return None
    slack, distortion, _, rows, cols = context
    x, y, width, height = field["bbox"]
    box = [x / w, y / h, (x + width) / w, (y + height) / h]
    dx, dy = width / (8 * w), height / (8 * h)
    crop = [max(0, box[0] - dx), max(0, box[1] - dy), min(1, box[2] + dx), min(1, box[3] + dy)]
    _, gh, gw = layout["A_grid"]
    projected = height * 14 * gh / h
    native, uniform = ({"grid_thw": layout[f"{key}_grid"], "requested_pixels": layout[f"{key}_pixels"],
                        "actual_visual_k": math.prod(layout[f"{key}_grid"]) // 4} for key in ("A", "C"))
    return {"question": question, "prompt": question + SUFFIX, "answers": answers, "gold": gold,
            "original_answer_aliases": answers, "ocr_annotation_id": field["id"],
            "ocr_bbox_xywh": field["bbox"], "ocr_mask": field["mask"],
            "ocr_polygon_xy": list(zip(field["mask"][::2], field["mask"][1::2], strict=True)),
            "bbox_normalized_xyxy": box, "bbox_native": [x * 14 * gw, y * 14 * gh, (x + width) * 14 * gw, (y + height) * 14 * gh],
            "glyph_height_native": projected, "crop_normalized_xyxy": crop,
            "geometry": layout, "native": native, "uniform118": uniform,
            "context_grid_hw": [rows, cols], "context_slack": slack, "context_aspect_distortion": distortion,
            "topic_upsampled": functions["question_hints"](question)["text_readout"],
            "source_parquet": row["source_parquet"], "source_row": row["source_row"],
            "stvqa_original_path": row["path"], "source_wh": [w, h]}


def ordered(rows, archive, historic):
    with ZipFile(BytesIO(archive)) as z:
        ocr = json.loads(z.read("cocotext.v2.json"))
    functions = load_functions()
    choices = defaultdict(list)
    issues = Counter()
    for row in rows:
        match = SOURCE_PATTERN.fullmatch(row["path"])
        coco = str(int(match[2]))
        if int(coco) in historic:
            issues["project_covered_coco_photo_id"] += 1
            continue
        if coco not in ocr["imgs"] or coco not in ocr["imgToAnns"]:
            issues["coco_photo_missing_annotations"] += 1
            continue
        image = ocr["imgs"][coco]
        if image["file_name"] != match[1]:
            raise ValueError(f"Source COCO filename differs for {coco}")
        annotations = [ocr["anns"][str(key)] for key in ocr["imgToAnns"][coco]]
        if record := eligible_record(row, annotations, image, functions, issues):
            choices[coco].append(record)
    bands = {key: [] for key in BANDS}
    for coco, options in choices.items():
        row = min(options, key=lambda value: (rank("question", f"{coco}/{value['question']}/{value['source_row']}"),
                                               value["source_parquet"], value["source_row"]))
        height = row["glyph_height_native"]
        band = next(key for key, (left, right) in BANDS.items() if left <= height and (right is None or height < right))
        parent = f"COCO:train2014:{coco}"
        filename = f"COCO_train2014_{int(coco):012d}.jpg"
        uid = f"STVQA_COCO_TRAIN_{int(coco):012d}"
        bands[band].append({**row, "id": uid, "parent": parent, "source_image_id": coco, "coco_id": int(coco),
                            "source_file_name": filename, "source_url": f"{COCO_IMAGE_ROOT}/{filename}",
                            "height_band": band, "stratum": "small" if height < 12 else "shoulder" if height < 24 else "guard",
                            "band_rank_sha256": rank(f"parent/{band}", parent)})
    for band, cases in bands.items():
        cases.sort(key=lambda value: (value["band_rank_sha256"], value["id"]))
        for index, row in enumerate(cases, 1):
            row.update(selection_rank=index, in_first_review_window=index <= REVIEW_CAP)
    return bands, dict(issues)


def main(out):
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f"Preserving an existing ST-VQA metadata freeze: {out}")
    qa, archive, transports = scan_qa()
    historical, witnesses = historical_ids()
    bands, exclusions = ordered(qa, archive, historical)
    counts = {band: len(rows) for band, rows in bands.items()}
    print("One fixed human QA per COCO photo. Final pre-raster bins:", counts, flush=True)
    rows = [row for band in BANDS for row in bands[band]]
    if len(rows) != len({row["parent"] for row in rows}):
        raise ValueError("Candidate list has duplicate photos")
    caps = {band: min(REVIEW_CAP, count) for band, count in counts.items()}
    shortages = {band: TARGETS[band] - count for band, count in counts.items() if count < TARGETS[band]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".stvqa-meta-") as scratch:
        stage = Path(scratch) / "freeze"
        stage.mkdir()
        (stage / "cocotext.v2.zip").write_bytes(archive)
        qa_bytes = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in qa).encode()
        (stage / "qa_coco_columns.jsonl.gz").write_bytes(gzip.compress(qa_bytes, mtime=0))
        manifest = {"schema": 1, "study_kind": "independent_stvqa_cocotext_candidates", "source_kind": "STVQA_COCO_TEXT_TRAIN",
                    "source_revision": TASK1_REVISION, "coco_annotation_sha256": COCO_ANNOTATION_SHA,
                    "rank_salt": SALT, "height_bands_native_pixels_half_open": BANDS,
                    "targets_by_band": TARGETS, "available_by_band": counts, "review_caps_by_band": caps,
                    "selection": {"question_hash_before_band": True, "one_parent_per_row": True,
                                  "first_review_window": REVIEW_CAP, "retained_reserves": "all metadata-qualified",
                                  "source_image_bodies_read": False, "model_outcomes_opened": False,
                                  "native_visual_k_max": 300, "roi_visual_k": 16},
                    "candidate_shortages": shortages, "items": rows}
        save(stage / "manifest.json", manifest)
        save(stage / "metadata_audit.json", {"source_archive_url": COCO_ANNOTATIONS, "source_archive_size": len(archive),
                    "source_parquet_column_reads": transports, "coco_path_questions": len(qa),
                    "coco_path_photo_count": len({row["path"] for row in qa}), "counts_by_band": counts,
                    "metadata_rejected": exclusions, "prior_coco_id_hits": witnesses,
                    "prior_coco_ids_indexed": len(historical), "raster_deduplication_pending": True,
                    "question_natural_answers_preserved": True, "origin": "ST-VQA Task1 public metadata repack; use original COCO 2014 images."})
        local = [{"path": str(out / p.name), "sha256": sha(p), "size": p.stat().st_size} for p in sorted(stage.iterdir())]
        code = [{"path": str(p.resolve()), "sha256": sha(p), "size": p.stat().st_size}
                for p in (Path(__file__), QWEN / "scripts/rres_roi_readout/vizwiz_transfer_candidates.py", *CODE_PINS)]
        save(stage / "freeze.json", {"schema": 1, "files": local + code})
        stage.rename(out)
    freeze = verify_freeze(out)
    save(out / "stage.json", {"stage": "metadata_candidates_frozen" if not shortages else "metadata_shortage",
                             "manifest_sha256": sha(out / "manifest.json"), "freeze_sha256": freeze,
                             "candidate_counts": counts, "review_caps": caps, "gpu_requests": 0})
    print(out / "manifest.json", freeze, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=RUN)
    main(parser.parse_args().out_dir)
