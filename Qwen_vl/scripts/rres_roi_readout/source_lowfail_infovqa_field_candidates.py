"""Screen frozen InfoVQA validation metadata for distinct question labels and values."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from math import hypot
from pathlib import Path
import re
from shutil import copy2
import sys

import pyarrow.parquet as pq

from scripts.rres_repair.common import UPSTREAM, save, verify_freeze
from scripts.rres_roi_readout import source_lowfail_infovqa_budget96_window as dataset
from scripts.rres_roi_readout.stroke_filter_prepare import box_from_xywh, intersection_area, pin, project_box
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure


ROOT = dataset.fresh.ROOT
SOURCE = ROOT / "cpu_infovqa_field_boundary_val_source_20261202" / "shards"
OUTPUT = ROOT / "cpu_infovqa_field_boundary_val_geometry_20261202"
VALUE = re.compile(r"[+-]?\d+(?:[.,]\d+)*(?:\s*%)?")
WORD = re.compile(r"[^\W\d_]{4,}", re.UNICODE)
COMMON = set("what which many much number percentage percent total shown chart figure listed following according "
             "about infographic have does were that there when from with than this these year years people".split())
SIDE = 112


def rectangle(selected, frame):
    left, top, right, bottom = selected
    px, py = .25 * (right - left), .25 * (bottom - top)
    return [max(0, left - px), max(0, top - py), min(frame[0], right + px), min(frame[1], bottom + py)]


def extent(box):
    return box[2] - box[0], box[3] - box[1]


def native_closures(target, label, frame):
    a, b = (box_from_xywh(row["bbox"]) for row in (target, label))
    united = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
    source = rectangle(united, frame)
    size = extent(source)
    fit = [max(1, round(axis * SIDE / max(size))) for axis in size]
    origin = [(SIDE - axis) // 2 for axis in fit]
    boxes = [project_box(box, source, fit, origin) for box in (a, b)]
    closures = [lattice_closure(dataset.fresh.actual.previous.integer_box(box, margin=3), 28) for box in boxes]
    if (min(min(extent(box)) for box in boxes) < 8 or intersection_area(*closures)
            or any(min(closure[:2]) < 0 or max(closure[2:]) > SIDE for closure in closures)):
        return None
    distance = hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
    return {"source_box": source, "fit_wh": fit, "origin_xy": origin, "value_xyxy": boxes[0], "label_xyxy": boxes[1],
            "value_closure_xyxy": closures[0], "label_closure_xyxy": closures[1], "source_center_distance": distance}


def shortlist(frame, words, question, answers):
    phrases = {dataset.normalize(answer) for answer in answers if isinstance(answer, str)}
    numeric = {item for item in phrases if VALUE.fullmatch(item)}
    values = [word for word in words if word["normalized"] in numeric]
    if len(values) != 1 or values[0]["confidence"] < 85:
        return []
    target, question_words = values[0], set(WORD.findall(dataset.normalize(question))) - COMMON
    frequency = Counter(row["normalized"] for row in words)
    labels = []
    for word in words:
        text = word["normalized"]
        if text not in question_words or frequency[text] != 1 or word["confidence"] < 85:
            continue
        geometry = native_closures(target, word, frame)
        if geometry is not None:
            labels.append({"value": target, "label": word, "layout": geometry})
    return sorted(labels, key=lambda row: (row["layout"]["source_center_distance"], row["label"]["id"]))


def run(shards, output):
    paths = sorted(shards.glob("validation-*-of-00004.parquet"))
    if len(paths) != 4:
        raise ValueError("Expected four pristine validation shards from the pinned revision")
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils.vision_process import smart_resize

    renderer = dataset.stock.TOOLS.frozen_renderer()
    rows, parents, headers, counts = [], defaultdict(list), {}, Counter()
    seen_questions = set()
    for path in paths:
        row_index = -1
        fields = ["image", "questionId", "question", "answers", "ocr", "data_split"]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=fields):
            for row in batch.to_pylist():
                row_index += 1
                counts["official_questions"] += 1
                question_id = row["questionId"]
                if row["data_split"] != "val" or question_id in seen_questions:
                    raise ValueError(f"Unexpected split or duplicate official question {question_id}")
                seen_questions.add(question_id)
                image, payload = row["image"]["path"], row["image"]["bytes"]
                encoded = sha256(payload).hexdigest()
                if image not in headers:
                    frame, words = dataset.word_annotations(payload, row["ocr"])
                    headers[image] = encoded, frame, words
                elif encoded != headers[image][0]:
                    raise ValueError(f"Mixed source bytes for original image {image}")
                _, frame, words = headers[image]
                matches = shortlist(frame, words, row["question"], row["answers"])
                if not matches:
                    continue
                best = matches[0]
                geometry = dataset.geometry(frame, best["value"]["bbox"], smart_resize, renderer)
                if geometry is None:
                    continue
                uid = f"InfoVQA_VAL_{question_id}"
                candidate = {"id": uid, "parent": f"InfoVQA_VAL:image:{image}", "question": row["question"],
                             "answers": row["answers"], "source_encoded_sha256": encoded, "source_wh": frame,
                             "source_parquet": str(path), "source_row": row_index,
                             "source_image_id": image, "geometry": geometry, **best,
                             "eligible_distinct_label_options": [item["label"]["id"] for item in matches]}
                rows.append(candidate)
                parents[image].append(candidate)
    pairs = []
    for parent, group in sorted(parents.items()):
        for a, b in combinations(group, 2):
            a_label, b_label = a["label"]["normalized"], b["label"]["normalized"]
            if (a_label == b_label or a["value"]["normalized"] == b["value"]["normalized"]
                    or a_label in WORD.findall(dataset.normalize(b["question"]))
                    or b_label in WORD.findall(dataset.normalize(a["question"]))):
                continue
            pairs.append({"source_image_id": parent, "original_question_pair": [a["id"], b["id"]],
                          "distinct_numeric_values": [a["value"]["text"], b["value"]["text"]],
                          "distinct_question_linked_labels": [a["label"]["text"], b["label"]["text"]]})
    if counts["official_questions"] != 2801:
        raise ValueError("Incomplete authoritative InfographicVQA validation split")
    output.mkdir(parents=True, exist_ok=False)
    script = Path(copy2(__file__, output / Path(__file__).name))
    receipt = output / "report.json"
    save(receipt, {"source_repository": "lmms-lab-encoder/DocVQA", "source_revision": dataset.REVISION,
                   "official_questions": counts["official_questions"], "official_parents": len(headers),
                   "candidate_questions": len(rows), "candidate_parents": len(parents),
                   "paired_questions": len(pairs), "paired_parents": len({row["source_image_id"] for row in pairs}),
                   "historical_project_exposure_and_blind_referent": "pending", "pixel_decodes": 0,
                   "vlm_requests": 0, "training": False, "items": rows, "pairs": pairs})
    sources = {*paths, script, receipt, dataset.stock.TOOLS.RENDERER}
    save(output / "freeze.json", {"files": [pin(path) for path in sorted(sources)]})
    print(len(rows), "question candidates", len(parents), "parents and", len(pairs), "pairs", verify_freeze(output))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.shards.resolve(strict=True), args.out.resolve())
