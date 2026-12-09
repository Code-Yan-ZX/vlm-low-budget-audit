"""Find and freeze original same-chart InfoVQA TRAIN field/value pairs on CPU."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
from math import ceil, floor
from pathlib import Path
import re
from shutil import copy2
import sys

from PIL import Image, ImageDraw, ImageOps
import pyarrow.parquet as pq

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_infovqa_budget96_intake as intake
from scripts.rres_roi_readout import source_lowfail_infovqa_budget96_window as dataset
from scripts.rres_roi_readout import source_lowfail_infovqa_field_candidates as base
from scripts.rres_roi_readout.stroke_filter_prepare import box_from_xywh, pin, project_box
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure


ROOT = base.ROOT
INPUT = ROOT / "cpu_infovqa_field_train_source_20261202"
OUTPUT = ROOT / "cpu_infovqa_field_train_supply_20261202"
PRIOR = dataset.RESEARCH / "EADP_amp/Qwen_vl/outputs/stage1_roundtrip_pilot/legacy_full/acc/L_R_MAIN025/InfoVQA_VAL_pred.tsv"
INFOVQA_TRAIN_EXPOSURE = ROOT / "cpu_source_lowfail_infovqa_budget96_intake_20261202"
WORD = re.compile(r"[^\W\d_]{3,}", re.UNICODE)
MIN_CONFIDENCE = 90
GUTTER = 3
SALT = "infovqa-train-field-supply-r1"
FRESH_SHARDS = range(8, 16)
BATCH_SIZE = 8


def ranked(identity):
    return sha256(f"{SALT}/{identity}".encode()).hexdigest()


def pin_shards(source, start_indices):
    release_path = source / "release_files.json"
    release = {Path(row["path"]).name: row for row in read(release_path)}
    cached = {path.name: path for parent in dataset.SHARD_PARENTS
              for path in sorted(parent.rglob("train-*.parquet"))}
    local = {path.name: path for path in (source / "shards").glob("train-*.parquet")}
    paths = []
    for index in start_indices:
        name = f"train-{index:05d}-of-00024.parquet"
        candidate = local.get(name, cached.get(name))
        if candidate is None:
            raise FileNotFoundError(name)
        meta = release[name]
        if (candidate.stat().st_size, sha(candidate)) != (meta["size"], meta["lfs"]["oid"]):
            raise ValueError(f"Original pinned source differs at {candidate}")
        paths.append(candidate)
    return paths, release_path


def prior_val():
    with PRIOR.open(newline="") as handle:
        rows = Counter((row["question"], row["image_local_name"]) for row in csv.DictReader(handle, delimiter="\t"))
    if rows.total() != 2801 or len({parent for _, parent in rows}) != 500:
        raise ValueError("Previous whole-VAL identities do not match the expected full split")
    prior_parents = {parent for _, parent in rows}
    hashes, raw = {}, {}
    shards = sorted(base.SOURCE.glob("validation-*.parquet"))
    good_questions = Counter()
    for path in shards:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["image", "question"]):
            for row in batch.to_pylist():
                parent, payload = row["image"]["path"], row["image"]["bytes"]
                key = row["question"], parent
                if parent in prior_parents and parent not in raw:
                    raw[parent] = payload
                if key in rows:
                    good_questions[key] += 1
    if good_questions != rows or raw.keys() != prior_parents:
        raise ValueError("Pinned validation mirrors do not fully bind previous VAL identities")
    near = NearIndex()
    for parent, payload in sorted(raw.items()):
        identity = visual_identity(payload)
        for name in ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256"):
            hashes[identity[name]] = parent
        near.add(identity["dhash64"], identity["image_size"], parent)
    return prior_parents, hashes, near, [PRIOR, *shards]


def name_candidates(words, question, answers):
    numbers = {base.dataset.normalize(answer) for answer in answers if isinstance(answer, str)}
    values = [word for word in words if word["normalized"] in numbers and base.VALUE.fullmatch(word["normalized"])]
    if len(values) != 1 or values[0]["confidence"] < MIN_CONFIDENCE:
        return None
    query = set(WORD.findall(base.dataset.normalize(question))) - base.COMMON
    frequencies = Counter(word["normalized"] for word in words)
    labels = [word for word in words if word["normalized"] in query and frequencies[word["normalized"]] == 1
              and word["confidence"] >= MIN_CONFIDENCE]
    return values[0], labels


def target_box(box):
    return [floor(box[0]) - GUTTER, floor(box[1]) - GUTTER, ceil(box[2]) + GUTTER, ceil(box[3]) + GUTTER]


def cells(rect):
    return {(y, x) for y in range(rect[1] // 28, rect[3] // 28) for x in range(rect[0] // 28, rect[2] // 28)}


def union_layout(selected, words, frame):
    """Search fixed crops for common 16-token geometry with clean value and label cell unions."""
    boxes = [box_from_xywh(word["bbox"]) for word in selected]
    if any(min(base.extent(rect)) <= 0 for rect in boxes):
        return None
    left, top, right, bottom = (min(rect[0] for rect in boxes), min(rect[1] for rect in boxes),
                                max(rect[2] for rect in boxes), max(rect[3] for rect in boxes))
    width, height = right - left, bottom - top
    ids = {word["id"] for word in selected}
    best = None
    for margin, shift_x, shift_y in product((.08, .15, .25), (0., -.5, .5), (0., -.5, .5)):
        dx, dy = width * margin, height * margin
        source = [max(0, left - dx * (1 + shift_x)), max(0, top - dy * (1 + shift_y)),
                  min(frame[0], right + dx * (1 - shift_x)), min(frame[1], bottom + dy * (1 - shift_y))]
        extent = base.extent(source)
        fit = tuple(max(1, round(axis * 112 / max(extent))) for axis in extent)
        origin = tuple((112 - axis) // 2 for axis in fit)
        projections = [project_box(box, source, fit, origin) for box in boxes]
        short_side = min(min(base.extent(box)) for box in projections)
        if short_side < 8:
            continue
        closures = [lattice_closure(target_box(box), 28) for box in projections]
        if any(min(closure[:2]) < 0 or max(closure[2:]) > 112 for closure in closures):
            continue
        groups = list(map(cells, closures))
        if any(a & b for a, b in combinations(groups, 2)):
            continue
        taken = set().union(*groups)
        other_numeric = []
        for word in words:
            if word["id"] in ids or not base.VALUE.fullmatch(word["normalized"]):
                continue
            rect = project_box(box_from_xywh(word["bbox"]), source, fit, origin)
            clipped = [max(origin[0], floor(rect[0])), max(origin[1], floor(rect[1])),
                       min(origin[0] + fit[0], ceil(rect[2])), min(origin[1] + fit[1], ceil(rect[3]))]
            if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
                if taken & cells(lattice_closure(clipped, 28)):
                    other_numeric.append(word["id"])
        if other_numeric:
            continue
        result = {"source_box": source, "fit_wh": fit, "origin_xy": origin, "source_canvas": 112,
                  "projected_boxes_xyxy": projections, "closures_xyxy": closures,
                  "role_order": ["value_a", "label_a", "value_b", "label_b"],
                  "short_side_px": short_side}
        rank = short_side, -len(taken)
        if best is None or rank > best[0]:
            best = rank, result
    return best[1] if best else None


def scan(paths, prior_parents, info):
    seen, questions, payloads, words, stats = {}, defaultdict(list), {}, {}, Counter()
    for path in paths:
        offset = -1
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=intake.COLUMNS):
            for row in batch.to_pylist():
                offset += 1
                stats["source_rows"] += 1
                parent, payload = row["image"]["path"], row["image"]["bytes"]
                encoded = sha256(payload).hexdigest()
                question_id = row["questionId"]
                if row["data_split"] != "train" or not row["question"].strip():
                    raise ValueError(f"Inconsistent official TRAIN row {path}:{offset}")
                if seen.setdefault(parent, encoded) != encoded:
                    raise ValueError(f"Inconsistent original byte identity for {parent}")
                if parent in prior_parents or parent in info.parents or encoded in info.byte or row["image_url"] in info.urls:
                    stats["prior_name_byte_or_url_rows"] += 1
                    continue
                if parent not in words:
                    words[parent] = dataset.word_annotations(payload, row["ocr"])
                frame, ocr = words[parent]
                available = name_candidates(ocr, row["question"], row["answers"])
                if available is None:
                    continue
                target, labels = available
                options = [label for label in labels if base.native_closures(target, label, frame)]
                if not options:
                    continue
                uid = f"InfoVQA_TRAIN_{question_id}"
                evidence = {"id": uid, "question_id": question_id, "question": row["question"],
                            "answers": row["answers"], "source_parquet": str(path), "source_row": offset,
                            "source_url": row["image_url"], "value": target, "label_options": options}
                questions[parent].append(evidence)
                payloads[parent] = payload
    stats["distinct_named_parents"] = len(seen)
    stats["single_field_candidate_questions"] = sum(map(len, questions.values()))
    stats["single_field_candidate_parents"] = len(questions)
    return questions, payloads, words, stats


def pairs(questions, words, smart_resize, renderer):
    eligible, paired_parents = defaultdict(list), set()
    for parent, group in sorted(questions.items()):
        frame, ocr = words[parent]
        if len(group) < 2:
            continue
        for first, second in combinations(group, 2):
            if first["value"]["normalized"].replace(",", "") == second["value"]["normalized"].replace(",", ""):
                continue
            queries = [set(WORD.findall(dataset.normalize(row["question"]))) for row in (first, second)]
            labels = [(a, b) for a, b in product(first["label_options"], second["label_options"])
                      if a["normalized"] not in queries[1] and b["normalized"] not in queries[0]]
            if not labels:
                continue
            paired_parents.add(parent)
            layouts = []
            for a, b in labels:
                geometry = union_layout([first["value"], a, second["value"], b], ocr, frame)
                if geometry is not None:
                    layouts.append((geometry, a, b))
            if not layouts:
                continue
            union, one, two = max(layouts, key=lambda entry: entry[0]["short_side_px"])
            common_budget = dataset.geometry(frame, first["value"]["bbox"], smart_resize, renderer)
            if common_budget is None:
                continue
            public = [{key: value for key, value in row.items() if key != "label_options"} | {"label": label}
                      for row, label in ((first, one), (second, two))]
            eligible[parent].append({"questions": public, "union_layout": union, "geometry": common_budget})
    return eligible, paired_parents


def mark(source, bounds, selected, max_size):
    view = ImageOps.contain(source.crop(bounds), max_size, Image.Resampling.LANCZOS)
    sx, sy = view.width / (bounds[2] - bounds[0]), view.height / (bounds[3] - bounds[1])
    pen = ImageDraw.Draw(view)
    for role, box in selected.items():
        x0, y0, x1, y1 = box
        rectangle = (floor((x0 - bounds[0]) * sx) - 3, floor((y0 - bounds[1]) * sy) - 3,
                     ceil((x1 - bounds[0]) * sx) + 3, ceil((y1 - bounds[1]) * sy) + 3)
        pen.rectangle(rectangle, outline={"label": "#0971ff", "value": "#ef6819"}[role], width=3)
    return view


def export(review, parent, payload, items):
    key = "TRP-" + ranked(parent)[:12].upper()
    results, pairs = {}, []
    with Image.open(BytesIO(payload)) as raw:
        source = raw.convert("RGB")
    full_path = Path("images") / f"{key}_original.jpg"
    ImageOps.contain(source, (1600, 2000), Image.Resampling.LANCZOS).save(review / full_path, quality=93)
    for pair in items:
        members = []
        for question in pair["questions"]:
            ident = "TRQ-" + ranked(question["id"] + question["label"]["id"])[:12].upper()
            members.append(ident)
            if ident in results:
                continue
            marked = {role: box_from_xywh(question[role]["bbox"]) for role in ("value", "label")}
            full = Path("images") / f"{ident}_full.jpg"
            detail = Path("images") / f"{ident}_detail.jpg"
            mark(source, (0, 0, *source.size), marked, (1600, 2000)).save(review / full, quality=93)
            rectangles = list(marked.values())
            union = [min(r[0] for r in rectangles), min(r[1] for r in rectangles),
                     max(r[2] for r in rectangles), max(r[3] for r in rectangles)]
            scales = base.extent(union)
            padding = [max(source.size[0] * .07, scales[0] * .45), max(source.size[1] * .07, scales[1] * .45)]
            bound = (max(0, floor(union[0] - padding[0])), max(0, floor(union[1] - padding[1])),
                     min(source.width, ceil(union[2] + padding[0])), min(source.height, ceil(union[3] + padding[1])))
            mark(source, bound, marked, (1300, 1300)).save(review / detail, quality=93)
            public = {"blind_id": ident, "blind_parent_id": key, "question": question["question"],
                      "full_image": str(full), "detail_image": str(detail), "unmarked_image": str(full_path),
                      "label_mark": "blue", "value_mark": "orange"}
            results[ident] = public
            question["blind_id"] = ident
        for question, ident in zip(pair["questions"], members, strict=True):
            question["blind_id"] = ident
        pair["blind_parent_id"] = key
        pair["blind_pair_id"] = "TRX-" + ranked('/'.join(members))[:12].upper()
        pairs.append({"blind_pair_id": pair["blind_pair_id"], "blind_parent_id": key, "blind_ids": members})
    return list(results.values()), pairs


def run(source, output, shard_start, shard_stop):
    paths, release = pin_shards(source, range(shard_start, shard_stop))
    info, broad, history_pins, catalog = intake.old_identities()
    prior_names, prior_hashes, prior_distance, prior_pins = prior_val()
    prior_train = read(INFOVQA_TRAIN_EXPOSURE / "physical_audit.json")
    for item in prior_train["attempts"]:
        if "identity" in item:
            broad.add(item["parent"], item["identity"], f"{INFOVQA_TRAIN_EXPOSURE}#{item['id']}")
            prior_names.add(item["parent"].rsplit(":", 1)[-1])
    questions, payloads, words, counts = scan(paths, prior_names, info)
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    eligible, possible = pairs(questions, words, smart_resize, dataset.stock.TOOLS.frozen_renderer())
    counts["same_chart_pair_candidate_parents"] = len(possible)
    counts["shared_grid_candidate_parents"] = len(eligible)
    counts["shared_grid_candidate_pairs"] = sum(map(len, eligible.values()))
    output.mkdir(exist_ok=False)
    snapshot = Path(copy2(__file__, output / Path(__file__).name))
    (output / "raw").mkdir()
    within, received_hashes = NearIndex(), {}
    rejected, retained, review_pairs = {}, [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        identities = dict(zip(eligible, pool.map(visual_identity, (payloads[parent] for parent in eligible)), strict=True))
    for parent in sorted(eligible, key=ranked):
        payload, identity = payloads[parent], identities[parent]
        hashes = {identity[name] for name in ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")}
        if identity["image_size"] != list(words[parent][0]):
            raise ValueError(f"Original encoded header and decoded size differ at {parent}")
        exact_val = hashes & prior_hashes.keys()
        near_val = prior_distance.match(identity["dhash64"], identity["image_size"])
        clean_target = f"InfoVQA_TRAIN:image:{parent}"
        known = intake.historical_match({"parent": clean_target, "source_image_id": parent,
                                         "source_url": eligible[parent][0]["questions"][0]["source_url"]},
                                        identity, info, broad)
        near_within = within.match(identity["dhash64"], identity["image_size"])
        if exact_val or near_val or known or near_within or hashes & received_hashes.keys():
            rejected[parent] = {"exact_val": [prior_hashes[digest] for digest in sorted(exact_val)],
                                "near_val": near_val, "prior_catalog": known,
                                "near_within": near_within,
                                "exact_within": [received_hashes[digest] for digest in sorted(hashes & received_hashes.keys())]}
            continue
        within.add(identity["dhash64"], identity["image_size"], parent)
        received_hashes.update(dict.fromkeys(hashes, parent))
        raw = output / "raw" / f"TRP-{ranked(parent)[:12].upper()}{identity['suffix']}"
        raw.write_bytes(payload)
        items = eligible[parent]
        retained.append({"parent": clean_target, "source_image_id": parent, "source_wh": identity["image_size"],
                         "source_encoded_sha256": identity["image_sha256"], "identity": identity, "raw": str(raw),
                         "candidate_pairs": items})
    for offset in range(0, len(retained), BATCH_SIZE):
        review = output / "review" / f"batch_{offset // BATCH_SIZE + 1:02d}"
        (review / "images").mkdir(parents=True)
        stimuli = []
        for parent in retained[offset:offset + BATCH_SIZE]:
            public, common = export(review, parent["source_image_id"], Path(parent["raw"]).read_bytes(),
                                    parent["candidate_pairs"])
            stimuli.extend(public)
            review_pairs.extend(common)
        save(review / "stimuli.json", {"items": stimuli})
        print(f"blind batch {review.name} ready with {len(stimuli)} rows", flush=True)
    if retained:
        save(output / "review" / "pair_index.json", {"pairs": review_pairs})
    counts["admitted_parents_before_referent_review"] = len(retained)
    counts["admitted_pairs_before_referent_review"] = len(review_pairs)
    manifest = output / "private_index.json"
    save(manifest, {"parents": retained})
    receipt = output / "report.json"
    save(receipt, {"source_release": dataset.REVISION, "source_split": "TRAIN",
                   "scope": "Public split annotation supply for frozen inference, prior project identities checked",
                   "candidate_geometry": "Shared 112x112 crop, all four 28-pixel label/value closures disjoint, no other OCR number in restored cells",
                   "cohort_counts": counts, "rejected_identity": rejected,
                   "historical_catalog": catalog, "shard_indices": list(range(shard_start, shard_stop)),
                   "val_exposure_receipt": {"path": str(PRIOR), "matched_questions": 2801, "matched_parents": 500},
                   "historical_predictions_consulted": 0, "vlm_requests": 0, "training": False})
    dependencies = {release, *paths, *prior_pins, *history_pins, snapshot, manifest, receipt,
                    INFOVQA_TRAIN_EXPOSURE / "physical_audit.json", INFOVQA_TRAIN_EXPOSURE / "freeze.json",
                    Path(base.__file__), Path(intake.__file__), Path(dataset.__file__),
                    *[path for path in (output / "raw").glob("*")],
                    *[path for path in (output / "review").rglob("*") if path.is_file()]}
    save(output / "freeze.json", {"files": [pin(path) for path in sorted(dependencies)]})
    print(verify_freeze(output), dict(counts), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=INPUT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--shard-start", type=int, default=FRESH_SHARDS.start)
    parser.add_argument("--shard-stop", type=int, default=FRESH_SHARDS.stop)
    args = parser.parse_args()
    run(args.source.resolve(strict=True), args.out.resolve(), args.shard_start, args.shard_stop)
