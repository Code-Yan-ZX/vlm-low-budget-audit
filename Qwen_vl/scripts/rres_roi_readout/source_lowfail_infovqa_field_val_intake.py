"""Stage answer-blind field review for the historically evaluated InfoVQA validation split."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from math import ceil, floor
from pathlib import Path
from shutil import copy2
import sqlite3

from PIL import Image, ImageDraw, ImageOps

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import source_lowfail_infovqa_budget96_intake as shared
from scripts.rres_roi_readout import source_lowfail_infovqa_field_candidates as geometry
from scripts.rres_roi_readout.stroke_filter_prepare import rgb_sha


OUTPUT = geometry.ROOT / "cpu_infovqa_field_boundary_val_intake_20261202"
HISTORICAL = shared.window.OLD / "student_broad/run_20261113_v2"
HISTORICAL_INTAKE = shared.OUTPUT / "physical_audit.json"
LABEL, VALUE = "#1979ef", "#ff7914"
PARENTS_PER_BATCH = 4


def opaque_id(kind, identity):
    return sha256(f"InfoVQA-val-field/v1/{kind}/{identity}".encode()).hexdigest()[:12].upper()


def history():
    manifest, state, ledger = (HISTORICAL / part for part in
                               ("manifest.json", "status.json", "evaluation/predictions.sqlite3"))
    rows = read(manifest)["datasets"]["InfoVQA_VAL"]["items"]
    with sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        outcome_counts = dict(db.execute(
            "SELECT item_id, COUNT(DISTINCT arm) FROM predictions WHERE dataset=? GROUP BY item_id",
            ("InfoVQA_VAL",),
        ))
    if (read(state)["status"] != "complete" or len(rows) != 2801 or len(outcome_counts) != 2801
            or set(outcome_counts.values()) != {7}):
        raise ValueError("Historical InfoVQA whole-image completion could not be corroborated")
    lookup = {row["item_id"]: row for row in rows}
    if set(lookup) != set(outcome_counts):
        raise ValueError("Historical metadata and QA identity ledgers disagree")
    return lookup, {manifest, state, ledger}, {
        "model_outcomes_read": False,
        "query_columns": ["dataset", "item_id", "arm"],
        "distinct_items": len(outcome_counts),
        "historical_outcomes": sum(outcome_counts.values()),
        "arms_per_item": 7,
        "status": "complete",
        "historical_model_exposure": "whole_image_prior_evaluation",
    }


def verify_official_row(item, row):
    payload = row["image"]["bytes"]
    if ((f"InfoVQA_VAL_{row['questionId']}", row["image"]["path"], row["question"], row["answers"],
         row["data_split"], sha256(payload).hexdigest())
            != (item["id"], item["source_image_id"], item["question"], item["answers"], "val",
                item["source_encoded_sha256"])):
        raise ValueError(f"Official parquet identity changed at {item['id']}")
    size, words = shared.window.word_annotations(payload, row["ocr"])
    ocr = {word["id"]: word for word in words}
    if list(size) != item["source_wh"] or any(ocr.get(item[key]["id"]) != item[key] for key in ("value", "label")):
        raise ValueError(f"Official OCR geometry changed at {item['id']}")
    return payload, words


def history_identity(item, current, old, evaluated):
    if (old["item_id"] != item["id"] or old["question"] != item["question"]
            or old["source_image_path"] != item["source_image_id"] or old["image_size"] != item["source_wh"]):
        raise ValueError(f"Cannot map exact whole-image history for {item['id']}")
    path = Path(old["image_path"])
    if evaluated["image_sha256"] != old["image_sha256"] or evaluated["pixel_sha256"] != old["pixel_sha256"]:
        raise ValueError(f"Historical image failed its frozen identity at {path}")
    distance = (int(current["dhash64"], 16) ^ int(evaluated["dhash64"], 16)).bit_count()
    return {
        "prior_item_id": old["item_id"],
        "prior_parent_id": old["parent_id"],
        "exact_original_prompt_source_image_id_dimensions": True,
        "historical_rendered_image_path": str(path),
        "historical_rendered_sha256_verified": True,
        "mirrored_bytes_equal_prior_source": current["image_sha256"] == old["source_image_sha256"],
        "mirrored_RGB_equal_prior_source": current["pixel_sha256"] == old["source_pixel_sha256"],
        "mirrored_RGB_equal_prior_rendered": current["pixel_sha256"] == evaluated["pixel_sha256"],
        "mirrored_vs_prior_rendered_dhash_distance": distance,
        "mirrored_vs_prior_rendered_dhash_near_match": distance <= 3,
        "source_model_exposure": "known_prior_whole_image_QA",
    }


def chart_view(source, bounds, boxes, max_size):
    view = ImageOps.contain(source.crop(bounds), max_size, Image.Resampling.LANCZOS)
    sx = view.width / (bounds[2] - bounds[0])
    sy = view.height / (bounds[3] - bounds[1])
    for (x0, y0, width, height), color in boxes:
        pad = 4
        coords = (floor((x0 - bounds[0]) * sx) - pad, floor((y0 - bounds[1]) * sy) - pad,
                  ceil((x0 + width - bounds[0]) * sx) + pad, ceil((y0 + height - bounds[1]) * sy) + pad)
        ImageDraw.Draw(view).rectangle(coords, outline=color, width=3)
    return view


def stimulus(source, batch, item, plain):
    box_map = {name: item[name]["bbox"] for name in ("label", "value")}
    boxes = [(box_map["label"], LABEL), (box_map["value"], VALUE)]
    sx0, sy0, sx1, sy1 = item["layout"]["source_box"]
    dx = max((sx1 - sx0) * 1.3, source.width * .10)
    dy = max((sy1 - sy0) * 1.3, source.height * .09)
    context = (max(0, floor(sx0 - dx)), max(0, floor(sy0 - dy)),
               min(source.width, ceil(sx1 + dx)), min(source.height, ceil(sy1 + dy)))
    exact = (floor(sx0), floor(sy0), ceil(sx1), ceil(sy1))
    chart = (0, 0, *source.size)
    views = {
        "annotated_chart": (chart, boxes, (1600, 1800)),
        "context": (context, [], (1150, 1200)),
        "marked_context": (context, boxes, (1150, 1200)),
        "field": (exact, boxes, (850, 720)),
    }
    paths = {"chart": plain}
    for role, (bounds, outlines, size) in views.items():
        relative = Path("images") / f"{item['blind_id']}_{role}.jpg"
        chart_view(source, bounds, outlines, size).save(batch / relative, quality=92, subsampling=0)
        paths[role] = str(relative)
    return {"blind_id": item["blind_id"], "blind_parent_id": item["blind_parent_id"], "question": item["question"],
            **paths, "label_mark": "blue", "value_mark": "orange"}


def public_pair(pair, lookup):
    ids = pair["original_question_pair"]
    return {
        "blind_pair_id": "VP-" + opaque_id("pair", "/".join(sorted(ids))),
        "blind_parent_id": lookup[ids[0]]["blind_parent_id"],
        "blind_ids": [lookup[item]["blind_id"] for item in ids],
    }


def materialize(geometry_path, output):
    source_pin = verify_freeze(geometry_path)
    report_path = geometry_path / "report.json"
    candidates = read(report_path)
    pairs, items = candidates["pairs"], candidates["items"]
    if (candidates["vlm_requests"] or candidates["training"] or len(items) != 54 or len(pairs) != 44
            or len({item["parent"] for item in items}) != 30):
        raise ValueError("Frozen VAL field geometry window changed")
    output.mkdir(exist_ok=False)
    status(output, "verifying_parent_identities", vlm_requests=0)
    snapshot = Path(copy2(__file__, output / Path(__file__).name))
    prior, pins, historical = history()
    info, broad, inherited_pins, inherited = shared.old_identities()
    pins.update(inherited_pins)
    pins.update({HISTORICAL_INTAKE, HISTORICAL_INTAKE.parent / "freeze.json"})
    verify_freeze(HISTORICAL_INTAKE.parent)
    for row in read(HISTORICAL_INTAKE)["attempts"]:
        broad.add(row["parent"], row["identity"], str(HISTORICAL_INTAKE))
    wanted = defaultdict(list)
    groups = defaultdict(list)
    for item in items:
        wanted[item["source_parquet"]].append(item["source_row"])
        groups[item["source_image_id"]].append(item)
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {path: pool.submit(shared.parquet_rows, path, indices) for path, indices in wanted.items()}
        indexed = {path: result.result() for path, result in tasks.items()}
    priority = {row["source_image_id"] for row in pairs}
    ordered = sorted(groups, key=lambda key: (key not in priority, opaque_id("order", key)))
    (output / "raw").mkdir()
    parents, prepared, batches = [], {}, []
    ranked = NearIndex()
    encoded, rgb = {}, {}
    for offset in range(0, len(ordered), PARENTS_PER_BATCH):
        batch = output / "review" / f"batch_{offset // PARENTS_PER_BATCH + 1:02d}"
        (batch / "images").mkdir(parents=True)
        public = []
        for image_id in ordered[offset:offset + PARENTS_PER_BATCH]:
            records = groups[image_id]
            parent = records[0]["parent"]
            pieces = []
            for item in records:
                row = indexed[item["source_parquet"]][item["source_row"]]
                payload, words = verify_official_row(item, row)
                pieces.append((item, row, payload, words))
            payload = pieces[0][2]
            if any(p[2] != payload for p in pieces[1:]):
                raise ValueError(f"Parent {parent} contains two different source byte strings")
            identity = visual_identity(payload)
            blind_parent = "VF-" + opaque_id("parent", parent)
            item_with_url = {**records[0], "source_url": pieces[0][1]["image_url"]}
            catalog = shared.historical_match(item_with_url, identity, info, broad)
            near = ranked.match(identity["dhash64"], identity["image_size"])
            already = {"encoded": encoded.get(identity["image_sha256"]), "rgb": rgb.get(identity["pixel_sha256"]),
                       "near": near}
            # This pilot deliberately retains known previously evaluated parents. A
            # second parent representing the same raster contributes no independent evidence.
            duplicate = any(value is not None for value in already.values())
            parents.append({"parent": parent, "blind_parent_id": blind_parent, "identity": identity,
                            "candidate_items": [item["id"] for item in records], "other_historical_catalog": catalog,
                            "within_current_window_witnesses": already, "excluded_duplicate": duplicate,
                            "source_model_exposure": "known_prior_whole_image_QA"})
            old = prior[records[0]["id"]]
            historical_asset = Path(old["image_path"])
            historical_image = visual_identity(historical_asset.read_bytes())
            pins.add(historical_asset)
            crosswalk = {item["id"]: history_identity(item, identity, prior[item["id"]], historical_image)
                         for item in records}
            parents[-1]["exact_whole_image_history"] = crosswalk
            if duplicate:
                continue
            encoded[identity["image_sha256"]] = parent
            rgb[identity["pixel_sha256"]] = parent
            ranked.add(identity["dhash64"], identity["image_size"], parent)
            raw_path = output / "raw" / (blind_parent + identity["suffix"])
            raw_path.write_bytes(payload)
            with Image.open(BytesIO(payload)) as jpeg:
                source = jpeg.convert("RGB")
                exif_orientation = jpeg.getexif().get(274, 1)
            raw = {"path": str(raw_path), "sha256": sha(raw_path), "wh": list(source.size), "rgb_sha256": rgb_sha(source),
                   "dhash64": identity["dhash64"], "exif_orientation": exif_orientation}
            plain = Path("images") / f"{blind_parent}_chart.jpg"
            chart_view(source, (0, 0, *source.size), (), (1600, 1800)).save(batch / plain, quality=92, subsampling=0)
            for item, row, _, words in pieces:
                material = {**item, "raw": raw, "official_ocr_words": words, "blind_parent_id": blind_parent,
                            "blind_id": "VQ-" + opaque_id("question", item["id"]), "source_url": row["image_url"],
                            "question_id": row["questionId"], "original_answer_aliases": row["answers"],
                            "review_batch": batch.name, "source_identity": identity,
                            "source_model_exposure": "known_prior_whole_image_QA",
                            "historical_whole_image_crosswalk": crosswalk[item["id"]]}
                prepared[item["id"]] = material
                public.append(stimulus(source, batch, material, str(plain)))
        save(batch / "stimuli.json", {"items": public, "vlm_requests": 0, "model_outcomes_read": False})
        save(batch / "freeze.json", {"files": [shared.stock.TOOLS.entry(path)
                                              for path in sorted(batch.rglob("*")) if path.is_file()]})
        batch_pin = verify_freeze(batch)
        batches.append({"batch": batch.name, "questions": len(public), "freeze_sha256": batch_pin})
        status(output, "building_review_packets", prepared=len(prepared), parents_audited=len(parents), vlm_requests=0)
        print(batch / "stimuli.json", len(public), flush=True)
    intersection = [pair | public_pair(pair, prepared) for pair in pairs
                    if all(item in prepared for item in pair["original_question_pair"])]
    pair_path = output / "review/pair_index.json"
    public_keys = ("blind_pair_id", "blind_parent_id", "blind_ids")
    save(pair_path, {"pairs": [{key: row[key] for key in public_keys} for row in intersection]})
    common = {"geometry_freeze_sha256": source_pin, "vlm_requests": 0, "training": False,
              "source_model_exposure": "known_prior_whole_image_QA", "independent_confirmation": False,
              "model_outcomes_used": False}
    save(output / "manifest.json", {**common, "items": list(prepared.values()), "pairs": intersection,
                                    "audited_questions": len(items), "audited_parents": len(parents),
                                    "review_packets": batches, "review_pair_index": str(pair_path)})
    crosswalk_rows = [row for parent in parents for row in parent["exact_whole_image_history"].values()]
    save(output / "physical_audit.json", {**common, "parents": parents, "exact_whole_image_run": historical,
                                           "inherited_catalogs": inherited, "questions_audited": len(crosswalk_rows),
                                           "paired_parents": len({p["blind_parent_id"] for p in intersection}),
                                           "within_window_duplicates": sum(p["excluded_duplicate"] for p in parents),
                                           "historical_comparisons": {
                                               key: Counter(row[key] for row in crosswalk_rows)
                                               for key in ("mirrored_bytes_equal_prior_source",
                                                           "mirrored_RGB_equal_prior_source",
                                                           "mirrored_RGB_equal_prior_rendered",
                                                           "mirrored_vs_prior_rendered_dhash_distance")}})
    pins.update({snapshot, report_path, geometry_path / "freeze.json", *map(Path, indexed),
                 *(path for path in output.rglob("*") if path.is_file() and path.name != "status.json")})
    save(output / "freeze.json", {"files": [shared.stock.TOOLS.entry(path) for path in sorted(pins)]})
    freeze = verify_freeze(output)
    status(output, "complete", freeze_sha256=freeze, prepared=len(prepared), audited=len(items), vlm_requests=0)
    print(f"Prepared {len(prepared)} historical questions and {len(intersection)} pairs. Freeze {freeze}.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=geometry.OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    materialize(arguments.geometry.resolve(), arguments.output.resolve())
