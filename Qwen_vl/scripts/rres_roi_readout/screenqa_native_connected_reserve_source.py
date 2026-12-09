"""Acquire a fixed non-overlapping ScreenQA app reserve without consulting model outcomes."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import hashlib
from io import BytesIO
from pathlib import Path
from shutil import copy2

from PIL import Image
import pyarrow.parquet as pq
import requests

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import screenqa_numeric_source_intake as old
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


ROOT = old.connected.ROOT
SUPPLY = ROOT / "cpu_screenqa_native_connected_supply_20261203"
SUPPLY_SHA = "08f0521c3c6ce33be916ff032e51761a632ff8e4d39bb1ff55ba7140dc48c1b5"
OLD_SHA = "963e1e5eb281bfee718f4762b3513cf2d00920369cec66af5d4b9d5f68333115"
OUT = ROOT / "cpu_screenqa_native_connected_reserve_source_20261203_v2"
# The first frozen pair for the selected screen is the registered proposal.
ROSTER = {
    "validation": (18986, 21450, 25330, 26802, 38682, 39585, 41184),
    "test": (11346, 18148, 27165, 40604, 40742, 49556, 52303, 69872),
}


def index_and_fetch(task):
    split, sid, offset, fields = task
    wanted = {item["question"] for item in fields}
    attempts = []
    for begin in (max(0, offset - 3), offset, offset + 5, max(0, offset - 10), offset + 10, offset + 17):
        config = {"dataset": old.MIRROR, "config": "default", "split": split, "offset": begin, "length": 10}
        try:
            response = requests.get(old.ROWS, params=config, timeout=(6, 9))
            response.raise_for_status()
            matches = [entry for entry in response.json()["rows"] if entry["row"]["screen_id"] == str(sid)
                       and entry["row"]["file_name"] == f"images/rico/{sid}.jpg" and entry["row"]["question"] in wanted]
            if {entry["row"]["question"] for entry in matches} != wanted:
                attempts.append({"start": begin, "reason": "both_official_questions_unmatched"})
                continue
            replies = [old.take_asset(split, entry) for entry in matches]
            payload, _ = replies[0]
            if any(body != payload or receipt["native_resolution"] != fields[0]["shape"] for body, receipt in replies):
                return task, None, {"resolutions_or_encoded_bytes_differ": True, "attempts": attempts}
            return task, payload, {"mirror_receipts": [receipt for _, receipt in replies], "attempts": attempts}
        except (requests.RequestException, ValueError) as error:
            attempts.append({"start": begin, "reason": type(error).__name__, "http_status": getattr(getattr(error, "response", None), "status_code", None)})
    return task, None, {"reason": "bounded_index_or_asset_unavailable", "attempts": attempts}


def tiled_evidence(image, detector, reader):
    # Full screenshot and overlapped native strips. Keep every recognized span for duplicate review.
    words, traces = old.locator_tools.detect_words(image, detector, reader)
    strips = []
    origins = sorted({min(top, max(0, image.height - 660)) for top in range(0, image.height, 520)})
    for top in origins:
        strip = image.crop((0, top, image.width, min(image.height, top + 660)))
        _, detected = old.locator_tools.detect_words(strip, detector, reader)
        for found in detected:
            l, t, r, b = found["source_box_xyxy"]
            strips.append({**found, "source_box_xyxy": [l, t + top, r, b + top], "tile_top": top})
    return words, traces, strips


def stage(out):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = old.locator_tools.compat_file_digest
    if (verify_freeze(SUPPLY), verify_freeze(old.OUT)) != (SUPPLY_SHA, OLD_SHA):
        raise ValueError("The independently frozen old optical/pair inventories changed")
    report = read(SUPPLY / "report.json")
    rows = {}
    for line in report["candidate_pairs"]:
        rows.setdefault((line["split"], line["screen_id"]), line)
    source_file = SUPPLY / "rico_app_index.parquet"
    app_ids = {row["ui_number"]: row["app_package_name"] for row in pq.read_table(source_file).to_pylist()}
    old_optical = read(old.OUT / "report.json")["pages"]
    prior_apps = {app_ids[row["source_screen_id"]] for row in old_optical}
    tasks, registry = [], {}
    for split, screens in ROSTER.items():
        answers = read(old.OUT / "official" / f"answers_and_bboxes_{split}.json")
        aliases = {(row["image_id"], row["question"]): row["ground_truth"]
                   for row in read(old.OUT / "official" / f"short_answers_{split}.json")}
        for sid in screens:
            original = rows[split, sid]
            app = original["app_package"]
            if original["previous_optical_screen"] or app in prior_apps or app in registry.values():
                raise ValueError("Reserve app families overlap a prior optical exposure or each other")
            registry[sid] = app
            author_rows = [(i, r) for i, r in enumerate(answers) if r["image_id"] == sid]
            by_question = {r["question"]: r for _, r in author_rows}
            fields = [old.official_number(by_question[r["question"]], aliases[sid, r["question"]]) for r in original["pair"]]
            if any(field["official_aliases"] != pair["official_aliases"] for field, pair in zip(fields, original["pair"], strict=True)):
                raise ValueError("The authors' original answer aliases changed after coarse selection")
            tasks.append((split, sid, author_rows[0][0], fields))
    with ThreadPoolExecutor(7) as workers:
        loaded = list(workers.map(index_and_fetch, tasks))
    detector, (model, model_deps) = old.locator.Locator(), old.locator_tools.ocr.model_files()
    reader = old.locator_tools.ocr.recognizer(model)
    scope, broad, history_deps, historical = old.locator_tools.supply.intake.old_identities()
    for row in old_optical:
        if row.get("decoded_identity"):
            broad.add(row["parent"], row["decoded_identity"], str(old.OUT / "report.json"))
    near = NearIndex()
    counts, audit = Counter(requested=len(tasks)), []
    out.mkdir(exist_ok=False)
    (out / "raw").mkdir()
    for (split, sid, _, fields), payload, receipt in loaded:
        parent = f"ScreenQA_{split}:RICO:{sid}"
        row = {"parent": parent, "split": split, "screen_id": sid, "app_package": registry[sid],
               "registered_pair": fields, "source_receipt": receipt}
        audit.append(row)
        if payload is None:
            counts["mirror_unavailable"] += 1
            continue
        counts["native_matched_original_screen"] += 1
        identity = visual_identity(payload)
        prior = old.locator_tools.supply.intake.historical_match(
            {"parent": parent, "source_url": "", "source_image_id": f"RICO/{sid}.jpg"}, identity, scope, broad)
        duplicate = near.match(identity["dhash64"], identity["image_size"])
        row.update(known_project_identity_match=prior, duplicate_within_reserve=duplicate, identity=identity)
        if prior or duplicate:
            counts["near_or_exact_prior_excluded"] += 1
            continue
        near.add(identity["dhash64"], identity["image_size"], parent)
        counts["physical_identity_clear"] += 1
        asset = out / "raw" / f"{sid}.jpg"
        asset.write_bytes(payload)
        with Image.open(BytesIO(payload)) as loaded_image:
            rgb = loaded_image.convert("RGB")
        row["source_file"] = {"path": str(asset), "sha256": sha256(payload).hexdigest(),
                               "wh": list(rgb.size), "rgb_sha256": rgb_sha(rgb)}
        words, full, tiles = tiled_evidence(rgb, detector, reader)
        row.update(full_recognized_words=words, full_detection=full, tiled_native_detection=tiles)
        for field in fields:
            reading = old.locator_tools.ocr.witness.transcribe(*reader, rgb.crop(field["registered_bbox_xyxy"]))
            field["source_independent_ocr"] = reading
            field["independent_ocr_exact"] = old.locator_tools.ocr.trusted(field["registered_text"], reading)
        counts["both_original_human_boxes_readable"] += all(f["independent_ocr_exact"] for f in fields)
    result = out / "report.json"
    save(result, {"scope": "Fifteen outcome-free distinct apps. Representative fixed questions selected from frozen author boxes.",
                  "counts": counts, "pages": audit, "previous_nine_screen_freeze_sha256": OLD_SHA,
                  "coarse_supply_freeze_sha256": SUPPLY_SHA, "historical_catalog": historical,
                  "source_raster": "Native indexed RICO mirror JPEG. Both exact original question rows fetch identical encoded bytes.",
                  "vlm_requests": 0})
    refs = {result, Path(copy2(__file__, out / Path(__file__).name)), old.OUT / "report.json", old.OUT / "freeze.json",
            SUPPLY / "report.json", SUPPLY / "freeze.json", Path(old.__file__), Path(old.locator_tools.__file__),
            Path(detector.metadata["model_path"]), *model_deps, *history_deps, *(out / "raw").glob("*.jpg")}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(refs)]})
    print("Reserve ScreenQA source", dict(counts), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    stage(parser.parse_args().out.resolve())
