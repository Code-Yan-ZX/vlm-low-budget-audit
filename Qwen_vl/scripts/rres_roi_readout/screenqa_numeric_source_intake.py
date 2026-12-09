"""Bind a fixed outcome-free pilot of original ScreenQA questions and native RICO screenshots."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import hashlib
from io import BytesIO
from pathlib import Path
from shutil import copy2
from urllib.parse import urlsplit, urlunsplit

from PIL import Image
import requests

from scripts.rres_auto_roi import locator
from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import save, verify_freeze
from scripts.rres_roi_readout import chartqa_field_ocr_reserve as locator_tools
from scripts.rres_roi_readout import dude_native_connected_fields as connected
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


OUT = connected.ROOT / "cpu_screenqa_numeric_source_intake_20261203"
GOOGLE_REVISION = "1dfdbccaf56948821b5fa8ffe5d186fe4751e46d"
AUTHOR_BASE = f"https://raw.githubusercontent.com/google-research-datasets/screen_qa/{GOOGLE_REVISION}"
SOURCE_SHA = {
    "answers_and_bboxes/validation": "1e32e5e06ea9bfe3421baceae800ee22de2481663b818ff47f9c6350b36ca138",
    "answers_and_bboxes/test": "0cb48a9d123343b3f7c025a8332411ae8a6251c366baf1e588c76949bcfb290f",
    "short_answers/validation": "4420ce951f6bad386e2549680f6c31025073501ef0f82a72afaefc43432da743",
    "short_answers/test": "dfe055f73e40beeb587b134ff0e79e03aec416f0426543226e4e9a39ea0d7037",
}
MIRROR = "bevaya/RICO-ScreenQA"
ASSET_REVISION = "44c8508ea528b4d4e035cc06e28d7baf8db09ec6"
ROWS = "https://datasets-server.huggingface.co/rows"
# Question wording is from the original Google authors, chosen before image optics or model outputs.
QUESTIONS = {
    ("validation", 1052): ("What is the age of Melley?", "What is the age of Mume?"),
    ("validation", 4062): ("How many views are there on this?", 'How many views are on "THE BRAND NEW TURBO CRATE/CC5 IN ROCKET LEAGUE!"?'),
    ("validation", 5324): ("How many available scanners are in Alabama?", "How many available scanners are in Alaska?"),
    ("validation", 6340): ('What percentage of people liked the " Tinder Girl" prank call?', 'What percentage of people liked "The Babysitter" prank call?'),
    ("validation", 11387): ('How many songs are in "Folk"?', 'How much music is in "CLASSICAL"?'),
    ("validation", 12442): ("What is the precipitation?", "How much is the percentage of humidity?"),
    ("test", 2235): ("How many likes are on Sarah's post?", "How many comments are there on Sarah's post?"),
    ("test", 2978): ('How many images are there in the "Download" folder?', 'How many images are in the "CameraWithStickers" folder?'),
    ("test", 5362): ('How many songs are in "All music"?', "How many folders are there?"),
}


def original_resource(key):
    response = requests.get(f"{AUTHOR_BASE}/{key}.json", timeout=(6, 15))
    response.raise_for_status()
    if sha256(response.content).hexdigest() != SOURCE_SHA[key]:
        raise ValueError(f"Original Google metadata identity changed for {key}")
    return key, response.content, response.json()


def official_number(row, aliases):
    parsed = connected.admission.stock.old.factorial.numeric
    parent, question = row["image_id"], row["question"]
    refs = {parsed(text, question) for text in aliases} - {None}
    options = [data["ui_elements"][0] for data in row["ground_truth"] if len(data["ui_elements"]) == 1
               and parsed(data["ui_elements"][0]["text"], question) in refs]
    if len(options) < 2 or len({parsed(x["text"], question) for x in options}) != 1:
        raise ValueError(f"Original RICO human numeric regions do not agree for {parent}")
    axis = tuple(sorted(x["bounds"][i] for x in options)[len(options) // 2] for i in range(4))
    if axis[0] >= axis[2] or axis[1] >= axis[3]:
        raise ValueError("Official RICO numeric polygon is degenerate")
    return {"question": question, "official_aliases": aliases, "human_ground_truth": row["ground_truth"],
            "registered_bbox_xyxy": axis, "registered_text": options[0]["text"], "shape": [row["image_width"], row["image_height"]]}


def take_asset(split, row):
    meta = row["row"]
    pointer = meta["image"]["src"]
    parts = urlsplit(pointer)
    if parts.netloc != "datasets-server.huggingface.co" or f"/--/{ASSET_REVISION}/--/" not in parts.path:
        raise ValueError("Screenshot was not served from the frozen RICO conversion")
    resp = requests.get(pointer, timeout=(8, 12))
    resp.raise_for_status()
    raw = resp.content
    if len(raw) > 850_000 or not raw.startswith(b"\xff\xd8"):
        raise ValueError("Expected bounded original-resolution RICO JPEG")
    receipt = {"row_index": row["row_idx"], "file_name": meta["file_name"],
               "provider_asset_path": urlunsplit((parts.scheme, parts.netloc, parts.path, "", "")),
               "source_split": split, "encoded_sha256": sha256(raw).hexdigest(), "native_resolution": [meta["image"]["width"], meta["image"]["height"]]}
    return raw, receipt


def fetch(group):
    split, sid, offset, fields = group
    wanted = {field["question"] for field in fields}
    failures = []
    for begin, span in ((max(0, offset - 3), 10), (offset, 8), (max(0, offset - 1), 5)):
        args = {"dataset": MIRROR, "config": "default", "split": split, "offset": begin, "length": span}
        try:
            response = requests.get(ROWS, params=args, timeout=(6, 10))
            response.raise_for_status()
        except requests.RequestException as error:
            failures.append(type(error).__name__)
            continue
        selected = [entry for entry in response.json()["rows"] if entry["row"]["screen_id"] == str(sid)
                    and entry["row"]["file_name"] == f"images/rico/{sid}.jpg" and entry["row"]["question"] in wanted]
        if {entry["row"]["question"] for entry in selected} == wanted:
            break
        failures.append("original_question_row_not_found")
    else:
        return group, None, [{"source_screen_id": sid, "source_split": split, "reason": "mirror_rows_unavailable",
                              "failures": failures}]
    payload, receipts = None, []
    for row in selected:
        raw, receipt = take_asset(split, row)
        if payload is None:
            payload = raw
        if raw != payload or receipt["native_resolution"] != fields[0]["shape"]:
            raise ValueError("Two question records have different native screenshot bytes or dimensions")
        receipts.append(receipt)
    return group, payload, receipts


def run(out):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = locator_tools.compat_file_digest
    with ThreadPoolExecutor(4) as workers:
        sources = {key: (raw, rows) for key, raw, rows in workers.map(original_resource, SOURCE_SHA)}
    tasks = []
    for (split, sid), questions in QUESTIONS.items():
        originals = [(i, row) for i, row in enumerate(sources[f"answers_and_bboxes/{split}"][1]) if row["image_id"] == sid]
        indexed = {row["question"]: row for _, row in originals}
        short = {row["question"]: row["ground_truth"] for row in sources[f"short_answers/{split}"][1] if row["image_id"] == sid}
        fields = [official_number(indexed[q], short[q]) for q in questions]
        tasks.append((split, sid, originals[0][0], fields))
    with ThreadPoolExecutor(6) as workers:
        candidates = list(workers.map(fetch, tasks))
    engine, (reader_path, reader_deps) = locator.Locator(), locator_tools.ocr.model_files()
    reader = locator_tools.ocr.recognizer(reader_path)
    history, broad, historical_pins, prior = locator_tools.supply.intake.old_identities()
    out.mkdir(exist_ok=False)
    (out / "raw").mkdir()
    (out / "official").mkdir()
    for key, (body, _) in sources.items():
        (out / "official" / f"{key.replace('/', '_')}.json").write_bytes(body)
    counts, complete, near = Counter(), [], NearIndex()
    for (split, sid, _, fields), body, receipts in candidates:
        parent = f"ScreenQA_{split}:RICO:{sid}"
        if body is None:
            counts["source_screens_unavailable"] += 1
            complete.append({"parent": parent, "source_screen_id": sid, "split": split, "fetch_failure": receipts})
            continue
        identity = visual_identity(body)
        historical = locator_tools.supply.intake.historical_match(
            {"parent": parent, "source_url": "", "source_image_id": f"RICO/{sid}.jpg"}, identity, history, broad)
        close = near.match(identity["dhash64"], identity["image_size"])
        counts["registered_untouched_source_screens"] += not bool(historical or close)
        near.add(identity["dhash64"], identity["image_size"], parent)
        raw = out / "raw" / f"{sid}.jpg"
        raw.write_bytes(body)
        with Image.open(BytesIO(body)) as original:
            rgb = original.convert("RGB")
        if list(rgb.size) != fields[0]["shape"] or fields[0]["shape"] != fields[1]["shape"]:
            raise ValueError("Exact original human-region dimensions differ from actual screenshot")
        words, evidence = locator_tools.detect_words(rgb, engine, reader)
        for field in fields:
            left, top, right, bottom = field["registered_bbox_xyxy"]
            reading = locator_tools.ocr.witness.transcribe(*reader, rgb.crop((left, top, right, bottom)))
            field.update(source_numeric_ocr=reading,
                         source_numeric_exact=locator_tools.ocr.trusted(field["registered_text"], reading))
        counts["screenshot_pair_both_human_numbers_exact_independent_ocr"] += all(f["source_numeric_exact"] for f in fields)
        complete.append({"parent": parent, "source_screen_id": sid, "split": split, "source_file": {
            "path": str(raw), "sha256": receipts[0]["encoded_sha256"], "wh": list(rgb.size),
            "rgb_sha256": rgb_sha(rgb)}, "decoded_identity": identity, "explicit_historical_match": historical,
            "pilot_near_match": close, "original_pairs": fields, "raw_screenshot_receipts": receipts,
            "detector_spans": evidence, "independent_confident_words": words})
    report = out / "report.json"
    save(report, {"source_native_raster_provenance": "RICO native-size JPEG from indexed ScreenQA mirror. The raw image identity, dimensions and both exact original human questions match across source records. Historical author TAR byte identity is unverified.",
                  "source_questions": "Google ScreenQA original human annotation, with unchanged short aliases from the official model-shortened split.",
                  "official_revision": GOOGLE_REVISION, "mirrored_screenshot_revision": ASSET_REVISION,
                  "scope": "Fixed 9 original screenshot pairs screened before optical or VLM outcomes.",
                  "prior_catalog": prior, "counts": counts, "pages": complete, "vlm_requests": 0})
    pins = {Path(copy2(__file__, out / Path(__file__).name)), Path(locator_tools.__file__), Path(locator.__file__),
            Path(engine.metadata["model_path"]), *historical_pins, *reader_deps}
    pins.update(p for p in out.rglob("*") if p.is_file())
    save(out / "freeze.json", {"files": [pin(p) for p in sorted(pins)]})
    print("ScreenQA native screenshots", dict(counts), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out.resolve())
