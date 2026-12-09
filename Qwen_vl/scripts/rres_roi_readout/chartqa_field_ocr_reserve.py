"""Qualify human-authored ChartQA TRAIN pairs with exact OCR and fixed native optics."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import hashlib
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from shutil import copy2
import sys

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from scripts.rres_auto_roi import locator
from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_repair.prepare import CHART_REVISION
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import source_lowfail_infovqa_field_train_crossed as crossed
from scripts.rres_roi_readout import source_lowfail_infovqa_field_train_supply as supply
from scripts.rres_roi_readout import source_lowfail_infovqa_field_val_intake as review
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


REPAIR = supply.dataset.OLD / "rres_repair/run_20261119/data"
SOURCE = REPAIR / "source_cache/chartqa/data/train-00000-of-00003.parquet"
OUTPUT = supply.ROOT / "cpu_chartqa_field_ocr_reserve_20261203"
DETECTION_EDGE = 768
DETECTION_MARGIN = .20
PILOT_LIMIT = 144
SALT = "chartqa-actual-two-human-field-v1"


def compat_file_digest(stream, algorithm):
    """Read the same archive checksums on the Python 3.10 OCR environment."""
    digest = hashlib.new(algorithm)
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest


def rank(text):
    return sha256(f"{SALT}/{text}".encode()).hexdigest()


def chart_exposures(broad):
    names, checked = set(), {}
    roots = (supply.dataset.OLD, supply.dataset.INNOVATION, supply.ROOT.parent)
    files = {REPAIR / "train_manifest.json", REPAIR / "manifest.json"}
    for root in roots:
        for path in root.rglob("*manifest*.json"):
            if (len(path.relative_to(root).parts) <= 6 and path.stat().st_size <= 24 * 1024 * 1024
                    and not {"research_archive", "source_snapshot", "hf_cache"}.intersection(path.parts)):
                files.add(path)
    for path in sorted(files):
        payload = path.read_bytes()
        if b"ChartQA_TRAIN" not in payload:
            continue
        records = 0
        for row in supply.dataset.nested_identities(json.loads(payload)):
            parent = row.get("parent_id", row.get("parent", ""))
            if row.get("dataset") != "ChartQA_TRAIN" and not str(parent).startswith("ChartQA_TRAIN:"):
                continue
            if row.get("source_image_id"):
                names.add(Path(row["source_image_id"]).stem)
            if row.get("source_image_path"):
                names.add(Path(row["source_image_path"]).stem)
            if all(row.get(key) for key in ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256", "dhash64", "image_size")):
                broad.add(parent, row, str(path))
            records += 1
        if records:
            checked[path] = {"rows": records, "sha256": sha256(payload).hexdigest()}
    return names, checked


def original_pairs(source, previous, limit):
    rows = pq.ParquetFile(source).read(columns=["imgname", "query", "label", "type"]).to_pylist()
    chart = defaultdict(list)
    for offset, row in enumerate(rows):
        if row["type"] != "human" or not supply.base.VALUE.fullmatch(str(row["label"]).strip()):
            continue
        chart[row["imgname"]].append(dict(row, row_index=offset))
    independent, population = {}, set()
    for image, questions in chart.items():
        pairs = [(a, b) for a, b in combinations(questions, 2)
                 if a["query"] != b["query"] and str(a["label"]).strip().replace(",", "") != str(b["label"]).strip().replace(",", "")
                 and ("%" in str(a["label"])) == ("%" in str(b["label"]))]
        if not pairs:
            continue
        population.add(image)
        if Path(image).stem not in previous:
            independent[image] = {row["row_index"]: row for pair in pairs for row in pair}
    selected = sorted(independent, key=rank)[:limit]
    return {name: independent[name] for name in selected}, {
        "source_rows": len(rows), "human_rows": sum(row["type"] == "human" for row in rows),
        "source_named_numeric_pair_parents": len(population), "train_id_clear_pair_parents": len(independent),
        "metadata_pilot_parents": len(selected), "excluded_known_train_source_names": len(population) - len(independent),
    }


def load_payloads(source, selected):
    result = {}
    wanted = set(selected)
    for batch in pq.ParquetFile(source).iter_batches(batch_size=24, columns=["imgname", "image"]):
        for row in batch.to_pylist():
            name = row["imgname"]
            if name in wanted:
                payload = row["image"]
                if result.setdefault(name, payload) != payload:
                    raise ValueError(f"ChartQA has different encoded images under the same published name: {name}")
    if result.keys() != wanted:
        raise ValueError("Some fixed ChartQA pairs did not bind to a published image")
    return result


def detect_words(image, detector, recognizer):
    width, height = image.size
    scale = min(1., DETECTION_EDGE / max(width, height))
    small_w, small_h = [max(32, round(axis * scale / 32) * 32) for axis in image.size]
    sample = detector.cv2.resize(np.asarray(image), (small_w, small_h), interpolation=detector.cv2.INTER_AREA)
    bgr = sample[..., ::-1].astype(np.float32) / 255.
    inputs = np.ascontiguousarray(((bgr - locator._MEAN) / locator._STD).transpose(2, 0, 1)[None])
    result, = detector.session.run(None, {detector.input_name: inputs})
    if result.shape != (1, 1, small_h, small_w) or not np.isfinite(result).all():
        raise ValueError("The fixed CPU detector returned an unexpected probability raster")
    words, traces = [], []
    for index, span in enumerate(locator._components(result[0, 0], detector.cv2)):
        x0, y0, x1, y1 = span["pixel_box"]
        margin = DETECTION_MARGIN * (y1 - y0)
        box = (max(0, int((x0 - margin) * width / small_w)),
               max(0, int((y0 - margin) * height / small_h)),
               min(width, int((x1 + margin) * width / small_w + .999)),
               min(height, int((y1 + margin) * height / small_h + .999)))
        reading = ocr.witness.transcribe(*recognizer, image.crop(box))
        traces.append({"source_box_xyxy": box, "detector_confidence": span["confidence"], "ocr": reading})
        if (not reading["normalized_text"] or reading["mean_ctc_confidence"] is None
                or reading["mean_ctc_confidence"] < ocr.MEAN or reading["min_ctc_confidence"] < ocr.MIN):
            continue
        words.append({"id": str(index), "text": reading["text"], "normalized": reading["normalized_text"],
                      "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                      "confidence": 100 * reading["mean_ctc_confidence"]})
    return words, traces


def exact_optics(name, rows, words, frame, source):
    candidates = []
    for offset, row in rows.items():
        question, origin = row["query"], str(row["label"]).strip()
        if (available := supply.name_candidates(words, question, [origin])) is None:
            continue
        value, labels = available
        # A detector-derived span is never silently treated as an official ChartQA word box.
        # The valid label is one exact recognized question token, not a substring or semantic guess.
        labels = [word for word in labels if supply.base.native_closures(value, word, frame)]
        if labels:
            qid = "human_" + sha256((Path(name).stem + "\0" + question).encode()).hexdigest()[:24]
            candidates.append({"id": "ChartQA_TRAIN_" + qid, "question_id": qid, "question": question,
                               "answers": [origin], "value": value, "label_options": labels,
                               "source_parquet": str(source), "source_row": offset})
    return candidates


def run(source, out, limit):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = compat_file_digest
    archive = REPAIR / "preparation_audit.json"
    scope = read(archive)["datasets"]["ChartQA_TRAIN"]["source_scope"]
    if (scope["revision"] != CHART_REVISION or scope["split"] != "train"
            or not any(str(source) == entry["path"] and sha(source) == entry["sha256"] for entry in scope["files"])):
        raise ValueError("ChartQA pilot did not use the pinned original cached TRAIN shard")
    info, broad, pins, receipts = supply.intake.old_identities()
    names, chart_records = chart_exposures(broad)
    selected, counts = original_pairs(source, names, limit)
    payloads = load_payloads(source, selected)
    detector, (reader_path, reader_deps) = locator.Locator(), ocr.model_files()
    recognizer = ocr.recognizer(reader_path)
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    renderer = supply.dataset.stock.TOOLS.frozen_renderer()
    out.mkdir(exist_ok=False)
    snap = Path(copy2(__file__, out / Path(__file__).name))
    save(out / "protocol.json", {"rank_salt": SALT, "pilot_limit": limit,
                                "annotation_origin": "original published human QA only",
                                "mandatory_exact_number_and_label": True, "ocr_mean_gate": ocr.MEAN,
                                "ocr_minimum_gate": ocr.MIN, "detection_edge": DETECTION_EDGE,
                                "detector_tight_expansion": DETECTION_MARGIN,
                                "geometry": "inherited non-overlapping 28px label/value groups and matched native 96 K; prefer shared 8+8",
                                "qualification": "CPU OCR spans and geometry, pending independent complete-word/referrer review",
                                "model_outcomes_consulted": False})
    historical, seen_bytes, physical, assembled, evidence = NearIndex(), set(), [], {}, {}
    for name, payload in payloads.items():
        identity = visual_identity(payload)
        stem = Path(name).stem
        parent = "ChartQA_TRAIN:image:" + stem
        signatures = {identity[k] for k in ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")}
        near = historical.match(identity["dhash64"], identity["image_size"])
        match = supply.intake.historical_match({"parent": parent, "source_image_id": name, "source_url": ""},
                                              identity, info, broad)
        physical.append({"parent": parent, "identity": identity, "known_historical_match": match,
                         "within_pilot_match": near or bool(signatures & seen_bytes)})
        if match or near or signatures & seen_bytes:
            continue
        historical.add(identity["dhash64"], identity["image_size"], parent)
        seen_bytes.update(signatures)
        with Image.open(BytesIO(payload)) as raw:
            image = raw.convert("RGB")
        words, traces = detect_words(image, detector, recognizer)
        span_counts = Counter(word["normalized"] for word in words)
        source_answers = {supply.base.dataset.normalize(str(row["label"])) for row in selected[name].values()}
        matched_numbers = {word["normalized"] for word in words if word["normalized"] in source_answers
                           and span_counts[word["normalized"]] == 1 and word["confidence"] >= supply.MIN_CONFIDENCE}
        raw_candidates = exact_optics(name, selected[name], words, image.size, source)
        evidence[name] = {"identity": identity, "all_cpu_ocr_spans": traces, "accepted_lexical_questions": len(raw_candidates),
                          "detected_confident_words": words, "exact_unique_original_numbers": len(matched_numbers)}
        if len(evidence) % 24 == 0:
            print("Scanned", len(evidence), "OCR charts; optical pair parents", len(assembled), flush=True)
        if len(raw_candidates) < 2:
            continue
        candidate = crossed.roster({name: raw_candidates}, {name: (image.size, words)}, smart_resize, renderer)
        if candidate:
            assembled[name] = candidate[name]
    counts.update(physical_clear_parents=len(evidence), detected_exact_lexical_pair_candidate_parents=sum(
        item["accepted_lexical_questions"] >= 2 for item in evidence.values()),
                  detected_two_unique_exact_numbers_parents=sum(item["exact_unique_original_numbers"] >= 2 for item in evidence.values()),
                  exact_crossed_geometry_parents=len(assembled), exact_crossed_geometry_pairs=sum(map(len, assembled.values())))
    wordsets = {name: (evidence[name]["identity"]["image_size"], evidence[name]["detected_confident_words"])
                for name in assembled}
    layouts, layout_source = crossed.prefer_eight_token_pairs(assembled, wordsets, renderer)
    counts["common_8plus8_geometry_parents"] = sum(value == "qwen3_qwen25" for value in layouts.values())
    counts["qwen3_only_8plus8_geometry_parents"] = sum(value == "qwen3" for value in layouts.values())
    counts["crossed_only_geometry_parents"] = sum(value == "crossed" for value in layouts.values())
    assets, material, public = [], [], []
    if assembled:
        packet = out / "review" / "batch_01"
        (packet / "images").mkdir(parents=True)
        (out / "raw").mkdir(exist_ok=False)
        for name, alternatives in assembled.items():
            parent = "ChartQA_TRAIN:image:" + Path(name).stem
            chart_id = "CF-" + rank(parent)[:12].upper()
            identity = evidence[name]["identity"]
            raw_path = out / "raw" / (chart_id + identity["suffix"])
            raw_path.write_bytes(payloads[name])
            assets.append(raw_path)
            with Image.open(raw_path) as raw:
                image = raw.convert("RGB")
            raw_view = {"path": str(raw_path), "sha256": sha(raw_path), "wh": list(image.size),
                        "rgb_sha256": rgb_sha(image), "dhash64": identity["dhash64"]}
            plain = Path("images") / f"{chart_id}_chart.jpg"
            review.chart_view(image, (0, 0, *image.size), (), (1600, 1800)).save(packet / plain, quality=93)
            pair, blind_ids = alternatives[0], []
            for item in pair["items"]:
                blind_id = "CQ-" + rank(item["id"])[:12].upper()
                receipt = {**item, "parent": parent, "blind_id": blind_id, "blind_parent_id": chart_id, "raw": raw_view}
                public.append(review.stimulus(image, packet, receipt, str(plain)))
                blind_ids.append(blind_id)
                material.append({**receipt, "detected_ocr_words": evidence[name]["detected_confident_words"],
                                 "source_image_id": name, "source_wh": list(image.size),
                                 "ocr_annotation_origin": "CPU detector and recognizer, no official word boxes"})
            pair["blind_parent_id"] = chart_id
            pair["blind_ids"] = blind_ids
            pair["blind_pair_id"] = "CP-" + rank("/".join(blind_ids))[:12].upper()
        save(packet / "stimuli.json", {"items": public, "vlm_requests": 0, "model_outcomes_read": False})
        save(packet / "freeze.json", {"files": [pin(path) for path in sorted(packet.rglob("*")) if path.is_file()]})
        save(out / "review" / "pair_index.json", {"pairs": [
            {key: pairs[0][key] for key in ("blind_pair_id", "blind_parent_id", "blind_ids")} for pairs in assembled.values()]})
        print(f"Frozen public secondary OCR review packet for {len(assembled)} parents", flush=True)
    save(out / "manifest.json", {"items": material, "pairs": [pairs[0] for pairs in assembled.values()],
                                "source_repository": "ahmed-masry/ChartQA", "source_revision": CHART_REVISION,
                                "raw_source_sha256": sha(source), "provisional_detected_ocr_only": True,
                                "training": False, "vlm_requests": 0})
    save(out / "report.json", {"counts": counts, "model_outcomes_consulted": False, "vlm_requests": 0,
                              "history": {str(path): receipt for path, receipt in chart_records.items()},
                              "inherited_history": receipts, "physical_identity_checks": physical,
                              "detector": detector.metadata, "ocr": evidence, "geometry_candidates": assembled,
                              "data_revision": CHART_REVISION, "stage": "pending blind referent and full word-box admission"})
    pins.update({source, archive, snap, REPAIR / "lineage.json", layout_source, Path(crossed.__file__), Path(supply.__file__),
                 Path(locator.__file__), Path(detector.metadata["model_path"]), *reader_deps, *chart_records, *assets})
    pins.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(pins)]})
    print(dict(counts), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int, default=PILOT_LIMIT)
    args = parser.parse_args()
    run(args.source.resolve(strict=True), args.out.resolve(), args.limit)
