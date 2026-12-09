"""Register author InfoVQA questions with a same-series OCR rival on CPU."""

from ast import literal_eval
from collections import Counter
from decimal import Decimal
import hashlib
from hashlib import sha256
from itertools import product
from json import loads
from math import ceil, floor, hypot
from pathlib import Path
import re
from shutil import copy2

import pyarrow.parquet as pq

from scripts.rres_keep_where.data import NearIndex
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout.chartqa_field_ocr_reserve import compat_file_digest
from scripts.rres_roi_readout import source_lowfail_infovqa_field_train_supply as supply
from scripts.rres_roi_readout import textocr_numeric_slots_intake as layout
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = supply.ROOT
POOL = ROOT / "cpu_infovqa_field_train_08_23_identity_pool_20261203"
POOL_PIN = "29b49e021471c5a340df55cf4417b4949bf83831d577506e23be211708a8fa78"
OUT = ROOT / "cpu_infovqa_unasked_percentage_distractor_intake86_20261203"
RESERVE = ROOT / "cpu_infovqa_field_natural_holdout_intake_20261203"
SOURCES = (
    (supply.INPUT, range(8, 16)),
    (ROOT / "cpu_infovqa_field_natural_holdout_source_20261203", range(16, 24)),
)
PROTECTED = (
    ROOT / "cpu_infovqa_field_train_crossed_intake_20261202/manifest.json",
    RESERVE / "manifest.json",
    RESERVE / "report.json",
    ROOT / "cpu_infovqa_field_natural_holdout_reserve_intake_20261203/manifest.json",
    ROOT / "cpu_source_lowfail_infovqa_budget96_intake_20261202/physical_audit.json",
)
PERCENT_WORD = re.compile(r"\d{1,3}(?:\.\d{1,2})?\s*%")
PERCENT_ALIAS = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*(?:%|percent|per cent)?", re.I)
PERCENT_QUESTION = re.compile(r"\b(?:percent(?:age)?|per cent)\b|%", re.I)
DERIVED = re.compile(
    r"\b(?:ratio|sum|difference|estimate|combined|subtract|compared|more than|less than|highest|lowest|"
    r"greatest|least|adding|excluding|remaining|increase by|decrease by|what about|how about)\b",
    re.I,
)
FIELDS = (
    "image.path",
    "image_url",
    "ocr",
    "questionId",
    "question",
    "answers",
    "data_split",
)
LIMIT_EACH = 6
SALT = "infovqa-original-single-percentage-rival-86-20261203"


def rank(*parts):
    return sha256("/".join((SALT, *map(str, parts))).encode()).hexdigest()


def walk(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from walk(value)


def source_inputs():
    if verify_freeze(POOL) != POOL_PIN:
        raise ValueError("The prior identity-only 08–23 inventory changed")
    inventory = read(POOL / "report.json")
    if (
        inventory["parents"] != 2881
        or inventory["model_outcomes_consulted"]
        or inventory["model_requests"]
        or inventory["source_release"] != supply.dataset.REVISION
    ):
        raise ValueError(
            "Expected original 08–23 candidate identities with no model requests"
        )
    dependencies, shards = {POOL / "freeze.json", POOL / "report.json"}, []
    for directory, indices in SOURCES:
        sources, listing = supply.pin_shards(directory, indices)
        dependencies.update({listing, *sources})
        shards.extend(sources)
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = compat_file_digest
    info, broad, pins, _ = supply.intake.old_identities()
    # Keep prior staged/withheld sources protected even when they never ran.
    current_pool = {}
    for row in inventory["rows"]:
        if current_pool.setdefault(row["source_image_id"], row) != row:
            raise ValueError(
                "The same original image name has conflicting source fingerprints"
            )
    if len(current_pool) != 2879:
        raise ValueError(
            "Expected two repeated native identities in the combined fingerprint index"
        )
    reserved = set()
    for path in PROTECTED:
        for row in walk(read(path)):
            ident = (
                row.get("source_image_id")
                or str(row.get("parent", "")).rsplit(":", 1)[-1]
            )
            if ident in current_pool:
                reserved.add(ident)
        dependencies.add(path)
    history = {
        name: result
        for name, row in current_pool.items()
        if (
            result := supply.intake.historical_match(
                {**row, "source_url": row["image_url"]}, row["identity"], info, broad
            )
        )
    }
    return inventory, shards, dependencies | pins, history, reserved


def percent_answer(row):
    q = row["question"]
    if not PERCENT_QUESTION.search(q) or DERIVED.search(q):
        return None
    matches = [
        PERCENT_ALIAS.fullmatch(answer.strip()) for answer in (row["answers"] or ())
    ]
    if not matches or not all(matches):
        return None
    values = {Decimal(match.group(1)) for match in matches}
    return (
        next(iter(values))
        if len(values) == 1 and all(0 <= value <= 100 for value in values)
        else None
    )


def word_annotations(ocr, frame):
    try:
        blocks = loads(literal_eval(ocr)[0])["WORD"]
    except (ValueError, SyntaxError, TypeError, KeyError, IndexError):
        return []
    words = []
    for block in blocks:
        if not block.get("Text"):
            continue
        bbox = block["Geometry"]["BoundingBox"]
        x, y, w, h = [bbox[key] for key in ("Left", "Top", "Width", "Height")]
        coords = (
            floor(x * frame[0]),
            floor(y * frame[1]),
            ceil((x + w) * frame[0]),
            ceil((y + h) * frame[1]),
        )
        if not (
            0 <= coords[0] < coords[2] <= frame[0]
            and 0 <= coords[1] < coords[3] <= frame[1]
        ):
            continue
        words.append(
            {
                "id": block["Id"],
                "text": block["Text"],
                "normalized": supply.dataset.normalize(block["Text"]),
                "confidence": block["Confidence"],
                "bbox_normalized_xywh": [x, y, w, h],
                "bbox": [
                    coords[0],
                    coords[1],
                    coords[2] - coords[0],
                    coords[3] - coords[1],
                ],
            }
        )
    return words


def center(word):
    x, y, w, h = word["bbox"]
    return x + w / 2, y + h / 2


def nearest_label(value, labels):
    dx, dy = center(value)
    ranked = sorted(
        (hypot(x - dx, y - dy), label["id"], label)
        for label in labels
        for x, y in (center(label),)
    )
    if not ranked or not 0.5 <= ranked[0][0] / value["bbox"][3] <= 14:
        return None
    return ranked[0]


def series(left, right):
    a, b = left["bbox"][3], right["bbox"][3]
    if min(a, b) / max(a, b) < 0.75:
        return False
    scale = (a + b) / 2
    ma, mi = sorted(
        (abs(x - y) / scale for x, y in zip(center(left), center(right), strict=True)),
        reverse=True,
    )
    return 1.6 <= ma <= 25 and mi <= 1.10


def pair_on_page(row, value, words, frame, renderer, count, cache):
    measurements = []
    frequency = Counter(word["normalized"] for word in words)
    numbers = Counter(
        Decimal(m.group().rstrip("%").strip())
        for word in words
        for m in PERCENT_WORD.finditer(word["normalized"])
    )
    whole = layout.context(frame, renderer)
    if whole["image_fraction"] < 0.80:
        return None
    for word in words:
        text = word["normalized"]
        if not PERCENT_WORD.fullmatch(text) or word["confidence"] < 90:
            continue
        printed = Decimal(text.rstrip("%").strip())
        height = word["bbox"][3] * whole["fitted_wh"][1] / frame[1]
        fmt = layout.format_key(word)
        if (
            fmt is not None
            and numbers[printed] == 1
            and 2 <= height <= 10
            and 0 <= printed <= 100
        ):
            measurements.append((word, printed, fmt, height))
    selected = [option for option in measurements if option[1] == value]
    if len(selected) != 1:
        return None
    target, _, fmt, height = selected[0]
    count["questions_with_unique_exact_ocr_target"] += 1
    q_tokens = (
        set(supply.WORD.findall(supply.dataset.normalize(row["question"])))
        - supply.base.COMMON
    )
    labels = [
        word
        for word in words
        if supply.WORD.fullmatch(word["normalized"])
        and word["normalized"] not in supply.base.COMMON
        and word["confidence"] >= 90
        and frequency[word["normalized"]] == 1
    ]
    label = nearest_label(
        target, [word for word in labels if word["normalized"] in q_tokens]
    )
    if label is None:
        return None
    count["questions_with_query_label_near_target"] += 1
    target_options = cache.get(target["id"])
    if target_options is None:
        target_options = cache[target["id"]] = layout.local.numeric_layouts(
            {"value": target}, words, frame, renderer
        )
    if not target_options:
        return None
    rivals = []
    for distractor, other_value, other_fmt, other_height in measurements:
        if other_value == value or fmt != other_fmt or not series(target, distractor):
            continue
        foil_location = nearest_label(
            distractor, [w for w in labels if w["normalized"] not in q_tokens]
        )
        if foil_location is None:
            continue
        rival_options = cache.get(distractor["id"])
        if rival_options is None:
            rival_options = cache[distractor["id"]] = layout.local.numeric_layouts(
                {"value": distractor}, words, frame, renderer
            )
        crops = next(
            (
                (left, right)
                for left, right in product(target_options, rival_options)
                if not layout.intersection(left["source_box"], right["source_box"])
            ),
            None,
        )
        if crops:
            rivals.append(
                (
                    rank(row["questionId"], distractor["id"]),
                    distractor,
                    other_height,
                    foil_location[2],
                    crops,
                )
            )
    if not rivals:
        return None
    _, foil, foil_height, foil_label, (left, right) = min(
        rivals, key=lambda entry: entry[0]
    )
    return {
        "target": {
            "value": target,
            "label_hint": label[2],
            "context_glyph_height": height,
            "layout": left,
        },
        "competitor": {
            "value": foil,
            "label_hint": foil_label,
            "context_glyph_height": foil_height,
            "layout": right,
        },
        "context70": whole,
    }


def scan(shards, identities, history, reserved):
    renderer = layout.frozen_renderer()
    candidates, counts, seen = {}, Counter(), set()
    scanned = Counter()
    for file in shards:
        offset, cached = 0, {}
        for batch in pq.ParquetFile(file).iter_batches(batch_size=24, columns=FIELDS):
            for row in batch.to_pylist():
                uid, name = row["questionId"], row["image"]["path"]
                index = offset
                offset += 1
                record = identities[name]
                identity = record["identity"]
                if (
                    uid in seen
                    or row["data_split"] != "train"
                    or row["image_url"] != record["image_url"]
                ):
                    raise ValueError(
                        f"Author image or question provenance changed at {file}:{index}"
                    )
                seen.add(uid)
                if name in reserved:
                    counts["protected_panel_questions"] += 1
                    continue
                if name in history:
                    counts["known_historical_identity_questions"] += 1
                    continue
                value = percent_answer(row)
                if value is None:
                    continue
                counts["literal_percentage_questions"] += 1
                frame = identity["image_size"]
                if name not in cached:
                    cached[name] = word_annotations(row["ocr"], frame), {}
                words, layout_cache = cached[name]
                pair = pair_on_page(
                    row, value, words, frame, renderer, counts, layout_cache
                )
                if pair is None:
                    continue
                counts["questions_with_same_series_ocr_proxy_and_clean_geometry"] += 1
                key = rank(name, uid)
                if name in candidates and candidates[name]["rank"] <= key:
                    continue
                candidates[name] = {
                    **pair,
                    "rank": key,
                    "parent": record["parent"],
                    "source_image_id": name,
                    "source_parquet": str(file),
                    "source_row": index,
                    "question_id": uid,
                    "question": row["question"],
                    "answers": row["answers"],
                    "source_url": row["image_url"],
                    "identity": identity,
                    "slice": "08–15" if int(file.name.split("-")[1]) < 16 else "16–23",
                }
        scanned[file.name] = offset
        print(
            f"{file.name}: {offset} rows, {len(candidates)} candidate parents so far",
            flush=True,
        )
    return candidates, counts, scanned


def shortlist(candidates):
    near, hashes, urls, picked = NearIndex(), set(), set(), []
    counts = Counter()
    for row in sorted(candidates.values(), key=lambda item: item["rank"]):
        identity = row["identity"]
        url = row["source_url"]
        digests = {
            identity[key]
            for key in ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")
        }
        if counts[row["slice"]] == LIMIT_EACH or digests & hashes or url in urls:
            continue
        if near.match(identity["dhash64"], identity["image_size"]):
            continue
        picked.append(row)
        counts[row["slice"]] += 1
        near.add(identity["dhash64"], identity["image_size"], row["parent"])
        hashes.update(digests)
        if url:
            urls.add(url)
    return picked


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    inventory, shards, dependencies, history, reserved = source_inputs()
    rows = {row["source_image_id"]: row for row in inventory["rows"]}
    OUT.mkdir(exist_ok=False)
    protocol = OUT / "protocol.json"
    save(
        protocol,
        {
            "source_release": inventory["source_release"],
            "source_pool_freeze_sha256": POOL_PIN,
            "target": "One intact publisher question with an exact, unique confidence >=90 author OCR percent value and "
            "a nearby uniquely matching question label; no lexical computation or ranking.",
            "competitor": "A distinct exact-format percentage word in a similar height, aligned row or column, with a "
            "nearby different label hint. This is a same-measure proxy until visual inspection.",
            "fixed_geometry": "70 whole + two clean disjoint native Qwen3 8-token number-only crops. "
            "Keep only 2–10 projected context glyph pixels. Both crop orders and matched sham planned.",
            "scope": "Whole local TRAIN 08–23 metadata only, at most six parents per half, ranked by frozen SHA.",
            "exposure_scope": "Exclude recorded project identities and all held-out staged/withheld families. The 2881-parent "
            "prior image-fingerprint inventory itself did not include asking the model.",
            "protected_parent_ids": sorted(reserved),
            "seed": SALT,
            "raster_decodes": 0,
            "model_outcome_reads": 0,
        },
    )
    candidates, counts, scan_counts = scan(shards, rows, history, reserved)
    if scan_counts.total() != 15962:
        raise ValueError("Expected complete 08–23 official provenance")
    picked = shortlist(candidates)
    manifest = OUT / "roster.json"
    save(
        manifest,
        {
            "items": picked,
            "status": "pre-outcome_metadata_candidates_pending_independent_raster_review",
            "prior_pool_is_identity_only": True,
            "model_requests": 0,
            "raster_column_reads": 0,
        },
    )
    report = OUT / "report.json"
    save(
        report,
        {
            "counts": dict(counts),
            "author_rows": scan_counts.total(),
            "questions_by_shard": dict(scan_counts),
            "source_unique_parent_names": len(rows),
            "known_historical_identity_parents": len(history),
            "fully_excluded_known_or_protected_parent_names": sorted(
                set(history) | reserved
            ),
            "known_protected_panel_parents": len(reserved),
            "metadata_candidate_parents": len(candidates),
            "candidate_parents_by_shard_half": dict(
                Counter(row["slice"] for row in candidates.values())
            ),
            "frozen_preoutcome_candidates": len(picked),
            "parent_roster_by_shard_half": dict(
                Counter(row["slice"] for row in picked)
            ),
            "input_columns": FIELDS,
            "pending": "Visually confirm the author target and rival have unique printed source "
            "roles in the same measurement series, check known-image historical near duplicates, "
            "then prove target readability, native sham separation and actual stock inputs.",
            "pixel_fetches": 0,
            "raster_decodes": 0,
            "model_outcome_reads": 0,
            "model_requests": 0,
        },
    )
    code = Path(copy2(__file__, OUT / Path(__file__).name))
    dependencies.update(
        (
            protocol,
            manifest,
            report,
            code,
            Path(layout.__file__),
            Path(layout.local.__file__),
        )
    )
    save(OUT / "freeze.json", {"files": [pin(path) for path in sorted(dependencies)]})
    print(verify_freeze(OUT), dict(counts), len(candidates), len(picked), flush=True)


if __name__ == "__main__":
    main()
