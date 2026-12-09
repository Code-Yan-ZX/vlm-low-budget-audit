"""Screen official TAT-DQA pages for untouched paired original numeric questions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
from pathlib import Path
from shutil import copy2
from zipfile import ZipFile
import json
import re
import sys

from PIL import Image

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_factorial_run as score
from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as native
from scripts.rres_roi_readout import source_lowfail_infovqa_field_train_supply as train
from scripts.rres_roi_readout import source_lowfail_infovqa_field_val_intake as review
from scripts.rres_roi_readout.stroke_filter_prepare import box_from_xywh, pin, rgb_sha


SOURCE = native.ROOT / "cpu_tatdqa_selective_digit_source_20261203"
OUT = native.ROOT / "cpu_tatdqa_selective_digit_intake_20261203_v2"
REVISION = "bc46208b22f0bfe47152c98fd0938d238ce868c2"
FILES = {"tatdqa_dataset_dev.json": "07395642f317754ed22bd8330525af7c1e15b7189efdf046cd0a257fc3178fcb",
         "tatdqa_docs_dev.zip": "0e463045f3f89dcfd0e7238480fc931bd5f301883d9a022d4bd54d3f9c3ee080"}
NUMBER = re.compile(r"(?:[$€£])?\s*([+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(%?)")
EXTRA_COMMON = {"year", "years", "yearly", "total", "respectively", "amount", "million", "thousand", "billion"}


def numeric(text):
    if match := NUMBER.fullmatch(text.strip().replace("−", "-")):
        return Decimal(match[1].replace(",", "")), bool(match[2])
    return None


def terms(text):
    return set(train.WORD.findall(train.dataset.normalize(text))) - train.base.COMMON - EXTRA_COMMON


def page_words(data_page):
    words = []
    for block in data_page["blocks"]:
        for index, (text, bbox) in enumerate(zip(block["words"]["word_list"], block["words"]["bbox_list"], strict=True)):
            x0, y0, x1, y1 = bbox
            if x0 < x1 and y0 < y1:
                words.append({"id": f"{block['uuid']}:{index}", "block": block["uuid"], "text": text,
                              "normalized": train.dataset.normalize(text), "bbox": [x0, y0, x1 - x0, y1 - y0]})
    return words


def answer_mapping(questions, page, words, counts):
    blocks = {row["uuid"]: row["text"] for row in page["blocks"]}
    occurrences = Counter(numeric(word["text"]) for word in words)
    by_block = defaultdict(list)
    for word in words:
        by_block[word["block"]].append(word)
    candidates = []
    for q in questions:
        answers, facts = q["answer"], q.get("facts", [])
        mapping = q.get("block_mapping", [])
        if (q["answer_type"] != "span" or q["req_comparison"] or q["derivation"]
                or not isinstance(answers, list) or len(answers) != 1 or len(facts) != 1 or len(mapping) != 1
                or len(mapping[0]) != 1):
            continue
        truth = numeric(answers[0])
        if truth is None or truth != numeric(facts[0]):
            continue
        block_id, offsets = next(iter(mapping[0].items()))
        if block_id not in blocks:
            continue
        counts["one_numeric_span_on_mapped_page"] += 1
        part = blocks[block_id][slice(*offsets)].strip()
        if numeric(part) != truth:
            continue
        matches = [word for word in by_block[block_id] if numeric(word["text"]) == truth]
        if len(matches) != 1 or occurrences[truth] != 1:
            continue
        if score.numeric(matches[0]["text"], q["question"]) is None:
            continue
        candidates.append({"id": "TATDQA_DEV:" + q["uid"], "question": q["question"], "authored_answer": answers[0],
                           "answers": list(dict.fromkeys([matches[0]["text"], answers[0]])), "value": matches[0],
                           "key": str(truth[0]), "percent": truth[1], "source_mapping": mapping[0], "scale": q["scale"]})
        counts["unique_native_word_with_exact_official_span"] += 1
    return candidates


def field_options(item, other, words, frame, renderer):
    only_this = terms(item["question"]) - terms(other["question"])
    counts = Counter(word["normalized"] for word in words)
    x0, y0, x1, y1 = box_from_xywh(item["value"]["bbox"])
    possible = []
    for label in words:
        if (label == item["value"] or label["normalized"] not in only_this
                or counts[label["normalized"]] != 1 or len(label["normalized"]) < 3):
            continue
        lx0, ly0, lx1, ly1 = box_from_xywh(label["bbox"])
        extent = (min(x0, lx0), min(y0, ly0), max(x1, lx1), max(y1, ly1))
        width, height = extent[2] - extent[0], extent[3] - extent[1]
        if min(x1 - x0, y1 - y0, lx1 - lx0, ly1 - ly0) * 112 < native.MIN_SIDE * max(width, height):
            continue
        distance = abs(lx0 + lx1 - x0 - x1) + abs(ly0 + ly1 - y0 - y1)
        possible.append((distance, label["id"], label, extent))
    result = []
    for _, _, label, (x0, y0, x1, y1) in sorted(possible)[:4]:
        w, h = x1 - x0, y1 - y0
        scope = (x0 - .60 * w, y0 - .60 * h, x1 + .60 * w, y1 + .60 * h)
        nearby = [word for word in words if native.intersection_area(box_from_xywh(word["bbox"]), scope)]
        row = {**item, "label": label, "layout": {"source_box":
               [max(0, x0 - .12 * w), max(0, y0 - .12 * h), min(frame[0], x1 + .12 * w), min(frame[1], y1 + .12 * h)]}}
        layouts = native.options(row, nearby, frame, tuple(native.PATCHES), renderer)
        if layouts:
            result.append((row, layouts))
    return result


def page_pair(candidates, words, frame, renderer, counts):
    for a, b in sorted(combinations(candidates, 2), key=lambda pair: (pair[0]["id"], pair[1]["id"])):
        if a["key"] == b["key"] or a["percent"] != b["percent"] or a["scale"] != b["scale"]:
            continue
        counts["same_format_distinct_numeric_question_pairs"] += 1
        first, second = (field_options(x, y, words, frame, renderer) for x, y in ((a, b), (b, a)))
        for (f, fl), (s, sl) in product(first, second):
            layouts = native.choose_pair(fl, sl)
            if layouts:
                for row, layout in zip((f, s), layouts, strict=True):
                    row["layout"]["source_box"] = list(layout.source)
                return f, s
    return None


def stage(source, out):
    receipt = source / "release_receipt.json"
    verified = read(receipt)
    files = [source / name for name in FILES]
    for versioned in files:
        if verified["files"][versioned.name] != sha(versioned) or verified["files"][versioned.name] != FILES[versioned.name]:
            raise ValueError("Author ZIP or original question release receipt disagrees with bytes")
    if verified["url"].rsplit("/", 1)[-1] != REVISION:
        raise ValueError("Author release revision changed")
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    broad_info, broad, bound, _ = train.intake.old_identities()
    recent_pools = [native.ROOT / f"cpu_infovqa_field_train_{part}_identity_pool_20261203"
                    for part in ("08_15", "16_23")]
    for directory in recent_pools:
        verify_freeze(directory)
        bound.update({directory / "freeze.json", directory / "report.json"})
        for row in read(directory / "report.json")["rows"]:
            broad.add(row["parent"], row["identity"], str(directory / "report.json"))
    renderer, counts, attempted = native.frozen_renderer(), Counter(), []
    near, exact, seen_documents = NearIndex(), set(), set()
    out.mkdir(exist_ok=False)
    raw_dir = out / "raw"
    raw_dir.mkdir()
    items, pairs, packets = [], [], []
    with ZipFile(files[1]) as archive:
        for doc in sorted(read(files[0]), key=lambda x: x["doc"]["uid"]):
            uid = doc["doc"]["uid"]
            for i, page in enumerate(json.loads(archive.read(f"dev/{uid}.json"))["pages"], 1):
                counts["author_pages"] += 1
                words = page_words(page)
                candidates = answer_mapping(doc["questions"], page, words, counts)
                if len(candidates) < 2:
                    continue
                counts["pages_with_two_unique_located_numbers"] += 1
                frame = page["bbox"][2:]
                if not (pair := page_pair(candidates, words, frame, renderer, counts)):
                    continue
                counts["pages_with_two_clean_common_native_crops"] += 1
                encoded = archive.read(f"dev/{uid}_{i}.png")
                identity = visual_identity(encoded)
                if identity["image_size"] != frame:
                    raise ValueError(f"Author raster and OCR coordinate system disagree at {uid}/{i}")
                parent = f"TATDQA_DEV:{uid}/{i}"
                document = doc["doc"]["source"].casefold()
                lookup = {"parent": parent, "source_url": document, "source_image_id": f"{uid}_{i}.png"}
                history = train.intake.historical_match(lookup, identity, broad_info, broad)
                hashes = {identity[key] for key in ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")}
                near_match = near.match(identity["dhash64"], identity["image_size"])
                attempted.append({"parent": parent, "source_document": document, "page": i, "identity": identity,
                                  "archive_hit": history, "cohort_exact": bool(hashes & exact), "cohort_near": near_match,
                                  "same_report_source": document in seen_documents})
                if history or hashes & exact or near_match or document in seen_documents:
                    continue
                geometry = train.dataset.geometry(frame, pair[0]["value"]["bbox"], smart_resize, renderer)
                if geometry is None:
                    counts["whole_context_budget_excluded"] += 1
                    continue
                counts["independent_physical_candidates"] += 1
                near.add(identity["dhash64"], identity["image_size"], parent)
                exact.update(hashes)
                seen_documents.add(document)
                chart_id = "TA-" + sha256(parent.encode()).hexdigest()[:12].upper()
                batch = out / "review" / f"batch_{len(pairs) + 1:02d}"
                (batch / "images").mkdir(parents=True)
                path = raw_dir / f"{chart_id}.png"
                path.write_bytes(encoded)
                with Image.open(BytesIO(encoded)) as image:
                    chart = image.convert("RGB")
                raw = {"path": str(path), "sha256": sha(path), "wh": list(chart.size),
                       "rgb_sha256": rgb_sha(chart), "dhash64": identity["dhash64"], "exif_orientation": 1}
                plain = Path("images") / "whole.jpg"
                review.chart_view(chart, (0, 0, *chart.size), (), (1600, 1800)).save(batch / plain,
                                                                                   quality=92, subsampling=0)
                public, ids = [], []
                for row in pair:
                    blind = sha256(row["id"].encode()).hexdigest()[:12].upper()
                    item = {**row, "parent": parent, "raw": raw, "geometry": geometry, "source_wh": frame,
                            "official_ocr_words": words, "source_document": document, "blind_id": blind,
                            "blind_parent_id": chart_id, "review_batch": batch.name, "source_identity": identity}
                    items.append(item)
                    ids.append(blind)
                    public.append(review.stimulus(chart, batch, item, str(plain)))
                save(batch / "stimuli.json", {"items": public, "vlm_requests": 0, "model_outcomes_read": False})
                freeze = batch / "freeze.json"
                save(freeze, {"files": [pin(p) for p in sorted(batch.rglob("*")) if p.is_file()]})
                packets.append({"batch": batch.name, "questions": 2, "freeze_sha256": verify_freeze(batch)})
                pairs.append({"blind_pair_id": f"{chart_id}-PAIR", "blind_parent_id": chart_id, "blind_ids": ids})
    pair_index = out / "review" / "pair_index.json"
    pair_index.parent.mkdir(exist_ok=True)
    save(pair_index, {"pairs": pairs})
    shared = {"independent_confirmation": True, "source_split": "author development split",
              "source_release": REVISION, "source_repository": "next-tat/TAT-DQA", "training": False,
              "model_outcomes_used": False, "vlm_requests": 0}
    save(out / "manifest.json", {**shared, "items": items, "pairs": pairs, "review_packets": packets,
                                 "review_pair_index": str(pair_index)})
    save(out / "report.json", {**shared, "counts": counts, "checked_physical_candidates": attempted,
                               "raw_author_original_rasters": True, "reader_stage": "blind referents pending"})
    script = Path(copy2(__file__, out))
    sources = {receipt, *files, script, *bound, Path(native.__file__), Path(review.__file__), Path(score.__file__)}
    sources.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(sources)]})
    print(dict(counts), verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=SOURCE)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    stage(args.source.resolve(strict=True), args.out.resolve())
