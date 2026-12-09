"""Stage independent TAT-DQA TRAIN pages with byte-range access to the author archive."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from pathlib import Path
from shutil import copy2
from struct import unpack_from
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
import hashlib
import json
import sys
import zlib

import requests

from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_numeric_only_intake as pilot
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = pilot.native.ROOT
OUT = ROOT / "cpu_tatdqa_numeric_confirmation_intake_20261203"
SPLIT = "author training split used only for frozen evaluation"
LIMIT = 16
DOC_WINDOW = 160
REVISION = pilot.source_intake.REVISION
URL = f"https://huggingface.co/datasets/next-tat/TAT-DQA/resolve/{REVISION}/tatdqa_docs_train.zip"
ARCHIVE_WHERE = "tatdqa_docs_train.zip"
ARCHIVE_SIZE = 1172553879
ARCHIVE_LFS = "412dde804ec9d5888b888a9d7179f2157bc2679b92379f9804e6f2062e7237d9"
QA_GIT_BLOB = "2c32b712309be7d1b3a868945624f4c89c7f0fbf"
QA_SHA256 = "3025b4ca9c3c87f5ecd2c504371e1ee92929ef1f31d8a3ac38bc3a5376582fab"


def seed(key):
    return sha256(f"tat-dqa-native-numeral-confirmation-train-v1/{key}".encode()).hexdigest()


def range_raw(start, stop):
    wanted = f"bytes {start}-{stop}/{ARCHIVE_SIZE}"
    size = stop - start + 1
    for attempt in range(3):
        try:
            url = f"{URL}?intake_range={start}-{stop}&try={attempt}"
            with requests.get(url, headers={"Range": f"bytes={start}-{stop}"}, stream=True, timeout=(8, 22)) as response:
                if response.status_code != 206 or response.headers.get("content-range") != wanted:
                    raise ValueError(f"Pinned range returned {response.status_code} {response.headers.get('content-range')}")
                raw = response.raw.read(size + 1)
                if len(raw) != size:
                    raise ValueError("Incomplete compressed archive range")
                return raw
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
    raise RuntimeError("Unreachable range retry finish")


class PartialZip:
    def __init__(self, directory):
        tail_start = ARCHIVE_SIZE - 65536
        tail = range_raw(tail_start, ARCHIVE_SIZE - 1)
        marker = tail.rindex(b"PK\x05\x06")
        _, disk, central_disk, disk_rows, total_rows, size, offset, comment = unpack_from("<4s4H2IH", tail, marker)
        if disk or central_disk or disk_rows != total_rows or offset + size != tail_start + marker or comment:
            raise ValueError("The pinned TRAIN archive central directory format differs")
        index = range_raw(offset, ARCHIVE_SIZE - 1)
        self.index = directory / "train_zip_central_directory.bin"
        self.index.write_bytes(index)
        with ZipFile(BytesIO(index)) as archive:
            self.entries = {entry.filename: entry for entry in archive.infolist()}
        if len(self.entries) != total_rows:
            raise ValueError("Duplicate or missing source ZIP central directory entries")
        self.offset, self.cache, self.reads = offset, {}, {}

    def read(self, member):
        if member in self.cache:
            return self.cache[member]
        entry = self.entries[member]
        start = self.offset + entry.header_offset
        stop = min(self.offset - 1, start + entry.compress_size + 1024)
        if not 0 < start <= stop or not 0 < entry.compress_size <= 18 * 1024 * 1024:
            raise ValueError(f"Unexpected compressed entry extent in {member}")
        block = range_raw(start, stop)
        signature, flags, method, filename_len, extra_len = (block[:4], *unpack_from("<2H", block, 6),
                                                            *unpack_from("<2H", block, 26))
        if signature != b"PK\x03\x04" or flags & 1 or method != entry.compress_type:
            raise ValueError("Unexpected archive member header")
        filename = block[30:30 + filename_len].decode("utf-8")
        body = 30 + filename_len + extra_len
        compressed = block[body:body + entry.compress_size]
        if filename != member or len(compressed) != entry.compress_size:
            raise ValueError(f"Range does not bind to exact archive member {member}")
        if method == ZIP_DEFLATED:
            raw = zlib.decompress(compressed, wbits=-15)
        elif method == ZIP_STORED:
            raw = compressed
        else:
            raise ValueError(f"Unregistered archive compression type {method}")
        if len(raw) != entry.file_size or zlib.crc32(raw) != entry.CRC:
            raise ValueError(f"Author central-directory CRC or size disagrees at {member}")
        self.cache[member] = raw
        self.reads[member] = {"offset": start, "bytes": len(block), "crc32": f"{entry.CRC:08x}", "member_sha256": sha256(raw).hexdigest()}
        return raw


def initial_q_rows(doc):
    numeric, fields = pilot.source_intake.numeric, []
    for question in doc["questions"]:
        answers, facts, maps = question["answer"], question.get("facts", []), question.get("block_mapping", [])
        if (question["answer_type"] != "span" or question["req_comparison"] or question["derivation"]
                or not isinstance(answers, list) or len(answers) != 1 or len(facts) != 1 or len(maps) != 1 or len(maps[0]) != 1):
            continue
        truth = numeric(answers[0])
        if truth is not None and truth == numeric(facts[0]):
            fields.append((question["question"], question["scale"], *truth))
    return any(a[0] != b[0] and a[1] == b[1] and a[2] != b[2] and a[3] == b[3] for a, b in combinations(fields, 2))


def name(doc):
    return doc["doc"]["source"].strip().casefold() or doc["doc"]["uid"].casefold()


def select_documents(rows, all_dev_names, forbidden, window):
    eligible = [doc for doc in rows if initial_q_rows(doc)]
    clear = [doc for doc in eligible if name(doc) not in forbidden]
    # Give each exact source report a first slot before considering further documents from it.
    seen, prioritized = Counter(), []
    ordered = sorted(clear, key=lambda doc: (name(doc) in all_dev_names, seed(doc["doc"]["uid"])))
    for doc in ordered:
        report = name(doc)
        prioritized.append(((report in all_dev_names, seen[report], seed(doc["doc"]["uid"])), doc))
        seen[report] += 1
    return [doc for _, doc in sorted(prioritized, key=lambda row: row[0])[:window]], len(eligible), len(clear)


def inherited_catalog():
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = pilot.compatibility.compat_file_digest
    info, broad, pins, n = pilot.train.intake.old_identities()
    for part in ("08_15", "16_23"):
        directory = ROOT / f"cpu_infovqa_field_train_{part}_identity_pool_20261203"
        verify_freeze(directory)
        path = directory / "report.json"
        pins.update((path, directory / "freeze.json"))
        for row in read(path)["rows"]:
            broad.add(row["parent"], row["identity"], str(path))
    verification = pilot.OUTPUT
    verify_freeze(verification)
    path = verification / "report.json"
    pins.update((path, verification / "freeze.json"))
    forbidden = set()
    for row in read(path)["physical_candidates"]:
        forbidden.add(row["source_document"])
        if row.get("identity"):
            broad.add(row["parent"], row["identity"], str(path))
    return info, broad, pins, n, forbidden


def geometry_pass(archive, docs, all_dev_names, stats):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    renderer = pilot.native.frozen_renderer()
    paths = [f"train/{doc['doc']['uid']}.json" for doc in docs]
    with ThreadPoolExecutor(max_workers=12) as pool:
        packed = list(pool.map(archive.read, paths))
    print(f"Verified {len(packed)} exact author OCR members", flush=True)
    possible = []
    for doc, payload in zip(docs, packed, strict=True):
        original, uid = name(doc), doc["doc"]["uid"]
        for page_number, page in enumerate(json.loads(payload)["pages"], 1):
            words = pilot.source_intake.page_words(page)
            candidates = pilot.source_intake.answer_mapping(doc["questions"], page, words, stats)
            if len(candidates) < 2:
                continue
            stats["pages_with_two_unique_located_numbers"] += 1
            frame = page["bbox"][2:]
            if not (pair := pilot.page_pair(candidates, words, frame, renderer, stats)):
                continue
            stats["two_disjoint_numeric_only_crops"] += 1
            for item in pair:
                item["id"] = item["id"].replace("TATDQA_DEV:", "TATDQA_TRAIN:", 1)
            geometry = pilot.train.dataset.geometry(frame, pair[0]["value"]["bbox"], smart_resize, renderer)
            if geometry:
                parent = f"TATDQA_TRAIN:{uid}/{page_number}"
                rank = (original in all_dev_names, *pilot.format_rank(*pair), seed(parent))
                possible.append((rank, parent, original, f"train/{uid}.pdf", page_number, frame, words, pair, geometry))
    return possible


def freeze(source, out, limit, window):
    tree, qa = source / "train_release_tree.json", source / "tatdqa_dataset_train.json"
    raw = qa.read_bytes()
    qa_blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    lfs = next(row for row in read(tree) if row["path"] == ARCHIVE_WHERE)["lfs"]
    if sha256(raw).hexdigest() != QA_SHA256 or qa_blob != QA_GIT_BLOB or (lfs["size"], lfs["oid"]) != (ARCHIVE_SIZE, ARCHIVE_LFS):
        raise ValueError("Pinned author TRAIN annotations or ZIP LFS pointer differ")
    dev = pilot.source_intake.SOURCE / "tatdqa_dataset_dev.json"
    if sha(dev) != pilot.source_intake.FILES[dev.name]:
        raise ValueError("Prior DEV author source changed")
    all_dev_names = {name(doc) for doc in read(dev)}
    info, broad, inherited, catalog, forbidden = inherited_catalog()
    docs, eligible, clear = select_documents(json.loads(raw), all_dev_names, forbidden, window)
    stats = Counter(author_documents=len(json.loads(raw)), paired_metadata_documents=eligible,
                    documents_after_prior_report_exclusion=clear, fixed_metadata_window=len(docs))
    print(f"Pinned TRAIN author roster {dict(stats)}", flush=True)
    reader_path, reader_deps = pilot.ocr.model_files()
    reader = pilot.ocr.recognizer(reader_path)
    with TemporaryDirectory(prefix="tatdqa-train-physical-") as temp:
        directory = Path(temp)
        archive = PartialZip(directory)
        possible = geometry_pass(archive, docs, all_dev_names, stats)
        print(f"Examining exact PDF pages from {len(possible)} numeric-only layouts", flush=True)
        candidates = sorted(possible)
        ahead = list(dict.fromkeys(candidate[3] for candidate in candidates))[:min(len(candidates), 2 * limit)]
        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(archive.read, ahead))
        chosen, attempts = pilot.shortlist(archive, candidates, info, broad, limit, directory, reader)
        out.mkdir(exist_ok=False)
        (out / "raw").mkdir()
        bundle = out / "source"
        bundle.mkdir()
        receipts = [Path(copy2(path, bundle / path.name)) for path in (archive.index, tree, qa)]
        for _, _, member, *_ in chosen:
            (bundle / Path(member).name).write_bytes(archive.cache[member])
            file = Path(member).with_suffix(".json")
            (bundle / file.name).write_bytes(archive.cache[str(file)])
    items, pairs, packets = pilot.materialize(out, chosen)
    pair_index = out / "review" / "pair_index.json"
    pair_index.parent.mkdir(exist_ok=True)
    save(pair_index, {"pairs": pairs})
    save(out / "review" / "method.json", {"instructions": pilot.BLIND_METHOD, "value_mark": "orange", "source_split": SPLIT})
    common = {"study_kind": "natural_numeric_only_crops_labels_fixed_in_whole_page", "source_split": SPLIT,
              "source_repository": "next-tat/TAT-DQA", "source_release": REVISION,
              "independent_label_clear_factor": False, "training": False, "vlm_requests": 0, "model_outcomes_used": False}
    save(out / "manifest.json", {**common, "items": items, "pairs": pairs, "review_packets": packets,
                                 "review_pair_index": str(pair_index)})
    save(out / "report.json", {**common, "counts": dict(stats), "selected_parents": len(pairs),
                               "no_underlying_report_in_any_dev_metadata": sum(row[1] not in all_dev_names for row in chosen),
                               "previous_physically_checked_dev_reports_excluded": len(forbidden),
                               "fixed_doc_ids": [doc["doc"]["uid"] for doc in docs], "physical_attempts": attempts,
                               "zip_release_lfs_sha256": ARCHIVE_LFS, "zip_url": URL,
                               "partial_zip_members": archive.reads, "requested_member_bytes": sum(r["bytes"] for r in archive.reads.values()),
                               "historical_inventory": catalog, "blind_admission": "pending review"})
    snap = Path(copy2(__file__, out / Path(__file__).name))
    paths = {snap, dev, Path(pilot.__file__), Path(pilot.source_intake.__file__), *receipts, *inherited, *reader_deps}
    paths.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths)]})
    print(f"Frozen {len(pairs)} distinct report parents / {len(items)} original questions: {verify_freeze(out)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--limit", type=int, default=LIMIT)
    parser.add_argument("--window", type=int, default=DOC_WINDOW)
    args = parser.parse_args()
    freeze(args.source.resolve(strict=True), args.out.resolve(), args.limit, args.window)
