"""Materialize raw DocVQA TRAIN rasters and supplied OCR only for frozen page IDs."""

from argparse import ArgumentParser
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from shutil import copy2

import pyarrow.parquet as pq
from PIL import Image

from scripts.rres_patch_alignment.worker import rgb_sha
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ARCHIVE = Path(
    "/media/disk2/YZX/research/EADP_v2/reproduction/20261104/deepstack_compression/m3_train_data"
)
INVENTORY = ARCHIVE / "source_inventory_001.json"
RECEIPT = ARCHIVE / "train_fetch_001/receipt.json"
RECEIPT_SHA = "56dfc5c3a96c4a20f4a5f83484cb582fda2dcca6f8fe7fc8901ffbd4633442c4"
REVISION = "33136ef456fa5a3fe68568d6e31dda4eeff95b9b"
QA_COLUMNS = ("question_id", "question", "answers", "data_split", "other_metadata")
MAX_PAGES = 32


def archive_paths():
    receipt = read(RECEIPT)
    if (
        sha(RECEIPT) != RECEIPT_SHA
        or receipt["source_revision"] != REVISION
        or receipt["source_inventory_sha256"] != sha(INVENTORY)
    ):
        raise ValueError("Historical DocVQA source receipt changed")
    rows = receipt["shards"]
    if len(rows) != 36 or any(
        Path(row["path"]).stat().st_size != row["bytes"] for row in rows
    ):
        raise ValueError("The 36 local source files do not match the frozen byte sizes")
    return rows


def bind_rows(shards, expected):
    bound = {}
    for row in shards:
        source = pq.ParquetFile(row["path"])
        for group in range(source.num_row_groups):
            columns = source.read_row_group(group, columns=list(QA_COLUMNS)).to_pylist()
            for index, candidate in enumerate(columns):
                uid = candidate["question_id"]
                if uid not in expected:
                    continue
                ref = expected[uid]
                md = candidate["other_metadata"]
                if (
                    uid in bound
                    or md["ucsf_document_id"] != ref["ucsf_document_id"]
                    or md["ucsf_document_page_no"] != ref["ucsf_document_page_no"]
                    or md["doc_id"] != ref["docId"]
                    or md["image"] != Path(ref["image"]).name
                    or candidate["data_split"] != "train"
                    or candidate["question"] != ref["question"]
                    or candidate["answers"] != ref["answers"]
                ):
                    raise ValueError(
                        f"Source parquet and author QA do not match at {uid}"
                    )
                bound[uid] = (row, group, index)
    if bound.keys() != expected.keys():
        raise ValueError("One or more frozen source QA IDs lack a local source row")
    return bound


def retrieve(out, requested, bindings, authors):
    selected = defaultdict(list)
    for qids in requested:
        representative = qids[0]
        shard, group, index = bindings[representative]
        selected[shard["path"], group].append((qids, index))
    results, files = [], []
    for (path, group), pages in selected.items():
        receipt = bindings[pages[0][0][0]][0]
        if sha(Path(path)) != receipt["sha256"]:
            raise ValueError(f"Selected original shard bytes changed: {path}")
        table = pq.ParquetFile(path).read_row_group(
            group, columns=["image", "ocr_results"]
        )
        for qids, index in pages:
            original = authors[qids[0]]
            row = table.slice(index, 1).to_pylist()[0]
            payload, ocr = row["image"]["bytes"], row["ocr_results"]
            with Image.open(BytesIO(payload)) as decoded:
                raw_format = decoded.format
                rgb = decoded.convert("RGB")
            if (
                raw_format != "PNG"
                or ocr["unit"] != "pixel"
                or list(rgb.size) != [ocr["width"], ocr["height"]]
            ):
                raise ValueError(
                    f"Raster or OCR pixel coordinates disagree at {original['image']}"
                )
            if any(
                len(polygon) != 8
                for line in ocr["lines"]
                for polygon in [
                    line["bounding_box"],
                    *(word["bounding_box"] for word in line["words"]),
                ]
            ):
                raise ValueError(
                    f"Invalid original OCR quadrilateral at {original['image']}"
                )
            image = out / Path(original["image"]).name
            ocr_path = image.with_suffix(".ocr.json")
            image.write_bytes(payload)
            save(ocr_path, ocr)
            files.extend((image, ocr_path))
            results.append(
                {
                    "source_identity": {
                        key: original[key]
                        for key in (
                            "ucsf_document_id",
                            "ucsf_document_page_no",
                            "docId",
                            "image",
                        )
                    },
                    "original_questions": [authors[uid] for uid in qids],
                    "raster": {
                        **pin(image),
                        "rgb_sha256": rgb_sha(rgb),
                        "wh": list(rgb.size),
                    },
                    "provided_ocr": pin(ocr_path),
                    "source_shard": receipt,
                    "row_group": group,
                    "row_index": index,
                }
            )
    return results, files


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shortlist", type=Path, required=True)
    parser.add_argument(
        "--field",
        default="selected_pages",
        help="Dotted path to the frozen selected page array",
    )
    parser.add_argument("--annotations", type=Path, required=True)
    args = parser.parse_args()
    out, source_path, author_path = (
        path.resolve() for path in (args.out, args.shortlist, args.annotations)
    )
    rows = read(source_path)
    source_freeze = verify_freeze(source_path.parent)
    frozen_paths = {
        row["path"] for row in read(source_path.parent / "freeze.json")["files"]
    }
    if str(source_path) not in frozen_paths or str(author_path) not in frozen_paths:
        raise ValueError(
            "Shortlist and author annotations must be part of the same input freeze"
        )
    for key in args.field.split("."):
        rows = rows[key]
    if not isinstance(rows, list) or len(rows) > MAX_PAGES or out.exists():
        raise ValueError(
            "Requires a new output and a fixed shortlist of at most 32 pages"
        )
    shards = archive_paths()
    outputs, files = [], []
    if rows:
        all_authors = read(author_path)["data"]
        requested = [tuple(map(int, row["question_ids"])) for row in rows]
        wanted = {uid for qids in requested for uid in qids}
        authors = {
            row["questionId"]: row for row in all_authors if row["questionId"] in wanted
        }
        if (
            authors.keys() != wanted
            or any(
                len(qids) != 2
                or len(set(qids)) != 2
                or len({authors[uid]["image"] for uid in qids}) != 1
                for qids in requested
            )
            or len({authors[qids[0]]["ucsf_document_id"] for qids in requested})
            != len(requested)
        ):
            raise ValueError(
                "Each frozen parent needs two distinct native questions on the same page"
            )
        bindings = bind_rows(shards, authors)
        out.mkdir(exist_ok=False)
        outputs, files = retrieve(out, requested, bindings, authors)
    else:
        out.mkdir(exist_ok=False)
    report = out / "report.json"
    save(
        report,
        {
            "shortlist": pin(source_path),
            "source_freeze_sha256": source_freeze,
            "input_field": args.field,
            "local_archive_receipt": pin(RECEIPT),
            "release": REVISION,
            "local_shards_checked_for_identity_and_size": len(shards),
            "selected_pages": len(rows),
            "images_opened": len(outputs),
            "provided_ocr_pages_opened": len(outputs),
            "scope": "Provided OCR coordinates are source metadata, to be verified on printed pixels. "
            "Only selected pages are exported; a selected local Parquet row group may load neighboring bytes.",
            "training": False,
            "gpu_requests": 0,
            "rows": outputs,
        },
    )
    script = Path(copy2(__file__, out / Path(__file__).name))
    pins = [
        report,
        script,
        RECEIPT,
        INVENTORY,
        source_path.parent / "freeze.json",
        source_path,
        author_path,
        *files,
    ]
    save(out / "freeze.json", {"files": [pin(path) for path in pins]})
    print(verify_freeze(out), len(outputs), flush=True)


if __name__ == "__main__":
    main()
