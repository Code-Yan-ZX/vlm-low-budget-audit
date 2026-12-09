"""Count prospective direct numeric QA pairs in original TableVQA-Bench release metadata."""

from collections import Counter, defaultdict
from csv import DictReader
from decimal import Decimal
from hashlib import sha256
from io import RawIOBase, StringIO
from pathlib import Path
import re
from shutil import copy2
from time import time_ns
from zipfile import ZipFile

from bs4 import BeautifulSoup
import pyarrow.parquet as pq
import requests

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
OUT = ROOT / "cpu_tablevqa_bench_numeric_pair_supply_20261203"
WTQ_SOURCE = (
    ROOT
    / "cpu_wikitablequestions_numeric_source_20261203/WikiTableQuestions-1.0.2-compact.zip"
)
WTQ_ROSTER = (
    ROOT / "cpu_wikitablequestions_numeric384_prereg_20261203/protocol_and_roster.json"
)
REPO = "terryoo/TableVQA-Bench"
REVISION = "17e291af2b1cbc9340509a0412a6f1c05b0a76b5"
SOURCES = {
    "vwtq": (
        "vwtq-00000-of-00001-764eb826ab450a91.parquet",
        64695905,
        "5b3e19c9be7e06d372043d49b00d08e0e61589d8b7458a059af598e7967d263d",
        750,
    ),
    "fintabnetqa": (
        "fintabnetqa-00000-of-00001-c337fe9eb7a70460.parquet",
        17671399,
        "919a70149e5a3e41d4222d597e35466813814dd682fb50ce0b5d2d838fb88fb7",
        250,
    ),
}
COLUMNS = ("qa_id", "question", "gt", "text_html_table")
NUMERAL = re.compile(
    r"([$€£])?([+−-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)(%?)"
)
NONDIRECT = re.compile(
    r"\b(?:difference|subtract|sum of|in total|combined|together|on average|average of|"
    r"how many (?:\w+ ){0,5}(?:are listed|are there|are shown|in the table)|what is the total number of|"
    r"largest|highest|lowest|smallest|fewest|most|least|rank(?:ed)?|ratio|percent change|increase by|"
    r"how many more|how many fewer|year|\bdate|second|third|first|last|\bbefore|\bafter)\b",
    re.I,
)


class ProjectedSource(RawIOBase):
    def __init__(self, filename, size, lfs):
        self.url = (
            f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data/{filename}"
        )
        self.position, self.size, self.lfs = 0, size, lfs
        self.session, self.ranges = requests.Session(), []
        self.footer_start = size - 65536
        self.footer = self.fetch(self.footer_start, size)

    def fetch(self, start, stop):
        if not 0 < stop - start <= 2 * 1024**2:
            raise ValueError(
                "Parquet metadata projection exceeded the 2 MiB request cap"
            )
        last = stop - 1
        with self.session.get(
            self.url,
            params={"download": "true", "metadata_range": time_ns()},
            headers={"Range": f"bytes={start}-{last}"},
            timeout=30,
            stream=True,
        ) as response:
            origin = response.history[0].headers
            if (
                response.status_code != 206
                or response.headers.get("Content-Range")
                != f"bytes {start}-{last}/{self.size}"
                or origin.get("X-Repo-Commit") != REVISION
                or origin.get("X-Linked-Size") != str(self.size)
                or origin.get("X-Linked-Etag", "").strip('"') != self.lfs
            ):
                raise ValueError("Range response does not match the pinned release")
            data = response.content
        if len(data) != stop - start:
            raise ValueError("Incomplete projection range")
        self.ranges.append(
            {"start": start, "stop_exclusive": stop, "sha256": sha256(data).hexdigest()}
        )
        return data

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = {0: 0, 1: self.position, 2: self.size}[whence] + offset
        return self.position

    def read(self, size=-1):
        start = self.position
        stop = self.size if size < 0 else min(start + size, self.size)
        self.position = stop
        if start >= stop:
            return b""
        if start >= self.footer_start:
            return self.footer[start - self.footer_start : stop - self.footer_start]
        return self.fetch(start, stop)


def number(text):
    match = NUMERAL.fullmatch(text.strip())
    if not match:
        return None
    currency, printed, percent = match.groups()
    plain = printed.replace(",", "").replace("−", "-")
    return currency or "", Decimal(plain), percent


def projected(rows, origins, prior):
    counts = Counter()
    tables = defaultdict(list)
    all_parents = Counter()
    for row in rows:
        qid, question, truth, table = (row[key] for key in COLUMNS)
        parent = sha256(table.encode()).hexdigest()
        all_parents[parent] += 1
        if qid in origins:
            table_id, split = origins[qid]
            counts[f"matched_author_wtq_{split}"] += 1
            if table_id in prior:
                counts["questions_on_wtq384_tables"] += 1
        else:
            table_id, split = None, None
        value = number(truth)
        if value is None:
            continue
        counts["numeric_scalar_gold"] += 1
        if NONDIRECT.search(question) or not question.rstrip().endswith("?"):
            continue
        counts["primary_question_wording"] += 1
        cells = BeautifulSoup(table, "html.parser").find_all(("td", "th"))
        matching = [
            cell.get_text(" ", strip=True)
            for cell in cells
            if number(cell.get_text(" ", strip=True)) == value
        ]
        if len(matching) != 1:
            continue
        counts["unique_numeric_cell_in_released_html"] += 1
        tables[parent].append(
            {
                "qa_id": qid,
                "question": question,
                "author_gold": truth,
                "printed_html": matching[0],
                "author_wtq_table": table_id,
                "author_wtq_split": split,
                "on_wtq384_table": table_id in prior,
                "pure_value": str(value[1]),
                "unit": (value[0], value[2]),
            }
        )
    ways = []
    for parent, candidates in tables.items():
        pairs = [
            [a["qa_id"], b["qa_id"]]
            for index, a in enumerate(candidates)
            for b in candidates[index + 1 :]
            if a["question"] != b["question"]
            and a["pure_value"] != b["pure_value"]
            and a["unit"] == b["unit"]
        ]
        if pairs:
            ways.append(
                {
                    "table_html_sha256": parent,
                    "qa": candidates,
                    "candidate_pairs": pairs,
                }
            )
    return {
        "flow": counts,
        "release_table_hashes": len(all_parents),
        "release_table_hashes_with_two_questions": sum(
            count >= 2 for count in all_parents.values()
        ),
        "pair_parents_after_metadata": len(ways),
        "rows": ways,
    }


def author_origin():
    origins = {}
    with ZipFile(WTQ_SOURCE) as source:
        for name in source.namelist():
            basename = Path(name).name
            if basename not in ("training.tsv", "pristine-unseen-tables.tsv"):
                continue
            label = "train" if basename == "training.tsv" else "test"
            for row in DictReader(StringIO(source.read(name).decode()), delimiter="\t"):
                origins[row["id"]] = (row["context"], label)
    return origins


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    origins = author_origin()
    prior = set(read(WTQ_ROSTER)["selected_table_ids"])
    runs = {}
    for label, (name, size, lfs, nrows) in SOURCES.items():
        source = ProjectedSource(name, size, lfs)
        if source.footer[-4:] != b"PAR1":
            raise ValueError("Pinned data object has no native Parquet footer")
        raw = (
            pq.ParquetFile(source, pre_buffer=False)
            .read(columns=list(COLUMNS), use_threads=False)
            .to_pylist()
        )
        if len(raw) != nrows:
            raise ValueError("Published split cardinality changed")
        runs[label] = {
            "ranges": source.ranges,
            "projected_columns": COLUMNS,
            "sha256": lfs,
            "row_count": len(raw),
            "qa_id_examples": [row["qa_id"] for row in raw[:5]],
            **projected(raw, origins, prior),
        }
    OUT.mkdir(exist_ok=False)
    report = OUT / "report.json"
    save(
        report,
        {
            "repository": REPO,
            "revision": REVISION,
            "archives_read": "metadata only; image column excluded",
            "prior_wtq_table_count": len(prior),
            "wtq_origin_qids": len(origins),
            "source_media": {
                "vwtq": "Author TableVQA-Bench screenshots captured after applying "
                "Wikipedia stylesheets to original WTQ HTML. Original human WTQ questions.",
                "fintabnetqa": "Original FinTabNet financial table images paired with GPT-4-generated published QA.",
            },
            "admission_limit": "Metadata-only. Direct referent, on-raster number occurrence and title/footnote conflicts need blind review.",
            "gpu_requests": 0,
            "image_bytes_requested": 0,
            "training": False,
            "splits": runs,
        },
    )
    script = Path(copy2(__file__, OUT / Path(__file__).name))
    save(
        OUT / "freeze.json",
        {"files": [pin(path) for path in (report, script, WTQ_SOURCE, WTQ_ROSTER)]},
    )
    print(
        verify_freeze(OUT),
        {split: value["pair_parents_after_metadata"] for split, value in runs.items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
