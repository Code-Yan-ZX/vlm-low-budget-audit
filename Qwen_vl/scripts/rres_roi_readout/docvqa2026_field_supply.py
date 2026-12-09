"""Inspect only page paths and authored questions in the official DocVQA2026 release."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import RawIOBase
from pathlib import Path, PurePosixPath
import re
import subprocess
import time

import pyarrow.parquet as pq
import requests

from scripts.rres_repair.common import save, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import pin


REPO = "VLR-CVC/DocVQA-2026"
REV = "2dba69d9cbc402416a8a7f2dacbbbc2887f6ff88"
RELEASE = {
    "val": (1190648470, "cfdcf75a3929881e5ff21f917c314005a6c1727430e8b8662f34dd9f4b82124f", 80),
    "test": (3995461246, "a7e3b603cf0b4a5eaa3faaa1bae6a8741ea6fdc619b87456b7d65295c007be66", 160),
}
COLUMNS = ("doc_id", "doc_category", "document.list.element.path", "questions")
NUMERIC = re.compile(
    r"\bhow (?:many|much|long|far|old|high|wide|tall|fast)\b|\b(?:what|which|in which)\s+(?:is\s+the\s+|was\s+the\s+)?"
    r"(?:percentage|proportion|fraction|number|amount|value|price|cost|year|date|time|age|increase|decrease|"
    r"growth|rate|size|distance|length|weight|temperature|height|width|count|revenue|speed|income|population)\b"
    r"|\bwhen\b|\bat what (?:time|temperature|speed|age)\b",
    re.IGNORECASE,
)
DERIVED = re.compile(
    r"\b(?:difference|combined|sum of|multiply|subtract|added together|on average|average of|in total|"
    r"highest|lowest|most|least|largest|smallest|biggest|greater than|fewer than|more than|"
    r"after adding|all together|altogether|increase by|decrease by|ratio of)\b",
    re.IGNORECASE,
)
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/rres_roi_readout/cpu_docvqa2026_field_supply_20261203"
INPUT_FILENAMES = {"manifest.json", "stage.json", "train_manifest.json", "window.json",
                   "history_registry.json", "doc_history_parent_audit.json"}
EXCLUDED_DIRS = {"analysis", "evaluation", "source_snapshot", "snapshot", "hf_cache", "research_archive", "attempts"}


class RemoteMetadata(RawIOBase):
    def __init__(self, split):
        self.size, self.linked_sha256, _ = RELEASE[split]
        self.url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{split}.parquet"
        self.position = 0
        self.session = requests.Session()
        self.ranges = []
        self.footer_start = self.size - 65536
        self.footer = self.fetch(self.footer_start, self.size)

    def fetch(self, start, stop):
        if stop - start > 2 * 1024 ** 2:
            raise ValueError(f"Metadata request attempted to read {stop - start} bytes from {self.url}")
        last = stop - 1
        with self.session.get(
            self.url, headers={"Range": f"bytes={start}-{last}"},
            params={"download": "true", "metadata_range": time.time_ns()}, timeout=30, stream=True,
        ) as response:
            origin = response.history[0].headers
            if (response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{last}/{self.size}"
                    or origin.get("X-Repo-Commit") != REV or origin.get("X-Linked-Size") != str(self.size)
                    or origin.get("X-Linked-Etag", "").strip('"') != self.linked_sha256):
                raise ValueError(f"Range response did not match its pinned release at {start}:{stop}")
            data = response.content
            if len(data) != stop - start:
                raise ValueError("Truncated data range")
        self.ranges.append({"start": start, "stop_exclusive": stop, "sha256": sha256(data).hexdigest()})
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
            return self.footer[start - self.footer_start:stop - self.footer_start]
        return self.fetch(start, stop)


def source_rows(split):
    handle = RemoteMetadata(split)
    try:
        table = pq.ParquetFile(handle).read(columns=list(COLUMNS), use_threads=False)
        if table.column_names != ["doc_id", "doc_category", "document", "questions"]:
            raise ValueError(f"Unexpected metadata projection: {table.column_names}")
        rows = []
        for record in table.to_pylist():
            paths = [entry["path"] for entry in record["document"]]
            qs = list(zip(record["questions"]["question_id"], record["questions"]["question"], strict=True))
            if (not paths or not all(isinstance(path, str) and path for path in paths)
                    or any(set(entry) != {"path"} for entry in record["document"])
                    or set(record["questions"]) != {"question_id", "question"}):
                raise ValueError("The source no longer contains separate question, page path, and answer columns")
            questions = [{"id": qid, "text": question, "numeric_cue": bool(NUMERIC.search(question)),
                          "explicit_derivation_or_rank_cue": bool(DERIVED.search(question))}
                         for qid, question in qs]
            rows.append({"doc_id": record["doc_id"], "category": record["doc_category"],
                         "page_paths": paths, "questions": questions})
        if sum(len(row["questions"]) for row in rows) != RELEASE[split][2]:
            raise ValueError(f"{split} question count differs from the authors' published source")
        return rows, {"release_url": handle.url, "size_bytes": handle.size,
                      "published_lfs_sha256": handle.linked_sha256, "ranges": handle.ranges}
    finally:
        handle.session.close()


def contains_token(haystack, value):
    token = re.escape(value.encode())
    return re.search(rb"(?<![A-Za-z0-9_-])" + token + rb"(?![A-Za-z0-9_-])", haystack) is not None


def archive_identity_check(rows):
    owners = {}
    for row in rows:
        names = {*row["page_paths"], *(PurePosixPath(name).name for name in row["page_paths"]), row["doc_id"]}
        for token in names:
            if len(token) >= 6:
                owners.setdefault(token, set()).add(row["doc_id"])
    paths = []
    for root in (ROOT / "outputs", ROOT.parent.parent / "EADP/Qwen_vl/outputs"):
        for path in sorted(root.rglob("*.json")):
            if (path.name not in INPUT_FILENAMES or len(path.relative_to(root).parts) > 7
                    or EXCLUDED_DIRS.intersection(path.relative_to(root).parts)):
                continue
            paths.append(path)
    literal_patterns = "\n".join(sorted(owners)).encode()
    checked, hits = [], []
    for start in range(0, len(paths), 500):
        segment = paths[start:start + 500]
        search = subprocess.run(["rg", "-l", "-F", "-f", "-", "--", *map(str, segment)], input=literal_patterns,
                                capture_output=True, check=False)
        if search.returncode not in (0, 1):
            raise RuntimeError(search.stderr.decode(errors="replace"))
        matched = set(search.stdout.decode().splitlines())
        for path in segment:
            payload = path.read_bytes()
            checked.append({"path": str(path), "sha256": sha256(payload).hexdigest()})
            if str(path) not in matched:
                continue
            for token, docs in owners.items():
                if token.encode() in payload and contains_token(payload, token):
                    hits.extend({"doc_id": uid, "token": token, "input_receipt": str(path)} for uid in sorted(docs))
    return checked, hits


def summary(rows):
    pages = [row for row in rows if len(row["page_paths"]) == 1]
    pool = [(row, [q["id"] for q in row["questions"] if q["numeric_cue"]
                   and not q["explicit_derivation_or_rank_cue"]]) for row in pages]
    candidates = [dict(doc_id=row["doc_id"], category=row["category"], question_ids=qs)
                  for row, qs in pool if len(qs) >= 2]
    return {"documents": len(rows), "pages": sum(len(row["page_paths"]) for row in rows),
            "questions": sum(len(row["questions"]) for row in rows),
            "document_categories": dict(Counter(row["category"] for row in rows)),
            "one_page_documents": len(pages),
            "one_page_documents_with_two_authored_questions": sum(len(row["questions"]) >= 2 for row in pages),
            "broad_numeric_single_page_candidates": candidates}


def run(out):
    if out.exists():
        raise FileExistsError(f"Use an independent metadata output: {out}")
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = dict(zip(RELEASE, workers.map(source_rows, RELEASE), strict=True))
    rows = [row for data, _ in results.values() for row in data]
    checked, hits = archive_identity_check(rows)
    out.mkdir(exist_ok=False)
    report = out / "report.json"
    save(report, {
        "dataset": REPO, "release_commit": REV, "study": "authored-question and page-path metadata pilot",
        "projected_columns": COLUMNS, "images_opened": 0, "answer_columns_read": False, "model_outcomes_read": False,
        "gpu_requests": 0, "training": False, "archive_checks": checked, "archive_identity_hits": hits,
        "archive_check_scope": "Known input manifest and identity registry exact document/path token hits; no raster deduplication.",
        "interpretation": "Question wording flags and a single-page document only identify candidates. "
                          "Printed correspondences and matched input geometry require an independent image check.",
        "splits": {split: {"source": source, "summary": summary(data), "documents": data}
                   for split, (data, source) in results.items()},
    })
    code = out / Path(__file__).name
    code.write_bytes(Path(__file__).read_bytes())
    save(out / "freeze.json", {"files": [pin(path) for path in (report, code)]})
    print({key: summary(data) for key, (data, _) in results.items()})
    print("Frozen DocVQA2026 metadata pilot", verify_freeze(out))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    run(cli.parse_args().out.resolve())


if __name__ == "__main__":
    main()
