"""Project answer-blind authored same-slide pairs from the official SlideVQA release."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha1, sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import urlparse

from PIL import Image
import requests

from scripts.rres_repair.common import save, verify_freeze
from scripts.rres_roi_readout.docvqa2026_field_supply import (
    DERIVED, NUMERIC, ROOT, archive_identity_check,
)
from scripts.rres_roi_readout.stroke_filter_prepare import pin


REPO = "nttmdlab-nlp/SlideVQA"
REV = "0d4168a935d60b0b218097205a02fb1133c8bead"
SPLITS = {"dev": ("631bf4c695c60826a504d5a93083da675f3f0340", 5512911, 1652),
          "train": ("3621a71407bddf65fd3fad4898b060f3a1733b9b", 35628655, 10617)}
KEYS = ("deck_name", "deck_url", "image_urls", "qa_id", "question", "evidence_pages")
FIELD_PATTERN = re.compile(r'(?<!\\)"(' + "|".join((*KEYS, "arithmetic_expression")) + r')"\s*:\s*')
NO_EXPRESSION = re.compile(r'(?:null|"\s*(?:None|N/A|null)?\s*"|\[\s*\])\s*[,}]', re.IGNORECASE)
OUTPUT = ROOT / "outputs/rres_roi_readout/cpu_slidevqa_field_supply_20261203"


def projection(line):
    values = {}
    for match in FIELD_PATTERN.finditer(line):
        field = match[1]
        if field in values:
            raise ValueError(f"Unexpected repeated top-level field {field}")
        if field == "arithmetic_expression":
            values[field] = not bool(NO_EXPRESSION.match(line, match.end()))
        else:
            values[field], _ = json.JSONDecoder().raw_decode(line, match.end())
    if set(values) != {*KEYS, "arithmetic_expression"}:
        raise ValueError("The original QA row no longer follows the question-only projection schema")
    return values


def load_author_split(split):
    source = f"https://raw.githubusercontent.com/{REPO}/{REV}/annotations/qa/{split}.jsonl"
    with requests.get(source, timeout=60) as response:
        response.raise_for_status()
        data = response.content
    published, size, count = SPLITS[split]
    if len(data) != size or sha1(f"blob {size}\0".encode() + data).hexdigest() != published:
        raise ValueError("Official annotation blob does not match its published Git object")
    questions = [projection(row) for row in data.decode("utf-8").splitlines() if row.strip()]
    if len(questions) != count:
        raise ValueError("Observed question count differs from the paper")
    return questions, {"url": source, "git_blob_sha1": published, "computed_sha256": sha256(data).hexdigest()}


def candidate_pages(questions):
    census, pages = Counter(), defaultdict(list)
    for item in questions:
        if len(item["evidence_pages"]) != 1:
            continue
        census["one_evidence_slide"] += 1
        if item["arithmetic_expression"]:
            continue
        census["one_slide_without_arithmetic"] += 1
        question = item["question"]
        if not NUMERIC.search(question) or DERIVED.search(question):
            continue
        page, = item["evidence_pages"]
        if not isinstance(page, int) or not 1 <= page <= len(item["image_urls"]):
            raise ValueError("One-based evidence-slide metadata is out of bounds")
        census["broad_numeric_wording"] += 1
        image_url = item["image_urls"][page - 1]
        pages[(item["deck_name"], page)].append((image_url, item))
    result = []
    for (deck, page), rows in pages.items():
        if len({record["question"].strip().casefold() for _, record in rows}) < 2:
            continue
        urls = {url for url, _ in rows}
        if len(urls) != 1:
            raise ValueError("The same official slide has multiple image paths")
        result.append({"doc_id": deck, "page": page, "deck_url": rows[0][1]["deck_url"],
                       "image_url": rows[0][0], "questions": [{"id": record["qa_id"], "question": record["question"]}
                                                             for _, record in rows]})
    return dict(census), result


def try_public_images(candidates, out):
    images = out / "images"
    images.mkdir()
    reports = []
    for index, row in enumerate(candidates, 1):
        url = row["image_url"]
        entry = {key: row[key] for key in ("doc_id", "page", "image_url")}
        try:
            with requests.get(url, timeout=15, stream=True) as response:
                entry.update(http_status=response.status_code, content_type=response.headers.get("Content-Type"),
                             etag=response.headers.get("ETag"))
                if response.status_code != 200 or not response.headers.get("Content-Type", "").startswith("image/"):
                    reports.append(entry)
                    continue
                payload = response.raw.read(12 * 1024 ** 2 + 1)
                if len(payload) > 12 * 1024 ** 2:
                    raise ValueError("Published page exceeds the pilot byte budget")
            image = Image.open(BytesIO(payload))
            image.verify()
            path = images / f"pilot_{index:02d}.{image.format.casefold()}"
            path.write_bytes(payload)
            entry.update(path=str(path), sha256=sha256(payload).hexdigest(), size=list(image.size))
        except (requests.RequestException, OSError, ValueError) as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
        reports.append(entry)
    return reports


def run(split, out, max_images):
    if out.exists():
        raise FileExistsError(f"Use a new metadata output: {out}")
    questions, source = load_author_split(split)
    census, candidates = candidate_pages(questions)
    archived, identity_hits = archive_identity_check(
        [{"doc_id": row["doc_id"], "page_paths": [urlparse(row["image_url"]).path]} for row in candidates]
    )
    if not archived:
        raise ValueError("No prior experiment input identity catalogs were checked")
    used = {item["doc_id"] for item in identity_hits}
    allowed = sorted((row for row in candidates if row["doc_id"] not in used),
                     key=lambda row: sha256(f"{row['doc_id']}/{row['page']}".encode()).hexdigest())
    out.mkdir(exist_ok=False)
    probes = try_public_images(allowed[:max_images], out)
    report, code = (out / name for name in ("report.json", Path(__file__).name))
    save(report, {"dataset": REPO, "release_commit": REV, "split": split, "source": source,
                  "original_questions": len(questions), "census": census, "broad_same_slide_candidates": candidates,
                  "candidate_count": len(candidates), "candidate_document_count": len({row["doc_id"] for row in candidates}),
                  "source_archive_identity_hits": identity_hits, "archive_inventory_hashes": archived,
                  "public_image_url_probes": probes, "answer_fields_decoded": False,
                  "model_outcomes_read": False, "gpu_requests": 0,
                  "scope": "Wording-based candidate supply and author image URL probes. No printed answer or box checked, "
                           "and no raster deduplication expanded from the archive ID check."})
    code.write_bytes(Path(__file__).read_bytes())
    files = [report, code, Path(__file__).with_name("docvqa2026_field_supply.py"),
             *(Path(probe["path"]) for probe in probes if "path" in probe)]
    save(out / "freeze.json", {"files": [pin(path) for path in files]})
    print(f"{split}: {len(questions)} questions, {census}, {len(candidates)} candidate pages, "
          f"{len(identity_hits)} archive hits, image status {dict(Counter(probe.get('http_status') for probe in probes))}")
    print("Frozen SlideVQA supply pilot", verify_freeze(out))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--split", default="dev", choices=SPLITS)
    cli.add_argument("--out", type=Path, default=OUTPUT)
    cli.add_argument("--max-image-probes", type=int, default=3)
    args = cli.parse_args()
    run(args.split, args.out.resolve(), args.max_image_probes)


if __name__ == "__main__":
    main()
