"""Freeze natural short ExtractBench documents and scorer-only literal evidence."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from shutil import copy2
from urllib.parse import quote
from urllib.request import urlopen

import fitz

from scripts.rres_repair.common import read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/rres_pdf_fields/cpu_extractbench_single_page_field_opportunity_20261203"
REVISION = "4665f36b411eadc32144d1032183446870eee3c3"
AUTHOR = f"https://huggingface.co/datasets/llamaindex/ExtractBench/resolve/{REVISION}"
PINS = {"short.jsonl": "3373bfdd44077f852b8f60e1d5b878a582c0c9517b22bcc5f4ec0d28f2ada36c",
        "README.md": "19bee013ce0070cef491eaa095c0af3f96951ddb87d997bcf2aab4d698489174",
        "eval.yaml": "e2c2778e880348ef341dc852934856af7ea4815a22651ebbb0d79301cabf189a"}
QUOTAS = {"printed_scan_tag": 12, "handwriting_tag": 6, "no_scan_tag": 6}
SALT = "rres-extractbench-natural-literal-first-20261203"
FIELDS_PER_DOCUMENT = 10
MIN_FIELDS = 6


def rank(role, key):
    return sha256(f"{SALT}/{role}/{key}".encode()).hexdigest()


def evidence_pages(example):
    pages = defaultdict(dict)
    for path, rule in json.loads(example["field_rules"]).items():
        if (rule.get("source_policy") != "verbatim" or rule.get("verified_by") != "human"
                or rule.get("verified") is not True or not rule.get("evidence_required")
                or rule.get("comparator") == "boolean"):
            continue
        for evidence in rule.get("evidence", ()):
            bounds, exact, page = (evidence.get(key) for key in ("bbox", "quote", "page"))
            if (not isinstance(exact, str) or not any(c.isalnum() for c in exact) or len(exact) > 160
                    or evidence.get("coarse") or not isinstance(page, int) or page < 1
                    or not isinstance(bounds, list) or len(bounds) != 4
                    or any(not isinstance(x, (int, float)) or not 0 <= x <= 1 for x in bounds)):
                continue
            x, y, w, h = bounds
            if not (w > 0 and h > 0 and x + w < 1.002 and y + h < 1.002):
                continue
            entry = pages[page].setdefault(path, [])
            entry.append({"box_xywh": bounds, "quote": exact})
    return pages


def register(examples):
    by_group = defaultdict(lambda: defaultdict(list))
    census = Counter()
    for item in examples:
        tags = set(item["tags"])
        if "source:real" not in tags or tags & {"perception:P1", "slice:task_slice"}:
            census["not_natural_or_task_slice"] += 1
            continue
        domain, = (tag.removeprefix("domain:") for tag in tags if tag.startswith("domain:"))
        branch = ("handwriting_tag" if "perception:P3" in tags else
                  "printed_scan_tag" if "perception:P2" in tags else "no_scan_tag")
        census[f"screened/{branch}/{domain}"] += 1
        pages = evidence_pages(item)
        eligible = [page for page, fields in pages.items() if len(fields) >= MIN_FIELDS]
        if not eligible:
            continue
        page = min(eligible, key=lambda p: rank("page", f"{item['id']}/{p}"))
        fields = sorted(pages[page], key=lambda f: rank("field", f"{item['id']}/{page}/{f}"))[:FIELDS_PER_DOCUMENT]
        key = rank("doc", item["id"])
        census[f"eligible/{branch}/{domain}"] += 1
        by_group[branch][domain].append({"key": key, "branch": branch, "domain": domain, "source_pdf": item["pdf"],
                                        "page": page, "exact_references": {f: pages[page][f] for f in fields}})

    result = []
    for group, quota in QUOTAS.items():
        ring = deque(deque(sorted(rows, key=lambda r: r["key"])) for _, rows in sorted(by_group[group].items()))
        for _ in range(quota):
            if not ring:
                raise ValueError(f"Insufficient grounded documents for {group}")
            ready = ring.popleft()
            result.append(ready.popleft())
            if ready:
                ring.append(ready)
    if len({r["source_pdf"] for r in result}) != sum(QUOTAS.values()):
        raise ValueError("The same PDF was registered twice")
    return result, dict(census)


def materialize(row, folder):
    relative = PurePosixPath(row["source_pdf"])
    if relative.parts[:2] != ("docs", "short") or len(relative.parts) != 3 or relative.suffix != ".pdf":
        raise ValueError("Unexpected publisher PDF path")
    path = folder / f"{row['key']}.pdf"
    if not path.is_file():
        with urlopen(f"{AUTHOR}/{quote(row['source_pdf'])}", timeout=60) as source:
            raw = source.read(40 * 1024 * 1024 + 1)
        if len(raw) > 40 * 1024 * 1024 or not raw.startswith(b"%PDF-"):
            raise ValueError("Unrecognized author PDF or acquisition limit exceeded")
        with fitz.open(stream=raw, filetype="pdf") as doc:
            if doc.page_count < row["page"]:
                raise ValueError("The author page index lies outside its PDF")
        temporary = path.with_suffix(".part")
        temporary.write_bytes(raw)
        temporary.replace(path)
    with fitz.open(path) as doc:
        page = doc[row["page"] - 1]
        geometry = {"pdf_name": path.name, "pdf_sha256": sha(path), "pdf_bytes": path.stat().st_size,
                    "pages": doc.page_count, "panel_page": row["page"], "page_rotation": page.rotation,
                    "page_wh": [page.rect.width, page.rect.height], "view_rgba_free": not page.rect.is_empty}
    return {key: row[key] for key in ("key", "branch", "domain")} | geometry


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out.resolve()
    if (out / "freeze.json").exists():
        raise FileExistsError(out)
    source = out / "source"
    if any(sha(source / name) != digest for name, digest in PINS.items()):
        raise ValueError("Local files differ from the registered v1.1 publisher bytes")
    with (source / "short.jsonl").open(encoding="utf-8") as source_rows:
        examples = [json.loads(line) for line in source_rows]
    if len(examples) != 252 or len({item["id"] for item in examples}) != 252:
        raise ValueError("The author short split census changed")
    selected, census = register(examples)
    review = {r["key"]: r["exact_references"] for r in selected}
    folder = out / "pdf"
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        roster = list(pool.map(lambda row: materialize(row, folder), selected))
    if len({record["pdf_sha256"] for record in roster}) != len(roster):
        raise ValueError("The publisher served duplicate PDF bytes")
    roster_file, gold, protocol = (out / file for file in ("manifest.json", "references_private.json", "protocol.json"))
    save(roster_file, {"items": roster, "fields": sum(map(len, review.values()))})
    save(gold, review)
    save(protocol, {"publisher": AUTHOR, "publisher_files": PINS, "selection_salt": SALT, "census": census,
                    "metadata_quotas": QUOTAS, "min_registered_fields_per_page": MIN_FIELDS,
                    "max_registered_fields": FIELDS_PER_DOCUMENT, "score_is_official": False,
                    "scope": ("One physically original page per natural publication. Adopt only human-verified exact "
                              "literal evidence boxes. Coordinates and quote are scorer-only. Assembly excludes "
                              "publisher recaptures and sliced task copies. No visual readability, OCR inference, "
                              "or model outcomes enter document and field registration."),
                    "continue_gate": {"min_mixed_pages_with_opportunity": 4, "min_independent_field_locations": 8,
                                      "later_required": "Improvement over hybrid OCR at matched false-positive rate on held-out pages."}})
    snapshot = out / "snapshot"
    snapshot.mkdir(exist_ok=True)
    navigation = ROOT.parent / "docs/RESEARCH_CURRENT.md"
    files = [roster_file, gold, protocol, *(source / name for name in PINS), *(folder / r["pdf_name"] for r in roster),
             Path(copy2(__file__, snapshot)), Path(copy2(navigation, snapshot))]
    save(out / "freeze.json", {"files": [{"path": str(f), "sha256": sha(f)} for f in files]})
    print(verify_freeze(out), len(roster), sum(map(len, review.values())), flush=True)


if __name__ == "__main__":
    main()
