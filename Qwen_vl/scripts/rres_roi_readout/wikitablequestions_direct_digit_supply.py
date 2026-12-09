"""Register and audit original WikiTableQuestions numeric pair supply without executing SQL or source code."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from csv import DictReader, reader
from decimal import Decimal
from hashlib import sha1, sha256
from html import escape
from io import StringIO
from itertools import combinations
from pathlib import Path
import re
from shutil import copy2
import subprocess
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import ZipFile

from bs4 import BeautifulSoup
from PIL import Image
import requests

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
SOURCE = ROOT / "cpu_wikitablequestions_numeric_source_20261203"
REGISTRY = ROOT / "cpu_wikitablequestions_numeric384_prereg_20261203"
OUT = ROOT / "cpu_wikitablequestions_numeric384_supply_20261203"
ARCHIVE = SOURCE / "WikiTableQuestions-1.0.2-compact.zip"
AUTHOR_COMMIT = "84dd647e7a2b47661e990c490d63b49d0b84c42a"
SQUALL_COMMIT = "ee6dda91eacafd5ee800eb3fdc5d3a6575dc47e7"
AUTHOR_RAW = f"https://raw.githubusercontent.com/ppasupat/WikiTableQuestions/{AUTHOR_COMMIT}"
ARCHIVE_SHA = "7c9ca7cc1ccd75fe4be0255b44be63f7b566761005f4ee6ce67e51c129d8b085"
SQUALL_SHA = "ceb244393916dc035a2f71a784c634d6a5fd4595b63e05d3b2fa58883af4f5cd"
SEED = "wtq-v102-direct-numeric-training-384-20261203-v1"
POPULATION = 384
NUMBER = r"[+\-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?\s*%?"
OCCURRENCE = re.compile(r"(?<![\d.])(" + NUMBER + r")(?![\d.])")
COLUMN = re.compile(r"c([1-9][0-9]*)(?:_(number))?")
FINANCIAL = re.compile(r"\b(?:finance|financial|profits?|revenue|sales|income|wage|salary|budget|dollars?|cost|expenses?|price|prices|market capitalization|investments?|gdp|subscriptions?)\b|[$€£¥]", re.I)
DERIVATION = re.compile(r"\b(?:calculate|sum|added together|difference|average|median|multiply|divided|maximum|minimum|highest|lowest|tallest|shortest|longest|most|least|combined|exactly how many rows|greater than|less than)\b", re.I)
INDEX_OR_TIME = re.compile(r"\b(?:id|identifier|serial|postal|zip|year|month|date|founded|opened|closed|established|released|born|died|dead|rank|no\.|code|index|position|season|episode|order)\b", re.I)
LEAF = re.compile(r"csv/(\d+)-csv/(\d+)\.csv")
TEXT_ONLY_TAGS = {"table", "caption", "colgroup", "col", "thead", "tbody", "tfoot", "tr", "td", "th", "span", "a", "b", "i", "em",
                  "strong", "u", "br", "small", "big", "sup", "sub", "div", "p", "ul", "ol", "li", "abbr", "del", "s", "ins"}
BAD_ELEMENTS = {"script", "iframe", "object", "embed", "form", "link", "style", "meta", "template", "audio", "video", "canvas", "noscript"}


def rank(*values):
    return sha256("/".join((SEED, *values)).encode()).hexdigest()


def clean(text):
    return " ".join(unicodedata.normalize("NFKC", text).replace("−", "-").replace("’", "'").split())


def number(text):
    text = clean(text)
    if not re.fullmatch(NUMBER, text):
        return None
    return Decimal(text.removesuffix("%").replace(",", "").strip()), text.endswith("%")


def qrows(data):
    return list(DictReader(StringIO(data.decode("utf-8")), delimiter="\t", quoting=3))


def preregister():
    if sha(ARCHIVE) != ARCHIVE_SHA or sha(SOURCE / "squall.json") != SQUALL_SHA:
        raise ValueError("Original dataset and secondary annotations must match their pinned public bytes")
    tsv = (SOURCE / "author_training.tsv").read_bytes()
    with ZipFile(ARCHIVE) as archive:
        if archive.read("WikiTableQuestions/data/training.tsv") != tsv:
            raise ValueError("Author tagged TSV and release archive differ")
    rows = qrows(tsv)
    tables = sorted({row["context"] for row in rows}, key=lambda name: rank(name))
    if len(rows) != 14152 or len(tables) < POPULATION or any(not LEAF.fullmatch(name) for name in tables):
        raise ValueError("Unexpected author training population")
    registered = {"author_release": "v1.0.2", "author_commit": AUTHOR_COMMIT, "supplemental_annotations_commit": SQUALL_COMMIT,
                  "dataset_license": "CC BY-SA 4.0; historic Wikipedia article contributor attribution preserved from author page/revision metadata.",
                  "original_author_training_rows": len(rows), "original_author_training_table_ids": len(tables),
                  "fixed_seed": SEED, "selected_table_ids": tables[:POPULATION], "scope": "First 384 train table IDs by SHA256(seed/table ID). Test and all remaining train table IDs are held out.",
                  "numeric": "One fully printed standalone numeric cell matching the unchanged original single answer; preserve exact visible notation and exclude a separate occurrence of the same value, including mixed text and headers.",
                  "semantics": "Require corresponding human SQuALL SQL evidence in exact original table and a direct column projection filtered by one or more native column=literal matches. Read as data; whitelist positions and compare Python strings/numbers. No SQL, author code or webpage code is executed.",
                  "secondary_exclusions": "Screen financial topics in original question/title/header; flag years, ranks and identifier-like projections as secondary and exclude from primary supply. Require two printed distinct same-format values at different independently anchored source cells.",
                  "source_identity": "For each metadata surviving table bind archived Wikipedia URL/revision and tableIndex; require target occurrence and visible table cell inventory to agree in unmodified author full-page HTML and author extracted table HTML. Deduplicate by article and structural table fingerprints.",
                  "render": "Headless Firefox on same HTML table structure with literal layout and no script/network/media. Identifiable original-source design pilot; RGB is browser-produced, not a naturally acquired photograph or an official historical screenshot.", "vlm_requests": 0}
    REGISTRY.mkdir(exist_ok=False)
    result = REGISTRY / "protocol_and_roster.json"
    save(result, registered)
    deps = {result, ARCHIVE, *(SOURCE / name for name in ("author_training.tsv", "git_tree_v102.json", "release_v102.json", "squall.json", "LICENSE-wtq", "LICENSE-squall")),
            Path(copy2(__file__, REGISTRY / Path(__file__).name))}
    save(REGISTRY / "freeze.json", {"files": [pin(path) for path in sorted(deps)]})
    print("WTQ source split freeze", len(rows), len(tables), POPULATION, verify_freeze(REGISTRY), flush=True)


def direct_spec(annotation, width):
    if annotation is None:
        return None, "missing_human_sql_annotation"
    tokens = [(token[0], token[1]) for token in annotation["sql"]]
    if len(tokens) < 8 or len(tokens) % 4 or [part[1] for part in tokens[:5:2]] != ["select", "from", "where"] or tokens[3][1] != "w":
        return None, "non_whitelisted_sql_aggregation_order_calculation_or_structure"

    def column(token):
        kind, value = token
        found = COLUMN.fullmatch(value) if kind == "Column" else None
        return (int(found[1]) - 1, bool(found[2])) if found and int(found[1]) <= width else None

    out = column(tokens[1])
    conditions = []
    for i in range(5, len(tokens), 4):
        expression, operator, (kind, value) = tokens[i:i + 3]
        selected = column(expression)
        if selected is None or operator != ("Keyword", "=") or kind not in {"Literal.String", "Literal.Number"}:
            return None, "non_whitelisted_sql_aggregation_order_calculation_or_structure"
        if i + 3 < len(tokens) and tokens[i + 3] != ("Keyword", "and"):
            return None, "non_whitelisted_sql_aggregation_order_calculation_or_structure"
        if kind == "Literal.Number":
            normalized = number(value)
            if normalized is None:
                return None, "unparsed_direct_filter_constant"
            literal = normalized[0]
        else:
            if selected[1] or not value.startswith("'") or not value.endswith("'"):
                return None, "unparsed_direct_filter_constant"
            literal = clean(value[1:-1].replace("''", "'")).casefold()
        conditions.append((selected[0], kind == "Literal.Number", literal))
    return (out[0], conditions) if out else None, None if out else "non_plain_projection"


def apply_direct_filter(rows, conditions):
    matches = []
    for i, row in enumerate(rows[1:], start=1):
        hits = True
        for column, numeric, expected in conditions:
            if numeric:
                val = number(row[column])
                hits &= (val is not None and val[0] == expected)
            else:
                hits &= clean(row[column]).casefold() == expected
        if hits:
            matches.append(i)
    return matches


def natural_table(soup, index=0):
    tables = soup.select("table.wikitable")
    if index >= len(tables):
        return None
    return tables[index]


def cells(table):
    result = []
    for cell in table.find_all(("td", "th", "caption")):
        if cell.find_parent("table") is not table:
            continue
        result.append((cell, clean(cell.get_text(" ", strip=True))))
    return result


def inventory(table):
    return [(cell.name, str(cell.get("rowspan", "1")), str(cell.get("colspan", "1")), text) for cell, text in cells(table)]


def occurrences(table):
    whole = Counter()
    for _, text in cells(table):
        whole.update(x[0] for match in OCCURRENCE.finditer(text) if (x := number(match[1])))
    return whole


def screen_question(row, annotation, table_id, rows, visible, numeric_counts):
    authored = number(row["targetValue"])
    if not authored:
        return None, "author_answer_not_one_standalone_number"
    if annotation and annotation["tbl"] != "_".join(LEAF.fullmatch(table_id).groups()):
        return None, "annotation_author_table_id_mismatch"
    direct, reason = direct_spec(annotation, len(rows[0]))
    if reason:
        return None, reason
    if DERIVATION.search(row["utterance"]):
        return None, "question_mentions_derivation_even_though_annotation_is_direct"
    column, filters = direct
    selected = apply_direct_filter(rows, filters)
    if len(selected) != 1:
        return None, "direct_filter_does_not_identify_one_author_csv_row"
    row_index, = selected
    printed = clean(rows[row_index][column])
    if number(printed) != authored or sum(number(text) == authored for _, text in visible) != 1:
        return None, "selected_author_number_is_not_one_exact_visible_cell"
    if numeric_counts[authored[0]] != 1:
        return None, "second_printed_number_occurrence_inside_original_table"
    header = clean(rows[0][column])
    safe_filter = [{"column_header": clean(rows[0][index]), "source_cell": clean(rows[row_index][index])} for index, _, _ in filters]
    return {"question_id": row["id"], "question": row["utterance"], "author_answer": row["targetValue"],
            "printed_number": printed, "key": str(authored[0].normalize()), "percent": authored[1], "projection_header": header,
            "source_csv_row_index": row_index, "source_csv_column_index": column, "direct_filter_cells": safe_filter,
            "index_or_time_projection": bool(INDEX_OR_TIME.search(header)), "nonfinancial_projection": not FINANCIAL.search(row["utterance"] + " " + header)}, None


def read_asset(member, indexed, to):
    file = indexed[member]
    url = f"{AUTHOR_RAW}/{member}"
    if file["size"] > 2_500_000:
        raise ValueError("Raw author asset exceeds the bounded size cap")
    result = requests.get(url, timeout=(7, 14))
    result.raise_for_status()
    b = result.content
    git = sha1(f"blob {len(b)}\0".encode() + b, usedforsecurity=False).hexdigest()
    if len(b) != file["size"] or git != file["sha"]:
        raise ValueError("Archived raw HTML bytes differ from the author's Git object")
    to.write_bytes(b)
    return b, {"file": str(to), "url": url, "sha256": sha256(b).hexdigest(), "git_blob_sha1": git}


def raw_archive(candidate, indexed, assets):
    topic, item = LEAF.fullmatch(candidate["table_id"]).groups()
    basename = f"page/{topic}-page/{item}"
    try:
        meta, mp = read_asset(basename + ".json", indexed, assets / f"{topic}_{item}.json")
        page, pp = read_asset(basename + ".html", indexed, assets / f"{topic}_{item}.html")
        import json

        metadata = json.loads(meta)
        actual = natural_table(BeautifulSoup(page, "lxml"), metadata["tableIndex"])
        if actual is None or inventory(actual) != candidate["compact_inventory"]:
            return {"status": "archived_full_page_and_compact_table_inventory_differ", "metadata": metadata,
                    "raw_html": pp, "source_metadata": mp}, None
        if FINANCIAL.search(metadata["title"]):
            return {"status": "financial_topic_in_original_article_title", "metadata": metadata,
                    "raw_html": pp, "source_metadata": mp}, None
        return {"status": "exact_archived_table_confirmed", "metadata": metadata, "raw_html": pp, "source_metadata": mp}, actual
    except (requests.RequestException, ValueError, KeyError) as error:
        return {"status": "author_full_html_retrieval_or_parse_failed", "error": f"{type(error).__name__}: {error}"}, None


def renderable(table, attribution):
    # Preserve original element order, visible text and spanning rows/columns. Strip external behavior and media.
    wrapper = BeautifulSoup(str(table), "lxml")
    tree = wrapper.find("table")
    for element in tree.find_all(True):
        if element.name is None:
            continue
        if element.name in BAD_ELEMENTS:
            element.decompose()
        elif element.name not in TEXT_ONLY_TAGS:
            if element.name in ("img", "svg", "picture", "source"):
                element.decompose()
            else:
                element.unwrap()
        else:
            element.attrs = {key: element[key] for key in ("colspan", "rowspan") if key in element.attrs}
    tree.attrs = {}
    return ("<!doctype html><meta charset=utf-8><meta http-equiv=Content-Security-Policy "
            'content="default-src \'none\'; style-src \'unsafe-inline\'">'
            "<style>html{background:#fff;color:#202122;font:16px Arial,sans-serif}body{margin:20px;width:max-content}"
            "table{border-collapse:collapse;background:#f8f9fa;border:1px solid #a2a9b1}td,th{border:1px solid #a2a9b1;"
            "padding:4px 8px;max-width:220px;overflow-wrap:anywhere}th{background:#eaecf0}caption{font-weight:600;padding:4px}</style>"
            f"<!-- Local research rendering of historical Wikipedia table. {escape(attribution)} -->\n{tree}\n")


def browsers(out, name, actual, extracted, metadata):
    left = out / f"{name}_raw_verified.html"
    right = out / f"{name}_compact_verified.html"
    credit = f"{metadata['title']} · {metadata['url']} · English Wikipedia contributors · CC BY-SA. Data from Pasupat & Liang (2015)."
    left.write_text(renderable(actual, credit), encoding="utf-8")
    right.write_text(renderable(extracted, credit), encoding="utf-8")
    log, traces = {}, []
    with TemporaryDirectory(prefix="wtq-offline-firefox-") as profile:
        Path(profile, "user.js").write_text('user_pref("javascript.enabled", false);\nuser_pref("browser.offline", true);\n', encoding="utf-8")
        for origin, page in (("raw_full_page", left), ("author_compact", right)):
            png = page.with_suffix(".png")
            try:
                completed = subprocess.run(["firefox", "--headless", "--no-remote", "--offline", "--profile", profile,
                                            "--window-size", "1600,1800", "--screenshot", str(png), page.as_uri()],
                                           check=False, capture_output=True, text=True, timeout=22)
                log[origin] = {"returncode": completed.returncode, "stderr_tail": completed.stderr[-400:]}
                with Image.open(png) as image:
                    traces.append({"source": origin, "png": str(png), "png_sha256": sha(png), "wh": list(image.size),
                                   "rgb_sha256": sha256(image.convert("RGB").tobytes()).hexdigest()})
            except (subprocess.TimeoutExpired, OSError) as failure:
                log[origin] = {"error": f"{type(failure).__name__}: {failure}"}
    return {"static_html_equal_after_sanitizing": left.read_bytes() == right.read_bytes(), "browsers": traces,
            "rgb_equal": len(traces) == 2 and traces[0]["rgb_sha256"] == traces[1]["rgb_sha256"], "terminal_log": log}


def audit():
    prereg_pin = verify_freeze(REGISTRY)
    roster = read(REGISTRY / "protocol_and_roster.json")
    selected = set(roster["selected_table_ids"])
    annotations = {row["nt"]: row for row in read(SOURCE / "squall.json")}
    indexed = {entry["path"]: entry for entry in read(SOURCE / "git_tree_v102.json")["tree"] if entry["type"] == "blob"}
    originals = defaultdict(list)
    for row in qrows((SOURCE / "author_training.tsv").read_bytes()):
        if row["context"] in selected:
            originals[row["context"]].append(row)
    counts = Counter(registered_training_tables=len(selected), registered_original_questions=sum(map(len, originals.values())))
    reasons, results, compact, candidates = Counter(), [], {}, []
    OUT.mkdir(exist_ok=False)
    assets, renders = OUT / "author_raw", OUT / "render_checks"
    assets.mkdir()
    renders.mkdir()
    with ZipFile(ARCHIVE) as archive:
        for table_id in roster["selected_table_ids"]:
            result = {"table_id": table_id, "original_question_count": len(originals[table_id]), "question_verdicts": []}
            results.append(result)
            stem = "WikiTableQuestions/" + table_id
            rows = list(reader(StringIO(archive.read(stem).decode("utf-8")), escapechar="\\"))
            raw_table = natural_table(BeautifulSoup(archive.read(stem[:-4] + ".html"), "lxml"))
            if raw_table is None or len(rows) < 2 or any(len(row) != len(rows[0]) for row in rows):
                result["status"] = "no_rectangular_author_csv_and_parsable_wikitable"
                counts[result["status"]] += 1
                continue
            visible, numeric_counts = cells(raw_table), occurrences(raw_table)
            fields = []
            for row in originals[table_id]:
                field, exclusion = screen_question(row, annotations.get(row["id"]), table_id, rows, visible, numeric_counts)
                if exclusion:
                    reasons[exclusion] += 1
                    result["question_verdicts"].append({"question_id": row["id"], "status": exclusion})
                    continue
                result["question_verdicts"].append({**field, "status": "exact_unique_direct_numeric_cell"})
                fields.append(field)
            format_pairs = [(a, b) for a, b in combinations(fields, 2) if a["key"] != b["key"] and a["percent"] == b["percent"]
                            and a["question"].casefold().strip() != b["question"].casefold().strip()
                            and (a["source_csv_row_index"], a["source_csv_column_index"]) != (b["source_csv_row_index"], b["source_csv_column_index"])]
            primary = [(a, b) for a, b in format_pairs if not FINANCIAL.search(" ".join(rows[0]))
                       and all(f["nonfinancial_projection"] and not f["index_or_time_projection"] for f in (a, b))]
            if len(fields) >= 2:
                counts["at_least_two_individually_exact_unique_direct_numeric_fields"] += 1
            if format_pairs:
                counts["candidate_tables_including_calendar_rank_or_financial"] += 1
            result.update(compatible_same_format_pairs=len(format_pairs), primary_pairs_after_topic_and_projection_filters=len(primary))
            if not primary:
                result["status"] = "no_primary_direct_numeric_pair"
                counts[result["status"]] += 1
                continue
            first = min(primary, key=lambda pair: rank(*(x["question_id"] for x in pair)))
            result.update(selected_pair=first, compact_inventory=inventory(raw_table))
            compact[table_id] = raw_table
            candidates.append(result)
    counts["metadata_primary_tables"] = len(candidates)
    print("WikiTableQuestions metadata", dict(counts), dict(reasons), flush=True)
    with ThreadPoolExecutor(6) as pool:
        checks = list(pool.map(lambda row: raw_archive(row, indexed, assets), candidates))
    left, article_ids, fingerprints = [], set(), set()
    for record, (receipt, table) in zip(candidates, checks, strict=True):
        record["raw_source_receipt"] = receipt
        record["status"] = receipt["status"]
        counts[receipt["status"]] += 1
        if table is None:
            continue
        article = receipt["metadata"]["id"]
        fingerprint = sha256(repr(record["compact_inventory"]).encode()).hexdigest()
        record["table_structural_sha256"] = fingerprint
        if article in article_ids or fingerprint in fingerprints:
            counts["article_or_table_duplicate_excluded"] += 1
            continue
        article_ids.add(article)
        fingerprints.add(fingerprint)
        left.append((record, table))
    for record, table in left[:4]:
        name = "_".join(LEAF.fullmatch(record["table_id"]).groups())
        record["browser_render_receipt"] = browsers(renders, name, table, compact[record["table_id"]], record["raw_source_receipt"]["metadata"])
        counts["exact_both_browser_renders"] += int(record["browser_render_receipt"]["rgb_equal"])
    counts["unique_articles_native_primary_pairs"] = len(left)
    result = OUT / "report.json"
    save(result, {"preregistered_roster_sha256": prereg_pin, "counts": counts, "question_exclusions": reasons,
                  "original_archive_verified": True, "raw_browser_probes_attempted": min(4, len(left)),
                  "table_attempts": results, "selected_native_primary_tables": [record["table_id"] for record, _ in left],
                  "render_scope": "Local CSS text-only reflow of captured original Wikipedia table, no model requests or optical edits. Full document and isolated table cell inventories must agree; report explicit viewport and RGB receipt.",
                  "license_urls": [f"{AUTHOR_RAW}/LICENSE", f"https://github.com/tzshi/squall/blob/{SQUALL_COMMIT}/LICENSE-data",
                                   "https://en.wikipedia.org/wiki/Wikipedia:Copyrights"], "no_external_code_executed": True, "vlm_requests": 0})
    deps = {REGISTRY / "freeze.json", REGISTRY / "protocol_and_roster.json", Path(copy2(__file__, OUT / Path(__file__).name))}
    deps.update(path for path in OUT.rglob("*") if path.is_file())
    save(OUT / "freeze.json", {"files": [pin(path) for path in sorted(deps)]})
    print("WikiTableQuestions native supply", dict(counts), verify_freeze(OUT), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze-roster", action="store_true")
    modes.add_argument("--audit", action="store_true")
    if parser.parse_args().freeze_roster:
        preregister()
    else:
        audit()
