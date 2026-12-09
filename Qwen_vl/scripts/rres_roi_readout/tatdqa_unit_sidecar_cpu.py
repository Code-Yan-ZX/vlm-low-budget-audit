"""Audit numeric-answer scales and extract amount-free scope cues from frozen PDFs."""

from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal
from pathlib import Path
import re
from shutil import copy2, which
from subprocess import run
import unicodedata
from xml.etree.ElementTree import fromstring

from scripts.rres_repair.common import read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
TAT_SOURCE = ROOT / "cpu_tatdqa_numeric_confirmation_intake_20261203/source/tatdqa_dataset_train.json"
TAT_PIN = "3025b4ca9c3c87f5ecd2c504371e1ee92929ef1f31d8a3ac38bc3a5376582fab"
HISTORICAL = ROOT / "cpu_tatdqa_context_nonrival_changes_20261203/report.json"
SOURCES = (
    "cpu_tatdqa_numeric_confirmation_intake_20261203",
    "cpu_tatdqa_appended_label_band12_intake_20261203",
    "cpu_tatdqa_appended_label_band12_affine_intake_20261203",
    "cpu_tatdqa_connected_native_reserve_intake_20261203_v2",
    "cpu_tatdqa_numeric_reserve_optics_20261203",
    "cpu_tatdqa_appended_label_band_intake_20261203",
)
OUT = ROOT / "cpu_tatdqa_unit_sidecar_20261203"
ALLOWED_SCALE = {"thousand": Decimal(1000), "million": Decimal(1000000), "billion": Decimal(1000000000), "percent": Decimal("0.01")}
TYPE = r"dollars?|shares?|amounts?|figures?|revenues?|values?"
CURRENCIES = r"u\.?s\.?\s+dollars?|canadian\s+dollars?|dollars?|euros?|pounds?|yen|usd|cad|gbp|eur|jpy"
SCALE = r"thousands?|millions?|billions?"
EXPLICIT = re.compile(rf"\b(?:(?P<lead>{TYPE})\s+)?(?:expressed\s+|stated\s+)?in\s+(?P<scale>{SCALE})\b(?:\s+of\s+(?P<currency>{CURRENCIES})\b)?")
EXCEPT = re.compile(r"\b(?:except|other than|excluding)\s+(?P<exception>per[ -]share(?:\s+(?:amounts?|data|information))?|calendar[ -]ship[ -]days?|percentages?)\b")
HEADER = re.compile(r"\b(table|summary|data)\b")
ALLOWED_WORDS = set("page a b c left middle right top bottom in U.S. Canadian dollars euros pounds yen USD CAD GBP EUR JPY shares amounts figures revenues values thousand million billion except per share calendar ship days percentages".split())
NUMERIC = re.compile(r"[+$\-]?\s*\$?\s*[0-9][0-9,]*(?:\.[0-9]+)?\s*(?P<scale>thousand|million|billion|percent)?", re.I)
XHTML = "{http://www.w3.org/1999/xhtml}"


def input_pdfs():
    """Deduplicate the already-materialized approved source PDFs by bytes."""
    docs = {}
    paths = set()
    for name in SOURCES:
        folder = ROOT / name
        verify_freeze(folder)
        allowed = {Path(entry["path"]).resolve() for entry in read(folder / "freeze.json")["files"]}
        for path in sorted((folder / "source").glob("*.pdf")):
            if path.resolve() not in allowed:
                raise ValueError(f"The PDF does not appear in its input freeze: {path}")
            identity = sha(path)
            if path.stem in docs and docs[path.stem][0] != identity:
                raise ValueError(f"Conflicting local PDF bytes for {path.stem}")
            docs.setdefault(path.stem, (identity, path))
            paths.add(path)
    if len(docs) != 19 or len({digest for digest, _ in docs.values()}) != 19:
        raise ValueError("The local 19-document census changed")
    return docs, paths


def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def scope_matches(line):
    """Recognize compact publisher declarations only, never extract free text."""
    matches = []
    segments = re.findall(r"\(([^()]*)\)", line)
    for segment in (*segments, line):
        for hit in EXPLICIT.finditer(segment):
            before = segment[:hit.start()].strip(" :–—-")
            after = segment[hit.end():].strip(" :–—-")
            matched_exception = EXCEPT.match(after.lstrip(", "))
            standalone = not before and (not after or matched_exception is not None)
            if segment == line and not standalone and not (HEADER.search(before) and hit["lead"] in {"amounts", "figures"}):
                continue
            lead = hit["lead"] or ""
            currency = hit["currency"] or ""
            if currency.startswith(("u.s.", "us ")):
                currency = "U.S. dollars"
            elif currency.startswith("canadian "):
                currency = "Canadian dollars"
            elif currency in {"usd", "cad", "eur", "gbp", "jpy"}:
                currency = currency.upper()
            elif currency.endswith("dollar") or currency.endswith("euro") or currency.endswith("pound"):
                currency += "s"
            commodity = {"dollar": "dollars", "share": "shares", "amount": "amounts", "figure": "figures", "revenue": "revenues", "value": "values"}.get(lead, lead)
            exception = matched_exception["exception"] if matched_exception else ""
            if exception.startswith(("per share", "per-share")):
                exception = "per share"
            elif exception.startswith("calendar"):
                exception = "calendar ship days"
            payload = {"scale": hit["scale"].rstrip("s"), "commodity": commodity, "currency": currency, "exception": exception}
            if payload not in matches:
                matches.append(payload)
    return matches


def page_sidecars(tool, path):
    """Build source-only text, with no argument for questions, values, or labels."""
    result = run([tool, "-bbox-layout", "-enc", "UTF-8", str(path), "-"], check=True, capture_output=True, timeout=30)
    xml = fromstring(result.stdout)
    pages = []
    for index, page in enumerate(xml.iter(XHTML + "page")):
        if index >= 3:
            raise ValueError("Author TAT-DQA PDFs have at most three pages")
        width, height = float(page.get("width")), float(page.get("height"))
        declarations = []
        public_lines = []
        word_count = len(list(page.iter(XHTML + "word")))
        if not word_count:
            raise ValueError(f"Empty embedded text page for {path.stem} page {index + 1}")
        for line in page.iter(XHTML + "line"):
            words = list(line.iter(XHTML + "word"))
            if not words:
                continue
            value = normalized(" ".join("".join(word.itertext()) for word in words))
            box = [round(float(line.get(key)), 3) for key in ("xMin", "yMin", "xMax", "yMax")]
            for scope in scope_matches(value):
                xpos, ypos = (box[0] + box[2]) / 2 / width, (box[1] + box[3]) / 2 / height
                xbin = ("left", "middle", "right")[min(2, int(xpos * 3))]
                ybin = ("top", "middle", "bottom")[min(2, int(ypos * 3))]
                fields = ["page", "abc"[index], ybin, xbin, scope["commodity"], scope["currency"], "in", scope["scale"]]
                if scope["exception"]:
                    fields.extend(("except", scope["exception"]))
                sentence = " ".join(field for field in fields if field)
                if any(char.isnumeric() for char in sentence) or set(sentence.split()) - ALLOWED_WORDS:
                    raise ValueError(f"Non-whitelisted output in {path.stem}")
                declarations.append(scope | {"pdf_bbox": box, "bands": [ybin, xbin]})
                if sentence not in public_lines:
                    public_lines.append(sentence)
        bases = sorted({scope["scale"] for scope in declarations})
        pages.append({"page": index + 1, "word_count": word_count, "declarations": declarations, "base_scales": bases,
                      "has_different_base_scales": len(bases) > 1, "public_lines": public_lines})
    return pages


def exact_decimal(text):
    match = NUMERIC.fullmatch(text.strip())
    if match is None:
        return None, None
    scale = (match["scale"] or "").casefold()
    coefficient = text[:text.casefold().rfind(scale)] if scale else text
    return Decimal(coefficient.strip().replace(",", "").replace("$", "").replace(" ", "")), scale


def audit_labels(documents, pages):
    labels = read(TAT_SOURCE)
    question_by_id = {q["uid"]: q for doc in labels for q in doc["questions"]}
    full_span = [q for q in question_by_id.values() if q["answer_type"] == "span" and q["scale"] in ALLOWED_SCALE]
    local = [doc for doc in labels if doc["doc"]["uid"] in documents]
    local_rows = []
    local_family = Counter()
    for doc in local:
        uid = doc["doc"]["uid"]
        spans = [q for q in doc["questions"] if q["answer_type"] == "span" and q["scale"] in ALLOWED_SCALE and len(q["answer"]) == 1 and exact_decimal(q["answer"][0])[0] is not None]
        metadata = {scale for p in pages[uid] for scale in p["base_scales"]}
        families = sorted({q["scale"] for q in spans})
        local_family.update(q["scale"] for q in spans)
        local_rows.append({"document": uid, "numeric_span_uids": [q["uid"] for q in spans], "families": families,
                           "any_two_scaled_annotation_families": len(families) > 1, "count_scaled_spans": len(spans),
                           "count_metadata_present_for_annotation": sum(q["scale"] in metadata for q in spans)})
    legacy = []
    for tokens, run_scope in read(HISTORICAL)["by_actual_visual_k"].items():
        for row in run_scope["rows"]:
            if row["type"] != "same_printed_magnitude_with_scale_or_notation":
                continue
            label = question_by_id[row["question_id"].split(":")[-1]]
            expected, inline_scale = exact_decimal(label["answer"][0])
            actual, supplied = exact_decimal(row["responses"]["digit_real"])
            will_count = expected is not None and actual is not None and not inline_scale and supplied in ALLOWED_SCALE and label["scale"] in ALLOWED_SCALE
            agrees = will_count and actual * ALLOWED_SCALE[supplied] == expected * ALLOWED_SCALE[label["scale"]]
            legacy.append({"question_id": row["question_id"], "budget": int(tokens), "published_scale": label["scale"],
                           "supplied_scale": supplied, "semantically_equal": agrees, "counted": will_count})
    return {
        "official_train_direct_span_scale_counts": dict(Counter(q["scale"] for q in full_span)),
        "local_numeric_single_spans_by_scale": dict(local_family), "local_documents": local_rows,
        "legacy_diagnostic_cases": legacy, "legacy_semantically_equal": sum(row["semantically_equal"] for row in legacy),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    if sha(TAT_SOURCE) != TAT_PIN:
        raise ValueError("Author TRAIN annotations changed")
    tool = which("pdftotext")
    if tool is None:
        raise FileNotFoundError("pdftotext")
    docs, paths = input_pdfs()
    pages = {uid: page_sidecars(tool, path) for uid, (_, path) in sorted(docs.items())}
    flat = [page for value in pages.values() for page in value]
    out.mkdir(parents=True)
    summary = {
        "scope": "CPU-only census on the 19 already-materialized publisher PDFs and separate TAT-DQA annotation audit. Heading bands are not table-cell scope proofs.",
        "primary_paper": "https://arxiv.org/html/2207.11871#S5.SS2",
        "author_prediction_format": "https://nextplusplus.github.io/TAT-DQA/#submission",
        "documents": len(pages), "pages": len(flat), "documents_with_publisher_declarations": sum(any(p["declarations"] for p in ps) for ps in pages.values()),
        "pages_with_publisher_declarations": sum(bool(p["declarations"]) for p in flat),
        "pages_with_different_base_scales": sum(p["has_different_base_scales"] for p in flat),
        "documents_with_different_base_scales": sum(len({s for p in ps for s in p["base_scales"]}) > 1 for ps in pages.values()),
        "pages_with_explicit_exceptions": sum(any(d["exception"] for d in p["declarations"]) for p in flat),
        "typed_scales": dict(Counter(d["scale"] for p in flat for d in p["declarations"])),
        "typed_exceptions": dict(Counter(d["exception"] for p in flat for d in p["declarations"] if d["exception"])),
        "pdf_source_bands_derived_without_reference_answers": True,
        "pdf_sidecar_numeric_characters": 0,
        "model_calls": 0,
    } | audit_labels(docs, pages)
    save(out / "typed_sidecars.json", {uid: [line for p in ps for line in p["public_lines"]] for uid, ps in pages.items()})
    save(out / "report.json", summary | {"source_pages": pages})
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    all_inputs = {TAT_SOURCE, HISTORICAL, Path(tool).resolve(), *paths, *(ROOT / name / "freeze.json" for name in SOURCES)}
    files = sorted(all_inputs | {snapshot, out / "typed_sidecars.json", out / "report.json"})
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in files]})
    print(verify_freeze(out), flush=True)


if __name__ == "__main__":
    main()
