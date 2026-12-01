"""Bounded, CPU-only rereading of a single field after the R-res draft."""

from __future__ import annotations

import csv
import ctypes as ct
import io
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps


_OCR_ROOT = Path("/tmp/eadp_cf_tools/root/usr")
_LIBDIR = _OCR_ROOT / "lib/x86_64-linux-gnu"
_DATA = _OCR_ROOT / "share/tesseract-ocr/4.00/tessdata"
_LIB = _LIBDIR / "libtesseract.so.4"
_LEPT = _LIBDIR / "liblept.so.5"

_YEAR = re.compile(r"(?:1[5-9]|20|21)[0-9]{2}")
_VALUE = re.compile(r"[+\-−]?[$£€]?\s*[0-9]+(?:[.,][0-9]+)*\s*%?")
_DATE = re.compile(r"[0-9]{1,4}([./-])[0-9]{1,2}\1[0-9]{1,4}")
_MEASURE = re.compile(r"\bhow many\s+(ml|cl|mg|kg|oz|g|cm|mm)\b")
_NUMERIC = re.compile(
    r"\b(?:what|which)\s+(?:is\s+the\s+)?(?:[0-9]+[ -]digit\s+)?"
    r"(?:number|digit|price|percent(?:age)?|amount|value)\b"
    r"|\bhow much\b.*\b(?:cost|costs|price|pay)\b|\b(?:price|number)\s+(?:is|written|printed|shown|on)\b"
)
_TEXT = re.compile(
    r"\bwhat\b[^?]{0,105}\b(?:say|says|read|reads|written|printed|spelled|spell)\b"
    r"|\b(?:what|which)\s+(?:is\s+the\s+)?(?:word|words|text|letters?|brand)\b"
)
_BLOCK = re.compile(
    r"\b(?:total number|number of|sum|difference|combined|ratio|average|compared to|increase|decrease|"
    r"more than|less than|colou?r|legend|series|bar chart|line chart|mean|means|meaning)\b"
)
_WORDS = re.compile(r"[^\W\d_]{2,}", re.UNICODE)
_STOP = set(
    "what which where when that this the and are does was were with from has have say says read reads "
    "word words letter letters written printed text number numbers digit digits date year years amount "
    "percent percentage price value how much on at for of an to by in it any image picture shown show "
    "there left right top bottom upper lower first second third front back visible".split()
)
_MAX_SIDE = 416
_PAGE_SIDE = 1024
_MIN_CONFIDENCE = 55.0


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


def _short_phrase(text: str) -> bool:
    return (
        1 <= len(text.split()) <= 5
        and len(text) <= 48
        and text.casefold() not in {"yes", "no", "unknown", "not visible", "unreadable", "i don't know"}
        and any(char.isalnum() for char in text)
    )


def field_kind(question: str, draft: str) -> str | None:
    """Route literal printed fields using only the question and first draft."""
    question = _normalized(question).casefold()
    draft = _normalized(draft)
    if _BLOCK.search(question) or not _short_phrase(draft):
        return None
    measure = _MEASURE.search(question)
    if measure and _VALUE.fullmatch(draft):
        return "measure"
    if re.search(r"\bhow many\b", question):
        return None
    if re.search(r"\b(?:what|which)\b[^?]{0,45}\byear\b", question):
        return "year" if _YEAR.fullmatch(draft) else None
    if re.search(r"\b(?:what|which)\b[^?]{0,35}\bdate\b", question):
        return "date" if _DATE.fullmatch(draft) else None
    if _NUMERIC.search(question):
        return "number" if _VALUE.fullmatch(draft) else None
    if _TEXT.search(question) and not re.search(r"\b(?:about|why|translate|language)\b", question):
        return "text"
    return None


def crop_pair(
    source: Image.Image, low: Image.Image, box: tuple[int, int, int, int]
) -> tuple[Image.Image, Image.Image]:
    """Sample the same source-coordinate rectangle at a common output geometry."""
    return source.crop(box), crop_low(low, source.size, box)


def crop_low(low, source_wh, box):
    x0, y0, x1, y1 = box
    width, height = source_wh
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Invalid source crop {box} for {source_wh}")
    size = (x1 - x0, y1 - y0)
    if tuple(source_wh) == low.size:
        return low.crop(box)
    scale_x = low.width / width
    scale_y = low.height / height
    bounds = (x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y)
    return low.transform(size, Image.Transform.EXTENT, bounds, Image.Resampling.BICUBIC)


def ocr_assets() -> tuple[Path, ...]:
    return _LIB.resolve(), _LEPT.resolve(), (_DATA / "eng.traineddata").resolve()


def _read_words(tsv: str) -> list[dict]:
    words = []
    fields = "level page_num block_num par_num line_num word_num left top width height conf text".split()
    for row in csv.DictReader(io.StringIO(tsv), fields, delimiter="\t", quoting=csv.QUOTE_NONE):
        word = (row.get("text") or "").strip()
        if row["level"] != "5" or not word:
            continue
        left, top, width, height = (int(row[key]) for key in ("left", "top", "width", "height"))
        words.append({
            "text": word,
            "confidence": float(row["conf"]),
            "box": [left, top, left + width, top + height],
            "line": tuple(int(row[key]) for key in ("block_num", "par_num", "line_num")),
        })
    return words


def _field_spans(words: list[dict], kind: str, unit: str | None) -> list[tuple[int, int, str]]:
    tokens = [_normalized(word["text"]) for word in words]
    if kind == "text":
        text = " ".join(tokens)
        return [(0, len(words), text)] if _short_phrase(text) else []
    if kind == "year":
        spans = []
        for index, token in enumerate(tokens):
            token = token.strip("()[]{};:,")
            if _YEAR.fullmatch(token):
                spans.append((index, index + 1, token))
        return spans
    pattern = _DATE if kind == "date" else _VALUE
    spans = []
    index = 0
    while index < len(tokens):
        # Rejoin only contiguous spans that form a single typed value.
        # Plain digit words must stay distinct unless punctuation joins them.
        for end in range(min(index + 5, len(tokens)), index, -1):
            value = " ".join(tokens[index:end]).strip("()[]{};:")
            value = re.sub(r"\s*([/.,%])\s*", r"\1", value)
            if kind == "date":
                value = re.sub(r"\s*-\s*", "-", value)
            if unit:
                unit_value = re.fullmatch(rf"(.+?)\s*{unit}\.?", value, re.IGNORECASE)
                if not unit_value:
                    continue
                value = unit_value[1].strip()
            value = re.sub(r"([$£€])\s+", r"\1", value)
            if pattern.fullmatch(value):
                spans.append((index, end, value))
                break
        else:
            end = index + 1
        index = end
    return spans


def _terms(text: str) -> set[str]:
    return set(_WORDS.findall(text.casefold())) - _STOP


def _candidates(words: list[dict], question: str, kind: str) -> list[dict]:
    lines = defaultdict(list)
    for word in words:
        lines[word["line"]].append(word)
    anchors = _terms(question)
    unit = None
    if kind == "measure":
        measure = _MEASURE.search(question.casefold())
        if measure is None:
            raise ValueError("Printed measure routing requires an explicit unit in the question")
        unit = measure[1]
    candidates = []
    for line in lines.values():
        line.sort(key=lambda word: word["box"][0])
        line_text = " ".join(word["text"] for word in line)
        for begin, end, text in _field_spans(line, kind, unit):
            field = line[begin:end]
            boxes = [word["box"] for word in field]
            candidates.append({
                "text": text,
                "confidence": min(word["confidence"] for word in field),
                "box": [min(box[0] for box in boxes), min(box[1] for box in boxes),
                        max(box[2] for box in boxes), max(box[3] for box in boxes)],
                "anchors": sorted(anchors & _terms(line_text)),
                "line_text": line_text,
            })
    return candidates


def _decide(candidates: list[dict], draft: str) -> tuple[str, str]:
    if not candidates:
        return draft, "no_field"
    best_matches = max(len(candidate["anchors"]) for candidate in candidates)
    eligible = [candidate for candidate in candidates if len(candidate["anchors"]) == best_matches]
    if len(eligible) != 1:
        return draft, "ambiguous_fields"
    best = eligible[0]
    if best["confidence"] < _MIN_CONFIDENCE:
        return draft, "low_confidence"
    if _normalized(best["text"]).casefold() == _normalized(draft).casefold():
        return draft, "agrees"
    return best["text"], "replaces"


class Reader:
    """Reuse one Tesseract C API instance for both region and whole-page OCR."""

    def __init__(self):
        ct.CDLL(str(_LEPT), mode=ct.RTLD_GLOBAL)
        self._library = ct.CDLL(str(_LIB))
        pointer, int_, char = ct.c_void_p, ct.c_int, ct.c_char_p
        signatures = {
            "TessVersion": (char, ()),
            "TessBaseAPICreate": (pointer, ()),
            "TessBaseAPIDelete": (None, (pointer,)),
            "TessBaseAPIInit3": (int_, (pointer, char, char)),
            "TessBaseAPIClear": (None, (pointer,)),
            "TessBaseAPIClearAdaptiveClassifier": (None, (pointer,)),
            "TessBaseAPISetPageSegMode": (None, (pointer, int_)),
            "TessBaseAPISetImage": (None, (pointer, char, int_, int_, int_, int_)),
            "TessBaseAPISetSourceResolution": (None, (pointer, int_)),
            "TessBaseAPIRecognize": (int_, (pointer, pointer)),
            "TessBaseAPIGetTsvText": (pointer, (pointer, int_)),
            "TessDeleteText": (None, (pointer,)),
        }
        for name, (result_type, arg_types) in signatures.items():
            function = getattr(self._library, name)
            function.restype = result_type
            function.argtypes = arg_types
        self.version = self._library.TessVersion().decode("ascii")
        self._handle = self._library.TessBaseAPICreate()
        if not self._handle:
            raise RuntimeError("Tesseract C API did not allocate a reader")
        if self._library.TessBaseAPIInit3(self._handle, bytes(_DATA), b"eng") != 0:
            self.close()
            raise RuntimeError(f"Tesseract could not initialize English data in {_DATA}")

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def close(self) -> None:
        if self._handle:
            self._library.TessBaseAPIDelete(self._handle)
            self._handle = None

    def _recognize(self, image: Image.Image, psm: int) -> list[dict]:
        if not self._handle:
            raise RuntimeError("OCR reader is closed")
        library = self._library
        handle = self._handle
        pixels = image.tobytes()
        library.TessBaseAPISetPageSegMode(handle, psm)
        library.TessBaseAPISetImage(handle, pixels, image.width, image.height, 1, image.width)
        library.TessBaseAPISetSourceResolution(handle, 150)
        try:
            if library.TessBaseAPIRecognize(handle, None) != 0:
                raise RuntimeError("Tesseract field recognition failed")
            tsv = library.TessBaseAPIGetTsvText(handle, 0)
            if not tsv:
                raise RuntimeError("Tesseract TSV extraction failed")
            try:
                return _read_words(ct.string_at(tsv).decode("utf-8", errors="replace"))
            finally:
                library.TessDeleteText(tsv)
        finally:
            library.TessBaseAPIClear(handle)
            library.TessBaseAPIClearAdaptiveClassifier(handle)

    def read(
        self, crop: Image.Image, question: str, draft: str, kind: str | None, *, ordinary: bool = False
    ) -> dict:
        if kind is None:
            return {"answer": draft, "changed": False, "reason": "ineligible", "words": [],
                    "candidates": [], "reader_ms": 0.0}
        if kind not in {"year", "number", "date", "measure", "text"}:
            raise ValueError(f"Unknown field type {kind}")
        started = time.perf_counter()
        image = crop.convert("L")
        limit = _PAGE_SIDE if ordinary else _MAX_SIDE
        image.thumbnail((limit, limit), Image.Resampling.BICUBIC)
        if not ordinary:
            image = ImageOps.expand(image, border=8, fill=255)
        # Local crops can include multiple lines. Read each line before resolving rivals.
        psm = 11 if ordinary else 6
        words = self._recognize(image, psm)
        candidates = _candidates(words, question, kind)
        answer, reason = _decide(candidates, draft)
        return {
            "answer": answer,
            "changed": reason == "replaces",
            "reason": reason,
            "words": words,
            "candidates": candidates,
            "reader_ms": (time.perf_counter() - started) * 1000,
            "ocr_size": list(image.size),
            "psm": psm,
        }
