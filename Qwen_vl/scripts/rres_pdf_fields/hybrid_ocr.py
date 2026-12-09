"""Extract native and independently visible PDF readings on the CPU."""

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import unicodedata

import fitz
import numpy as np
from PIL import Image, ImageDraw

from scripts.rres_auto_roi import locator
from scripts.rres_repair.common import sha
from scripts.rres_roi_readout import low_crop_stability_replay as ocr_models
from scripts.rres_roi_readout import stvqa_receiver_ocr_witness as ocr_words


RECOGNIZER = ocr_models.READER / "en_PP-OCRv4_rec_mobile.onnx"
DEFAULT_DPI = 180
MAX_DETECT_EDGE = 1536


@dataclass(frozen=True)
class Reading:
    text: str
    box: tuple[float, float, float, float]
    source: str
    confidence: float | None = None
    min_confidence: float | None = None


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def extent(page):
    return page.rect * page.derotation_matrix


def overlap(a, b):
    return (a & b).get_area() / min(a.get_area(), b.get_area()) if a.get_area() and b.get_area() else 0.0


def native_readings(page, include_hidden=False):
    """Check extracted words against positioned glyphs from visible paint operations."""
    bins = {}
    step = 24
    for trace in page.get_texttrace():
        if trace["type"] not in (0, 1) or trace["opacity"] <= 0:
            continue
        for code, _, _, box in trace["chars"]:
            glyph = fitz.Rect(box)
            center = (glyph.tl + glyph.br) / 2
            bins.setdefault((math.floor(center.x / step), math.floor(center.y / step)), []).append((center, chr(code)))
    frame = extent(page)
    readings = []
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        rect = fitz.Rect(x0, y0, x1, y1) & frame
        if rect.is_empty or not normalized(text):
            continue
        coordinates = (range(math.floor(rect.x0 / step), math.floor(rect.x1 / step) + 1),
                       range(math.floor(rect.y0 / step), math.floor(rect.y1 / step) + 1))
        ink = [char for x in coordinates[0] for y in coordinates[1] for point, char in bins.get((x, y), ())
               if rect.contains(point)]
        # Require evidence for the extracted glyphs, while tolerating ligature expansion.
        glyphs = Counter(normalized(text))
        drawn = not (glyphs - Counter(normalized("".join(ink))))
        if drawn or include_hidden:
            readings.append(Reading(text, tuple(rect), "native_drawn" if drawn else "native_selectable"))
    return readings


def raster_regions(page):
    """Merge overlapping embedded rasters and tiny adjacent strips in PDF coordinates."""
    frame = extent(page)
    regions = []
    for entry in page.get_image_info():
        bbox = (fitz.Rect(entry["bbox"]) + (-3, -3, 3, 3)) & frame
        if bbox.width < 6 or bbox.height < 6:
            continue
        remaining = []
        for previous in regions:
            if previous.intersects(bbox):
                bbox |= previous
            else:
                remaining.append(previous)
        regions = [*remaining, bbox]
    return sorted(regions, key=lambda box: (box.y0, box.x0, box.y1, box.x1))


class PageReader:
    """Run the same pinned English OCR detector and recognizer in each arm."""

    def __init__(self, detector=locator.MODEL_PATH, recognizer=RECOGNIZER, dpi=DEFAULT_DPI):
        recognizer = Path(recognizer).resolve()
        if sha(recognizer) != ocr_words.MODEL_SHA:
            raise ValueError(f"Unexpected English recognizer bytes: {recognizer}")
        if dpi < 72:
            raise ValueError("A PDF OCR render must be at least 72 dpi")
        self.detector = locator.Locator(detector)
        self.recognizer = ocr_models.recognizer(recognizer)
        self.dpi = dpi
        self.metadata = {"detector": self.detector.metadata | {"page_detector_max_side": MAX_DETECT_EDGE},
                         "recognizer_path": str(recognizer), "recognizer_sha256": ocr_words.MODEL_SHA,
                         "dpi": dpi, "providers": self.recognizer[0].get_providers()}

    @staticmethod
    def native(page, include_hidden=False):
        return native_readings(page, include_hidden=include_hidden)

    def detect(self, image):
        """Apply the pinned DB model without the question locator's top-64 truncation."""
        cv2 = self.detector.cv2
        ratio = min(1.0, MAX_DETECT_EDGE / max(image.size))
        width, height = (max(32, round(value * ratio / 32) * 32) for value in image.size)
        preview = cv2.resize(np.asarray(image), (width, height), interpolation=cv2.INTER_AREA)
        bgr = preview[..., ::-1].astype(np.float32) / 255.0
        tensor = np.ascontiguousarray(((bgr - locator._MEAN) / locator._STD).transpose(2, 0, 1)[None])
        scores = self.detector.session.run(None, {self.detector.input_name: tensor})[0]
        if scores.shape != (1, 1, height, width) or not np.isfinite(scores).all():
            raise ValueError("Unexpected PP-OCR detector output")
        values = scores[0, 0]
        mask = (values > locator.MAP_THRESHOLD).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        weights = np.bincount(labels.ravel(), weights=values.ravel(), minlength=len(stats))
        for index, (x, y, w, h, area) in enumerate(stats[1:], start=1):
            if min(w, h) < 2 or area < 10 or weights[index] / area < 0.5:
                continue
            x_factor, y_factor = image.width / width, image.height / height
            # DB components are deliberately shrunken. Expand to include the full glyphs.
            dx, dy = max(2, h * 0.45), max(2, h * 0.55)
            yield (max(0, math.floor((x - dx) * x_factor)), max(0, math.floor((y - dy) * y_factor)),
                   min(image.width, math.ceil((x + w + dx) * x_factor)), min(image.height, math.ceil((y + h + dy) * y_factor)))

    def ocr(self, page, clip=None, mask=()):
        """Read a rendered page or region; masks are unrotated page-coordinate boxes."""
        frame = extent(page)
        region = frame if clip is None else (fitz.Rect(clip) & frame)
        if region.is_empty:
            return []
        scale = self.dpi / 72.0
        rotated = region * page.rotation_matrix
        matrix = fitz.Matrix(scale, scale)
        pdf_to_pix = page.rotation_matrix * matrix
        pix_to_pdf = ~pdf_to_pix
        pix = page.get_pixmap(matrix=matrix, clip=rotated, colorspace=fitz.csRGB, alpha=False, annots=True)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        draw = ImageDraw.Draw(image)
        for item in mask:
            bbox = (fitz.Rect(item) & region) * pdf_to_pix
            if not bbox.is_empty:
                draw.rectangle((math.floor(bbox.x0 - pix.x), math.floor(bbox.y0 - pix.y),
                                math.ceil(bbox.x1 - pix.x), math.ceil(bbox.y1 - pix.y)), fill=(255, 255, 255))
        readings = []
        mode = "ocr_regional" if clip is not None or mask else "ocr_full"
        for crop in self.detect(image):
            reply = ocr_words.transcribe(*self.recognizer, image.crop(crop))
            if not reply["text"]:
                continue
            box = fitz.Rect(crop[0] + pix.x, crop[1] + pix.y, crop[2] + pix.x, crop[3] + pix.y) * pix_to_pdf
            readings.append(Reading(reply["text"], tuple(box & region), mode,
                                    reply["mean_ctc_confidence"], reply["min_ctc_confidence"]))
        return sorted(readings, key=lambda row: (row.box[1], row.box[0], row.text))

    def hybrid(self, page, all_residual=False):
        """Preserve visible native words and OCR the raster residuals (or the full complement)."""
        native = self.native(page)
        if not native:
            return self.ocr(page)
        regions = [extent(page)] if all_residual else raster_regions(page)
        masks = tuple(row.box for row in native)
        regional = []
        for clip in regions:
            for row in self.ocr(page, clip=clip, mask=masks):
                if not any(overlap(fitz.Rect(row.box), fitz.Rect(previous.box)) >= 0.75
                           and normalized(row.text) == normalized(previous.text) for previous in regional):
                    regional.append(row)
        return sorted([*native, *regional], key=lambda row: (row.box[1], row.box[0], row.text))
