"""Classify OCR evidence with two independent, fixed, open-transcription readers."""

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import importlib
import io
import math
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import time
from types import ModuleType
import zipfile

import numpy as np
from PIL import Image, ImageOps, __version__ as pillow_version

from scripts.rres_field_readout.reader import Reader, _DATA, _LEPT, _LIB
from scripts.rres_natural_readout import pixel_probe
from scripts.rres_patch_alignment.worker import rgb_sha
from scripts.rres_repair.common import read, save, sha


ARMS = ("native", "same_pixels", "source")
STRATA = ("small", "shoulder", "guard")
GROUPS = ("retained", "source", "unresolved")
READERS = ("ppocr", "secondary")
GLYPH_BANDS = ((0, 6), (6, 9), (9, 12), (12, 24), (24, math.inf))
TESS_HEIGHT, TESS_MAX_WIDTH, TESS_BORDER, TESS_PSM = 48, 512, 8, 8
TESS_PINS = {
    _LIB: "0a3caead53959d34e54b5c9cdfca07496bc355807baa71f5a7258de18f5b2eae",
    _LEPT: "277a7b650ea6f5c61af186b49ab7d2ef204c5f9c478f26abcd3f06a523206b0f",
    _DATA / "eng.traineddata": "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
}
EASY_HEIGHT, EASY_MAX_WIDTH = 64, 512
EASY_SOURCE = "https://codeload.github.com/JaidedAI/EasyOCR/tar.gz/refs/tags/v1.7.2"
EASY_WEIGHTS = "https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip"
EASY_PINS = {"easyocr-v1.7.2.tar.gz": "1c20356483964c7c80ccf86f2a0957cfed47768e9bbc99b9ff2eb47cb9cb1448",
             "english_g2.zip": "1b5eaebf1c062de6205560c97ffcfa8dc0e6f413c340e8adc5cfc57e159f61ff"}
EASY_MODEL_MD5 = "5864788e1821be9e454ec108d61b887d"
EASY_MODEL_SHA256 = "e2272681d9d67a04e2dff396b6e95077bc19001f8f6d3593c307b9852e1c29e8"


def tess_open_transcript(reader, crop):
    width = min(TESS_MAX_WIDTH, max(1, math.ceil(TESS_HEIGHT * crop.width / crop.height)))
    scaled = crop.convert("L").resize((width, TESS_HEIGHT), Image.Resampling.BILINEAR)
    image = ImageOps.expand(scaled, border=TESS_BORDER, fill=255)
    # Reuse the independent engine and adaptive-state reset, without its VQA field selector.
    words = reader._recognize(image, TESS_PSM)
    return " ".join(word["text"] for word in words)


class EasyReader:
    """Use the upstream recognition model with no detector, candidate list or contrast retries."""

    def __init__(self, assets):
        import torch

        if assets is None or any(sha(assets / name) != digest for name, digest in EASY_PINS.items()):
            raise ValueError("An author-published, digest-pinned EasyOCR asset directory is required")
        with TemporaryDirectory(prefix="rres-easyocr-") as temporary:
            root = Path(temporary)
            with tarfile.open(assets / "easyocr-v1.7.2.tar.gz") as archive:
                for name in ("config.py", "model/vgg_model.py", "model/modules.py"):
                    member = archive.extractfile(f"EasyOCR-1.7.2/easyocr/{name}")
                    with member:
                        path = root / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(member.read())
            namespace = "_rres_easyocr_172"
            package = ModuleType(namespace)
            package.__path__ = [str(root)]
            sys.modules[namespace] = package
            try:
                config = importlib.import_module(f"{namespace}.config")
                model_type = importlib.import_module(f"{namespace}.model.vgg_model").Model
                model_config = config.recognition_models["gen2"]["english_g2"]
                if config.imgH != EASY_HEIGHT or model_config["md5sum"] != EASY_MODEL_MD5:
                    raise ValueError("Unexpected upstream EasyOCR recognition network")
                self.characters = [""] + list(model_config["characters"])
                self.model = model_type(input_channel=1, output_channel=256, hidden_size=256,
                                        num_class=len(self.characters)).eval()
            finally:
                for key in list(sys.modules):
                    if key == namespace or key.startswith(namespace + "."):
                        del sys.modules[key]
        with zipfile.ZipFile(assets / "english_g2.zip") as archive:
            weight_bytes = archive.read("english_g2.pth")
        if (hashlib.md5(weight_bytes, usedforsecurity=False).hexdigest() != EASY_MODEL_MD5
                or hashlib.sha256(weight_bytes).hexdigest() != EASY_MODEL_SHA256):
            raise ValueError("EasyOCR recognized weight bytes changed")
        state = torch.load(io.BytesIO(weight_bytes), map_location="cpu", weights_only=True)
        if not all(key.startswith("module.") for key in state):
            raise ValueError("Unexpected EasyOCR state-dict names")
        self.model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
        self.torch = torch

    def transcribe(self, crop):
        width = min(EASY_MAX_WIDTH, max(1, math.ceil(EASY_HEIGHT * crop.width / crop.height)))
        padded_width = math.ceil(width / EASY_HEIGHT) * EASY_HEIGHT
        scaled = crop.convert("L").resize((width, EASY_HEIGHT), Image.Resampling.BICUBIC)
        pixels = np.asarray(scaled, dtype=np.float32) / 127.5 - 1
        padded = np.pad(pixels, [(0, 0), (0, padded_width - width)], mode="edge")
        with self.torch.inference_mode():
            logits = self.model(self.torch.from_numpy(padded[None, None]), None)[0]
            if logits.ndim != 2 or logits.shape[1] != len(self.characters) or not logits.isfinite().all():
                raise ValueError("Unexpected EasyOCR symbol output")
            codes = logits.argmax(dim=-1).numpy()
        keep = (codes != 0) & np.r_[True, codes[1:] != codes[:-1]]
        return "".join(self.characters[index] for index in codes[keep]).strip()


def string_class(word):
    if word.isdecimal():
        return "numeric"
    if word.isalpha():
        return "alphabetic"
    if word.isalnum():
        return "alphanumeric"
    return "with_space_or_punctuation"


def classify(views):
    a, b, c = (views[arm] for arm in ARMS)
    if all(view["both_exact"] for view in (a, b, c)):
        return "retained"
    if a["neither_exact"] and b["neither_exact"] and c["both_exact"]:
        return "source"
    return "unresolved"


def crop_view(item, arm, root):
    view = item["views"][arm]
    path = (root / view["path"]).resolve(strict=True)
    if not path.is_relative_to(root) or sha(path) != view["sha256"]:
        raise ValueError(f"Expected frozen raster bytes below the manifest directory: {path}")
    box = pixel_probe.crop_coordinates(item, arm)
    with Image.open(path) as image:
        w, h = image.size
        if (image.mode != "RGB" or list(image.size) != view["wh"] or rgb_sha(image) != view["rgb_sha256"]
                or view["grid"] != [1, h // 14, w // 14]):
            raise ValueError(f"Frozen raster geometry or RGB changed: {path}")
        crop = image.crop(box)
    if min(crop.size) == 0:
        raise ValueError(f"Empty fixed annotated crop: {item['id']}/{arm}")
    return crop, list(box)


def score_view(ppreader, other, crop, box, gold):
    ppocr = pixel_probe.transcribe(*ppreader, crop)
    secondary = other(crop)
    pp_score = pixel_probe.exact(ppocr) == gold
    secondary_score = pixel_probe.exact(secondary) == gold
    return {"crop_xyxy": box, "ppocr": {"transcript": ppocr, "exact": pp_score},
            "secondary": {"transcript": secondary, "exact": secondary_score},
            "both_exact": pp_score and secondary_score, "neither_exact": not (pp_score or secondary_score),
            "transcript_agrees": pixel_probe.exact(ppocr) == pixel_probe.exact(secondary),
            "exactness_agrees": pp_score == secondary_score}


def grouped_summary(rows):
    counts = Counter(row["group"] for row in rows)
    by_arm = {}
    for arm in ARMS:
        views = [row["views"][arm] for row in rows]
        by_arm[arm] = {f"{reader}_exact": sum(view[reader]["exact"] for view in views) for reader in READERS}
        by_arm[arm].update({name: sum(view[name] for view in views) for name in
                            ("both_exact", "neither_exact", "transcript_agrees", "exactness_agrees")})
        by_arm[arm]["both_blank"] = sum(not any(view[reader]["transcript"] for reader in READERS) for view in views)
    return {"parents": len(rows), "counts": {group: counts[group] for group in GROUPS}, "views": by_arm,
            "source_both_correct_without_retained": sum(row["views"]["source"]["both_exact"]
                                                         and row["group"] != "retained" for row in rows)}


def summarize(rows):
    summary = {"all": grouped_summary(rows)}
    summary["by_stratum"] = {s: grouped_summary([row for row in rows if row["stratum"] == s]) for s in STRATA}
    summary["by_glyph_height_px"] = {
        f"[{lo},{hi if math.isfinite(hi) else 'inf'})": grouped_summary(
            [row for row in rows if lo <= row["glyph_height_native"] < hi]) for lo, hi in GLYPH_BANDS}
    summary["by_string_class"] = {s: grouped_summary([row for row in rows if row["string_class"] == s])
                                   for s in ("numeric", "alphabetic", "alphanumeric", "with_space_or_punctuation")}
    summary["by_string_length"] = {
        f"[{lo},{hi if math.isfinite(hi) else 'inf'})": grouped_summary(
            [row for row in rows if lo <= row["string_length"] < hi]) for lo, hi in ((1, 4), (4, 7), (7, math.inf))}
    return summary


def run(manifest, output, previous=None, secondary="tesseract", assets=None):
    started = time.perf_counter()
    if output.exists():
        raise FileExistsError(f"Use a new reader receipt: {output}")
    manifest_digest = sha(manifest)
    items = read(manifest)["items"]
    if (not items or len({item["id"] for item in items}) != len(items)
            or len({item["parent"] for item in items}) != len(items)):
        raise ValueError("Expected one item from each frozen parent")
    old = None
    if previous is not None:
        receipt = read(previous)
        old = {row["id"]: row for row in receipt["rows"]}
        if (receipt["manifest_sha256"] != manifest_digest or receipt["recognizer_sha256"] != pixel_probe.RECOGNIZER_SHA
                or set(old) != {item["id"] for item in items}):
            raise ValueError("Prior PP-OCR ledger does not match this frozen manifest")
    if secondary == "tesseract":
        if any(sha(path) != expected for path, expected in TESS_PINS.items()):
            raise ValueError("Tesseract binary or training data changed from the previous project's pin")
        method = {"model": "Tesseract 4.1.1 English", "language": "eng", "dpi": 150,
                  "psm": TESS_PSM, "height": TESS_HEIGHT, "max_width": TESS_MAX_WIDTH,
                  "white_border": TESS_BORDER, "grayscale_resize": "bilinear",
                  "support_sha256": {str(path): digest for path, digest in TESS_PINS.items()}}
    else:
        method = {"model": "EasyOCR v1.7.2 english_g2 VGG-BiLSTM-CTC", "language": "en", "device": "cpu",
                  "weight_source": EASY_WEIGHTS, "source_archive": EASY_SOURCE, "asset_sha256": EASY_PINS,
                  "weights_sha256": EASY_MODEL_SHA256, "weights_md5": EASY_MODEL_MD5,
                  "height": EASY_HEIGHT, "max_width": EASY_MAX_WIDTH, "grayscale_resize": "bicubic",
                  "pad": "repeat last column to next multiple of height", "decoding": "greedy CTC",
                  "dtype": "float32"}
    v4 = pixel_probe.load_recognizer()
    alphabet = [""] + v4.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    ppreader = (v4, v4.get_inputs()[0].name, alphabet)
    rows = []
    with (Reader() if secondary == "tesseract" else nullcontext(EasyReader(assets))) as other:
        if secondary == "tesseract" and other.version != "4.1.1":
            raise ValueError(f"Unexpected Tesseract version: {other.version}")
        other_read = (lambda crop: tess_open_transcript(other, crop)) if secondary == "tesseract" else other.transcribe
        for item in items:
            gold = pixel_probe.exact(item["gold"])
            height = item["glyph_height_native"]
            if (not gold or not 0 < height < math.inf or item["stratum"] not in STRATA
                    or item["views"]["same_pixels"]["grid"] != item["views"]["source"]["grid"]):
                raise ValueError(f"Expected independently scored label and matching A/B/C conditions: {item['id']}")
            views = {}
            for arm in ARMS:
                crop, box = crop_view(item, arm, manifest.parent)
                view = score_view(ppreader, other_read, crop, box, gold)
                if old is not None:
                    replay = {"answer": view["ppocr"]["transcript"], "exact": view["ppocr"]["exact"], "crop_xyxy": box}
                    if replay != old[item["id"]]["views"][arm]:
                        raise ValueError(f"PP-OCR exact replay changed: {item['id']}/{arm}")
                views[arm] = view
            rows.append({"id": item["id"], "parent": item["parent"], "stratum": item["stratum"],
                         "glyph_height_native": height, "gold": item["gold"], "string_class": string_class(gold),
                         "string_length": len(gold), "group": classify(views), "views": views})
    summary = summarize(rows)
    save(output, {"manifest_sha256": manifest_digest, "manifest": str(manifest), "implementation_sha256": sha(__file__),
                  "pillow": pillow_version, "previous_ppocr_exact_replay": old is not None,
                  "previous_ppocr_sha256": sha(previous) if previous is not None else None,
                  "readers": {"ppocr": {"model": "RapidOCR PP-OCRv4 English mobile", "model_sha256": pixel_probe.RECOGNIZER_SHA,
                                        "artifact_url": pixel_probe.RECOGNIZER_URL, "height": pixel_probe.HEIGHT,
                                        "max_width": pixel_probe.MAX_WIDTH},
                              "secondary": method},
                  "definitions": {"retained": "both open readers exact on each of A, B and C",
                                  "source": "both open readers individually wrong on each of A and B, both exact on C",
                                  "unresolved": "other outcomes", "margin": pixel_probe.PADDING,
                                  "scope": "Known annotated crop under two machine recognizers, not human transcription. "
                                           "No question, candidate string, answer type, whitelist or confidence cutoff given to either reader."},
                  "elapsed_seconds": time.perf_counter() - started, "groups": summary, "rows": rows})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--secondary-reader", choices=("tesseract", "easyocr"), default="tesseract")
    parser.add_argument("--easyocr-assets", type=Path)
    args = parser.parse_args()
    if args.secondary_reader == "easyocr" and args.easyocr_assets is None:
        parser.error("--easyocr-assets is required for the EasyOCR reader")
    stats = run(args.manifest.resolve(), args.output.resolve(), args.previous.resolve() if args.previous else None,
                args.secondary_reader, args.easyocr_assets.resolve() if args.easyocr_assets else None)
    print({section: values["counts"] for section, values in {"all": stats["all"], **stats["by_stratum"]}.items()}, flush=True)
