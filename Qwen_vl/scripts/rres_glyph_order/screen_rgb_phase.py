"""Check for coherent RGB subpixel edges in a fixed ScreenSpot-Pro panel."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath
from shutil import copy2
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen
import json
import time

import numpy as np
from PIL import Image

from scripts.rres_repair.common import read, save, sha, status, verify_freeze


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/rres_glyph_order/cpu_screenspot_rgb_phase_20261203"
REV = "210e78d3844251110bff86c95835ebd37a6930fa"
PUBLISHER = f"https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/{REV}"
COHORTS = {"windows_common_windows": 3, "powerpoint_windows": 3, "autocad_windows": 3,
           "photoshop_windows": 3, "stata_windows": 3, "macos_common_macos": 2, "linux_common_linux": 2}
MIN_SIZE, MAX_SIZE = (12, 7), (400, 42)
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MIN_SUPPORT = 12
MIN_CONSISTENCY = 0.8


def fetch(relative, max_bytes):
    for attempt in range(3):
        try:
            with urlopen(f"{PUBLISHER}/{quote(relative)}", timeout=28) as response:
                payload = response.read(max_bytes + 1)
            if len(payload) <= max_bytes:
                return payload
            raise ValueError("Author asset exceeds the planned size bound")
        except (HTTPError, URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def selected(annotations):
    import hashlib

    items = []
    for app, count in COHORTS.items():
        rows = read(annotations / f"{app}.json")
        for row in rows:
            l, t, r, b = row["bbox"]
            w, h = row["img_size"]
            if not (0 <= l < r <= w and 0 <= t < b <= h):
                raise ValueError(f"Out of bounds authored box {row['id']}")
        frames = [row for row in rows if row["ui_type"] == "text" and
                  all(lo <= size <= hi for size, lo, hi in zip((row["bbox"][2] - row["bbox"][0], row["bbox"][3] - row["bbox"][1]),
                                                               MIN_SIZE, MAX_SIZE, strict=True))]
        order = sorted(frames, key=lambda row: hashlib.sha256(f"rres-screen-rgb/1/{row['id']}".encode()).hexdigest())
        distinct = {}
        for row in order:
            distinct.setdefault(row["img_filename"], row)
        cohort = list(distinct.values())[:count]
        if len(cohort) != count:
            raise ValueError(f"Not enough bounded text boxes for {app}")
        items.extend({key: row[key] for key in ("id", "img_filename", "img_size", "bbox", "platform")} |
                     {"cohort": app} for row in cohort)
    return items


def axis_support(array):
    """Count signed red-blue offsets between neutral, contrasting endpoints."""
    low, center, high = array[:, :-4], array[:, 2:-2], array[:, 4:]
    slope = high[..., 1] - low[..., 1]
    neutral_ends = (np.ptp(low, axis=-1) <= 9) & (np.ptp(high, axis=-1) <= 9)
    dark = np.minimum(low[..., 1], high[..., 1]) <= 130
    light = np.maximum(low[..., 1], high[..., 1]) >= 160
    contrast = neutral_ends & dark & light & (np.abs(slope) >= 65)
    rg = center[..., 0] - center[..., 1]
    gb = center[..., 1] - center[..., 2]
    chromatic = (np.abs(rg + gb) >= 20) & ((rg * gb) >= 0)
    offset = np.sign(rg + gb) * np.sign(slope)
    signed = offset[contrast & chromatic]
    return {"neutral_contrast_edges": int(contrast.sum()), "coherent_color_edges": int(signed.size),
            "negative_phase": int((signed < 0).sum()), "positive_phase": int((signed > 0).sum())}


def signed_fingerprint(horizontal, vertical):
    total = horizontal["coherent_color_edges"]
    if (total < MIN_SUPPORT or max(horizontal["positive_phase"], horizontal["negative_phase"]) / total < MIN_CONSISTENCY
            or horizontal["coherent_color_edges"] < 2 * vertical["coherent_color_edges"]):
        return None
    return "RGB" if horizontal["negative_phase"] > horizontal["positive_phase"] else "BGR"


def read_png(item, folder):
    target = PurePosixPath(item["img_filename"])
    if len(target.parts) != 2 or ".." in target.parts or target.suffix != ".png":
        raise ValueError("Expect an author-provided original PNG")
    raw = fetch(f"images/{item['img_filename']}", MAX_IMAGE_BYTES)
    with Image.open(BytesIO(raw)) as image:
        if image.format != "PNG" or list(image.size) != item["img_size"] or image.mode not in ("RGB", "RGBA"):
            raise ValueError("Released screenshot dimensions or format disagree")
        crop = np.asarray(image.crop(item["bbox"]).convert("RGB"), dtype=np.int32)
    horizontal = axis_support(crop)
    vertical = axis_support(crop.transpose(1, 0, 2))
    path = folder / (item["id"] + ".png")
    path.write_bytes(raw)
    return item | {"source_sha256": sha(path), "horizontal": horizontal, "vertical": vertical,
                   "consistent_horizontal_subpixel_phase": signed_fingerprint(horizontal, vertical)}


def audit(out):
    if out.exists():
        raise FileExistsError(out)
    annotations = out / "annotations"
    annotations.mkdir(parents=True)
    for app in COHORTS:
        path = annotations / f"{app}.json"
        path.write_bytes(fetch(f"annotations/{path.name}", 500000))
    selection = selected(annotations)
    contract = out / "protocol.json"
    save(contract, {"source": PUBLISHER, "selection": selection, "target_size_pixels": [MIN_SIZE, MAX_SIZE],
                    "scope": ("Locked, size-screened authored text target boxes. A signed horizontal color pattern is "
                              "an optical proxy and can also arise from nonglyph edges. No literal label or OCR result."),
                    "continue_if_windows_pages": 4, "continue_if_windows_apps": 2,
                    "min_phase_samples": MIN_SUPPORT, "min_same_sign_fraction": MIN_CONSISTENCY,
                    "min_horizontal_to_vertical_counts": 2})
    code = Path(copy2(__file__, out))
    inputs = [contract, code, *sorted(annotations.glob("*.json"))]
    save(out / "freeze.json", {"files": [{"path": str(file), "sha256": sha(file)} for file in inputs]})
    input_pin = verify_freeze(out)
    originals = out / "originals"
    originals.mkdir()
    status(out, "cpu_acquiring", expected=len(selection))
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(lambda item: read_png(item, originals), selection))
    if len({item["source_sha256"] for item in rows}) != len(selection):
        raise ValueError("The panel contains duplicate screenshot bytes")
    tested = Counter(row["platform"] for row in rows)
    screened = [row for row in rows if row["consistent_horizontal_subpixel_phase"]]
    phased = Counter(row["platform"] for row in screened)
    apps = len({row["cohort"] for row in screened if row["platform"] == "windows"})
    report = out / "report.json"
    save(report, {"input_pin": input_pin, "training": False, "gpu_requests": 0, "tested": dict(tested),
                  "phase_candidates": dict(phased), "windows_apps_with_candidates": apps,
                  "meets_supply_gate": phased["windows"] >= 4 and apps >= 2, "rows": rows})
    files = (*sorted(originals.glob("*.png")), out / "freeze.json", report)
    save(out / "scored_freeze.json", {"files": [{"path": str(file), "sha256": sha(file)} for file in files]})
    status(out, "complete", tested=len(selection), phase_candidates=len(screened), gpu_requests=0)
    print(dict(tested), dict(phased), apps, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    audit(parser.parse_args().out.resolve())
