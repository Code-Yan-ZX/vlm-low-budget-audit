"""Freeze word-window intersection strata from geometry alone."""

from argparse import ArgumentParser
from collections import Counter
import math
from pathlib import Path

from scripts.rres_repair.common import read, save, sha


WINDOW = 112
NAMES = {(False, False): "neither", (True, False): "native_only",
         (False, True): "dense_only", (True, True): "both"}


def crosses(box, size, window):
    x0, y0, x1, y1 = (coordinate * size[i % 2] for i, coordinate in enumerate(box))
    if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
        raise ValueError("Word box is outside the frozen source raster")
    return any(lo < edge < hi for lo, hi in ((x0, x1), (y0, y1))
               for edge in range(window, math.ceil(hi), window))


def classify(item, window=WINDOW):
    box = item["bbox_normalized_xyxy"]
    states = tuple(crosses(box, item["views"][scale]["wh"], window) for scale in ("native", "same_pixels"))
    return NAMES[states]


def prepare(manifest, output):
    if output.exists():
        raise FileExistsError(f"Preserving the existing cohort freeze: {output}")
    items = [{"id": row["id"], "parent": row["parent"], "stratum": row["stratum"], "group": classify(row)}
             for row in read(manifest)["items"]]
    counts = Counter(row["group"] for row in items)
    if len({row["parent"] for row in items}) != len(items) or counts != {
            "neither": 100, "native_only": 55, "dense_only": 88, "both": 62}:
        raise ValueError("Unexpected full development roster or 112px window strata")
    gates = [next(row["id"] for row in items if row["group"] == group) for group in ("native_only", "dense_only")]
    record = {"manifest_sha256": sha(manifest), "implementation_sha256": sha(__file__), "window_size_px": WINDOW,
              "criterion": "An internal 112px vertical or horizontal edge strictly intersects the projected word box",
              "counts": counts, "gates": gates, "items": items}
    save(output, record)
    return record


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.manifest.resolve(), args.output.resolve())
    print({"counts": result["counts"], "gates": result["gates"]}, flush=True)
