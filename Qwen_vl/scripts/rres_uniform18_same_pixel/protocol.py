"""Frozen R-res and +18% pixel-source comparisons."""

import hashlib

from scripts.rres_repair.common import ROOT

RUN = ROOT / "Qwen_vl/outputs/rres_uniform18_same_pixel/run_20261124"
TIMING_ARMS = ("A", "B", "C")
GATE_ARMS = ("A", "B", "C", "N")
NATURAL_CAP, TIMING_CAP, TIMING_REPEATS = 2048, 16, 2
POST_LOAD_SECONDS, QUEUE_SECONDS = 3600, 1800


def order(values, label):
    return sorted(values, key=lambda value: hashlib.sha256(
        f"rres-uniform18-same-pixel-v1/{label}/{value}".encode()
    ).digest())
