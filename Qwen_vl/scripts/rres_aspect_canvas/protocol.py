"""Bounded same-canvas geometry experiment."""

import hashlib

from scripts.rres_repair.common import ROOT

RUN = ROOT / "Qwen_vl/outputs/rres_aspect_canvas/run_20261124"
ARMS = ("stock", "fit", "area_control")
TIMING_ARMS = ARMS
NATURAL_CAP, TIMING_CAP, TIMING_REPEATS = 2048, 16, 2
POST_LOAD_SECONDS, QUEUE_SECONDS = 4200, 1800


def order(values, label):
    return sorted(values, key=lambda value: hashlib.sha256(
        f"rres-aspect-canvas-v1/{label}/{value}".encode()
    ).digest())
