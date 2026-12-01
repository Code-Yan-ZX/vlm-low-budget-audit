"""Fixed comparisons for retaining the original first vision block."""

import hashlib

from scripts.rres_repair.common import ROOT

RUN = ROOT / "Qwen_vl/outputs/rres_shallow_supplement/run_20261124"
QA_ARMS = ("supplement", "weak_replace", "native_gain")
TIMING_ARMS = ("rres20", "shallow_dense", "supplement", "uniform118")
ALPHA = .25
TIMING_REPEATS = 2
TIMING_CAP = 16
NATURAL_CAP = 2048
POST_LOAD_SECONDS = 5400
QUEUE_SECONDS = 1800
GATE_ARM_COUNT = 8
INTERFACE = ("input_ids_sha256", "image_grid_thw", "actual_keep_tokens", "original_prompt_tokens", "runtime")


def order(values, label):
    return sorted(values, key=lambda value: hashlib.sha256(
        f"rres-shallow-supplement-v1/{label}/{value}".encode()
    ).digest())
