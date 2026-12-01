"""Frozen contract for one first-block intervention on three full benchmarks."""

import hashlib

from scripts.rres_repair.common import ROOT

RUN = ROOT / "Qwen_vl/outputs/rres_shallow_dense/run_20261124"
CANDIDATE = "shallow_dense"
BASELINES = ("rres20", "uniform106", "uniform112")
TIMING_ARMS = (CANDIDATE, *BASELINES)
EXTRA_FACTORS = (1.18, 1.24, 1.36, 1.50)
CALIBRATION_ARMS = (*TIMING_ARMS, *(f"uniform{round(factor * 100)}" for factor in EXTRA_FACTORS))
TEXT = "TextVQA_VAL"
NATURAL_CAP = 2048
TIMING_CAP = 16
TIMING_REPEATS = 2
MATCH_TOLERANCE = .05
POST_LOAD_SECONDS = 14400
LAUNCH_SECONDS = 15000
QUEUE_SECONDS = 7200

GATE_FIELDS = (
    "text", "output_token_ids", "raw_generated_ids", "input_ids_sha256",
    "image_grid_thw", "actual_keep_tokens", "original_prompt_tokens", "runtime",
)
INTERFACE_FIELDS = ("input_ids_sha256", "image_grid_thw", "actual_keep_tokens", "original_prompt_tokens")


def stable_order(values, label):
    return sorted(values, key=lambda value: hashlib.sha256(
        f"rres-shallow-dense-v1/{label}/{value}".encode()
    ).digest())
