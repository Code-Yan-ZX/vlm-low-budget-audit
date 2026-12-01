"""Fixed contracts for the full official uniform-resolution confirmation."""

import hashlib
import math
from pathlib import Path

from scripts.rres_repair.common import MAX_PIXELS, MIN_PIXELS, MODEL, ROOT, UPSTREAM

OUTPUTS = ROOT / "Qwen_vl/outputs"
RUN = OUTPUTS / "rres_night_uniform/run_20261120"
PRIOR = OUTPUTS / "rres_night_binding/run_20261120"
REPAIR = OUTPUTS / "rres_repair/run_20261119"
HAWK = OUTPUTS / "hawk_full/run_20261118"
HAWK_SCORES = HAWK / "analysis_20261120T013128_539811Z_2621759/scores.jsonl"
HAWK_SCORES_SHA = "145e70f7691876dadb79dac4f6c6950c1a3dabf057976e04f0fd2214bf654947"
HAWK_FREEZE_SHA = "ed26b75bd3aa06cb0741f69eb70eae391825444832ae2c54aa186f72d3f7d828"
REPAIR_FREEZE_SHA = "0ae82c49d54f49712866930b2287cffd2e94098c45a86013ca94d5d23925f2e7"
DOC = ROOT / "docs/rres_night_uniform_prereg_20261120.md"

COUNTS = {"RealWorldQA": 765, "ChartQA_TEST": 2500, "TextVQA_VAL": 5000}
HISTORICAL_ARMS = ("rres20", "hawk20")
ARMS = ("rres20", "uniform106", "uniform112")
NEW = ARMS[1:]
FACTORS = {"rres20": 1., "uniform106": 1.06, "uniform112": 1.12}
GATE_SAVED = (("ChartQA_TEST_1674", 26), ("TextVQA_VAL_36283", 12))
NATURAL_CAP = 2048
TIMING_N_PER_DOMAIN = 24
TIMING_REPEATS = 3
TIMING_CAP = 16
POST_LOAD_SECONDS = 17200
HARD_SECONDS = 18000
QUEUE_SECONDS = 7200


def stable_order(values, label):
    return sorted(values, key=lambda v: hashlib.sha256(f"night-uniform-v1/{label}/{v}".encode()).digest())


def plan_geometry(resize, wh):
    w, h = wh
    height, width = resize(h, w, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    native = height * width // 784
    requested = (native + 4) // 5
    result = {}
    for arm, factor in FACTORS.items():
        budget = math.ceil(requested * factor) * 784
        target_h, target_w = resize(h, w, factor=28, min_pixels=budget, max_pixels=budget)
        result[arm] = {"pixels": budget, "grid": [1, target_h // 14, target_w // 14],
                       "tokens": target_h * target_w // 784}
    return native, result
