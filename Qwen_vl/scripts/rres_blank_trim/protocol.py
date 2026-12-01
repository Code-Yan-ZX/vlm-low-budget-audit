"""Run identities, inference caps and immutable predecessor."""

import hashlib

from scripts.rres_repair.common import ROOT


RUN = ROOT / "Qwen_vl/outputs/rres_blank_trim/run_20261122"
PRIOR = ROOT / "Qwen_vl/outputs/rres_night_uniform/run_20261120"
PRIOR_FREEZE = "0ff7d2d22e9807a2f738ddabd2828ae997059112d871e7607aa5ac9d6b62a51b"
DOC = ROOT / "docs/rres_blank_trim_prereg_20261122.md"
COUNTS = {"TextVQA_VAL": 5000, "ChartQA_TEST": 2500, "RealWorldQA": 765}
ROLES = {"TextVQA_VAL": "confirm", "ChartQA_TEST": "transfer", "RealWorldQA": "real"}
ARMS = ("rres20", "uniform106", "uniform85", "trim106", "trim85", "guarded")
NEW = ("uniform85", "trim106", "trim85")
NATURAL_CAP = 2048
TIMING_CAP = 16
TIMING_REPEATS = 2
POST_LOAD_SECONDS = 21600
HARD_SECONDS = 22800
QUEUE_SECONDS = 7200


def ordered(values, label):
    return sorted(values, key=lambda value: hashlib.sha256(f"blank-trim-v1/{label}/{value}".encode()).digest())
