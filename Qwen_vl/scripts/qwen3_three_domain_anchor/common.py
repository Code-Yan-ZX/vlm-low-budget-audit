"""Shared constants, Qwen3 grid planning and the append-only journal.

Frozen references (read-only):
  * items/targets/geometry  : legacy rres_shallow_dense data freeze (8,265 questions)
  * trigger rule            : Qwen_vl/baselines/question_triggered_rres.py
  * scorer                  : scripts/hawk_full/analyze_full.py (pinned official)
Nothing under Qwen_vl/outputs/ from earlier runs is modified by this module.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]              # Qwen_vl/
REPO = ROOT.parent
LEGACY_DATA = Path("/media/disk2/YZX/research/EADP/Qwen_vl/outputs/"
                   "rres_shallow_dense/run_20261124/data")
HOME = ROOT / "outputs/qwen3_three_domain_anchor"
RUN = HOME / "run_20261209"
PREREG = REPO / "docs/qwen3_three_domain_anchor_prereg_20261209.md"
MODEL = Path("/data/models/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/"
             "snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
PYTHON = Path("/home/dell/miniconda3/envs/qwen3vl_clean/bin/python")
TRANSFORMERS_VERSION = "4.57.6"

DATASETS = ("TextVQA_VAL", "ChartQA_TEST", "RealWorldQA")
COUNTS = {"TextVQA_VAL": 5000, "ChartQA_TEST": 2500, "RealWorldQA": 765}
ARMS = ("rres20", "uniform118", "question_uniform118", "eadp20")

# Qwen3-VL: vision patch 16, spatial merge 2 -> grid factor 32, 1 token = 1024 px.
FACTOR = 32
TOKEN_PIXELS = 1024
NATIVE_MIN_PIXELS = 65536        # processor size.shortest_edge (64 tokens)
NATIVE_MAX_PIXELS = 16777216     # processor size.longest_edge (16384 tokens)
RRES_RATIO = 0.20
UPSCALE_RATIO = 1.18
NATURAL_CAP = 2048
FIXED_CAPS = (1, 16)
TIMING_PARENTS = 8
TIMING_REPEATS = 3
BOOT_SEED = 20261209
BOOT_DRAWS = 10000
DEADLINE_SECONDS = {"gates": 2400, "timing": 3 * 3600, "qa": 20 * 3600}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def smart_resize(height: int, width: int, factor: int = FACTOR,
                 min_pixels: int = NATIVE_MIN_PIXELS, max_pixels: int = NATIVE_MAX_PIXELS):
    """qwen_vl_utils v0.0.8 smart_resize arithmetic, pinned to the Qwen3 grid."""
    if min(height, width) < factor:
        raise ValueError("image side shorter than one merge block")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def plan_pixels(width: int, height: int) -> dict:
    """Frozen geometry plan mirroring panel.py for the Qwen2.5 anchor run."""
    native_h, native_w = smart_resize(height, width)
    native_n = native_h * native_w // TOKEN_PIXELS
    rres_k = max(1, math.ceil(native_n * RRES_RATIO))
    up_k = math.ceil(rres_k * UPSCALE_RATIO)
    return {"native_n": native_n,
            "rres20": {"k": rres_k, "pixels": rres_k * TOKEN_PIXELS},
            "uniform118": {"k": up_k, "pixels": up_k * TOKEN_PIXELS}}


def stable_order(keys, salt: str):
    return sorted(keys, key=lambda key: hashlib.sha256(f"{salt}/{key}".encode()).hexdigest())


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


class Journal:
    """Append-only JSONL with resume; one record per (kind, id, arm, repeat)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.done = set()
        if self.path.exists():
            with self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        self.done.add((row["kind"], row["id"], row["arm"], row.get("repeat", -1)))

    def has(self, kind, uid, arm, repeat=-1):
        return (kind, uid, arm, repeat) in self.done

    def append(self, row):
        row = dict(row)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.done.add((row["kind"], row["id"], row["arm"], row.get("repeat", -1)))

    def rows(self):
        with self.path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
