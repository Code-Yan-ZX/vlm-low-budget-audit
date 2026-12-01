"""Frozen source references, expected panel sizes and timing limits."""

from pathlib import Path

from scripts.rres_repair.common import MAX_PIXELS, MIN_PIXELS, MODEL, ROOT, UPSTREAM

OUTPUTS = ROOT / 'Qwen_vl/outputs'
BASE = OUTPUTS / 'rres_repair/run_20261119'
CROP = OUTPUTS / 'rres_crop_probe/run_20261120'
DEFAULT_RUN = OUTPUTS / 'rres_merge_boundary/run_20261120'
PROTOCOL = ROOT / 'docs/rres_merge_boundary_prereg_20261120.md'
BASE_FREEZE = '0ae82c49d54f49712866930b2287cffd2e94098c45a86013ca94d5d23925f2e7'
PANEL_COUNTS = {'train': 64, 'roi': 11, 'numeric': 48}
NATURAL_CAP = 2048
TIMING_CAP = 16
TIMING_N = 8
TIMING_REPEATS = 3
TIMING_ARMS = ('untouched', 'left', 'up', 'left_up', 'cheap')
POST_LOAD_SECONDS = 5400
QUEUE_SECONDS = 43200
HARD_SECONDS = 6200
