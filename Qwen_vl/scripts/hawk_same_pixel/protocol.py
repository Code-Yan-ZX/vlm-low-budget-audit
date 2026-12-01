"""Fixed rosters and request counts for the whole-image HAWK comparison."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

from scripts.rres_repair.common import ROOT, read


RUN = ROOT / 'Qwen_vl/outputs/hawk_same_pixel/run_20261123'
PROTOCOL = ROOT / 'docs/hawk_same_pixel_prereg_20261123.md'
PYTHON = Path('/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python')
ARMS = ('hawk_hd', 'hawk_up', 'uniform_hd', 'uniform_up')
DIRECT = 'rres106'
TIMED_ARMS = (*ARMS, DIRECT, 'scaled')
CALIBRATION_SCALES = {'scale60': 60, 'scale75': 75, 'scale90': 90, 'scale100': 100}
CALIBRATION_ARMS = ('hawk_hd', DIRECT, *CALIBRATION_SCALES)
GROUP_COUNTS = {'historical': 315, 'fresh': 384, 'calibration': 16, 'edit': 48}
NATURAL_CAP = 2048
TIMING_CAP = 16
TIMING_REPEATS = 2
LATENCY_TOLERANCE = 0.05
POST_LOAD_SECONDS = 7200
HARD_SECONDS = 7800
QUEUE_SECONDS = 1800


def rank(label, value):
    return sha256(f'hawk-same-pixel-v1/{label}/{value}'.encode()).digest()


def ordered(values, label):
    return sorted(values, key=lambda value: (rank(label, value), value))


def expected(*, latency_confirmed=False):
    return {
        'gate': 4 * (len(ARMS) + 2),
        'warmup': len(TIMED_ARMS),
        'calibration': GROUP_COUNTS['calibration'] * len(CALIBRATION_ARMS) * TIMING_REPEATS,
        'timing': 24 * len(TIMED_ARMS) * TIMING_REPEATS,
        'qa': GROUP_COUNTS['historical'] + GROUP_COUNTS['edit'] * len(ARMS)
        + GROUP_COUNTS['fresh'] * (len(ARMS) + 1 + int(latency_confirmed)),
    }


def inspect_manifest(run):
    manifest = read(run / 'data/manifest.json')
    items = {row['id']: row for row in manifest['items']}
    by_group = Counter(row['group'] for row in items.values())
    if len(items) != len(manifest['items']) or by_group != GROUP_COUNTS:
        raise ValueError(f'Unexpected roster: {by_group}')
    if any('answers' in row or 'historical' in row for row in items.values()):
        raise ValueError('Scoring-only fields appeared in the GPU-facing roster')
    timing = manifest['timing_ids']
    gates = manifest['gate_ids']
    if len(set(timing)) != len(timing) or len(timing) != 24 or any(
        items[uid]['group'] != 'fresh' for uid in timing
    ):
        raise ValueError('Independent timing roster must contain 24 fresh parents')
    if len(set(gates)) != len(gates) or Counter(items[uid]['group'] for uid in gates) != {
        'historical': 3, 'fresh': 1,
    }:
        raise ValueError('Expected three historical GPU gates and one fresh GPU gate')
    independent = [row['parent'] for row in items.values() if row['group'] in ('fresh', 'calibration')]
    prior = {row['parent'] for row in items.values() if row['group'] in ('historical', 'edit')}
    if len(independent) != len(set(independent)) or prior.intersection(independent):
        raise ValueError('Independent panel parents are duplicated or overlap exposed panels')
    return items, timing, gates


def requested_tokens(item, percent):
    _, height, width = item['C_grid']
    return max(1, (height * width // 4 * percent + 99) // 100)
