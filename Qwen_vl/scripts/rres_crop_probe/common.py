"""Frozen runtime reference and local experiment paths."""

from pathlib import Path

from scripts.rres_repair.common import (
    MAX_PIXELS, MIN_PIXELS, MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze,
)

PRIOR_RUN = ROOT / 'Qwen_vl/outputs/rres_repair/run_20261119'
REFERENCE_RUN = ROOT / 'Qwen_vl/outputs/hawk_full/run_20261118'
DEFAULT_RUN = ROOT / 'Qwen_vl/outputs/rres_crop_probe/run_20261120'
PRIOR_FREEZE = '0ae82c49d54f49712866930b2287cffd2e94098c45a86013ca94d5d23925f2e7'
ARMS = ('rres', 'crop_lr', 'crop_hr', 'uniform')
NATURAL_CAP = 2048
TIMING_CAP = 16


def verify_bundle(run):
    run = Path(run)
    path = run / 'freeze.json'
    contract = read(path)
    if contract['prior_freeze_sha256'] != PRIOR_FREEZE or sha(PRIOR_RUN / 'freeze.json') != PRIOR_FREEZE:
        raise ValueError('Previous executable runtime reference changed')
    for entry in contract['files']:
        if sha(run / entry['path']) != entry['sha256']:
            raise ValueError('Frozen crop probe dependency changed: ' + entry['path'])
    return sha(path)


def verify_runtime():
    if verify_freeze(PRIOR_RUN) != PRIOR_FREEZE:
        raise ValueError('Previous executable runtime could not be verified')
