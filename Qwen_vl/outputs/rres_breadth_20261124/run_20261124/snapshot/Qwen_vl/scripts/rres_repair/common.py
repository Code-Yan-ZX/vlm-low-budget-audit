"""CPU-safe contracts and durable writes for the explicitly authorized run."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path('/media/disk2/YZX/research/EADP')
OLD_RUN = ROOT / 'Qwen_vl/outputs/hawk_full/run_20261118'
DEFAULT_RUN = ROOT / 'Qwen_vl/outputs/rres_repair/run_20261119'
MODEL = Path('/home/dell/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5')
UPSTREAM = ROOT / 'Qwen_vl/outputs/cvpr2026_reproduction/run_20261118/upstream/HAWK'
ARMS = ('rres20', 'qk_targeted', 'qk_random', 'frequency_hf', 'frequency_lf')
TRAINED = ARMS[1:]
COUNTS = {'RealWorldQA': 765, 'ChartQA_TEST': 2500, 'TextVQA_VAL': 5000}
SEED = 20261119
MIN_PIXELS, MAX_PIXELS = 1280 * 784, 16384 * 784


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w', encoding='utf-8') as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def append(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def status(run, stage, **details):
    save(Path(run) / 'status.json', {'stage': stage, 'pid': os.getpid(),
                                   'updated_unix': time.time(), **details})


def verify_freeze(run):
    freeze = read(Path(run) / 'freeze.json')
    for row in freeze['files']:
        path = Path(row['path'])
        if row.get('verified_weight_stat'):
            st = path.stat()
            if st.st_size != row['size'] or st.st_mtime_ns != row['mtime_ns']:
                raise ValueError('Previously hashed weight changed: ' + str(path))
        elif sha(path) != row['sha256']:
            raise ValueError('Frozen dependency changed: ' + str(path))
    return sha(Path(run) / 'freeze.json')
