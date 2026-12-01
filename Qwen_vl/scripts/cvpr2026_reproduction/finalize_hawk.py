"""Finalize reviewed driver v2 without repeating the verified model-byte scan."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'Qwen_vl/outputs/cvpr2026_reproduction/run_20261118'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    base = RUN / 'freeze_hawk_v1.json'
    output = RUN / 'freeze_hawk_v2.json'
    if output.exists():
        raise FileExistsError(output)
    smoke = RUN / 'hawk_setup/cpu_runner_smoke.json'
    assert json.loads(smoke.read_text())['status'] == 'PASS'
    rows = json.loads(base.read_text())['files']
    records = {}
    for row in rows:
        p = Path(row['path'])
        if p.suffix == '.safetensors':
            stat = p.stat()
            assert stat.st_size == row['size'] and stat.st_mtime_ns < base.stat().st_mtime_ns
            row = dict(row, mtime_ns=stat.st_mtime_ns, verified_weight_stat=True,
                       byte_hash_verified_in=str(base))
        else:
            assert sha(p) == row['sha256'], 'Already-frozen source/input changed: ' + str(p)
        records[str(p)] = row
    runtime = RUN / 'upstream/HAWK/.runtime/python/transformers'
    extras = [Path(__file__), Path(__file__).with_name('run_hawk_v2.py'),
              Path(__file__).with_name('launch_hawk.py'), RUN / 'execution_hawk_v2.json',
              Path(__file__).with_name('cpu_runner_smoke.py'), base, smoke,
              runtime / 'generation/configuration_utils.py',
              runtime / 'generation/logits_process.py',
              runtime / 'generation/stopping_criteria.py']
    snapshot = RUN / 'snapshot_hawk_v2'
    for p in extras:
        records[str(p)] = {'path': str(p), 'size': p.stat().st_size, 'sha256': sha(p)}
        dest = snapshot / 'sources' / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    result = {'schema': 2, 'files': list(records.values()), 'base_freeze': str(base),
              'reason': 'Driver v2 adds exact CPU input, compacted prefix/position/decode and post-persistence deadline assertions before any GPU call',
              'algorithm_changes': [],
              'weight_hash_policy': 'All checkpoint shard byte hashes verified in v1; unchanged size/mtime guarded at finalization and loading, no redundant full shard scan',
              'navigation': 'Only previously copied snapshots are inference dependencies'}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Final freeze', len(result['files']), 'dependencies')


if __name__ == '__main__':
    main()
