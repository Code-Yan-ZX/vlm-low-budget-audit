"""Freeze original data, inherited dependencies and an executable source snapshot."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import time

from .common import ARMS, DEFAULT_RUN, MODEL, OLD_RUN, ROOT, UPSTREAM, read, save, sha, verify_freeze


def build(run=DEFAULT_RUN):
    run = Path(run).resolve()
    if (run / 'freeze.json').exists():
        return {'freeze_sha256': verify_freeze(run), 'already_frozen': True}
    config = {'schema': 1, 'arms': list(ARMS), 'model': str(MODEL), 'upstream': str(UPSTREAM),
              'queue_wait_seconds': 96 * 3600, 'worker_wall_seconds': 96 * 3600,
              'attempt_cap': 46000, 'seed': 20261119, 'head_groups': 8, 'qk_rank': 8,
              'frequency_rank': 16, 'epochs': 3, 'learning_rate': 1e-4,
              'batch_size': 1, 'validation_every_updates': 256,
              'checkpoint_selection': 'held-out TRAIN val loss only; merged QK deployment',
              'main_qa': 41325, 'timing': 720, 'warmup': 5,
              'identity_gates': 'five arms, three domains plus maximum native grid, fixed16 and first logits',
              'no_accuracy_screen_before_full': True}
    save(run / 'runtime_config.json', config)
    snapshot = run / 'snapshot'
    source = ROOT / 'Qwen_vl/scripts/rres_repair'
    copied = []
    paths = list(source.glob('*.py')) + [
        ROOT / ('Qwen_vl/scripts/hawk_full/' + name)
        for name in ('engine.py', 'variants.py', 'storage.py', 'resources.py', 'analyze_full.py')]
    paths += [ROOT / 'Qwen_vl/model/pruner.py']
    for path in paths:
        dest = snapshot / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and sha(dest) != sha(path):
            raise FileExistsError('Existing snapshot differs: ' + str(dest))
        shutil.copyfile(path, dest)
        copied.append(dest)
    for relative in ('AGENTS.md', 'docs/RESEARCH_CURRENT.md', 'docs/project_handoff.md',
                     'docs/rres_repair_prereg_20261119.md'):
        path = ROOT / relative
        dest = snapshot / 'navigation' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        copied.append(dest)
    inherited = read(OLD_RUN / 'freeze_v1.json')['files']
    entries = {row['path']: dict(row) for row in inherited}
    additional = copied + list((run / 'data').glob('*.json')) + list((run / 'audits').glob('*')) + [run / 'runtime_config.json', OLD_RUN / 'freeze_v1.json']
    training = read(run / 'data/train_manifest.json')['splits']
    for item in training['fit'] + training['val']:
        additional.append(Path(item['image_path']))
    for path in additional:
        entries[str(path)] = {'path': str(path), 'size': path.stat().st_size, 'sha256': sha(path)}
    freeze = {'schema': 1, 'created_unix': time.time(), 'run': str(run),
              'git_status': subprocess.check_output(['git', 'status', '--short', '--branch'], cwd=ROOT, text=True),
              'inherited_dependency_freeze': str(OLD_RUN / 'freeze_v1.json'),
              'inherited_sha256': sha(OLD_RUN / 'freeze_v1.json'),
              'navigation': 'copied snapshot only; live navigation is not an inference dependency',
              'future_training_checkpoints': 'separate training/trained_freeze.json after validation selection',
              'files': [entries[key] for key in sorted(entries)]}
    save(run / 'freeze.json', freeze)
    return {'freeze_sha256': verify_freeze(run), 'files': len(entries), 'snapshot': str(snapshot)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    print(build(parser.parse_args().run))
