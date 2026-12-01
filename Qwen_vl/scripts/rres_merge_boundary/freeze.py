"""Create the executable source copy and bind all runtime/data dependencies."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.rres_repair.common import read, save, sha, verify_freeze

from .common import BASE, BASE_FREEZE, CROP, DEFAULT_RUN, MODEL, PROTOCOL, ROOT, UPSTREAM


def freeze(run=DEFAULT_RUN):
    run = Path(run).resolve()
    freeze_path = run / 'freeze.json'
    if freeze_path.exists():
        return verify_freeze(run)
    cpu = read(run / 'cpu_gates.json')
    manifest = read(run / 'data/manifest.json')
    if not cpu['complete'] or set(cpu['items']) != {item['id'] for item in manifest}:
        raise ValueError('Frozen source requires qualified processor packets')
    base_freeze = BASE / 'freeze.json'
    if sha(base_freeze) != BASE_FREEZE:
        raise ValueError('Inherited engine source contract changed')
    base_entries = {row['path']: row for row in read(base_freeze)['files']}
    included = {
        name: row for name, row in base_entries.items()
        if (Path(name).is_relative_to(UPSTREAM) or Path(name).is_relative_to(MODEL)
            or ('site-packages' in name and not Path(name).is_relative_to(ROOT)))
    }
    new_src = ROOT / 'Qwen_vl/scripts/rres_merge_boundary'
    baseline_root = BASE / 'snapshot'
    baseline_paths = ['Qwen_vl/model/pruner.py', 'Qwen_vl/scripts/rres_repair/common.py']
    baseline_paths.extend('Qwen_vl/scripts/hawk_full/' + name
                          for name in ('engine.py', 'variants.py', 'resources.py', 'analyze_full.py'))
    copies = {path: path.relative_to(ROOT) for path in new_src.glob('*.py')}
    for name in baseline_paths:
        source = baseline_root / name
        if sha(source) != base_entries[str(source)]['sha256']:
            raise ValueError(f'Frozen runtime source mismatch: {source}')
        copies[source] = Path(name)
    for path in (PROTOCOL, ROOT / 'docs/RESEARCH_CURRENT.md', ROOT / 'AGENTS.md'):
        copies[path] = Path('navigation') / path.relative_to(ROOT)
    frozen_sources = []
    for source, name in copies.items():
        target = run / 'snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = source.read_bytes()
        if target.exists():
            if target.read_bytes() != payload:
                raise FileExistsError(f'Preserving differing source snapshot: {target}')
        else:
            target.write_bytes(payload)
        frozen_sources.append(target)
    extra = [base_freeze, run / 'cpu_gates.json', *frozen_sources]
    prep = read(run / 'data/selection_audit.json')
    extra.extend((Path(prep['train_source']), Path(prep['font_path']),
                  CROP / 'panel.json', CROP / 'targets_private.json'))
    extra.extend((run / 'data').glob('*.json'))
    extra.extend(Path(item['image_path']) for item in manifest)
    for path in extra:
        included[str(path)] = {'path': str(path), 'sha256': sha(path), 'size': path.stat().st_size}
    save(freeze_path, {'schema': 1, 'inherited_runtime_freeze_sha256': BASE_FREEZE,
                       'files': [included[key] for key in sorted(included)]})
    result = verify_freeze(run)
    print(f'Verified {len(included)} frozen dependencies: {result}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    freeze(parser.parse_args().run)
