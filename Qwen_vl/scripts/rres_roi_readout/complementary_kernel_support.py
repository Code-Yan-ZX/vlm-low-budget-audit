"""Probe exact source support of a complementary half-kernel acquisition."""

from functools import lru_cache
from pathlib import Path
from shutil import copy2

import numpy as np
import PIL
from PIL import Image

from scripts.rres_repair.common import read, save
from scripts.rres_roi_readout.sampling_phase_replay import COHORTS, ROOT, file_entry, freeze


OUT = ROOT / 'cpu_complementary_kernel_support_20261203_v2'


@lru_cache(maxsize=12)
def impulse_basis(size):
    # One one-dimensional impulse per row of a float Pillow image.
    return Image.fromarray(np.eye(size, dtype=np.float32))


def weights(before, after, left, right):
    return np.asarray(impulse_basis(before).resize((after, before), Image.Resampling.BICUBIC,
                      box=(left, 0, right, before))).T


def axis_support(item, axis):
    geom = item['crop_status']
    raw = item['raw']['wh'][axis]
    context = item['arms']['context_lowcrop']['views'][0]['wh'][axis]
    context_fit = geom['context_fit_wh'][axis]
    context_offset = geom['context_origin_xy'][axis]
    receiver_fit = geom['crop_fit_wh'][axis]
    begin, end = [geom['context_box'][axis + diff] for diff in (0, 2)]
    local = weights(context, receiver_fit, begin, end)
    old_rows = np.any(local[:, context_offset:context_offset + context_fit] != 0, axis=0)
    sample_centers = (np.flatnonzero(old_rows) + 0.5) * raw / context_fit
    raw_centers = np.arange(raw) + 0.5
    taps = weights(raw, context_fit, 0, raw)[old_rows] != 0
    lower_half = raw_centers[None, :] < sample_centers[:, None]
    begin, end = [geom['source_box'][axis + diff] for diff in (0, 2)]
    return {'full': np.any(taps, axis=0),
            'low_half': np.any(taps & lower_half, axis=0),
            'high_half': np.any(taps & ~lower_half, axis=0),
            'direct': np.any(weights(raw, receiver_fit, begin, end) != 0, axis=0),
            'low_observations': int(old_rows.sum())}


def measure(item):
    x, y = [axis_support(item, i) for i in (0, 1)]
    def pixels(kind_x, kind_y, direct_only=False):
        if direct_only:
            return int((x[kind_x] & x['direct']).sum() * (y[kind_y] & y['direct']).sum())
        return int(x[kind_x].sum() * y[kind_y].sum())
    direct = pixels('direct', 'direct')
    options = {}
    for axis, name in enumerate(('split_x', 'split_y')):
        for half in ('low_half', 'high_half'):
            split = ('full', half) if axis else (half, 'full')
            options[name + '_' + half] = {'raw_coordinate_union': pixels(*split),
                                           'direct_coordinates_also_read': pixels(*split, direct_only=True),
                                           'relative_to_dense_roi_source_reads': pixels(*split) / direct}
    return {'id': item['id'], 'parent': item['parent'], 'raw_direct_source_coordinates': direct,
            'original_coarse_observations': x['low_observations'] * y['low_observations'],
            'options': options, 'optimistic_ratio': min(v['relative_to_dense_roi_source_reads'] for v in options.values())}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir()
    script = OUT / Path(__file__).name
    copy2(__file__, script)
    protocol = OUT / 'protocol.json'
    save(protocol, {'hypothesis': 'For an already observed low sample, measure one half of its original signed bicubic kernel in source coordinates. Subtract its weighted sum from the stored original sum to infer the other half. After mass normalization, the halves can be placed sequentially in one physical receiver image.',
                    'fixed_controls': 'Same original rectangle and stock direct bicubic receiver; count distinct underlying source RGB coordinates regardless of access order. Audit float (Pillow F) support with an impulse per coordinate. Fix all relevant existing coarse taps to preserve the exact real low crop dependency. The most favorable split axis or side per image is only an optimistic physical bound.',
                    'advance_rule': 'Consider this mechanism for source-access economy only if on both exposed panels the median most-favorable raw coordinate union is at most 0.75 of direct and at least half the photos stay at or below 0.75. Report byte-equivalent image/QA effects as unmeasured. Raw coordinate counts alone do not give measured bytes or latency.'})
    inputs, results = [], {}
    for name, (slot, count) in COHORTS.items():
        folder = ROOT / slot
        manifest, receipt = folder / 'manifest.json', folder / 'freeze.json'
        pin = file_entry(manifest)
        if not any(row['path'] == pin['path'] and row['sha256'] == pin['sha256'] for row in read(receipt)['files']):
            raise ValueError(f'Changed frozen manifest {manifest}')
        inputs.extend([manifest, receipt])
        items = read(manifest)['items']
        if len({item['parent'] for item in items}) != count:
            raise ValueError(f'Changed parent membership {name}')
        rows = [measure(item) for item in items]
        optimistic = np.asarray([row['optimistic_ratio'] for row in rows])
        results[name] = {'parents': count, 'min_median_max_optimistic_raw_union_relative_to_dense':
                         [float(optimistic.min()), float(np.median(optimistic)), float(optimistic.max())],
                         'at_most_75_pct': int((optimistic <= 0.75).sum()),
                         'at_least_95_pct': int((optimistic >= 0.95).sum()), 'rows': rows}
    report = OUT / 'report.json'
    save(report, {'scope': 'On already exposed source geometry, count nonzero support of the same Pillow sampling filters; no source pixels or QA read.',
                  'pillow': PIL.__version__, 'numpy': np.__version__, 'vlm_requests': 0, 'gpu_requests': 0,
                  'measured': results})
    print(freeze(OUT, [script, protocol, report, *inputs]), flush=True)
    for name, result in results.items():
        print(name, {key: value for key, value in result.items() if key != 'rows'}, flush=True)


if __name__ == '__main__':
    main()
