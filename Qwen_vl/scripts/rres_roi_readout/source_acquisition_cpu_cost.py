"""Time conditional acquisition after the actual low context has been cached in RAM."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from shutil import copy2
from time import perf_counter_ns

import numpy as np
from PIL import Image

from scripts.rres_repair.common import save, sha, verify_freeze, read
from scripts.rres_roi_readout import sampling_phase_replay as old
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = old.ROOT / 'cpu_source_acquisition_cost_20261203'
ORDERS = ((False, True), (True, False), (False, True), (True, False))


def receipt(folder, item):
    low_spec, source_spec = (item['arms'][arm] for arm in old.ARMS)
    if low_spec['views'][0] != source_spec['views'][0] or low_spec['grid_thw'] != source_spec['grid_thw']:
        raise ValueError('Context, position or budget differ across the original paired arms')
    low = old.open_view(folder, low_spec['views'][0])
    raw_path = folder / item['raw']['path']
    status = item['crop_status']
    bounds = {False: status['context_box'], True: status['source_box']}
    spec = {False: low_spec['views'][1], True: source_spec['views'][1]}
    xy, fit = status['crop_origin_xy'], status['crop_fit_wh']
    canvas_box = (*xy, xy[0] + fit[0], xy[1] + fit[1])
    expected = {restore: old.open_view(folder, view).crop(canvas_box).tobytes() for restore, view in spec.items()}
    timings = {True: [], False: []}
    for order in ORDERS:
        for restore in order:
            begin = perf_counter_ns()
            payload = raw_path.read_bytes() if restore else None
            received = perf_counter_ns()
            if restore:
                with Image.open(BytesIO(payload)) as decoded:
                    base = decoded.convert('RGB')
            else:
                base = low
            decoded_at = perf_counter_ns()
            sampled = base.resize(fit, Image.Resampling.BICUBIC, box=bounds[restore])
            done = perf_counter_ns()
            if sampled.tobytes() != expected[restore]:
                raise ValueError('Timed branch did not reconstruct the true unpadded receiver pixels')
            timings[restore].append({'read_ns': received - begin, 'decode_ns': decoded_at - received,
                                     'sample_ns': done - decoded_at, 'total_ns': done - begin})
    return {'id': item['id'], 'parent': item['parent'], 'raw_encoded_bytes': raw_path.stat().st_size,
            'low_raster_already_in_ram_bytes': low.width * low.height * 3,
            'timings': {'cached_low': timings[False], 'load_raw': timings[True]}}


def summarize(rows):
    medians = {arm: np.array([[np.median([entry[phase] / 1e6 for entry in row['timings'][arm]])
                              for phase in ('read_ns', 'decode_ns', 'sample_ns', 'total_ns')] for row in rows])
               for arm in ('cached_low', 'load_raw')}
    names = ('read_ms', 'decode_ms', 'sample_ms', 'total_ms')
    by_arm = {arm: dict(zip(names, np.median(array, axis=0).tolist(), strict=True)) for arm, array in medians.items()}
    delta = medians['load_raw'][:, -1] - medians['cached_low'][:, -1]
    rng = np.random.default_rng(20261203)
    replicas = rng.choice(delta, (10000, len(delta)), replace=True)
    raw = np.array([row['raw_encoded_bytes'] for row in rows], dtype=np.int64)
    return {'n': len(rows), 'by_arm': by_arm, 'source_minus_cache_parent_median_ms': float(np.median(delta)),
            'source_minus_cache_parent_bootstrap_95': np.percentile(np.median(replicas, axis=1), [2.5, 97.5]).tolist(),
            'source_jpeg_parent_median_bytes': float(np.median(raw)), 'all_source_jpeg_bytes': int(raw.sum())}


def main(out):
    if out.exists():
        raise FileExistsError(out)
    evidence, dependencies = {}, set()
    for name, (entry, n) in old.COHORTS.items():
        folder = old.ROOT / entry
        digest = verify_freeze(folder)
        items = read(folder / 'manifest.json')['items']
        if len(items) != n or len({item['parent'] for item in items}) != n:
            raise ValueError('Expected every parent of a single common frozen panel')
        # Verification has already touched the files, so the observed runtime is explicitly warm-cache access.
        rows = [receipt(folder, item) for item in items]
        evidence[name] = {'input_freeze': digest, **summarize(rows), 'rows': rows}
        dependencies.update((folder / 'freeze.json', folder / 'manifest.json'))
    out.mkdir(exist_ok=False)
    report = out / 'report.json'
    save(report, {'scope': 'CPU acquisition boundary with entire actual low raster already in RAM, true box given, warm local storage, '
                  'four balanced repeats. Ends at sampled content. Neither network nor model inference is measured.',
                  'source_physical_storage_cold': False, 'actual_rerender_exact_on_all_requests': True,
                  'training': False, 'model_requests': 0, 'results': evidence})
    dependencies.update((report, Path(copy2(__file__, out / Path(__file__).name))))
    save(out / 'freeze.json', {'files': [pin(path) for path in sorted(dependencies)]})
    print(sha(out / 'freeze.json'), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=OUT)
    main(cli.parse_args().out.resolve())
