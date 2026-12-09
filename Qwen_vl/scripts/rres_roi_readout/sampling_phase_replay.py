"""Freeze low-grid optical forecasts separately from existing QA scoring."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re
from shutil import copy2
from time import perf_counter

import numpy as np
import PIL
from PIL import Image, ImageDraw

from scripts.rres_repair.common import read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2] / 'outputs/rres_roi_readout'
BASELINE = ROOT / 'cpu_low_crop_confidence_replay_20261202'
OUTPUT = ROOT / 'cpu_sampling_phase_source_policy_20261203'
COHORTS = {
    'TextVQA': ('cpu_operational_confirm_20261202', 160),
    'ST-VQA': ('cpu_stvqa_receiver_confirm_20261202', 64),
}
ARMS = ('context_lowcrop', 'context_sourcecrop')
PARENT = re.compile(rb'(?:STVQA_COCO_TRAIN_0*|COCO:train2014:0*|COCO_train2014_0*)([0-9]+)')
POLICIES = {'phase': ('low_phase_loss', False), 'height': ('height', True),
            'dual_source': ('receiver_boundary_loss', False)}


def file_entry(path):
    return {'path': str(path), 'sha256': sha(path)}


def freeze(folder, files):
    paths = sorted(set(files))
    save(folder / 'freeze.json', {'files': [file_entry(path) for path in paths]})
    return verify_freeze(folder)


def open_view(folder, view):
    path = folder / view['path']
    if sha(path) != view['sha256']:
        raise ValueError(f'Encoded image changed: {path}')
    with Image.open(path) as image:
        rgb = image.convert('RGB')
    if sha256(rgb.tobytes()).hexdigest() != view['rgb_sha256']:
        raise ValueError(f'Decoded image changed: {path}')
    return rgb


def project(polygon, origin, scale):
    coords = np.asarray(polygon, dtype=float).reshape(-1, 2)
    return [tuple(point) for point in (coords - origin) * scale]


def masked_luma(image, polygon):
    mask = Image.new('1', image.size)
    ImageDraw.Draw(mask).polygon(polygon, fill=1)
    return np.asarray(image.convert('L'), dtype=np.float64), np.asarray(mask, dtype=bool)


def thresholds(luma, mask):
    if mask.sum() < 8:
        return ()
    lo, hi = np.percentile(luma[mask], [10, 90])
    if hi - lo < 8:
        return ()
    return tuple(lo + (hi - lo) * q for q in (1 / 3, 1 / 2, 2 / 3))


def edges(luma, mask, cuts, axis):
    raster, valid = np.moveaxis(luma, axis, -1), np.moveaxis(mask, axis, -1)
    support = valid[..., :-1] & valid[..., 1:]
    return sum(int(((raster[..., :-1] >= threshold) != (raster[..., 1:] >= threshold))[support].sum())
               for threshold in cuts)


def phase_loss(luma, mask):
    cuts = thresholds(luma, mask)
    losses, original, shifted = [], [], []
    for axis in (0, 1):
        raster = np.moveaxis(luma, axis, -1)
        valid = np.moveaxis(mask, axis, -1)
        half = (raster[..., :-1] + raster[..., 1:]) / 2
        half_support = valid[..., :-1] & valid[..., 1:]
        common = half_support[..., :-1] & half_support[..., 1:]
        # Restrict all three transition counts to the same contiguous 3-pixel support.
        def restricted(a, b):
            return sum(int(((a >= cut) != (b >= cut))[common].sum()) for cut in cuts)
        base = (restricted(raster[..., :-2], raster[..., 1:-1])
                + restricted(raster[..., 1:-1], raster[..., 2:])) / 2
        mid = restricted(half[..., :-1], half[..., 1:])
        original.append(base)
        shifted.append(mid)
        losses.append(base - mid)
    total = sum(original)
    return (sum(losses) / total if total else None), original, shifted


def forecast_row(folder, item):
    uid = item['id']
    low, source = (item['arms'][arm] for arm in ARMS)
    if (low['views'][0] != source['views'][0] or low['grid_thw'] != source['grid_thw']
            or low['actual_visual_k'] != source['actual_visual_k'] or low['views'][1]['role'] != 'roi_from_context'
            or source['views'][1]['role'] != 'roi_from_original'):
        raise ValueError(f'Visually unmatched sources: {uid}')
    geometry = item['crop_status']
    fit = geometry['crop_fit_wh']
    x, y = geometry['crop_origin_xy']
    source_box = np.asarray(geometry['source_box'], dtype=float)
    context_box = np.asarray(geometry['context_box'], dtype=float)
    context = open_view(folder, low['views'][0])
    context_polygon = project(item['ocr_polygon_xy'], source_box[:2],
                              (context_box[2:] - context_box[:2]) / (source_box[2:] - source_box[:2]))
    context_polygon = [tuple(np.asarray(point) + context_box[:2]) for point in context_polygon]
    extent = (max(0, int(np.floor(min(p[0] for p in context_polygon)))),
              max(0, int(np.floor(min(p[1] for p in context_polygon)))),
              min(context.width, int(np.ceil(max(p[0] for p in context_polygon))) + 1),
              min(context.height, int(np.ceil(max(p[1] for p in context_polygon))) + 1))
    start = perf_counter()
    context_luma, context_mask = masked_luma(context.crop(extent),
                                            [(px - extent[0], py - extent[1]) for px, py in context_polygon])
    phase, original, shifted = phase_loss(context_luma, context_mask)
    phase_cpu_ms = 1000 * (perf_counter() - start)
    raw_path = folder / item['raw']['path']
    if sha(raw_path) != item['raw']['sha256']:
        raise ValueError(f'Original JPEG differs: {uid}')
    with Image.open(raw_path) as image:
        raw = image.convert('RGB')
    if list(raw.size) != item['raw']['wh']:
        raise ValueError(f'Original image dimensions differ: {uid}')
    polygon = project(item['ocr_polygon_xy'], source_box[:2], np.asarray(fit) / (source_box[2:] - source_box[:2]))
    low_view, source_view = (open_view(folder, spec['views'][1]) for spec in (low, source))
    low_fit, source_fit = [view.crop((x, y, x + fit[0], y + fit[1])) for view in (low_view, source_view)]
    low_render = context.resize(tuple(fit), Image.Resampling.BICUBIC, box=tuple(context_box))
    source_render = raw.resize(tuple(fit), Image.Resampling.BICUBIC, box=tuple(source_box))
    if low_render.tobytes() != low_fit.tobytes() or source_render.tobytes() != source_fit.tobytes():
        raise ValueError(f'Actual low or raw sampled pixels do not replay: {uid}')
    source_y, mask = masked_luma(source_fit, polygon)
    low_y, _ = masked_luma(low_fit, polygon)
    cuts = thresholds(source_y, mask)
    source_edges = sum(edges(source_y, mask, cuts, axis) for axis in (0, 1))
    low_edges = sum(edges(low_y, mask, cuts, axis) for axis in (0, 1))
    return {'id': uid, 'parent': item['parent'], 'height': item['glyph_height_native'],
            'actual_visual_k': low['actual_visual_k'], 'context_word_support_pixels': int(context_mask.sum()),
            'low_phase_loss': phase, 'low_original_edges_by_axis': original, 'low_shifted_edges_by_axis': shifted,
            'low_phase_feature_ms_after_context_decode': phase_cpu_ms, 'receiver_source_edges': source_edges,
            'receiver_low_edges': low_edges,
            'receiver_boundary_loss': (source_edges - low_edges) / source_edges if source_edges else None,
            'image_fingerprints': {'low_context': low['views'][0]['rgb_sha256'], 'low_roi': low['views'][1]['rgb_sha256'],
                                   'source_roi': source['views'][1]['rgb_sha256'], 'raw_file': item['raw']['sha256']}}


def ranking(rows, policy):
    name, ascending = POLICIES[policy]
    def key(row):
        score = row[name]
        return (score is None, 0 if score is None else score if ascending else -score, row['id'])
    return [row['id'] for row in sorted(rows, key=key)]


def predictions(output):
    files = []
    rows_by_dataset = {}
    for dataset, (slot, expected) in COHORTS.items():
        source = ROOT / slot
        original = verify_freeze(source)
        items = read(source / 'manifest.json')['items']
        if len(items) != expected or len({item['parent'] for item in items}) != expected:
            raise ValueError(f'Unexpected roster: {dataset}')
        rows = [forecast_row(source, item) for item in items]
        rows_by_dataset[dataset] = {'source_freeze_sha256': original, 'rows': rows,
                                    'rankings': {policy: ranking(rows, policy) for policy in POLICIES}}
        files.extend([source / 'manifest.json', source / 'freeze.json'])
    report = output / 'predictions.json'
    save(report, {'scope': 'Development. Forecasts generated without QA file reads in this process.',
                  'exact_unpadded_color_raster_rerender': True, 'model_requests': 0,
                  'numpy': np.__version__, 'pillow': PIL.__version__, 'datasets': rows_by_dataset})
    return files + [report]


def scan_holdout(output):
    reserve = ROOT / 'cpu_stroke_ring_fresh_supply_20261202'
    pool_file = reserve / 'unopened_reserve.json'
    pool = read(pool_file)
    pool_sha = verify_freeze(reserve)
    inventories = set()
    for pattern in ('cpu_stvqa_*', 'cpu_stroke*', 'cpu_source_lowfail*', 'cpu_rres*'):
        for folder in ROOT.glob(pattern):
            if not folder.is_dir() or folder.name.endswith('candidates_20261202'):
                continue
            if folder in (reserve, ROOT / 'cpu_stroke_stvqa_reserve_20261202'):
                continue
            for entry in ('manifest.json', 'private_index.json', 'private_download.json', 'window.json',
                          'physical_registry.json', 'physical_audit.json'):
                inventories.update(folder.rglob(entry))
    excluded = set()
    for path in sorted(inventories):
        excluded.update(int(uid) for uid in PARENT.findall(path.read_bytes()))
    caps = {'h06_09': 24, 'h09_12': 24, 'h12_24': 48}
    roster, counts = {}, {}
    for band, population in pool['ordered_candidates'].items():
        matched = [item for item in population if int(item['parent'].rsplit(':', 1)[-1]) not in excluded]
        counts[band] = {'archived_pool': len(population), 'recent_id_hits': len(population) - len(matched),
                        'remaining': len(matched), 'fixed_window_cap': caps[band]}
        roster[band] = matched[:caps[band]]
    path = output / 'holdout_route.json'
    save(path, {'scope': 'Prospective metadata window, before image bytes, blind review, and QA. Identity only pending physical checks.',
                'reserve_freeze_sha256': pool_sha, 'reserve_metadata': file_entry(pool_file), 'counts': counts,
                'ordered_candidates': roster, 'history_metadata_files': [file_entry(path) for path in sorted(inventories)],
                'new_images_opened': 0, 'holdout_qa_reads': 0, 'holdout_vlm_requests': 0})
    return [path, pool_file, reserve / 'freeze.json']


def summarize(rows, quota):
    result, selected = {}, {}
    for policy in {*POLICIES, 'low_confidence'}:
        ids = ([row['id'] for row in sorted(rows, key=lambda row: (-1 if row['low_mean_ctc'] is None else row['low_mean_ctc'], row['id']))]
               if policy == 'low_confidence' else ranking(rows, policy))
        chosen = selected[policy] = set(ids[:quota])
        values = [row['source_minus_low'] for row in rows if row['id'] in chosen]
        result[policy] = {'gain_pp_vs_low': 100 * sum(values) / len(rows), 'positive': sum(value > 0 for value in values),
                          'negative': sum(value < 0 for value in values), 'selected_ids': ids[:quota]}
    for policy in ('phase', 'dual_source'):
        lhs, rhs = selected[policy], selected['height']
        delta = [100 * row['source_minus_low'] * ((row['id'] in lhs) - (row['id'] in rhs)) for row in rows]
        rng = np.random.default_rng(20261203)
        # Paired parent bootstrap conditions on these fixed policy assignments and ranks.
        boot = rng.choice(np.asarray(delta), (10000, len(rows)), replace=True).mean(axis=1)
        result[policy].update(vs_height_pp=float(np.mean(delta)),
                              conditional_parent_bootstrap_95ci_pp=np.quantile(boot, [0.025, 0.975]).tolist())
    return result


def replay(output):
    predict = output / 'forecast'
    previous = verify_freeze(predict)
    forecasts = read(predict / 'predictions.json')['datasets']
    baseline_sha = verify_freeze(BASELINE)
    scored = read(BASELINE / 'report.json')['datasets']
    results = {}
    for dataset, forecast in forecasts.items():
        ledger = scored[dataset]
        joined = {row['id']: row for row in ledger['rows']}
        rows = forecast['rows']
        if {row['id'] for row in rows} != set(joined):
            raise ValueError(f'Roster mismatch: {dataset}')
        for row in rows:
            other = joined[row['id']]
            if (row['parent'], row['height']) != (other['parent'], other['height']):
                raise ValueError(f'Gold score row mismatch: {row["id"]}')
            row.update({key: other[key] for key in ('source_minus_low', 'low_mean_ctc')})
        policy_scores = summarize(rows, ledger['quota'])
        for policy, reference in (('height', 'small_native_word'), ('low_confidence', 'low_confidence')):
            expected = ledger['allocations'][reference]['gain_pp_over_all_low']
            if not np.isclose(policy_scores[policy]['gain_pp_vs_low'], expected):
                raise ValueError(f'Historical baseline failed to replay: {dataset}/{policy}')
        results[dataset] = {'score': ledger['metric'], 'n': len(rows), 'quota': ledger['quota'],
                            'uniform_expected_pp_vs_low': ledger['random_quota_expected_gain_pp_over_all_low'],
                            'all_source_pp_vs_low': ledger['all_source']['gain_pp_over_all_low'],
                            'missing_low_phase': sum(row['low_phase_loss'] is None for row in rows),
                            'phase_cpu_median_ms_after_context_decode': float(np.median([row['low_phase_feature_ms_after_context_decode'] for row in rows])),
                            'allocations': policy_scores, 'rows': rows}
    report = output / 'report.json'
    save(report, {'scope': 'Existing outcome-exposed matched QA. Replayed, no new training, OCR, or model requests.',
                  'forecast_freeze_sha256': previous, 'qa_score_receipt_sha256': baseline_sha,
                  'datasets': results})
    return freeze(output, [report, predict / 'freeze.json', BASELINE / 'freeze.json', BASELINE / 'report.json'])


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=OUTPUT)
    cli.add_argument('--stage', choices=('forecast', 'replay'), required=True)
    cli.add_argument('--protocol', type=Path)
    args = cli.parse_args()
    out = args.out.resolve()
    if args.stage == 'forecast':
        folder = out / 'forecast'
        folder.mkdir(parents=True, exist_ok=False)
        snapshot = folder / Path(__file__).name
        copy2(__file__, snapshot)
        protocol = folder / 'protocol.json'
        copy2(args.protocol, protocol)
        routed = scan_holdout(folder)
        print('forecast freeze', freeze(folder, [snapshot, protocol, *routed, *predictions(folder)]), flush=True)
    else:
        if sha(Path(__file__)) != sha(out / 'forecast' / Path(__file__).name):
            raise ValueError('Run replay with the frozen forecast source.')
        print('replay freeze', replay(out), flush=True)


if __name__ == '__main__':
    main()
