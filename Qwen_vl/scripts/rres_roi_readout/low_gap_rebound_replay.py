"""Evaluate native low-raster inter-stroke gap rebound as a source-acquisition forecast."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2
from time import perf_counter

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import low_crop_confidence_replay as baseline
from scripts.rres_roi_readout import sampling_phase_replay as geometry
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = geometry.ROOT
OUT = ROOT / 'cpu_low_gap_rebound_replay_20261203'
DOC = Path(__file__).resolve().parents[3] / 'docs/rres_roi_low_gap_rebound_20261203.md'
SOURCE_PINS = {
    'TextVQA': '126743c4f98171aa4a36cca3aa004752e93ee48ca67f61fd9a99931ff1b205c9',
    'ST-VQA': '2ce6921c67ac04599d45ecf169257414dac84b5df1148946b5be94d37c246d54',
}
QUOTA_PERCENT = 25
MIN_GAPS = 3
SEED = 90122026
PERMUTATIONS = 10000


def gap_rebound(luma, mask):
    if mask.sum() < 8:
        return None, [0, 0]
    lo, hi = np.percentile(luma[mask], [10, 90])
    contrast = hi - lo
    if contrast < 8:
        return None, [0, 0]
    scores, per_axis = [], []
    for axis in (0, 1):
        raster = np.moveaxis(luma, axis, -1)
        valid = np.moveaxis(mask, axis, -1)
        by_axis = []
        for size in (5, 6):
            if raster.shape[-1] < size:
                continue
            pixels = np.lib.stride_tricks.sliding_window_view(raster, size, axis=-1)
            support = np.lib.stride_tricks.sliding_window_view(valid, size, axis=-1).all(axis=-1)
            selected = pixels[support]
            for polarity in (1, -1):
                window = polarity * selected
                left, right = window[:, 1], window[:, -2]
                guard = np.minimum(window[:, 0] - left, window[:, -1] - right)
                middle = window[:, 2:-2].max(axis=-1)
                fit = (guard >= contrast / 6) & (middle >= np.minimum(left, right) - contrast / 20)
                gap = (middle[fit] - np.maximum(left[fit], right[fit])) / guard[fit]
                by_axis.extend(np.clip(gap, 0, 1).tolist())
        per_axis.append(len(by_axis))
        scores.extend(by_axis)
    return (float(np.quantile(scores, .25)) if len(scores) >= MIN_GAPS else None), per_axis


def project_context(folder, item):
    low, high = (item['arms'][label] for label in geometry.ARMS)
    if (low['views'][0] != high['views'][0] or low['grid_thw'] != high['grid_thw']
            or low['actual_visual_k'] != high['actual_visual_k'] or low['views'][1]['role'] != 'roi_from_context'):
        raise ValueError('Original source arm does not match low visual budget, context, or grid')
    ctx_view = low['views'][0]
    context = geometry.open_view(folder, ctx_view)
    status = item['crop_status']
    src, ctx = (np.asarray(status[key], dtype=float) for key in ('source_box', 'context_box'))
    points = np.asarray(item['ocr_polygon_xy'], dtype=float).reshape(-1, 2)
    projected = (points - src[:2]) * ((ctx[2:] - ctx[:2]) / (src[2:] - src[:2])) + ctx[:2]
    first = np.maximum(0, np.floor(projected.min(axis=0)).astype(int))
    last = np.minimum(context.size, np.ceil(projected.max(axis=0)).astype(int) + 1)
    extent = (*first, *last)
    if (last <= first).any():
        raise ValueError('Projected word has no native pixels')
    timestamp = perf_counter()
    luma, mask = geometry.masked_luma(context.crop(extent), [tuple(row) for row in projected - first])
    value, evidence = gap_rebound(luma, mask)
    return {'id': item['id'], 'parent': item['parent'], 'band': item['height_band'], 'height': item['glyph_height_native'],
            'actual_visual_k': low['actual_visual_k'], 'native_crop_wh': list(luma.shape[::-1]),
            'support_pixels': int(mask.sum()), 'gap_rebound': value, 'candidate_counts_by_axis': evidence,
            'feature_cpu_ms_after_context_decode': 1000 * (perf_counter() - timestamp)}, folder / ctx_view['path']


def freeze_forecast(out):
    folder = out / 'forecast'
    folder.mkdir(parents=True, exist_ok=False)
    assets, cohorts = set(), {}
    for name, (reference, n) in geometry.COHORTS.items():
        source = ROOT / reference
        manifest = source / 'manifest.json'
        freeze_path = source / 'freeze.json'
        digest = sha(freeze_path)
        if digest != SOURCE_PINS[name]:
            raise ValueError(f'Original development freeze changed: {name}')
        metadata = {row['path']: row['sha256'] for row in read(freeze_path)['files']}
        if sha(manifest) != metadata[str(manifest)]:
            raise ValueError(f'Original development manifest changed: {name}')
        items = read(manifest)['items']
        if len(items) != n or len({row['parent'] for row in items}) != n:
            raise ValueError(f'Expected one observation per prior parent in {name}')
        projected = [project_context(source, row) for row in items]
        cohorts[name] = {'source_freeze_sha256': digest, 'rows': [row for row, _ in projected]}
        assets.update((manifest, source / 'freeze.json', *(path for _, path in projected)))
    receipt = folder / 'predictions.json'
    save(receipt, {'scope': 'Already answered development population. Predictor reads only saved native context pixels and word geometry.',
                   'model_outcomes_read_for_prediction': False, 'source_images_opened_for_prediction': False,
                   'model_requests': 0, 'datasets': cohorts})
    assets.update((receipt, Path(copy2(__file__, folder / Path(__file__).name)), Path(copy2(DOC, folder / DOC.name))))
    save(folder / 'freeze.json', {'files': [pin(path) for path in sorted(assets)]})
    print(verify_freeze(folder), flush=True)


def rank_key(row, policy):
    height = row['height'], row['id']
    if policy == 'height':
        return height
    if policy == 'gap':
        value = row['gap_rebound']
        return (value is None, 0 if value is None else value, *height)
    if policy == 'half_grid':
        value = row['low_phase_loss']
        return (value is None, 0 if value is None else -value, *height)
    value = row['low_mean_ctc']
    return (-1 if value is None else value, row['id'])


def quota_slices(rows, stratified):
    by_band = defaultdict(list)
    for row in rows:
        by_band[row['band'] if stratified else 'all'].append(row)
    expected = {band: len(group) * QUOTA_PERCENT for band, group in by_band.items()}
    counts = Counter({band: n // 100 for band, n in expected.items()})
    extra = len(rows) * QUOTA_PERCENT // 100 - counts.total()
    priority = sorted(counts, key=lambda band: (-(expected[band] % 100), band))
    counts.update(priority[:extra])
    return by_band, counts


def conditional_audit(rows, chosen):
    # Keep low correctness and height-band mix fixed, and ask whether the raw outcome differs within that mix.
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['band'], row['low_score']].append(row)
    rng = np.random.default_rng(SEED)
    permuted = np.zeros(PERMUTATIONS)
    observed, strict_failures, recovered = 0.0, 0, 0
    for group in grouped.values():
        selection = np.array([row['id'] in chosen for row in group])
        low = np.array([row['low_score'] for row in group])
        source = np.array([row['source_score'] for row in group])
        observed += float((source - low)[selection].sum())
        strict_failures += int(np.sum((low < 1) & selection))
        recovered += int(np.sum((low < 1) & (source == 1) & selection))
        draws = rng.random((PERMUTATIONS, len(group))).argsort(1)
        permuted += (source[draws] - low)[:, selection].sum(1)
    return {'observed_minus_difficulty_matched_expectation_pp': 100 * (observed - float(permuted.mean())) / len(rows),
            'randomization_upper_tail': float((1 + (permuted >= observed - 1e-12).sum()) / (1 + PERMUTATIONS)),
            'selected_low_failures': strict_failures, 'selected_low_failures_solved_at_source': recovered}


def allocations(rows, stratified):
    groups, counts = quota_slices(rows, stratified)
    decisions = {}
    for policy in ('gap', 'height', 'ocr_confidence', 'half_grid'):
        chosen = {x['id'] for key, group in groups.items()
                  for x in sorted(group, key=lambda row: rank_key(row, policy))[:counts[key]]}
        decisions[policy] = {**baseline.allocation(rows, chosen), 'selected': sorted(chosen)}
        if stratified:
            decisions[policy]['conditional_difficulty'] = conditional_audit(rows, chosen)
    gap = decisions['gap']['gain_pp_over_all_low']
    return {'band_quotas': dict(counts), 'policies': decisions,
            'gap_delta_over_baseline_pp': {name: gap - entry['gain_pp_over_all_low'] for name, entry in decisions.items()
                                          if name != 'gap'}}


def score(out):
    forecast = out / 'forecast'
    freeze = verify_freeze(forecast)
    if (forecast / Path(__file__).name).read_bytes() != Path(__file__).read_bytes():
        raise ValueError('Use the frozen forecast implementation for historical replay')
    scored = read(baseline.OUTPUT / 'cpu_low_crop_confidence_replay_20261202/report.json')['datasets']
    half_path = geometry.OUTPUT / 'forecast/predictions.json'
    phase = read(half_path)['datasets']
    assets, result = {forecast / 'freeze.json', half_path}, {}
    configs = {entry[0]: entry for entry in baseline.CONFIGS}
    for name, cohort in read(forecast / 'predictions.json')['datasets'].items():
        _, _, _, old, metric, low_arm, source_arm = configs[name]
        score_path = ROOT / old / 'analysis/report.json'
        assets.add(score_path)
        quality = {row['id']: row for row in read(score_path)['quality']['rows']}
        prior = {row['id']: row for row in scored[name]['rows']}
        phases = {row['id']: row for row in phase[name]['rows']}
        rows = cohort['rows']
        if {row['id'] for row in rows} != set(prior) or set(prior) != set(quality) or set(prior) != set(phases):
            raise ValueError('Prior exact matched cohorts changed')
        for row in rows:
            key = row['id']
            q, p = quality[key], prior[key]
            low, raw = (q[metric][arm] for arm in (low_arm, source_arm))
            if (q['parent'] != row['parent'] or p['height'] != row['height'] or raw - low != p['source_minus_low']
                    or q['visual_k'][low_arm] != q['visual_k'][source_arm]):
                raise ValueError('Paired outcome or budget mismatch')
            row.update({'low_score': low, 'source_score': raw, 'source_minus_low': raw - low,
                        'low_mean_ctc': p['low_mean_ctc'], 'low_phase_loss': phases[key]['low_phase_loss']})
        result[name] = {'n': len(rows), 'metric': metric, 'same_band_quota': allocations(rows, True),
                        'any_parent_quota': allocations(rows, False), 'gap_unavailable': sum(row['gap_rebound'] is None for row in rows),
                        'cpu_feature_median_ms': float(np.median([row['feature_cpu_ms_after_context_decode'] for row in rows])), 'rows': rows}
    passed = all(all(entry['same_band_quota']['gap_delta_over_baseline_pp'][name] > 0
                     for name in ('height', 'ocr_confidence')) for entry in result.values())
    output = out / 'report.json'
    if output.exists():
        raise FileExistsError(output)
    save(output, {'scope': 'Retrospective development replay from matched results. No new model requests.',
                  'forecast_freeze': freeze, 'passed_cross_domain_expansion_gate': passed,
                  'holdout_opened': False, 'datasets': result})
    assets.update((output, baseline.OUTPUT / 'cpu_low_crop_confidence_replay_20261202/report.json'))
    save(out / 'freeze.json', {'files': [pin(path) for path in sorted(assets)]})
    print(verify_freeze(out), passed, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('forecast', 'score'))
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    (freeze_forecast if args.stage == 'forecast' else score)(args.out.resolve())
