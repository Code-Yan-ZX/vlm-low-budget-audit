"""Strict CPU closeout of the registered oracle-crop diagnostic.

No model, CUDA context, writable SQLite connection, or benchmark package
initializer is used. ``analyze(run)`` requires every registered QA/timing key;
gates, warmups and other journal kinds do not enter the comparison.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import statistics

import numpy as np

ARMS = ('rres', 'crop_lr', 'crop_hr', 'uniform')
PAIRS = (('crop_lr', 'crop_hr'), ('rres', 'crop_lr'), ('rres', 'crop_hr'),
         ('rres', 'uniform'), ('uniform', 'crop_lr'), ('uniform', 'crop_hr'))
SEED, BOOTSTRAPS = 20261120, 2000


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Missing/nonfinite measurement: ' + name)
    if value < 0 or (positive and value <= 0):
        raise ValueError('Invalid measurement: ' + name)
    return float(value)


def _expected_tokens(item, payload, arm):
    """Recognize explicit total-token fields; never invent an expected budget."""
    candidates = [(payload, 'expected_visual_tokens'), (payload, 'expected_total_visual_tokens')]
    roi = payload.get('roi')
    if isinstance(roi, dict):
        candidates += [(roi, 'expected_visual_tokens'), (roi, 'expected_total_visual_tokens')]
    candidates += [(item, 'expected_visual_tokens'), (item, 'expected_tokens'), (item, 'token_budgets')]
    values = []
    for source, key in candidates:
        value = source.get(key)
        if isinstance(value, dict):
            value = value.get(arm)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            values.append(value)
    if len(set(values)) > 1:
        raise ValueError('Conflicting registered expected token totals')
    return values[0] if values else None


def _validate(item, arm, kind, payload):
    for key, expected in [('id', item['id']), ('dataset', item['dataset']),
                          ('parent', item['parent']), ('arm', arm)]:
        if key in payload and payload[key] != expected:
            raise ValueError('Payload identity mismatch: ' + key)
    if payload.get('status') != 'complete' or any(payload.get(k) for k in
            ('error', 'failed', 'budget_interrupted', 'deadline_exceeded_on_return')):
        raise ValueError('Unfinished or failed qualified generation')
    integrity = payload.get('runtime_integrity')
    if not isinstance(integrity, dict) or not integrity or not all(integrity.values()):
        raise ValueError('Native runtime integrity did not pass')
    forced, cap = kind == 'timing', 16 if kind == 'timing' else 2048
    if payload.get('force_length') is not forced:
        raise ValueError('Natural/fixed generation contract mismatch')
    generated = payload.get('generated_tokens')
    if isinstance(generated, bool) or not isinstance(generated, int) or not 1 <= generated <= cap:
        raise ValueError('Invalid generated length')
    if forced and generated != 16:
        raise ValueError('Fixed16 request did not return16 tokens')
    if not isinstance(payload.get('text'), str):
        raise ValueError('Decoded answer must be a string')
    ids = payload.get('output_token_ids')
    if ids is not None and (not isinstance(ids, list) or len(ids) != generated):
        raise ValueError('Output token IDs disagree with generated length')
    elapsed = _number(payload.get('elapsed_ms'), 'elapsed_ms', positive=True)
    first = _number(payload.get('first_token_seconds'), 'first_token_seconds') * 1000
    if first > elapsed + 1.:
        raise ValueError('First-token boundary exceeds request wall time')
    if forced:
        resource = payload.get('resource') or {}
        if payload.get('resource_competed') or resource.get('resource_competed'):
            raise ValueError('Qualified timing contains sampled compute competition')
        if payload.get('timing_eligible') is False:
            raise ValueError('Timing explicitly marked ineligible')
    initial, actual = payload.get('initial_visual_tokens'), payload.get('actual_keep_tokens')
    if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in (initial, actual)):
        raise ValueError('Missing actual visual-token counts')
    if initial != actual:
        raise ValueError('Keep-all crop diagnostic silently pruned visual tokens')
    if payload.get('geometry_matches') is False:
        raise ValueError('Actual geometry failed the registered input contract')
    grid = payload.get('image_grid_thw')
    if not isinstance(grid, list) or not grid:
        raise ValueError('Missing actual image grid')
    if any(not isinstance(g, list) or len(g) != 3 or any(
            isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in g) for g in grid):
        raise ValueError('Invalid actual image grid')
    # All arms use frozen Qwen2.5 spatial_merge_size=2.
    if any(g[1] % 2 or g[2] % 2 for g in grid) or sum(math.prod(g) // 4 for g in grid) != actual:
        raise ValueError('Grid and actual visual-token totals disagree')
    expected = _expected_tokens(item, payload, arm)
    if expected is not None and expected != actual:
        raise ValueError('Registered and actual token budgets disagree')
    return {'expected_visual_tokens': expected, 'initial_visual_tokens': initial,
            'actual_visual_tokens': actual, 'image_grid_thw': grid,
            'expected_image_wh': payload.get('expected_image_wh'),
            'actual_image_wh': [[g[2] * 14, g[1] * 14] for g in grid],
            'roi': payload.get('roi', item.get('roi', item.get('roi_xyxy_norm'))),
            'geometry': payload.get('geometry', item.get('geometry'))}


def _paired_quality(selected, scores, reference, candidate):
    grouped, repairs, harms = defaultdict(lambda: [0., 0]), 0, 0
    for item in selected:
        delta = scores[item['id']][candidate] - scores[item['id']][reference]
        grouped[item['parent']][0] += delta
        grouped[item['parent']][1] += 1
        repairs += delta > 1e-12
        harms += delta < -1e-12
    sums, counts = np.asarray(list(grouped.values()), dtype=float).T
    rng, boot = np.random.default_rng(SEED), []
    for _ in range(BOOTSTRAPS // 100):
        idx = rng.integers(0, len(counts), size=(100, len(counts)))
        boot.extend((sums[idx].sum(axis=1) / counts[idx].sum(axis=1) * 100).tolist())
    return {'candidate': candidate, 'reference': reference,
            'difference_pp': float(sums.sum() / counts.sum() * 100),
            'paired_parent_bootstrap_95ci_pp': np.quantile(boot, [.025, .975]).tolist(),
            'questions': len(selected), 'parents': len(grouped), 'improvements': repairs,
            'harms': harms, 'ties': len(selected) - repairs - harms,
            'bootstrap_replicates': BOOTSTRAPS, 'multiplicity_adjusted': False}


def _quality_group(selected, scores):
    return {'questions': len(selected), 'parents': len({x['parent'] for x in selected}),
            'score_percent': {a: statistics.mean(scores[x['id']][a] for x in selected) * 100 for a in ARMS},
            'paired': {c + '_minus_' + r: _paired_quality(selected, scores, r, c) for r, c in PAIRS}}


def _cost_group(selected, item_timing):
    """Repeat median per question, then question medians per parent, then panel."""
    parents = defaultdict(list)
    for item in selected:
        parents[item['parent']].append(item)
    per_parent = {}
    for parent, group in parents.items():
        per_parent[parent] = {a: {field: statistics.median(item_timing[x['id']][a][field] for x in group)
            for field in ('elapsed_ms', 'first_token_ms')} for a in ARMS}
    arms = {a: {field + '_parent_median': statistics.median(p[a][field] for p in per_parent.values())
                for field in ('elapsed_ms', 'first_token_ms')} for a in ARMS}
    paired = {}
    for r, c in PAIRS:
        fields = {}
        for field in ('elapsed_ms', 'first_token_ms'):
            deltas = [p[c][field] - p[r][field] for p in per_parent.values()]
            ratios = [p[c][field] / p[r][field] for p in per_parent.values() if p[r][field] > 0]
            fields[field] = {'paired_parent_median_difference_ms': statistics.median(deltas),
                            'paired_parent_median_ratio': statistics.median(ratios) if ratios else None}
        paired[c + '_minus_' + r] = fields
    uniform = {}
    for crop in ('crop_lr', 'crop_hr'):
        fields = {}
        for field in ('elapsed_ms', 'first_token_ms'):
            denominator = arms[crop][field + '_parent_median']
            ratio = arms['uniform'][field + '_parent_median'] / denominator if denominator > 0 else None
            ratios = [p['uniform'][field] / p[crop][field] for p in per_parent.values() if p[crop][field] > 0]
            fields[field] = {'uniform_over_crop_ratio_of_parent_medians': ratio,
                'observed_within_10_percent': ratio is not None and .9 <= ratio <= 1.1,
                'parents_within_10_percent': sum(.9 <= value <= 1.1 for value in ratios),
                'parents_measured': len(ratios), 'all_parents_within_10_percent': bool(ratios) and all(.9 <= value <= 1.1 for value in ratios)}
        uniform[crop] = fields
    return {'questions': len(selected), 'parents': len(parents), 'arms': arms, 'paired': paired,
            'uniform_observed_cost_match': uniform, 'per_parent': per_parent}


def analyze(run):
    """Validate complete registered keys, score native answers, save and return."""
    from scripts.hawk_full.analyze_full import OfficialMetrics

    run = Path(run).resolve()
    panel = _read(run / 'panel.json')
    items = panel['items']
    item_map = {x['id']: x for x in items}
    if not items or len(item_map) != len(items) or tuple(panel['arms']) != ARMS:
        raise ValueError('Invalid/duplicate panel identities or registered arms')
    if panel.get('timing_repeats') != 3:
        raise ValueError('Exactly three registered timing repeats required')
    timing_ids = panel['timing_ids']
    if not timing_ids or len(set(timing_ids)) != len(timing_ids) or not set(timing_ids) <= set(item_map):
        raise ValueError('Invalid registered timing roster')
    for item in items:
        if not all(isinstance(item.get(k), str) and item[k] for k in ('id', 'dataset', 'parent', 'role')):
            raise ValueError('Missing panel dataset/parent/role identity')
    expected = {('qa', x['id'], a, 2048, 0) for x in items for a in ARMS}
    expected |= {('timing', identity, a, 16, repeat) for identity in timing_ids for a in ARMS for repeat in range(3)}
    records, ignored = {}, Counter()
    db_path = run / 'results.sqlite'
    connection = sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True)
    connection.execute('PRAGMA query_only=ON')
    connection.execute('BEGIN')  # Read WAL consistently without checkpointing the live journal.
    try:
        for kind, identity, dataset, parent, arm, cap, repeat, body in connection.execute(
                'SELECT kind,id,dataset,parent,arm,cap,repeat,payload_json FROM records'):
            if kind not in ('qa', 'timing'):
                ignored[kind] += 1
                continue
            key = kind, identity, arm, cap, repeat
            if key in records:
                raise ValueError('Duplicate registered result key: ' + repr(key))
            if identity not in item_map or (dataset, parent) != (item_map[identity]['dataset'], item_map[identity]['parent']):
                raise ValueError('Result dataset/parent does not match frozen panel')
            records[key] = json.loads(body)
        tables = {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        attempts = dict(connection.execute('SELECT status,count(*) FROM attempts GROUP BY status')) if 'attempts' in tables else None
    finally:
        connection.close()
    missing, unexpected = expected - set(records), set(records) - expected
    counts = {'expected_qa': len(items) * len(ARMS), 'actual_qa': sum(k[0] == 'qa' for k in records),
              'expected_timing': len(timing_ids) * len(ARMS) * 3, 'actual_timing': sum(k[0] == 'timing' for k in records),
              'missing_keys': [list(k) for k in sorted(missing)], 'unexpected_keys': [list(k) for k in sorted(unexpected)],
              'ignored_other_kinds': dict(ignored), 'attempts_by_status': attempts}
    _save(run / 'analysis/integrity.json', counts)
    if missing or unexpected:
        raise ValueError('Registered closeout incomplete or contains unexpected QA/timing keys; see analysis/integrity.json')
    token_rows = []
    for (kind, identity, arm, cap, repeat), payload in records.items():
        token = _validate(item_map[identity], arm, kind, payload)
        token_rows.append({'kind': kind, 'id': identity, 'arm': arm, 'cap': cap, 'repeat': repeat, **token})
    for identity in item_map:
        lr, hr = (records['qa', identity, a, 2048, 0] for a in ('crop_lr', 'crop_hr'))
        if lr['image_grid_thw'] != hr['image_grid_thw'] or lr['actual_keep_tokens'] != hr['actual_keep_tokens']:
            raise ValueError('Primary crop pair does not have identical actual grid/token budgets')
        for field in ('input_ids_sha256', 'rendered_prompt', 'expected_image_wh', 'geometry'):
            if field in lr or field in hr:
                if lr.get(field) != hr.get(field):
                    raise ValueError('Primary crop pair changed input contract: ' + field)
    for identity in timing_ids:
        for arm in ARMS:
            reference = records['qa', identity, arm, 2048, 0]
            for repeat in range(3):
                timed = records['timing', identity, arm, 16, repeat]
                if timed['image_grid_thw'] != reference['image_grid_thw']:
                    raise ValueError('Natural and fixed16 input grids differ')
        for repeat in range(3):
            lr, hr = (records['timing', identity, a, 16, repeat] for a in ('crop_lr', 'crop_hr'))
            for field in ('input_ids_sha256', 'rendered_prompt', 'expected_image_wh', 'geometry'):
                if field in lr or field in hr:
                    if lr.get(field) != hr.get(field):
                        raise ValueError('Timed crop pair changed input contract: ' + field)
    targets = _read(run / 'targets_private.json')['targets']
    if not set(item_map) <= set(targets):
        raise ValueError('Missing frozen native targets')
    metrics = OfficialMetrics()
    scores, scored_rows = defaultdict(dict), []
    for item in items:
        for arm in ARMS:
            payload = records['qa', item['id'], arm, 2048, 0]
            result = metrics.score(item['dataset'], payload['text'], targets[item['id']])
            scores[item['id']][arm] = result['raw_score']
            scored_rows.append({'id': item['id'], 'dataset': item['dataset'], 'parent': item['parent'],
                'role': item['role'], 'arm': arm, 'text': payload['text'], **result})
    quality, natural = {}, {}
    for dataset in sorted({x['dataset'] for x in items}):
        selected = [x for x in items if x['dataset'] == dataset]
        quality[dataset] = _quality_group(selected, scores)
        quality[dataset]['by_role'] = {role: _quality_group([x for x in selected if x['role'] == role], scores)
                                     for role in sorted({x['role'] for x in selected})}
        natural[dataset] = {}
        for arm in ARMS:
            values = [records['qa', x['id'], arm, 2048, 0] for x in selected]
            natural[dataset][arm] = {'requests': len(values),
                'mean_generated_tokens': statistics.mean(x['generated_tokens'] for x in values),
                'empty_answers': sum(not x['text'].strip() for x in values),
                'truncated_answers': sum(bool(x.get('truncated')) for x in values),
                'request_ms_median': statistics.median(x['elapsed_ms'] for x in values),
                'first_token_ms_median': statistics.median(x['first_token_seconds'] * 1000 for x in values),
                'interpretation': 'Natural output length; descriptive, separate from fixed16.'}
    item_timing = {}
    for identity in timing_ids:
        item_timing[identity] = {}
        for arm in ARMS:
            values = [records['timing', identity, arm, 16, repeat] for repeat in range(3)]
            item_timing[identity][arm] = {
                'elapsed_ms': statistics.median(x['elapsed_ms'] for x in values),
                'first_token_ms': statistics.median(x['first_token_seconds'] * 1000 for x in values),
                'actual_tokens': values[0]['actual_keep_tokens'], 'repeats': 3,
                'max_peak_allocated_bytes': max((x.get('peak_allocated_bytes', 0) for x in values), default=0)}
    timed_items = [item_map[x] for x in timing_ids]
    costs = {'all_panel': _cost_group(timed_items, item_timing), 'by_dataset': {}}
    for dataset in sorted({x['dataset'] for x in timed_items}):
        selected = [x for x in timed_items if x['dataset'] == dataset]
        costs['by_dataset'][dataset] = _cost_group(selected, item_timing)
        costs['by_dataset'][dataset]['by_role'] = {role: _cost_group([x for x in selected if x['role'] == role], item_timing)
                                                  for role in sorted({x['role'] for x in selected})}
    limitations = [
        'Oracle, outcome-selected regions from already explored public data; no independent confirmation, learned ROI, deployment selector or novelty claim.',
        'Original crop versus actual-low-RGB crop is the primary contrast; shared full-image context and source/ROI construction require the separate runtime gates.',
        'Matching source crop grids controls tokens, not available source detail. Expected and actual token fields are reported separately; absent expected totals remain unknown.',
        'Uniform cost matching is measured, not assumed: fixed16 and first-token ratios plus per-parent variability are reported, using an observed ±10% rule.',
        'Native scores retain annotation, numeric-format and alias limitations; TextVQA gains/harms include fractional consensus-score changes.',
        'Small selected panels/roles and paired bootstrap intervals do not establish population effects, causality or statistical robustness; intervals are unadjusted.',
        'No cross-task quality macro average. Timing pools are cost summaries only, not a shared accuracy metric or full benchmark throughput.',
        'Three repeats are aggregated per question before parent-image aggregation. Sampling cannot rule out competition between observations; arm/block clock drift may remain.',
        'Natural cap2048 truncations stay in the quality denominator; natural latency depends on answer length. Failed/extra attempts are separate from qualified records.']
    token_summary = {}
    for dataset in quality:
        token_summary[dataset] = {}
        for arm in ARMS:
            selected = [x for x in token_rows if x['kind'] == 'qa' and x['arm'] == arm
                        and item_map[x['id']]['dataset'] == dataset]
            expected_values = [x['expected_visual_tokens'] for x in selected if x['expected_visual_tokens'] is not None]
            actual_values = [x['actual_visual_tokens'] for x in selected]
            token_summary[dataset][arm] = {
                'questions': len(selected), 'unknown_expected': len(selected) - len(expected_values),
                'expected_min': min(expected_values) if expected_values else None,
                'expected_max': max(expected_values) if expected_values else None,
                'actual_min': min(actual_values), 'actual_max': max(actual_values)}
    result = {'complete': True, 'counts': counts, 'arms': list(ARMS), 'primary': 'crop_hr_minus_crop_lr',
        'quality_by_dataset': quality, 'natural_costs': natural, 'fixed16_costs': costs,
        'timing_per_item_repeat_medians': item_timing, 'tokens': token_rows,
        'token_summary_by_dataset_arm': token_summary,
        'unknown_expected_token_rows': sum(x['expected_visual_tokens'] is None for x in token_rows),
        'metrics': metrics.metadata, 'panel_selection': {k: v for k, v in panel.items() if k != 'items'},
        'source_sha256': {str(p): _sha(p) for p in (run / 'panel.json', run / 'targets_private.json', Path(__file__))},
        'limitations': limitations}
    _save(run / 'analysis/report.json', result)
    _save(run / 'analysis/scores.json', scored_rows)
    lines = ['# Same-region crop diagnostic', '',
        f'Complete: {counts["actual_qa"]}/{counts["expected_qa"]} QA; {counts["actual_timing"]}/{counts["expected_timing"]} fixed16 timing records.', '',
        '| Dataset | n | R-res % | Low-RGB crop % | Original crop % | Uniform % | HR−LR pp (95% parent CI) | Gain / harm |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |']
    for dataset, q in quality.items():
        primary = q['paired']['crop_hr_minus_crop_lr']
        lo, hi = primary['paired_parent_bootstrap_95ci_pp']
        values = ' | '.join(f'{q["score_percent"][a]:.3f}' for a in ARMS)
        lines.append(f'| {dataset} | {q["questions"]} | {values} | {primary["difference_pp"]:+.3f} [{lo:+.3f}, {hi:+.3f}] | {primary["improvements"]} / {primary["harms"]} |')
    lines += ['', '| Timing dataset | Arm | Fixed16 ms | First token ms |', '| --- | --- | ---: | ---: |']
    for dataset, c in costs['by_dataset'].items():
        for arm, values in c['arms'].items():
            lines.append(f'| {dataset} | {arm} | {values["elapsed_ms_parent_median"]:.2f} | {values["first_token_ms_parent_median"]:.2f} |')
    lines += ['', 'Uniform observed latency matching across the timed panel:', '',
              '| Compared crop | Fixed16 uniform/crop | Within ±10% | First-token uniform/crop | Within ±10% |',
              '| --- | ---: | --- | ---: | --- |']
    for crop, fields in costs['all_panel']['uniform_observed_cost_match'].items():
        elapsed, first = fields['elapsed_ms'], fields['first_token_ms']
        er, fr = elapsed['uniform_over_crop_ratio_of_parent_medians'], first['uniform_over_crop_ratio_of_parent_medians']
        ef, ff = f'{er:.3f}' if er is not None else 'unmeasured', f'{fr:.3f}' if fr is not None else 'unmeasured'
        lines.append(f'| {crop} | {ef} | {elapsed["observed_within_10_percent"]} | {ff} | {first["observed_within_10_percent"]} |')
    lines += ['', f'Expected-token total absent on {result["unknown_expected_token_rows"]} records; actual grids/counts are retained in report.json.',
              'Per-item native scores, every dataset/role contrast, paired timing and expected/actual token records are in the JSON files.', '']
    lines += ['| Dataset | Arm | Expected total token range | Actual total token range |',
              '| --- | --- | --- | --- |']
    for dataset, arms in token_summary.items():
        for arm, values in arms.items():
            expected_range = ('unknown' if values['expected_min'] is None else
                              f'{values["expected_min"]}–{values["expected_max"]}')
            lines.append(f'| {dataset} | {arm} | {expected_range} | {values["actual_min"]}–{values["actual_max"]} |')
    lines.append('')
    lines += ['- ' + text for text in limitations]
    (run / 'analysis/report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    analyze(parser.parse_args().run)
