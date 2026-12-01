"""CPU native scoring; cluster-paired differences and complete request costs."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sqlite3
import statistics

import numpy as np

from .common import ARMS, COUNTS, DEFAULT_RUN, OLD_RUN, SEED, read, save


def paired_interval(rows, reference, candidate, seed=SEED):
    grouped = defaultdict(lambda: [0., 0])
    repairs = breaks = 0
    for item, scores in rows:
        if reference not in scores or candidate not in scores:
            continue
        delta = scores[candidate] - scores[reference]
        grouped[item['parent']][0] += delta
        grouped[item['parent']][1] += 1
        repairs += int(delta > 0)
        breaks += int(delta < 0)
    if not grouped:
        return None
    sums, counts = np.array(list(grouped.values()), dtype=float).T
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(20):
        indices = rng.integers(0, len(counts), size=(100, len(counts)))
        samples.extend((sums[indices].sum(axis=1) / counts[indices].sum(axis=1) * 100).tolist())
    return {'difference_pp': float(sums.sum() / counts.sum() * 100),
            'paired_parent_bootstrap_95ci_pp': np.quantile(samples, [.025, .975]).tolist(),
            'parents': len(grouped), 'questions': int(counts.sum()),
            'score_improved_questions': repairs, 'score_harmed_questions': breaks,
            'bootstrap_repeats': 2000, 'multiplicity_adjusted': False}


def read_records(path, arms=None):
    import json
    path = Path(path)
    if not path.exists():
        return []
    connection = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    try:
        values = []
        for kind, identity, arm, cap, repeat, body in connection.execute(
                'SELECT kind,id,arm,cap,repeat,payload_json FROM records'):
            if arms is None or arm in arms:
                values.append((kind, identity, arm, cap, repeat, json.loads(body)))
        return values
    finally:
        connection.close()


def analyze(run=DEFAULT_RUN):
    from scripts.hawk_full.analyze_full import OfficialMetrics
    run = Path(run)
    manifest = read(run / 'data/manifest.json')['items']
    items = {item['id']: item for item in manifest}
    # Evaluation targets are first opened here, after inference, never by training.
    targets = read(run / 'data/targets_private.json')['targets']
    metrics = OfficialMetrics()
    records = read_records(run / 'results.sqlite')
    scores, timing, natural = defaultdict(dict), defaultdict(list), defaultdict(list)
    score_rows = []
    for kind, identity, arm, cap, repeat, payload in records:
        if kind == 'qa':
            item = items[identity]
            result = metrics.score(item['dataset'], payload['text'], targets[identity])
            scores[identity][arm] = result['raw_score']
            natural[(item['dataset'], arm)].append(payload)
            score_rows.append({'id': identity, 'dataset': item['dataset'], 'parent': item['parent'],
                               'arm': arm, **result})
        elif kind == 'timing':
            timing[(items[identity]['dataset'], arm, cap)].append(payload)
    quality = {}
    differences = {}
    for dataset, expected in COUNTS.items():
        rows = [(item, scores[item['id']]) for item in manifest if item['dataset'] == dataset]
        quality[dataset] = {}
        for arm in ARMS:
            values = [s[arm] for _, s in rows if arm in s]
            quality[dataset][arm] = {'completed': len(values), 'expected': expected,
                       'complete': len(values) == expected,
                       'score_percent': float(np.mean(values) * 100) if len(values) == expected else None}
        differences[dataset] = {}
        for reference, candidate in [('rres20', arm) for arm in ARMS[1:]] + [
                ('qk_random', 'qk_targeted'), ('frequency_lf', 'frequency_hf')]:
            if quality[dataset][reference]['complete'] and quality[dataset][candidate]['complete']:
                differences[dataset][candidate + '_minus_' + reference] = paired_interval(rows, reference, candidate)
    costs = {}
    for (dataset, arm, cap), payloads in timing.items():
        parents = defaultdict(list)
        for payload in payloads:
            parents[payload['parent']].append(payload)
        per_parent = [statistics.median(x['elapsed_ms'] for x in entries) for entries in parents.values()]
        first = [statistics.median(x['first_token_seconds'] * 1000 for x in entries) for entries in parents.values()]
        costs.setdefault(dataset, {}).setdefault(arm, {})[str(cap)] = {
            'completed': len(payloads), 'expected': 24, 'parents': len(parents),
            'complete': len(payloads) == 24 and len(parents) == 8,
            'elapsed_ms_parent_median': statistics.median(per_parent),
            'first_token_ms_parent_median': statistics.median(first),
            'max_peak_allocated_bytes': max(x['peak_allocated_bytes'] for x in payloads)}
    natural_costs = {}
    for (dataset, arm), payloads in natural.items():
        natural_costs.setdefault(dataset, {})[arm] = {
            'requests': len(payloads), 'total_request_seconds': sum(x['elapsed_seconds'] for x in payloads),
            'median_ms': statistics.median(x['elapsed_ms'] for x in payloads),
            'mean_generated_tokens': statistics.mean(x['generated_tokens'] for x in payloads),
            'truncated_count': sum(bool(x.get('truncated')) for x in payloads),
            'interpretation': 'natural output length; reported separately from fixed-length latency'}
    # Historical Full/HAWK are labelled cross-run references, never new arms.
    historical = defaultdict(lambda: defaultdict(list))
    baseline_identity = {'compared': 0, 'different_output_ids': 0}
    current_baseline = {identity: p for kind, identity, arm, cap, rep, p in records if kind == 'qa' and arm == 'rres20'}
    for kind, identity, arm, cap, repeat, payload in read_records(OLD_RUN / 'results.sqlite', {'full', 'hawk20', 'rres20'}):
        if kind != 'qa' or identity not in items:
            continue
        item = items[identity]
        if payload.get('prompt') != item['prompt'] or payload.get('image_path') != item['image_path']:
            raise ValueError('Historical reference input differs from frozen roster')
        historical[item['dataset']][arm].append(metrics.score(item['dataset'], payload['text'], targets[identity])['raw_score'])
        if arm == 'rres20' and identity in current_baseline:
            baseline_identity['compared'] += 1
            baseline_identity['different_output_ids'] += int(payload['output_token_ids'] != current_baseline[identity]['output_token_ids'])
    history = {dataset: {arm: {'completed': len(values), 'expected': COUNTS[dataset],
                    'score_percent': float(np.mean(values)*100) if len(values) == COUNTS[dataset] else None}
                  for arm, values in entries.items()} for dataset, entries in historical.items()}
    experiment_db = sqlite3.connect(f'file:{run / "results.sqlite"}?mode=ro', uri=True)
    try:
        attempts = dict(experiment_db.execute('SELECT status,COUNT(*) FROM attempts GROUP BY status').fetchall())
    finally:
        experiment_db.close()
    trained_path = run / 'training/trained_freeze.json'
    trained = read(trained_path) if trained_path.exists() else {}
    result = {'quality': quality, 'paired_differences': differences, 'fixed_length_costs': costs,
              'natural_costs': natural_costs, 'historical_cross_run_reference': history,
              'baseline_output_identity_against_historical': baseline_identity,
              'training': trained, 'generation_attempts_by_status': attempts,
              'completed_training_job_wall_seconds': sum(x.get('elapsed_seconds', 0) for x in trained.values()),
              'metrics': metrics.metadata,
              'limitations': ['Single training seed; full public benchmarks were previously observed.',
                'Calibration uses TRAIN gold answers offline; deployment receives only source image and question.',
                'HF input uses original-image high-frequency information; no same-low-pixel claim.',
                'Fixed latency panel: eight parent images per task, three repeats, single GPU, not benchmark throughput.',
                'Arms timed in separate time blocks; repeated measurements do not remove cross-block clock drift.',
                'Natural request sums cover qualified returns only; attempts and training are separately accounted.',
                'Historical Full/HAWK were executed separately under the same frozen inference recipe.',
                'Bootstrap is paired by parent, unadjusted for multiple comparisons; no automatic novelty/SOTA conclusion.']}
    save(run / 'analysis/report.json', result)
    save(run / 'analysis/scores.json', score_rows)
    lines = ['# R-res repair full benchmark results', '',
             '| Dataset | R-res | targeted QK | random QK | HF input | LF control |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for dataset, entries in quality.items():
        values = [f"{entries[arm]['score_percent']:.3f}" if entries[arm]['complete'] else f"partial {entries[arm]['completed']}/{entries[arm]['expected']}" for arm in ARMS]
        lines.append('| ' + dataset + ' | ' + ' | '.join(values) + ' |')
    lines += ['', 'Scores use native task metrics. Read report.json for paired differences, latency, training and limitations.', '']
    (run / 'analysis/report.md').write_text('\n'.join(lines), encoding='utf-8')
    return result
