"""Report paired quality and independent fresh fixed-length latency."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import re

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import read, save

from .common import TIMING_ARMS, TIMING_N, TIMING_REPEATS
from .phase import ARMS, PHASES, blind_phase


def paired(deltas):
    d = np.asarray(deltas)
    rng = np.random.default_rng(20261120)
    point = float(d.mean())
    indices = rng.integers(d.size, size=(5000, d.size))
    lo, hi = np.quantile(d[indices].mean(axis=1), [.025, .975])
    return {'delta_pp': point * 100, 'ci95_pp': [float(lo) * 100, float(hi) * 100],
            'gains': int(np.sum(d > 0)), 'losses': int(np.sum(d < 0)), 'units': int(d.size)}


def comparison(data, arm, base='native'):
    return paired([values[arm] - values[base] for values in data])


def compare_score(item, text, targets, metrics):
    target = targets[item['id']]
    if item['panel'] == 'numeric':
        match = re.fullmatch(r'\s*(\d{4})[.!]?\s*', text)
        return float(bool(match and match[1] == target['answer']))
    return metrics.score('TextVQA_VAL', text, target)['raw_score']


def report(run):
    path = run / 'records.jsonl'
    with path.open(encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle]
    items = {item['id']: item for item in read(run / 'data/manifest.json')}
    targets = read(run / 'data/targets_private.json')
    geometry = read(run / 'data/geometry_private.json')
    cpu = read(run / 'cpu_gates.json')['items']
    metrics = official_metrics()
    qa, times = defaultdict(dict), defaultdict(list)
    raw = {}
    for row in rows:
        if row['kind'] == 'qa':
            uid, arm, text = row['id'], row['arm'], row['result']['text']
            if arm in qa[uid]:
                raise ValueError(f'Duplicate natural answer: {uid}/{arm}')
            qa[uid][arm] = compare_score(items[uid], text, targets, metrics)
            raw[uid, arm] = text
        if row['kind'] == 'timing':
            times[row['arm']].append(row)
    panels = defaultdict(list)
    numeric = defaultdict(list)
    for uid, item in items.items():
        expected = set(ARMS) | ({'full'} if item['panel'] == 'numeric' else set())
        if set(qa[uid]) != expected:
            raise ValueError(f'Missing or extra natural answers: {uid}')
        values = qa[uid]
        values['cheap'] = values[cpu[uid]['phase']]
        values['random'] = values[blind_phase(item['parent'])]
        values['mean_nonzero'] = float(np.mean([values[a] for a in PHASES[1:]]))
        values['oracle'] = max(values[arm] for arm in PHASES)
        panels[item['panel']].append(values)
        if item['panel'] == 'numeric':
            numeric[item['parent']].append(values)
    summaries = {}
    for panel, data in panels.items():
        summaries[panel] = {
            'scores': {arm: float(np.mean([r[arm] for r in data])) * 100 for arm in data[0]},
            'versus_native': {arm: comparison(data, arm) for arm in data[0] if arm != 'native'},
            'cheap_vs_mean_nonzero': comparison(data, 'cheap', 'mean_nonzero'),
            'cheap_vs_hash_random': comparison(data, 'cheap', 'random'),
        }
        if panel == 'numeric':
            # Edited variants share one parent; treat pairs as the unit of inference.
            pair_means = [{name: float(np.mean([v[name] for v in pair])) for name in pair[0]}
                          for pair in numeric.values()]
            summaries[panel]['versus_native'] = {
                arm: comparison(pair_means, arm) for arm in data[0] if arm != 'native'}
            summaries[panel]['cheap_vs_mean_nonzero'] = comparison(pair_means, 'cheap', 'mean_nonzero')
            summaries[panel]['cheap_vs_hash_random'] = comparison(pair_means, 'cheap', 'random')
    proofs = {row['parent']: row for row in geometry['numeric']}
    pair_scores = [{arm: float(all(r[arm] for r in pair))
                    for arm in (*ARMS, 'cheap', 'random', 'full')}
                   for pair in numeric.values()]
    cross, pairable = [], []
    for parent, pair in numeric.items():
        proof = proofs[parent]
        within, across = proof['within'], proof['across']
        cross.append(float(all(x[within] for x in pair)) - float(all(x[across] for x in pair)))
        if all(x['full'] for x in pair):
            pairable.append(cross[-1])
    summaries['numeric_pairs'] = {
        'both_exact_count': {arm: int(sum(row[arm] for row in pair_scores)) for arm in pair_scores[0]},
        'compared_pairs': len(numeric), 'geometry_within_vs_across': paired(cross),
        'within_vs_across_among_full_pair_success': paired(pairable) if pairable else None,
        'full_pair_success': len(pairable),
    }
    valid_count = TIMING_N * TIMING_REPEATS
    if set(times) != set(TIMING_ARMS) or any(len(v) != valid_count for v in times.values()):
        raise ValueError('Incomplete fixed-length timing')
    timing = {}
    for arm in TIMING_ARMS:
        group = times[arm]
        wall = np.asarray([r['result']['elapsed_ms'] for r in group])
        keys = {(r['id'], r['repeat']) for r in group}
        if len(keys) != valid_count or keys != {(r['id'], r['repeat']) for r in times['untouched']}:
            raise ValueError('Timing keys must match exact prompt/repeat blocks')
        timing[arm] = {
            'n': len(wall), 'median_ms': float(np.median(wall)), 'p90_ms': float(np.quantile(wall, .9)),
            'median_first_token_ms': float(np.median([r['result']['first_token_seconds'] * 1000 for r in group])),
            'peak_allocated_gib': max(r['result']['peak_allocated_bytes'] for r in group) / 2**30,
        }
    for arm, values in timing.items():
        values['pct_vs_rres'] = (values['median_ms'] / timing['untouched']['median_ms'] - 1.) * 100
    train = summaries['train']
    gates = {
        'cheap_beats_rres_by_two_points': train['versus_native']['cheap']['delta_pp'] >= 2.,
        'cheap_beats_random': train['cheap_vs_mean_nonzero']['delta_pp'] > 0.
                               and train['cheap_vs_hash_random']['delta_pp'] > 0.,
        'cheap_speed_overhead_within_five_percent': timing['cheap']['pct_vs_rres'] <= 5.,
        'within_group_geometry_improves_edited_pairs': summaries['numeric_pairs']['geometry_within_vs_across']['delta_pp'] > 0.,
    }
    score_records = [{'id': uid, 'panel': items[uid]['panel'], 'parent': items[uid]['parent'],
                      'scores': scores, 'raw_answers': {arm: raw[uid, arm] for arm in scores if (uid, arm) in raw},
                      'phase': cpu[uid]['phase'], 'blind_phase': blind_phase(items[uid]['parent'])}
                     for uid, scores in qa.items()]
    result = {'panels': summaries, 'timing': timing, 'qualification_gates': gates,
              'phase_frequencies': dict(Counter(cpu[uid]['phase'] for uid in items)),
              'record_counts': dict(Counter(row['kind'] for row in rows))}
    save(run / 'analysis/scores.json', score_records)
    save(run / 'analysis/report.json', result)
    lines = ['# R-res 固定 token 的视觉合并边界结果', '',
             '真实 TRAIN 只抽取有 OCR 词匹配且题目明确要求读取字段的题。历史 ROI 与数字编辑单列。所有变体使用相同的编码后逐 patch 特征。', '',
             '| 面板 | Native | Left | Up | Left + Up | 原组内换位 | 廉价选择 | 盲选 | 事后 oracle |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for panel in ('train', 'roi', 'numeric'):
        score = summaries[panel]['scores']
        keys = (*ARMS, 'cheap', 'random', 'oracle')
        vals = ' | '.join(f'{score[k]:.2f}' for k in keys)
        lines.append(f'| {panel} | {vals} |')
    summary = train['versus_native']['cheap']
    lines.extend(['', f'TRAIN 廉价选择相对 native 为 {summary["delta_pp"]:+.2f}pp，'
                 f'修复 {summary["gains"]} 题，损伤 {summary["losses"]} 题。',
                 f'廉价选择相对三个非零偏移的均值 {train["cheap_vs_mean_nonzero"]["delta_pp"]:+.2f}pp，'
                 f'相对固定盲选 {train["cheap_vs_hash_random"]["delta_pp"]:+.2f}pp。', '',
                 '## 成对数字改写',
                 '',
                 f'Full 两个版本都答对 {len(pairable)}/{len(numeric)} 对。'
                 f'几何上不跨组相对跨组的双版本全对率差为 {paired(cross)["delta_pp"]:+.2f}pp。', '',
                 '## 独立固定 16 token 时延', '',
                 '| 条件 | 中位 ms | P90 ms | 中位首 token ms | 相对 R-res |',
                 '|---|---:|---:|---:|---:|'])
    for arm, values in timing.items():
        lines.append(f'| {arm} | {values["median_ms"]:.1f} | {values["p90_ms"]:.1f} | '
                     f'{values["median_first_token_ms"]:.1f} | {values["pct_vs_rres"]:+.2f}% |')
    lines.extend(['', '时延请求各自重新执行一次视觉编码，含位移与选择成本。多偏移复用仅用于质量机制测量。'
                  '偏移组包括两侧边缘的环形拼接，仍可能影响模型全局读出。'
                  '其余假设、逐题分数、配对区间和晋级条件记录见同目录 JSON。'])
    (run / 'analysis/report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return result
