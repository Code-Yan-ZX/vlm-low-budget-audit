"""Aggregate paired native scores and independently timed requests."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from scripts.rres_repair.common import read, save
from .study import ARMS, score


COMPARISONS = (
    ('semantic_hr', 'semantic_lr'), ('pixel_hr', 'pixel_lr'), ('semantic_hr', 'random_hr'),
    ('gain_hr', 'semantic_hr'), ('pixel_hr', 'semantic_hr'), ('pixel_hr', 'gain_hr'),
    ('pixel_gate', 'pixel_hr'), ('pixel_hr', 'rres'), ('pixel_gate', 'rres'),
    ('pixel_gate', 'uniform'), ('pixel_gate', 'uniform_plus'),
)


def paired(values, rng):
    values = np.asarray(values)
    indices = rng.integers(len(values), size=(5000, len(values)))
    interval = np.quantile(values[indices].mean(axis=1) * 100, (.025, .975))
    return {'pp': float(100 * values.mean()), 'ci_pp': interval.tolist(),
            'gain': int((values > 1e-9).sum()), 'harm': int((values < -1e-9).sum())}


def median(values):
    return float(np.median(values))


def report(run):
    panel = read(run / 'panel.json')
    targets = read(run / 'data/targets_private.json')
    expected = panel['expected']
    items = {x['id']: x for x in panel['items'] if x['role'] != 'fit'}
    assert set(targets) == set(items)
    records = {}
    uri = (run / 'results.sqlite').as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        counts = dict(db.execute('SELECT kind, COUNT(*) FROM records GROUP BY kind'))
        attempts = dict(db.execute('SELECT status, COUNT(*) FROM attempts GROUP BY status'))
        assert db.execute('PRAGMA quick_check').fetchone() == ('ok',)
        assert counts == expected, (counts, expected)
        for kind, identity, arm, repeat, payload in db.execute(
                "SELECT kind,id,arm,repeat,payload_json FROM records WHERE kind IN ('qa','timing')"):
            row = json.loads(payload)
            assert row['id'] == identity and row['arm'] == arm and row['dataset'] == items[identity]['dataset']
            records[kind, identity, arm, repeat] = row
    rng = np.random.default_rng(20261120)
    scores = {}
    references = Counter()
    for identity, item in items.items():
        values = {}
        for arm in ARMS:
            row = records['qa', identity, arm, 0]
            values[arm] = score(item, targets[identity], row)
            references[row['dataset'], arm, 'truncated'] += int(row['truncated'])
            references[row['dataset'], arm, 'empty'] += int(not row['text'].strip())
        scores[identity] = values
    quality, contrasts, timing, geometry = {}, {}, {}, {}
    for dataset in sorted({x['dataset'] for x in items.values()}):
        identities = [i for i, x in items.items() if x['dataset'] == dataset]
        assert len({items[i]['parent'] for i in identities}) == len(identities)
        quality[dataset] = {}
        contrasts[dataset] = {}
        timing[dataset] = {}
        geometry[dataset] = {'pairs_exact_rres_tokens': sum(
            items[i]['geometry']['pair_tokens'] == items[i]['geometry']['baseline_tokens']
            for i in identities), 'pairs_exact_uniform_tokens': sum(
            items[i]['geometry']['pair_tokens'] == items[i]['geometry']['uniform_tokens']
            for i in identities), 'median_local_source_limited_ratio': median(
            [items[i]['geometry']['source_limited_sampling_vs_baseline'] for i in identities]),
            'source_limited_ratio_above_one': sum(
            items[i]['geometry']['source_limited_sampling_vs_baseline'] > 1.000001 for i in identities)}
        for arm in ARMS:
            timing_rows = [records['timing', i, arm, repeat]
                           for i in panel['timing_ids'] if items[i]['dataset'] == dataset
                           for repeat in range(panel['timing_repeats'])]
            assert len(timing_rows) == 4 * panel['timing_repeats']
            assert all(not x['resource']['resource_competed'] for x in timing_rows)
            per_item = [
                [records['timing', i, arm, repeat] for repeat in range(panel['timing_repeats'])]
                for i in panel['timing_ids'] if items[i]['dataset'] == dataset]
            timing[dataset][arm] = {
                field: median([median([row[field] for row in rows]) for rows in per_item])
                for field in ('outer_wall_ms', 'outer_first_token_ms', 'route_ms', 'actual_keep_tokens',
                              'peak_allocated_bytes', 'peak_reserved_bytes',
                              'pipeline_peak_allocated_bytes', 'pipeline_peak_reserved_bytes')}
            timing[dataset][arm]['per_image'] = {rows[0]['id']: {
                field: median([row[field] for row in rows])
                for field in ('outer_wall_ms', 'outer_first_token_ms', 'route_ms', 'actual_keep_tokens')
            } for rows in per_item}
            timing[dataset][arm]['p95_outer_wall_ms'] = float(
                np.quantile([row['outer_wall_ms'] for row in timing_rows], .95))
            quality[dataset][arm] = {
                'n': len(identities),
                'score_pct': float(100 * np.mean([scores[i][arm] for i in identities])),
                'mean_visual_tokens': float(np.mean([records['qa', i, arm, 0]['actual_keep_tokens']
                                                    for i in identities])),
                'cropped': sum(records['qa', i, arm, 0]['decision']['candidate'] is not None for i in identities),
                'truncated': references[dataset, arm, 'truncated'], 'empty': references[dataset, arm, 'empty']}
        for a, b in COMPARISONS:
            result = paired([scores[i][a] - scores[i][b] for i in identities], rng)
            result['fixed16_latency_ratio'] = timing[dataset][a]['outer_wall_ms'] / timing[dataset][b]['outer_wall_ms']
            result['first_token_latency_ratio'] = (timing[dataset][a]['outer_first_token_ms']
                                                   / timing[dataset][b]['outer_first_token_ms'])
            contrasts[dataset][f'{a} - {b}'] = result
    out = {'counts': counts, 'attempts': attempts, 'quality': quality, 'comparisons': contrasts,
           'timing': timing, 'geometry': geometry, 'fit': read(run / 'training/ridge.json')}
    save(run / 'analysis/report.json', out)
    save(run / 'analysis/scores.json', scores)
    lines = ['# R-res 局部证据检索实验', '',
             f"完成 {counts['fit']} 次 fit 生成、{counts['qa']} 次独立评估生成、"
             f"{counts['timing']} 次固定 16 token 计时、{counts['gate']} 次门禁和 {counts['warmup']} 次暖机。", '',
             'TextVQA 使用独立划分的同一公开 TRAIN 数据家族，ChartQA 和 RealWorldQA 为项目此前已评估的官方迁移面板。'
             '各数据集保留原生分数。本实验使用固定九框、两图接口和单次小规模拟合。', '',
             '| 数据集 | 条件 | 原生分数 % | 视觉 tokens 均值 | 裁剪题数 | 固定 16 ms | 首 token ms | 检索及准备 ms |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for dataset, block in quality.items():
        for arm, q in block.items():
            t = timing[dataset][arm]
            lines.append(f"| {dataset} | {arm} | {q['score_pct']:.3f} | {q['mean_visual_tokens']:.1f} | "
                         f"{q['cropped']}/{q['n']} | {t['outer_wall_ms']:.1f} | {t['outer_first_token_ms']:.1f} | "
                         f"{t['route_ms']:.1f} |")
    lines.extend(['', '## 配对差异', '', '| 数据集 | 条件差 | 分数 pp | 父图 95% 区间 | 得益 | 损害 | 固定 16 时间比 |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for dataset, block in contrasts.items():
        for name, row in block.items():
            lower, upper = row['ci_pp']
            lines.append(f"| {dataset} | {name} | {row['pp']:+.3f} | [{lower:+.3f}, {upper:+.3f}] | "
                         f"{row['gain']} | {row['harm']} | {row['fixed16_latency_ratio']:.3f} |")
    lines += ['', '配对区间为描述性父图 bootstrap，未作多重比较校正。'
              '计时每域四父图、单请求三重复，按父图中位数汇总，包含检索、源图处理、视觉编码和生成。'
              '近似等 token 的两张图与单张图存在视觉接口差异，实测时间另列。'
              '原图与缩略图裁剪在同一候选、相同 token 和同一双图接口下比较。']
    (run / 'analysis/report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    report(parser.parse_args().run.resolve())
