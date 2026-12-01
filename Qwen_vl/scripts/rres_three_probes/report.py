"""Score the complete paired panels from the immutable request journal."""

from argparse import ArgumentParser
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_field_distill.report import COST_FIELDS, cost_group, interval, paired_means
from scripts.rres_repair.common import save

from .protocol import CHART, CONFIG, DEPLOY, MECHANISM, MECH_STRATA, PRIMARY, RUN, SCOPES_ARMS, STOCK, UNIFORMS, expected, read_roster


CONTROLS = {'fused': ('sharp',), 'strokes': ('stroke_control',), 'pos_area': ('pos_center', 'pos_taper')}
LABEL = {
    'stock': '原生 R-res', 'uniform106': '固定 +6%', 'uniform112': '固定 +12%', 'sharp': '普通锐化',
    'fused': '融合投影', 'stroke_control': '等幅锐化', 'strokes': '笔画保真', 'pos_center': '中心映射',
    'pos_taper': '等范数衰减', 'pos_area': '覆盖面积', 'up2': '同像素 2×放大',
}
EPS = 1e-9


def paired(rows, comparisons):
    values = np.array([[s['scores'][a] - s['scores'][b] for a, b in comparisons] for s in rows])
    boots = paired_means(values, [row['parent'] for row in rows])
    summary = {}
    for column, (a, b) in enumerate(comparisons):
        delta = values[:, column]
        summary[f'{a}-{b}'] = {
            'pp': float(delta.mean() * 100), 'ci_pp': interval(100 * boots[:, column]),
            'better': int(sum(delta > EPS)), 'worse': int(sum(delta < -EPS)),
            'zero_to_full': sum(s['scores'][b] < EPS and s['scores'][a] > 1 - EPS for s in rows),
            'full_to_lower': sum(s['scores'][b] > 1 - EPS and s['scores'][a] < 1 - EPS for s in rows),
        }
    return summary


def score_panel(rows, arms, *, compare_uniform=False):
    comparisons = [(a, STOCK) for a in arms if a != STOCK]
    for a, controls in CONTROLS.items():
        if a in arms:
            comparisons.extend((a, b) for b in controls if b in arms)
    if compare_uniform:
        comparisons.extend((a, b) for a in PRIMARY for b in UNIFORMS)
    return {
        'n': len(rows), 'parents': len({r['parent'] for r in rows}),
        'means': {a: float(np.mean([r['scores'][a] for r in rows]) * 100) for a in arms},
        'comparisons': paired(rows, comparisons),
    }


def inputs_match(arm, row, baseline):
    other, stock = row['native'], baseline['native']
    view, stock_view = row['view'], baseline['view']
    if arm in UNIFORMS:
        factor = 1.06 if arm == 'uniform106' else 1.12
        desired = math.ceil((stock['min_pixels'] // 784) * factor) * 784
        if view.get('uniform_budget_pixels') != desired:
            raise ValueError('Missing fixed uniform pixel budget')
        return
    if view['low_rgb_sha256'] != stock_view['low_rgb_sha256']:
        raise ValueError(f'Native ancestor mismatch for {row["id"]}/{arm}')
    if arm == 'up2':
        if other['actual_keep_tokens'] != 4 * stock['actual_keep_tokens']:
            raise ValueError('Same-pixel enlarged grid lacks exactly 4× tokens')
        return
    fields = ('input_ids_sha256', 'image_grid_thw', 'actual_keep_tokens')
    if any(other[key] != stock[key] for key in fields):
        raise ValueError(f'Intervention changed the native token grid: {row["id"]}/{arm}')
    if arm == 'fused' or arm.startswith('pos_'):
        if view['delivered_sha256'] != stock_view['delivered_sha256']:
            raise ValueError(f'Model-side arm unexpectedly changed RGB: {row["id"]}/{arm}')


def check_stroke_pair(first, second):
    left, right = first['view']['stroke'], second['view']['stroke']
    if (any(left[key] != right[key] for key in ('rgb_squared_delta', 'rgb_l1_delta', 'changed_pixels'))
            or not all(row[key] for row in (left, right)
                       for key in ('chroma_preserved_exact', 'cell_rgb_mean_preserved_exact'))):
        raise ValueError('Stroke comparison changed perturbation dose')


def costs(timing, manifest, items):
    result = {}
    repeats = range(CONFIG['timing_repeats'])
    for label, ids in {
            'text': [uid for uid in manifest['timing'] if items[uid]['role'] == 'text'],
            'chart': [uid for uid in manifest['timing'] if items[uid]['role'] == 'chart'],
            'all': manifest['timing'], 'up2_only': manifest['up_timing']}.items():
        arms = (STOCK, 'up2') if label == 'up2_only' else DEPLOY
        rows = []
        for uid in ids:
            for repeat in repeats:
                entries = {a: timing[uid, a, repeat] for a in arms}
                for arm, row in entries.items():
                    inputs_match(arm, row, entries[STOCK])
                    if row['resource']['resource_competed'] or row['native']['generated_tokens'] != CONFIG['timing_cap']:
                        raise ValueError('Invalid fixed timing request')
                if 'strokes' in entries:
                    check_stroke_pair(entries['strokes'], entries['stroke_control'])
                rows.append((items[uid]['parent'], {a: row['native'] for a, row in entries.items()}))
        result[label] = cost_group(rows, arms, COST_FIELDS)
    return result


def analyze(run):
    manifest, items = read_roster(run)
    with closing(sqlite3.connect((run / 'requests.sqlite').as_uri() + '?mode=ro', uri=True)) as connection:
        if connection.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('SQLite integrity gate failed')
        rows = {kind: [json.loads(payload) for payload, in connection.execute(
            'SELECT payload_json FROM records WHERE kind=? ORDER BY record_id', (kind,))]
                for kind in ('qa', 'timing', 'warmup')}
        attempts = dict(connection.execute('SELECT status,COUNT(*) FROM attempts GROUP BY status'))
    if {k: len(v) for k, v in rows.items()} != expected(manifest):
        raise ValueError('Results have not completed the frozen roster')
    entries = {(row['id'], row['arm']): row for row in rows['qa']}
    for row in rows['qa'] + rows['timing']:
        n = row['native']
        if (n['status'] != 'complete' or row['view']['vision_calls'] != 1 or n['keep_ratio'] != 1.
                or n['actual_keep_tokens'] != n['initial_visual_tokens'] or not all(n['runtime_integrity'].values())):
            raise ValueError('Non-native or malformed inference result')
    all_expected = {(item['id'], arm) for role, arms in SCOPES_ARMS.items() for item in manifest[role] for arm in arms}
    all_expected.update((uid, 'up2') for uid in manifest['up_new'])
    if set(entries) != all_expected or len(entries) != len(rows['qa']):
        raise ValueError('QA roster has duplicates or wrong arm identities')

    scorer = official_metrics()
    scored = {}
    for (uid, arm), row in entries.items():
        inputs_match(arm, row, entries[uid, STOCK])
        item = items[uid]
        dataset = 'ChartQA_TEST' if item['role'].startswith('chart') else 'TextVQA_VAL'
        raw = scorer.score(dataset, row['prediction'], {'answers': item['answers']})
        result = scored.setdefault(uid, {'id': uid, 'role': item['role'], 'parent': item['parent'],
                                         'scores': {}, 'predictions': {}, 'kernels': {}})
        result['scores'][arm] = raw['raw_score']
        result['predictions'][arm] = row['prediction']
        if arm in ('strokes', 'stroke_control'):
            result['kernels'][arm] = row['view']['stroke']
    for uid, arm in entries:
        if arm == 'strokes' and (uid, 'stroke_control') in entries:
            check_stroke_pair(entries[uid, arm], entries[uid, 'stroke_control'])

    def scored_rows(source):
        return [scored[item['id']] for item in source]

    panels = {
        'text': score_panel(scored_rows(manifest['text']), DEPLOY, compare_uniform=True),
        'chart': score_panel(scored_rows(manifest['chart']), CHART),
        'chart_color': score_panel(scored_rows([item for item in manifest['chart'] + manifest['chart_color']
                                               if item['chart_human_color']]), CHART),
        'up_new': score_panel([scored[uid] for uid in manifest['up_new']], MECHANISM),
    }
    for stratum in MECH_STRATA:
        panels[stratum] = score_panel(scored_rows([item for item in manifest['mechanism']
                                                   if item['stratum'] == stratum]), MECHANISM)
    timing = costs({(row['id'], row['arm'], row['repeat']): row for row in rows['timing']}, manifest, items)
    outcomes = {}
    for arm in PRIMARY:
        quality = panels['text']['comparisons'][f'{arm}-{STOCK}']
        chart = panels['chart']['comparisons'][f'{arm}-{STOCK}']
        time = timing['text']['by_field']['elapsed_ms'][arm]
        outcomes[arm] = {
            'text_target_point_met': quality['pp'] >= CONFIG['text_target_pp'],
            'text_ci_above_zero': quality['ci_pp'][0] > 0,
            'mechanism_controls_point_better': all(panels['text']['comparisons'][f'{arm}-{other}']['pp'] > 0
                                                   for other in CONTROLS[arm]),
            'latency_within_5_pct': time['over_stock_pct'] <= CONFIG['latency_margin_pct'],
            'chart_point_above_margin': chart['pp'] >= CONFIG['chart_margin_pp'],
            'chart_ci_above_margin': chart['ci_pp'][0] > CONFIG['chart_margin_pp'],
            'beats_uniform_at_equal_or_lower_mean_cost': {
                other: (time['mean'] <= timing['text']['by_field']['elapsed_ms'][other]['mean']
                        and panels['text']['comparisons'][f'{arm}-{other}']['pp'] > 0)
                for other in UNIFORMS},
        }
    quality_errors = {key: sum(test(row) for row in rows['qa']) for key, test in {
        'truncated': lambda row: row['native']['truncated'],
        'empty': lambda row: not row['prediction'].strip(),
        'competed': lambda row: row['resource']['resource_competed'],
    }.items()}
    stroke_text = [r['kernels']['strokes'] for r in scored_rows(manifest['text'])]
    coverage = {'text_parents_changed': sum(row['changed_pixels'] > 0 for row in stroke_text),
                'text_parents_differing_from_control': sum(row['source_control_different_pairs'] > 0 for row in stroke_text),
                'mean_changed_percent': float(100 * np.mean([row['changed_fraction'] for row in stroke_text]))}
    result = {'counts': expected(manifest), 'panels': panels, 'timing': timing, 'stroke_coverage': coverage,
              'outcomes': outcomes, 'request_attempts': attempts, 'quality_errors': quality_errors,
              'bootstrap': '5000 fixed-seed paired parent-cluster draws; unadjusted intervals'}
    output = run / 'analysis'
    output.mkdir(exist_ok=True)
    save(output / 'report.json', result)
    path = output / 'scores.jsonl'
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for row in scored.values():
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)
    write_markdown(output, result)
    return result


def write_markdown(output, result):
    counts = result['counts']
    panel_labels = {'text': '独立 TextVQA', 'chart': 'ChartQA 随机样本', 'chart_color': 'ChartQA 人写颜色',
                    'up_new': '独立样本的放大子集', 'up_recover': '已暴露的同像素恢复组',
                    'source_only': '已暴露的原图独有恢复组', 'reverse': '已暴露的反向组'}
    lines = ['# R-res 三个固定预算实验', '',
             f'完成 {counts["qa"]} 条自然问答、{counts["timing"]} 条固定 16 token 计时和 {counts["warmup"]} 条暖机。', '',
             '| 面板 | 条件 | 分数 | 相对原生 pp | 父图配对 95% 区间 | 提分／掉分 |',
             '|---|---|---:|---:|---|---:|']
    for name, panel in result['panels'].items():
        for arm, score in panel['means'].items():
            delta = panel['comparisons'].get(f'{arm}-{STOCK}')
            suffix = '— | — | —' if delta is None else (
                f'{delta["pp"]:+.2f} | [{delta["ci_pp"][0]:+.2f}, {delta["ci_pp"][1]:+.2f}] | '
                f'{delta["better"]}／{delta["worse"]}')
            lines.append(f'| {panel_labels[name]} {panel["n"]} 题 | {LABEL[arm]} | {score:.2f}% | {suffix} |')
    lines.extend(['', '| 独立 TextVQA 归因对照 | 分差 pp | 父图配对 95% 区间 | 提分／掉分 |',
                  '|---|---:|---|---:|'])
    for name, delta in result['panels']['text']['comparisons'].items():
        a, b = name.split('-')
        if b == STOCK:
            continue
        ci = delta['ci_pp']
        lines.append(f'| {LABEL[a]} − {LABEL[b]} | {delta["pp"]:+.2f} | '
                     f'[{ci[0]:+.2f}, {ci[1]:+.2f}] | {delta["better"]}／{delta["worse"]} |')
    lines.extend(['', '| 计时面板 | 条件 | 总均值 ms | 首 token 均值 ms | 总时延相对原生 |',
                  '|---|---|---:|---:|---:|'])
    for name, panel in result['timing'].items():
        for arm, row in panel['by_field']['elapsed_ms'].items():
            ttft = panel['by_field']['first_token_seconds'][arm]['mean']
            lines.append(f'| {name} | {LABEL[arm]} | {row["mean"]:.2f} | {ttft:.2f} | {row["over_stock_pct"]:+.2f}% |')
    lines.extend(['', 'ChartQA 随机样本与人写颜色分别计算。放大参照是低清像素 2× 浮点插值，11 月 22 日的历史高网格用于选取机制题。',
                  '机制题按历史结果选择，普通独立面板的净分差及掉分用于判断迁移。',
                  f'笔画法在独立 TextVQA 改动 {result["stroke_coverage"]["text_parents_changed"]} 张图，'
                  f'与等幅锐化输出有差异 {result["stroke_coverage"]["text_parents_differing_from_control"]} 张。',
                  '逐题公开分数、判据和异常计数见 [report.json](report.json) 与 [scores.jsonl](scores.jsonl)。', ''])
    (output / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    analyze(parser.parse_args().run.resolve())
