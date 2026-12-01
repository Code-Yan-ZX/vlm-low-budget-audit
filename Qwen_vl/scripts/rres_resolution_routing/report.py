"""Score frozen actions and policies, then report paired quality and request timing."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import ROOT, read, save

from .experiment import (
    ACTIONS, FIXED_CAP, POLICIES, SHARE, TIMED_ARMS, TIMING_REPEATS, decisions, hashed, score_key, threshold,
)

QUALITY_ARMS = ACTIONS + POLICIES
REPEATS = range(TIMING_REPEATS)
EPSILON = 1e-9
BOOTSTRAP = 5000
OLD_SCORES = (ROOT / 'Qwen_vl/outputs/hawk_full/run_20261118'
              / 'analysis_20261120T013128_539811Z_2621759/scores.jsonl')
PAIR_ROLES = ('pair_reader', 'pair_layout')
FEATURE_SCORE_KEYS = {'question': 'question_score', 'global': 'global_score',
                      'local': 'local_score', 'sham': 'control_score'}


def cluster_means(values, parents, rng):
    """Resample complete image clusters, retaining the per-question weighting."""
    values = np.asarray(values, dtype=np.float64)
    if not len(values) or len(values) != len(parents) or not np.isfinite(values).all():
        raise ValueError('Expected finite matched values and corresponding parent IDs')
    _, indexes = np.unique(parents, return_inverse=True)
    groups = np.bincount(indexes)
    sums = np.zeros((len(groups),) + values.shape[1:], dtype=np.float64)
    np.add.at(sums, indexes, values)
    sample = rng.integers(len(groups), size=(BOOTSTRAP, len(groups)))
    units = groups[sample].sum(axis=1)
    if values.ndim == 2:
        units = units[:, None]
    return sums[sample].sum(axis=1) / units


def interval(values, scale=100.):
    return (scale * np.quantile(values, (.025, .975))).tolist()


def paired(new, reference, parents, rng):
    new = np.asarray(new, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if new.shape != reference.shape or new.ndim != 1:
        raise ValueError('Paired quality requires two matching vectors')
    delta = new - reference
    n = len(delta)
    return {
        'pp': float(100 * delta.mean()),
        'ci_pp': interval(cluster_means(delta, parents, rng)),
        'gain': int(np.count_nonzero(delta > EPSILON)),
        'harm': int(np.count_nonzero(delta < -EPSILON)),
        'gain_mass_pp': float(100 * np.clip(delta, 0, None).sum() / n),
        'harm_mass_pp': float(-100 * np.clip(delta, None, 0).sum() / n),
        'zero_to_positive': int(np.count_nonzero((reference == 0) & (new > 0))),
        'perfect_to_lower': int(np.count_nonzero((reference == 1) & (new < 1))),
        'questions': n, 'parents': len(set(parents)),
    }


def keys_for(panel):
    if len(panel['main']) != len(set(panel['main'])) or len(panel['timing']) != len(set(panel['timing'])):
        raise ValueError('Repeated question in main or timing roster')
    if not set(panel['timing']) <= set(panel['main']):
        raise ValueError('Timing roster must be contained in main quality')
    return (
        {('qa', i, arm, 0) for i in panel['main'] for arm in ACTIONS}
        | {('timing', i, arm, repeat) for i in panel['timing']
           for arm in TIMED_ARMS for repeat in REPEATS}
    )


def load_records(run, panel):
    uri = (run / 'requests.sqlite').as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        counts = dict(db.execute('SELECT kind,COUNT(*) FROM records GROUP BY kind'))
        attempts = dict(db.execute('SELECT status,COUNT(*) FROM attempts GROUP BY status'))
        if db.execute('PRAGMA quick_check').fetchone() != ('ok',) or counts != panel['expected']:
            raise ValueError(f'Incomplete or invalid request ledger: {counts}')
        records = {(kind, i, arm, repeat): json.loads(payload) for kind, i, arm, repeat, payload in db.execute(
            "SELECT kind,id,arm,repeat,payload_json FROM records WHERE kind IN ('qa','timing')")}
    expected = keys_for(panel)
    if records.keys() != expected:
        raise ValueError(f'Request key mismatch ({len(records.keys()-expected)} extra, '
                         f'{len(expected-records.keys())} missing)')
    return counts, attempts, records


def verify_routes(run, panel, items, routes):
    calibration = read(run / 'calibration.json')
    dev = calibration['dev_rows']
    if set(dev) != set(panel['dev']) or set(dev) & set(routes):
        raise ValueError('Routing calibration must remain disjoint from evaluated parents')
    paths = {row['parent'] for row in items.values() if row['id'] in dev}
    if paths & {items[i]['parent'] for i in routes} or len(paths) != len(dev):
        raise ValueError('Unexpected repeated parent in development or overlap with evaluation')
    thresholds = {arm: threshold([score_key(dev[i]['features'][key], items[i]) for i in dev])
                  for arm, key in FEATURE_SCORE_KEYS.items()}
    if thresholds != calibration['thresholds']:
        raise ValueError('Saved thresholds do not reproduce calibration from development features')
    for identity, row in {**dev, **routes}.items():
        if row['decisions'] != decisions(items[identity], row['features'], thresholds):
            raise ValueError(f'Frozen route differs from its calibration: {identity}')
    return {'development_questions': len(dev), 'thresholds': thresholds,
            'dev_upgrades': {arm: sum(row['decisions'][arm] == 'uniform' for row in dev.values()) for arm in POLICIES}}


def request_integrity(kind, item, payload):
    if any(payload[key] != item[key] for key in ('id', 'dataset', 'parent')):
        raise ValueError(f'Request failed the identity gate: {kind}/{item["id"]}')
    native = payload['native']
    integrity = native['runtime_integrity']
    if native['status'] != 'complete' or not integrity or not all(integrity.values()):
        raise ValueError(f'Incomplete native request: {kind}/{item["id"]}')
    if native['generated_tokens'] != len(native['output_token_ids']) or native['generated_tokens'] < 1:
        raise ValueError(f'Native request lacks a valid generation: {kind}/{item["id"]}')
    if kind == 'timing':
        if not native['force_length'] or native['generated_tokens'] != FIXED_CAP:
            raise ValueError(f'Not a fixed-length timing request: {item["id"]}')
        if payload['resource']['resource_competed']:
            raise ValueError(f'Timing request has compute contention: {item["id"]}')
    elif native['force_length']:
        raise ValueError(f'Forced length in a quality request: {item["id"]}')


def score_rows(items, order, targets, routes, records):
    scorer = official_metrics()
    rows = []
    for identity in order:
        item = items[identity]
        if set(routes[identity]['decisions']) != set(POLICIES):
            raise ValueError(f'Wrong frozen policies for {identity}')
        action = {a: a for a in ACTIONS} | routes[identity]['decisions']
        if any(choice not in ACTIONS for choice in action.values()):
            raise ValueError(f'Unknown resolution action for {identity}')
        if item['dataset'] not in ('TextVQA_TRAIN', 'ChartQA_TEST'):
            raise ValueError(f'Unregistered routing dataset {item["dataset"]}')
        dataset = 'TextVQA_VAL' if item['dataset'] == 'TextVQA_TRAIN' else item['dataset']
        native = {a: records['qa', identity, a, 0] for a in ACTIONS}
        for value in native.values():
            request_integrity('qa', item, value)
        prediction = {a: raw['native']['text'] for a, raw in native.items()}
        scores = {a: scorer.score(dataset, text, targets[identity])['raw_score']
                  for a, text in prediction.items()}
        tokens = {a: raw['native']['actual_keep_tokens'] for a, raw in native.items()}
        rows.append({
            'id': identity, 'dataset': item['dataset'], 'parent': item['parent'], 'role': item['role'],
            'scores': {arm: scores[choice] for arm, choice in action.items()},
            'predictions': {arm: prediction[choice] for arm, choice in action.items()},
            'actions': action, 'features': routes[identity]['features'],
            'actual_visual_tokens': tokens,
            'truncated': {a: raw['native']['truncated'] for a, raw in native.items()},
        })
    return rows


def summarize_quality(rows, rng):
    parents = [row['parent'] for row in rows]
    scores = {a: np.array([row['scores'][a] for row in rows]) for a in QUALITY_ARMS}
    delta = scores['uniform'] - scores['rres']
    n = len(rows)
    ups = {arm: sum(row['actions'][arm] == 'uniform' for row in rows) for arm in QUALITY_ARMS}
    references = [(a, 'rres') for a in QUALITY_ARMS[1:]]
    references.extend((a, 'uniform') for a in POLICIES)
    references.extend(('local', a) for a in POLICIES if a != 'local')
    oracle = np.maximum(scores['uniform'], scores['rres'])
    expected_at_matched_share = {}
    for arm in POLICIES:
        share = ups[arm] / n
        expected_random = scores['rres'] + share * delta
        expected_at_matched_share[arm] = {
            'share': share, 'score_pct': float(100 * expected_random.mean()),
            'policy_minus_expected': paired(scores[arm], expected_random, parents, rng),
        }
    return {
        'questions': n, 'parents': len(set(parents)),
        'scores_pct': {arm: float(100 * values.mean()) for arm, values in scores.items()},
        'upgrade_counts': ups, 'upgrade_share': {arm: count / n for arm, count in ups.items()},
        'higher_token_count': sum(row['actual_visual_tokens']['uniform'] > row['actual_visual_tokens']['rres']
                                  for row in rows),
        'contrasts': {a + ' − ' + b: paired(scores[a], scores[b], parents, rng) for a, b in references},
        'random_expected_at_matched_share': expected_at_matched_share,
        'gold_oracle': {'score_pct': float(100 * oracle.mean()),
                        'versus_rres': paired(oracle, scores['rres'], parents, rng),
                        'versus_uniform': paired(oracle, scores['uniform'], parents, rng),
                        'best_at_most_local_n_upgrades_pct': float(
                            100 * (scores['rres'].mean() + np.maximum(np.sort(delta)[::-1][:ups['local']], 0.).sum() / n)),
                        'cost_scope': 'Oracle uses score labels; quota is an upgrade count, not matched latency.'},
    }


def matched_quota(rows, rng):
    """Select equal-size cohorts for an offline, label-free ranking sensitivity."""
    count = math.ceil(SHARE * len(rows))
    rres = np.array([r['scores']['rres'] for r in rows])
    uniform = np.array([r['scores']['uniform'] for r in rows])
    parents = [r['parent'] for r in rows]
    order = {arm: sorted(range(len(rows)),
                         key=lambda i: score_key(rows[i]['features'][key], rows[i]), reverse=True)
             for arm, key in FEATURE_SCORE_KEYS.items()}
    order['random'] = sorted(range(len(rows)), key=lambda i: hashed('random', rows[i]['parent']))
    scores = {}
    selected = {}
    for arm, indexes in order.items():
        chosen = indexes[:count]
        selected[arm] = [rows[i]['id'] for i in chosen]
        scores[arm] = rres.copy()
        scores[arm][chosen] = uniform[chosen]
    return {
        'upgrades': count, 'share': count / len(rows), 'selected_ids': selected,
        'scores_pct': {arm: float(100 * score.mean()) for arm, score in scores.items()},
        'vs_rres': {arm: paired(score, rres, parents, rng) for arm, score in scores.items()},
        'local_vs_control': {arm: paired(scores['local'], score, parents, rng) for arm, score in scores.items()
                             if arm != 'local'},
    }


def summarize_timing(items, wanted, routes, records, rng):
    values = {}
    for arm in TIMED_ARMS:
        samples = []
        for identity in wanted:
            decision = arm if arm in ACTIONS else routes[identity]['decisions'][arm]
            for repeat in REPEATS:
                payload = records['timing', identity, arm, repeat]
                request_integrity('timing', items[identity], payload)
                native = payload['native']
                if payload['action'] != decision:
                    raise ValueError(f'Actual timing action differs from frozen route: {identity}/{arm}')
                duration, route_ms = payload['elapsed_ms'], payload['router_ms']
                if not (math.isfinite(duration) and math.isfinite(route_ms) and 0 <= route_ms <= duration and duration > 0):
                    raise ValueError(f'Invalid timing components: {identity}/{arm}')
                samples.append((duration, route_ms, native['first_token_seconds'] * 1000.,
                                native['actual_keep_tokens'], int(payload['action'] == 'uniform'),
                                native['peak_allocated_bytes']))
        array = np.asarray(samples)
        values[arm] = {
            'requests': len(array), 'items': len(wanted),
            'parents': len({items[identifier]['parent'] for identifier in wanted}),
            'mean_ms': float(array[:, 0].mean()), 'median_ms': float(np.median(array[:, 0])),
            'p95_ms': float(np.quantile(array[:, 0], .95)),
            'router_mean_ms': float(array[:, 1].mean()),
            'model_first_token_mean_ms': float(array[:, 2].mean()),
            'estimated_router_plus_first_token_mean_ms': float((array[:, 1] + array[:, 2]).mean()),
            'mean_visual_tokens': float(array[:, 3].mean()),
            'uniform_count': int(array[:, 4].sum()), 'uniform_share': float(array[:, 4].mean()),
            'peak_allocated_bytes': int(array[:, 5].max()),
            '_ms': array[:, 0].reshape(len(wanted), len(REPEATS)).mean(axis=1),
        }

    parents = [items[identity]['parent'] for identity in wanted]
    paired_arrays = np.column_stack(tuple(values[a].pop('_ms') for a in TIMED_ARMS))
    draws = cluster_means(paired_arrays, parents, rng)
    for col, arm in enumerate(TIMED_ARMS):
        for ref in ACTIONS:
            ratio = values[arm]['mean_ms'] / values[ref]['mean_ms'] - 1
            values[arm]['over_' + ref + '_pct'] = float(100 * ratio)
            values[arm]['over_' + ref + '_ci_pct'] = interval(draws[:, col] / draws[:, TIMED_ARMS.index(ref)] - 1)
    return values


def chart_comparison(rows, rng):
    panel = {row['id']: row['parent'] for row in rows}
    reference = {}
    with OLD_SCORES.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            uid = row['id']
            if uid not in panel or row['arm'] != 'hawk20':
                continue
            if uid in reference or row['parent'] != panel[uid]:
                raise ValueError(f'Historical Chart HAWK identity mismatch: {uid}')
            reference[uid] = row['score']
    if set(reference) != set(panel):
        raise ValueError('Incomplete historical HAWK coverage for Chart protection')
    scores = [reference[row['id']] for row in rows]
    parents = [row['parent'] for row in rows]
    return {
        'hawk_pct': float(100 * np.mean(scores)),
        'versus_hawk': {arm: paired([row['scores'][arm] for row in rows], scores, parents, rng)
                        for arm in QUALITY_ARMS},
        'reference_path': str(OLD_SCORES),
    }


def vote_order(pair_rows, directions, informative, available):
    signs = np.sign(directions[informative & available])
    truth = np.sign(pair_rows[informative & available])
    agreement = signs * truth
    direction_count = int(np.count_nonzero(signs))
    concordant = int(np.count_nonzero(agreement > 0))
    return {
        'informative_and_available': int(len(agreement)),
        'missing_on_informative_pairs': int(np.count_nonzero(informative & ~available)),
        'concordant': concordant,
        'discordant': int(np.count_nonzero(agreement < 0)),
        'tied': int(np.count_nonzero(signs == 0)),
        'conditional_accuracy_pct': 100. * concordant / direction_count if direction_count else None,
    }


def feature_value(row, key):
    value = row['features'].get(key)
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else float('nan')


def summarize_pairs(rows, rng):
    paired_rows = defaultdict(dict)
    for row in rows:
        group = paired_rows[row['parent']]
        if row['role'] in group:
            raise ValueError(f'Same-image pair has duplicate role: {row["parent"]}')
        group[row['role']] = row
    if any(set(group) != set(PAIR_ROLES) for group in paired_rows.values()):
        raise ValueError('Same-image roster requires one reader and one layout question per parent')
    pairs = [tuple(group[role] for role in PAIR_ROLES) for group in paired_rows.values()]
    parents = list(paired_rows)

    def numeric_delta(row):
        return row['scores']['uniform'] - row['scores']['rres']

    reader_delta = np.array([numeric_delta(reader) for reader, _ in pairs])
    layout_delta = np.array([numeric_delta(layout) for _, layout in pairs])
    true_direction = reader_delta - layout_delta
    informative = np.abs(true_direction) > EPSILON
    policy = {}
    for arm in POLICIES:
        reader = np.array([q['actions'][arm] == 'uniform' for q, _ in pairs])
        layout = np.array([q['actions'][arm] == 'uniform' for _, q in pairs])
        direction = reader.astype(int) - layout.astype(int)
        result = {
            'upgrade_reader_only': int(np.count_nonzero(reader & ~layout)),
            'upgrade_layout_only': int(np.count_nonzero(layout & ~reader)),
            'upgrade_both': int(np.count_nonzero(reader & layout)),
            'upgrade_neither': int(np.count_nonzero(~reader & ~layout)),
            'action_matches_more_responsive_question': vote_order(
                true_direction, direction, informative, np.ones(len(pairs), dtype=bool)),
        }
        key = FEATURE_SCORE_KEYS.get(arm)
        if key:
            reader_feature = np.array([feature_value(q, key) for q, _ in pairs])
            layout_feature = np.array([feature_value(q, key) for _, q in pairs])
            feature_gap = reader_feature - layout_feature
            feature_gap[np.isfinite(feature_gap) & (np.abs(feature_gap) < EPSILON)] = 0
            result['feature_ranks_more_responsive_question'] = vote_order(
                true_direction, feature_gap, informative, np.isfinite(feature_gap))
        policy[arm] = result
    return {
        'pair_count': len(pairs), 'different_gain_pairs': int(np.count_nonzero(informative)),
        'uniform_gains_reader_more': int(np.count_nonzero(true_direction > EPSILON)),
        'uniform_gains_layout_more': int(np.count_nonzero(true_direction < -EPSILON)),
        'uniform_gain_reader_minus_layout': paired(reader_delta, layout_delta, parents, rng),
        'policy': policy,
    }


def outcome_gates(quality, timing, chart):
    point = quality['confirm']
    contrast = point['contrasts']
    latency = timing['confirm']['local']
    guards = {
        'TextVQA 相对 R-res 净增至少 2 pp': contrast['local − rres']['pp'] >= 2.,
        '固定 16 token 相对 R-res 均值开销至多 5%': latency['over_rres_pct'] <= 5.,
        '胜过 Uniform106 且相对时延劣势至多 2%': (
            contrast['local − uniform']['pp'] > 0. and latency['over_uniform_pct'] <= 2.),
        '质量胜过问题和整图像素对照': (
            contrast['local − question']['pp'] > 0. and contrast['local − global']['pp'] > 0.),
        '质量胜过同升级比例的随机期望': (
            point['random_expected_at_matched_share']['local']['policy_minus_expected']['pp'] > 0.),
        'ChartQA 保护面板相对 R-res 降幅至多 1 pp': (
            quality['transfer']['contrasts']['local − rres']['pp'] >= -1.),
        'ChartQA 保护面板保留对历史 HAWK 的正优势': chart['versus_hawk']['local']['pp'] > 0.,
    }
    strict_wins = (contrast['local − uniform']['pp'] > 0. and latency['over_uniform_pct'] <= 0.)
    return guards, {'dominates_fixed_uniform': strict_wins, 'all_gates_pass': all(guards.values())}


def render(report):
    lines = [
        '# R-res 整图分辨率路由首轮', '',
        '每道自然题运行两种冻结分辨率。各路由的决策事先保存，得分直接来自该决策选中的实际回答。'
        '固定 16 token 时延由独立请求实测，每次包含路由处理和一次整图推理。', '',
        '|面板|题数|父图|R-res|Uniform106|问题|整图像素|问题局部像素|随机|局部位置对照|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for group, data in report['quality'].items():
        cells = ' | '.join(f'{data["scores_pct"][a]:.2f}%' for a in QUALITY_ARMS)
        lines.append(f'|{group}|{data["questions"]}|{data["parents"]}|{cells}|')
    for name in ('confirm', 'transfer', 'pairs'):
        quality = report['quality'][name]
        lines.extend([
            '', f'## {name}', '',
            '|条件|升级题数|实际升级比例|', '|---|---:|---:|',
        ])
        for arm in POLICIES:
            lines.append(f'|{arm}|{quality["upgrade_counts"][arm]}|{quality["upgrade_share"][arm]:.1%}|')
        lines.extend([
            '', '|配对比较|差值 pp|父图 bootstrap 95% 区间|提分|降分|',
            '|---|---:|---:|---:|---:|',
        ])
        comparisons = dict(quality['contrasts'])
        comparisons['local − 同升级比例随机期望'] = (
            quality['random_expected_at_matched_share']['local']['policy_minus_expected'])
        for label, values in comparisons.items():
            lo, hi = values['ci_pp']
            counts = ('—', '—') if label.endswith('随机期望') else (values['gain'], values['harm'])
            lines.append(f'|{label}|{values["pp"]:+.2f}|[{lo:+.2f}, {hi:+.2f}]|'
                         f'{counts[0]}|{counts[1]}|')
        oracle = quality['gold_oracle']
        lines.extend(['',
                      f'在这两档分辨率间按答案择优的得分为 {oracle["score_pct"]:.2f}%。'
                      f'只允许与 local 同等或更少的升级请求时，事后上界为 {oracle["best_at_most_local_n_upgrades_pct"]:.2f}%。'
                      '二者都读取标准评分，上界的配额按升级次数计。'])
        lines.extend([
            '', '|固定 16 token 条件|平均 ms|中位 ms|P95 ms|平均路由 ms|相对 R-res|相对 Uniform106|',
            '|---|---:|---:|---:|---:|---:|---:|',
        ])
        for arm, values in report['timing'][name].items():
            lines.append(f'|{arm}|{values["mean_ms"]:.2f}|{values["median_ms"]:.2f}|{values["p95_ms"]:.2f}|'
                         f'{values["router_mean_ms"]:.2f}|{values["over_rres_pct"]:+.2f}%|'
                         f'{values["over_uniform_pct"]:+.2f}%|')
    chart = report['chart_reference']
    pair = report['same_photo']
    quota = report['matched_quota']
    lines.extend([
        '', '## 独立 Text 等升级次数敏感性', '',
        f'每种规则在评估样本中按分数排序并升级 {quota["upgrades"]} 道题（{quota["share"]:.1%}）。'
        '排序不读取答案。这项离线对照匹配升级次数，主表仍用开发集冻结阈值和实测时延。', '',
        '|条件|得分|相对 R-res pp|', '|---|---:|---:|',
    ])
    for arm in POLICIES:
        lines.append(f'|{arm}|{quota["scores_pct"][arm]:.2f}%|{quota["vs_rres"][arm]["pp"]:+.2f}|')
    lines.extend([
        '', '## 同图双问', '',
        f'{pair["pair_count"]} 张图各含一题读字段和一题布局或颜色问题。'
        f'其中 {pair["different_gain_pairs"]} 对的两道题升清收益不同，'
        f'读字段更受益 {pair["uniform_gains_reader_more"]} 对，布局更受益 {pair["uniform_gains_layout_more"]} 对。', '',
        '|条件|只升级读字段|只升级布局|两个都升级|两个都保留|收益不同且路由分开时方向正确／错误|',
        '|---|---:|---:|---:|---:|---:|',
    ])
    for arm, counts in pair['policy'].items():
        match = counts['action_matches_more_responsive_question']
        lines.append(f'|{arm}|{counts["upgrade_reader_only"]}|{counts["upgrade_layout_only"]}|{counts["upgrade_both"]}|'
                     f'{counts["upgrade_neither"]}|{match["concordant"]}／{match["discordant"]}|')
    lines.extend([
        '', '未阈值化特征对两问的排序、所有父图配对区间、真实 token 数和逐题预测见 JSON。', '',
        f'ChartQA 已暴露保护面板中，历史 HAWK 为 {chart["hawk_pct"]:.2f}%。'
        f'本次 R-res 对 HAWK 为 {chart["versus_hawk"]["rres"]["pp"]:+.2f}pp，'
        f'local 对 HAWK 为 {chart["versus_hawk"]["local"]["pp"]:+.2f}pp。', '',
        '## 晋级条件', '',
    ])
    for label, passed in report['gates'].items():
        lines.append(f'- {label} {"通过" if passed else "未通过"}')
    determination = report['decision']
    lines.extend([
        '', f'local 质效点估计占优（准确率更高且时延不增）{"通过" if determination["dominates_fixed_uniform"] else "未通过"}。'
        f'本轮扩大资格 {"通过" if determination["all_gates_pass"] else "未通过"}。', '',
        '主 TextVQA 面板来自发布的 TRAIN。ChartQA 的非劣结论需另行验证。'
        '阈值在开发面板无答案校准为约 25% 升级比例，评估比例因输入分布而异。'
        '同升级比例的随机期望匹配请求数，等时判断使用独立实测。'
        '局部位置对照重放已有答案，没有独立计时。', '',
    ])
    return '\n'.join(lines)


def analyze(run, output_name='analysis'):
    run = Path(run).resolve()
    panel = read(run / 'panel.json')
    targets = read(run / 'data/targets_private.json')
    routes = read(run / 'routes.json')
    if set(routes) != set(panel['main']):
        raise ValueError('Frozen route roster differs from main questions')
    items = {item['id']: item for item in panel['items']}
    if len(items) != len(panel['items']):
        raise ValueError('Panel has duplicate item identifiers')
    calibration_summary = verify_routes(run, panel, items, routes)
    counts, attempts, records = load_records(run, panel)
    rng = np.random.default_rng(20261120)
    rows = score_rows(items, panel['main'], targets, routes, records)
    groups = {role: [row for row in rows if row['role'] == role]
              for role in ('confirm', 'transfer', *PAIR_ROLES)}
    if sum(map(len, groups.values())) != len(rows) or any(not values for values in groups.values()):
        raise ValueError('Unexpected reporting panel roles')
    groups['pairs'] = groups[PAIR_ROLES[0]] + groups[PAIR_ROLES[1]]
    transfer = read(run / 'data/preparation_audit.json')['transfer']
    for row in groups['transfer']:
        metadata = transfer[row['id']]
        groups.setdefault(metadata['official_split'], []).append(row)
        if metadata['official_split'] == 'test_human':
            groups.setdefault('test_' + metadata['chart_group'], []).append(row)
    quality = {role: summarize_quality(group, rng) for role, group in groups.items()}
    timing = {}
    timing_ids = set(panel['timing'])
    for role in ('confirm', 'transfer', 'pairs'):
        selected = [row['id'] for row in groups[role] if row['id'] in timing_ids]
        timing[role] = summarize_timing(items, selected, routes, records, rng)
    chart = chart_comparison(groups['transfer'], rng)
    gates, decision = outcome_gates(quality, timing, chart)
    report = {'counts': counts, 'attempts': attempts, 'quality': quality, 'timing': timing,
              'matched_quota': matched_quota(groups['confirm'], rng),
              'same_photo': summarize_pairs(groups['pairs'], rng), 'chart_reference': chart,
              'gates': gates, 'decision': decision, 'calibration': calibration_summary}
    if Path(output_name).name != output_name:
        raise ValueError('Output name must be a single directory name')
    markdown = render(report)
    out = run / output_name
    out.mkdir(exist_ok=False)
    save(out / 'report.json', report)
    (out / 'report.md').write_text(markdown, encoding='utf-8')
    with (out / 'scores.jsonl').open('x', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + '\n')
    return report


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output-name', default='analysis')
    args = parser.parse_args()
    analyze(args.run, args.output_name)
