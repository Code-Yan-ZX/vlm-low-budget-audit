"""Read-only request audit and paired analysis for projector-only R-res training."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import re
import sqlite3
import unicodedata

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import read, save, sha

from .protocol import ARMS, VARIANTS, VIEWS


BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 20261122
EPS = 1e-9
CHART_MARGIN_PP = -1.0
TEXT_TARGET_PP = 2.0
TIMING_MARGIN_PCT = 5.0
INPUT_FIELDS = ('image_path', 'prompt', 'image_grid_thw', 'initial_visual_tokens',
                'input_ids_sha256', 'actual_keep_tokens', 'view_audit')
COST_FIELDS = (('elapsed_ms', 1.0), ('first_token_seconds', 1000.0))
COLORS = re.compile(r"\b(?:red|blue|green|orange|yellow|purple|black|grey|gray|pink|colou?r)\b", re.I)


def paired_means(values, parents):
    """Resample parents as clusters while preserving question-level weighting."""
    array = np.asarray(values, dtype=float)
    if not len(array) or len(array) != len(parents) or not np.isfinite(array).all():
        raise ValueError("Invalid values for parent bootstrap")
    _, inverse = np.unique(parents, return_inverse=True)
    counts = np.bincount(inverse)
    totals = np.zeros((len(counts), array.shape[1]))
    np.add.at(totals, inverse, array)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    batches = []
    for start in range(0, BOOTSTRAP_DRAWS, 128):
        sampled = rng.integers(len(counts), size=(min(128, BOOTSTRAP_DRAWS-start), len(counts)))
        batches.append(totals[sampled].sum(axis=1) / counts[sampled].sum(axis=1)[:, None])
    return np.concatenate(batches)


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def score_group(rows, arms):
    """Keep partially improved and fully recovered examples distinguishable."""
    if not rows:
        return None
    stock, sft, direct, screened = arms
    pairs = [(arm, stock) for arm in (sft, direct, screened)] + [(screened, direct), (screened, sft)]
    scores = {arm: np.asarray([row['scores'][arm] for row in rows]) for arm in arms}
    parents = [row['parent'] for row in rows]
    deltas = np.column_stack([scores[arm] - scores[ref] for arm, ref in pairs])
    boots = paired_means(deltas, parents)
    contrasts = {}
    for column, (arm, ref) in enumerate(pairs):
        delta = deltas[:, column]
        before, after = scores[ref], scores[arm]
        before_zero, after_zero = before < EPS, after < EPS
        before_full, after_full = before > 1-EPS, after > 1-EPS
        contrasts[f'{arm}_minus_{ref}'] = {
            'delta_pp': float(100 * delta.mean()),
            'ci_pp': interval(100 * boots[:, column]),
            'improved': int((delta > EPS).sum()),
            'harmed': int((delta < -EPS).sum()),
            'gain_mass_pp': float(100 * np.maximum(delta, 0).mean()),
            'harm_mass_pp': float(100 * np.maximum(-delta, 0).mean()),
            'zero_to_positive': int((before_zero & ~after_zero).sum()),
            'zero_to_perfect': int((before_zero & after_full).sum()),
            'perfect_to_lower': int((before_full & ~after_full).sum()),
            'perfect_to_zero': int((before_full & after_zero).sum()),
            'reference_perfect': int(before_full.sum()),
        }
    return {'questions': len(rows), 'parents': len(set(parents)),
            'scores_pct': {arm: float(100 * values.mean()) for arm, values in scores.items()},
            'contrasts': contrasts}


def cost_group(rows, arms, fields):
    """Pair costs on each request, then resample whole source parents."""
    if not rows:
        return None
    parents = [parent for parent, _ in rows]
    costs = {'question_or_timing_parents': len(set(parents)), 'by_field': {}}
    for field, scale in fields:
        raw = np.asarray([[entry[arm][field] for arm in arms] for _, entry in rows], dtype=float) * scale
        if not np.isfinite(raw).all() or (raw <= 0).any():
            raise ValueError(f'Invalid completed timing measurements in {field}')
        boots = paired_means(raw, parents)
        by_arm = {}
        for idx, arm in enumerate(arms):
            by_arm[arm] = {
                'mean': float(raw[:, idx].mean()),
                'median': float(np.median(raw[:, idx])),
                'p95': float(np.quantile(raw[:, idx], .95)),
                'difference_to_stock': float((raw[:, idx] - raw[:, 0]).mean()),
                'over_stock_pct': float(100 * (raw[:, idx].mean() / raw[:, 0].mean() - 1)),
                'over_stock_ci_pct': interval(100 * (boots[:, idx] / boots[:, 0] - 1)),
            }
        costs['by_field'][field] = by_arm
    return costs


def record_index(path, fields):
    records = {}
    if not path.is_file():
        return records
    with path.open(encoding='utf-8') as source:
        for line_no, line in enumerate(source, start=1):
            row = json.loads(line)
            key = tuple(row[field] for field in fields)
            if key in records:
                raise ValueError(f'Duplicate result in {path}:{line_no}: {key}')
            records[key] = row
    return records


def competed(row):
    resource = row.get('resource', row['native'].get('resource', {}))
    return bool(resource.get('resource_competed', False))


def check_native(row, *, cap, forced, item, view='native'):
    native = row['native']
    count = native['generated_tokens']
    integrity = native['runtime_integrity']
    pixels = native['view_audit']
    if (native['status'] != 'complete' or native['deadline_exceeded_on_return']
            or not integrity or not all(integrity.values()) or bool(native['force_length']) != forced
            or not 0 < count <= cap or (forced and count != cap)
            or len(native['output_token_ids']) != count
            or native['keep_ratio'] != 1.0 or native['initial_visual_tokens'] != native['actual_keep_tokens']
            or native['vision_encode_count'] != 1 or pixels['view'] != view):
        raise ValueError(f'Invalid native result for {row["id"]}')
    if any(native[key] != item[key] for key in ('image_path', 'prompt')):
        raise ValueError(f'Unexpected inference input for {row["id"]}')
    if view == 'native' and pixels['low_rgb_sha256'] != pixels['delivered_rgb_sha256']:
        raise ValueError(f'Unexpected change to original R-res input for {row["id"]}')
    if 'prediction' in row and row['prediction'] != native['text']:
        raise ValueError(f'Prediction differs from native return for {row["id"]}')
    if forced and competed(row):
        raise ValueError(f'Contested fixed-length result for {row["id"]}')
    return native


def gate_metrics(records):
    by_split = defaultdict(lambda: defaultdict(dict))
    for (split, uid, variant, view), row in records.items():
        if split not in ('gate', 'train') or variant not in VARIANTS or view not in VIEWS:
            raise ValueError(f'Unexpected field qualification row for {uid}')
        by_split[split][uid][variant, view] = row

    result = {}
    expected_conditions = {(variant, view) for variant in VARIANTS for view in VIEWS}
    for split, families in by_split.items():
        family_results = []
        for uid, rows in sorted(families.items()):
            if set(rows) != expected_conditions:
                continue
            parents = {row['parent'] for row in rows.values()}
            if len(parents) != 1 or any(type(row['correct']) is not bool for row in rows.values()):
                raise ValueError(f'Invalid field qualification family {uid}')
            targets = {variant: rows[variant, 'native']['target'] for variant in VARIANTS}
            if (targets['base'] == targets['target_edit'] or targets['base'] != targets['distractor_edit']
                    or any(rows[v, 'up']['target'] != targets[v] for v in VARIANTS)):
                raise ValueError(f'Field qualification targets do not implement the intended edits for {uid}')
            for variant in VARIANTS:
                source = rows[variant, 'native']['native']['view_audit']
                enlarged = rows[variant, 'up']['native']['view_audit']
                if source['delivered_rgb_sha256'] != enlarged['low_rgb_sha256']:
                    raise ValueError(f'Field teacher does not use the matching R-res RGB for {uid}/{variant}')
            family_results.append({
                'id': uid, 'parent': next(iter(parents)),
                'native_all_correct': all(rows[v, 'native']['correct'] for v in VARIANTS),
                'up_all_correct': all(rows[v, 'up']['correct'] for v in VARIANTS),
                'native_base_correct': rows['base', 'native']['correct'],
                'up_base_correct': rows['base', 'up']['correct'],
            })
        result[split] = {
            'observed_families': len(families), 'completed_families': len(family_results),
            'result_rows': sum(map(len, families.values())),
            'native_pass': sum(r['native_all_correct'] for r in family_results),
            'teacher_pass': sum(r['up_all_correct'] for r in family_results),
            'teacher_only_pass': sum(r['up_all_correct'] and not r['native_all_correct'] for r in family_results),
            'native_only_pass': sum(r['native_all_correct'] and not r['up_all_correct'] for r in family_results),
            'base_teacher_rescue_among_passes': sum(r['up_all_correct'] and not r['native_base_correct'] for r in family_results),
            'base_teacher_losses': sum(r['native_base_correct'] and not r['up_base_correct'] for r in family_results),
            'families': family_results,
        }
    return result


def field_normalize(value):
    text = unicodedata.normalize('NFKC', value).casefold()
    return ' '.join(text.split()).rstrip('.!?').rstrip()


def id_list(items):
    return [item if isinstance(item, str) else item['id'] for item in items]


def metric_dataset(dataset):
    if dataset.startswith('TextVQA'):
        return 'TextVQA_VAL'
    if dataset.startswith('ChartQA'):
        return 'ChartQA_TEST'
    raise ValueError(f'Unexpected evaluation dataset: {dataset}')


def is_human_color(item):
    split = item['chart_split']
    expected = split == 'test_human' and bool(COLORS.search(item['question']))
    if bool(item['chart_human_color']) != expected:
        raise ValueError(f'Inconsistent human color subgroup tag for {item["id"]}')
    return expected


def qualified_roster(roster, observed, label):
    expected = set(roster)
    found = set(observed)
    if len(expected) != len(roster) or not found <= expected:
        raise ValueError(f'Unexpected {label} roster: {len(found)} observed for {len(expected)} unique expected')
    return {'expected': len(expected), 'completed': len(found), 'complete': found == expected}


def check_match(conditions, *, keys, identity):
    first, *rest = conditions
    if any(any(other[key] != first[key] for key in keys) for other in rest):
        raise ValueError(f'Paired input identity mismatch for {identity}')


def journal_audit(run, panels):
    path = run / 'requests.sqlite'
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as journal:
        if journal.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise ValueError('Request journal failed SQLite integrity check')
        counts = dict(journal.execute('SELECT kind, COUNT(*) FROM records GROUP BY kind'))
        attempts = dict(journal.execute('SELECT status, COUNT(*) FROM attempts GROUP BY status'))
        for kind, (fields, exported) in panels.items():
            saved = (json.loads(body) for (body,) in journal.execute(
                'SELECT payload_json FROM records WHERE kind=?', (kind,)))
            if (counts.get(kind, 0) != len(exported) or
                    any(exported.get(tuple(row[field] for field in fields)) != row for row in saved)):
                raise ValueError(f'Raw {kind} export differs from the accepted request journal')
    status_path = run / 'status.json'
    status = read(status_path) if status_path.is_file() else None
    if status and status['stage'] in ('gpu_complete', 'complete') and status['count'] != counts:
        raise ValueError('Completed status count differs from the accepted request journal')
    return {'quick_check': 'ok', 'qualified_counts': counts, 'attempts_by_status': attempts, 'status': status}


def validate_gate(manifest, gate_summary, records, protocol):
    gate_rosters = {
        'gate': {item['id']: item for item in manifest['gate']},
        'train': {item['id']: item for item in manifest['train'] if item.get('variants')},
    }
    for (split, uid, variant, view), row in records.items():
        family = gate_rosters[split][uid]
        item = family['variants'][variant]
        check_native(row, cap=protocol['gate_cap'], forced=False, item=item, view=view)
        if (row['parent'] != family['parent'] or row['target'] != item['training_answer']
                or row['correct'] != (field_normalize(row['prediction']) == field_normalize(row['target']))):
            raise ValueError(f'Unexpected label or field result for {split}/{uid}/{variant}')

    by_split = gate_metrics(records)
    for split, roster in gate_rosters.items():
        expected = [(split, uid, variant, view) for uid in roster for variant in VARIANTS for view in VIEWS]
        observed = [key for key in records if key[0] == split]
        status = qualified_roster(expected, observed, f'{split} field qualification')
        if split in by_split:
            by_split[split]['roster'] = status

    summary_fields = {'families': 'completed_families', 'native_pass': 'native_pass',
                      'up_pass': 'teacher_pass', 'rescued': 'teacher_only_pass',
                      'broken': 'native_only_pass', 'up_pass_native_base_miss': 'base_teacher_rescue_among_passes'}
    for split, summary_key in [('gate', 'independent'), ('train', 'train')]:
        summary = (gate_summary or {}).get(summary_key)
        if summary is None:
            continue
        audited = by_split.get(split)
        if not audited or not audited['roster']['complete']:
            raise ValueError(f'Field qualification reached a decision with incomplete {split} records')
        if any(summary[key] != audited[other] for key, other in summary_fields.items() if key in summary):
            raise ValueError(f'Field qualification summary does not match raw {split} records')
    return by_split


def evaluate_qa(items, records, protocol):
    contract = qualified_roster([(uid, arm) for uid in items for arm in ARMS], records, 'natural QA')
    rows = {}
    metrics = official_metrics() if records else None
    for uid, item in items.items():
        data = {arm: records[uid, arm] for arm in ARMS if (uid, arm) in records}
        if not data:
            continue
        native = {arm: check_native(row, cap=protocol['natural_cap'], forced=False, item=item)
                  for arm, row in data.items()}
        check_match(list(native.values()), keys=INPUT_FIELDS, identity=uid)
        dataset = metric_dataset(item['dataset'])
        outcomes = {arm: metrics.score(dataset, row['prediction'], {'answers': item['answers']})
                    for arm, row in data.items()}
        rows[uid] = {
            'id': uid, 'parent': item['parent'], 'dataset': dataset, 'role': item['role'],
            'scores': {arm: row['raw_score'] for arm, row in outcomes.items()},
            'normalized_predictions': {arm: row['extracted'] for arm, row in outcomes.items()},
            'predictions': {arm: row['prediction'] for arm, row in data.items()},
            'output_token_ids': {arm: row['output_token_ids'] for arm, row in native.items()},
            'visual_tokens': next(iter(native.values()))['actual_keep_tokens'],
            'grid': next(iter(native.values()))['image_grid_thw'],
        }
    return rows, contract, metrics.metadata if metrics else None


def timing_analysis(timing_ids, items, records, protocol):
    repeats = range(protocol['timing_repeats'])
    cap = protocol['timing_cap']
    expected = [(uid, arm, repeat, cap) for uid in timing_ids for repeat in repeats for arm in ARMS]
    contract = qualified_roster(expected, records, 'fixed-length timing')
    blocks = defaultdict(list)
    for uid in timing_ids:
        item = items[uid]
        input_records = []
        for repeat in repeats:
            arm_records = {arm: check_native(records[uid, arm, repeat, cap], cap=cap, forced=True, item=item)
                           for arm in ARMS if (uid, arm, repeat, cap) in records}
            if arm_records:
                input_records.extend(arm_records.values())
            if len(arm_records) == len(ARMS):
                pair = (item['parent'], arm_records)
                blocks['all'].append(pair)
                blocks[metric_dataset(item['dataset'])].append(pair)
        if input_records:
            check_match(input_records, keys=INPUT_FIELDS, identity=uid)
    values = {label: cost_group(rows, ARMS, COST_FIELDS) for label, rows in blocks.items()} if contract['complete'] else {}
    for label, group in values.items():
        group['paired_blocks'] = len(blocks[label])
        group['cap'] = cap
    return values, contract


def natural_analysis(ids, items, records):
    paired = [(items[uid]['parent'], {arm: records[uid, arm]['native'] for arm in ARMS}) for uid in ids]
    result = cost_group(paired, ARMS, COST_FIELDS)
    for arm in ARMS:
        samples = [records[uid, arm] for uid in ids]
        result.setdefault('by_arm', {})[arm] = {
            'requests': len(samples),
            'truncated': sum(row['native']['truncated'] for row in samples),
            'empty': sum(not row['prediction'].strip() for row in samples),
            'resource_competed': sum(competed(row) for row in samples),
            'mean_generated_tokens': float(np.mean([row['native']['generated_tokens'] for row in samples])),
            'peak_allocated_bytes': max(row['native']['peak_allocated_bytes'] for row in samples),
        }
    return result


def assess(quality, fixed_cost, protocol):
    if not {'text_new', 'chart_overall'} <= quality.keys() or 'all' not in fixed_cost:
        return None
    text = quality['text_new']['contrasts']['screened_minus_stock']
    increment = quality['text_new']['contrasts']['screened_minus_direct']
    chart = quality['chart_overall']['contrasts']['screened_minus_stock']
    timing = fixed_cost['all']['by_field']['elapsed_ms']['screened']
    timing_margin = protocol.get('timing_limit_pct', TIMING_MARGIN_PCT)
    chart_margin = -protocol.get('chart_margin_pp', -CHART_MARGIN_PP)
    return {
        'text_point_target_met': text['delta_pp'] >= protocol.get('quality_target_pp', TEXT_TARGET_PP),
        'text_improvement_ci_above_zero': text['ci_pp'][0] > 0,
        'screened_point_better_than_direct': increment['delta_pp'] > 0,
        'screened_minus_direct_ci_above_zero': increment['ci_pp'][0] > 0,
        'fixed16_point_latency_within_margin': timing['over_stock_pct'] <= timing_margin,
        'fixed16_latency_ci_within_margin': timing['over_stock_ci_pct'][1] <= timing_margin,
        'chart_point_within_margin': chart['delta_pp'] >= chart_margin,
        'chart_ci_supports_noninferiority': chart['ci_pp'][0] > chart_margin,
        'chart_margin_pp': chart_margin,
        'fixed16_margin_pct': timing_margin,
        'text_target_pp': protocol.get('quality_target_pp', TEXT_TARGET_PP),
    }


def check_training(run, training, manifest, protocol):
    if training is None:
        return None
    path = run / 'training' / 'schedule.json'
    schedule = read(path)
    expected_seen = Counter({item['id']: protocol['epochs'] for item in manifest['train']})
    if (sha(path) != training['schedule_sha256'] or Counter(schedule['ids']) != expected_seen
            or schedule['epochs'] != protocol['epochs'] or schedule['seed'] != protocol['seed']
            or set(training['arms']) != set(ARMS[1:])):
        raise ValueError('Unmatched training schedule')
    summaries = training['arms']
    results = {}
    for arm in ARMS[1:]:
        summary = summaries[arm]
        if (summary['arm'] != arm or summary['optimizer_updates'] != len(schedule['ids'])
                or summary['seed'] != protocol['seed'] or not summary['final_step_only']
                or sha(summary['checkpoint']) != summary['checkpoint_sha256']):
            raise ValueError(f'Unmatched or mutated projector checkpoint for {arm}')
        updates = {}
        path = run / 'training' / arm / 'updates.jsonl'
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                entry = json.loads(line)
                step = entry['step']
                if not 1 <= step <= len(schedule['ids']) or entry['id'] != schedule['ids'][step-1]:
                    raise ValueError(f'Unexpected training example for {arm}/{step}')
                if (any(not math.isfinite(entry[field]) for field in ('ce', 'loss', 'gradient_norm'))
                        or entry['gradient_norm'] <= 0):
                    raise ValueError(f'Invalid committed gradient for {arm}/{step}')
                updates[step] = entry
        kd = [entry for entry in updates.values() if entry['kd'] is not None]
        if (len(updates) != len(schedule['ids']) or len(kd) != summary['distilled_exposures']
                or len({entry['id'] for entry in kd}) != summary['distilled_item_count']):
            raise ValueError(f'Incomplete or unmatched KD exposure log for {arm}')
        results[arm] = {'updates': len(updates), 'kd_exposures': len(kd), 'updates_sha256': sha(path)}
    if (results['sft']['kd_exposures'] != 0
            or results['direct']['kd_exposures'] != results['screened']['kd_exposures']
            or summaries['direct']['trainable_projection'] != summaries['screened']['trainable_projection']
            or summaries['sft']['trainable_projection'] != summaries['screened']['trainable_projection']):
        raise ValueError('Projector architecture or KD exposure count differs across controls')
    return results


def write_report(run, result, scores):
    output = run / 'analysis'
    output.mkdir(exist_ok=True)
    save(output / 'report.json', result)
    temporary = output / 'scores.jsonl.tmp'
    with temporary.open('w', encoding='utf-8') as handle:
        for row in scores.values():
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(output / 'scores.jsonl')

    lines = ['# 原生 R-res 投影层三组对照', '']
    audit = result['audit']
    lines += [f"自然问答 {audit['natural']['completed']}/{audit['natural']['expected']}，"
              f"固定长度计时 {audit['fixed_timing']['completed']}/{audit['fixed_timing']['expected']}。"]
    gate = result['gate']['decision']
    if gate:
        decision = {'run_training': '通过，允许进入三组训练', 'hold': '停在字段资格阶段'}.get(gate, gate)
        lines += [f'资格判定为{decision}。']
    for label, info in result['gate']['raw_recomputed'].items():
        label = {'gate': '独立新图', 'train': '训练字段图'}[label]
        lines += [f"{label}完成 {info['completed_families']} 个父图字段三元组。原生通过 {info['native_pass']}，"
                  f"放大通过 {info['teacher_pass']}，仅放大通过 {info['teacher_only_pass']}，"
                  f"仅原生通过 {info['native_only_pass']}。放大全通过且原生原题答错 {info['base_teacher_rescue_among_passes']}。"]
    summary = result['gate']['summary'] or {}
    if summary.get('reason'):
        reason = {'insufficient_independent_field_transfer': '独立字段图中放大通过数或救回数不足',
                  'insufficient_screened_training_families': '训练字段图中通过筛选的样本不足',
                  'direct_and_screened_exposures_identical': '匹配后两组蒸馏样本完全相同'}
        lines += [f"停止原因是{reason.get(summary['reason'], summary['reason'])}。"]
    training_gate = summary.get('train') or {}
    if selection := training_gate.get('selection'):
        lines += [f"直接蒸馏和筛选蒸馏各有 {len(selection['screened'])} 个教师监督样本，"
                  f"共享其中 {selection['direct_overlap']} 个。"]

    labels = {'text_new': 'TextVQA 新父图', 'chart_overall': 'ChartQA 整体抽样',
              'chart_human': 'ChartQA 人写题抽样', 'chart_augmented': 'ChartQA 自动题抽样',
              'chart_human_color': 'ChartQA 人写颜色题'}
    if result['quality']:
        lines += ['', '| 面板 | 题数 | 父图数 | 原生 | 普通微调 | 直接蒸馏 | 筛选蒸馏 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for panel, quality in result['quality'].items():
        values = ' | '.join(f'{quality["scores_pct"][arm]:.2f}%' for arm in ARMS)
        lines.append(f'| {labels[panel]} | {quality["questions"]} | {quality["parents"]} | {values} |')

    arm_labels = dict(zip(ARMS, ('原生', '普通微调', '直接蒸馏', '筛选蒸馏')))
    if result['quality']:
        lines += ['', '| 面板 | 配对比较 | 分差 pp | 父图配对 95% 区间 | 提分 | 掉分 | 零分→满分 | 满分→非满分 |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for panel, quality in result['quality'].items():
        salient = quality['contrasts'].items() if panel in ('text_new', 'chart_overall', 'chart_human_color') else ()
        for name, row in salient:
            arm, ref = name.split('_minus_')
            left, right = row['ci_pp']
            lines += [f'| {labels[panel]} | {arm_labels[arm]} − {arm_labels[ref]} | {row["delta_pp"]:+.2f} | '
                      f'[{left:+.2f}, {right:+.2f}] | {row["improved"]} | {row["harmed"]} | '
                      f'{row["zero_to_perfect"]} | {row["perfect_to_lower"]} |']

    if result['fixed_length_costs'] or result['natural_costs']:
        lines += ['', '| 计时范围 | 条件 | 请求总时延均值 ms | 首 token 均值 ms | 总时延相对原生 | 配对 95% 区间 |',
                  '| --- | --- | ---: | ---: | ---: | ---: |']
    fixed_labels = {'all': '合计', 'TextVQA_VAL': 'TextVQA', 'ChartQA_TEST': 'ChartQA'}
    for kind, groups in [('fixed', result['fixed_length_costs']), ('natural', result['natural_costs'])]:
        for name, group in groups.items():
            label = f'固定 {group["cap"]} · {fixed_labels[name]}' if kind == 'fixed' else f'自然回答 · {labels[name]}'
            for arm in ARMS:
                total = group['by_field']['elapsed_ms'][arm]
                first = group['by_field']['first_token_seconds'][arm]
                left, right = total['over_stock_ci_pct']
                lines += [f'| {label} | {arm_labels[arm]} | {total["mean"]:.2f} | {first["mean"]:.2f} | '
                          f'{total["over_stock_pct"]:+.2f}% | [{left:+.2f}%, {right:+.2f}%] |']

    assessment = result['assessment']
    if assessment:
        text = '达到' if assessment['text_point_target_met'] else '低于'
        timing = '在范围内' if assessment['fixed16_point_latency_within_margin'] else '超限'
        chart = '在界值内' if assessment['chart_point_within_margin'] else '低于界值'
        ni = '区间支持非劣' if assessment['chart_ci_supports_noninferiority'] else '区间尚不足以支持非劣'
        increment = '高于' if assessment['screened_point_better_than_direct'] else '未高于'
        lines += ['', f"筛选蒸馏相对原生的 TextVQA 点估计{text} {assessment['text_target_pp']:g}pp 目标，"
                  f'相对直接蒸馏的点估计{increment}零。固定长度总时延{timing}，ChartQA 整体分差点估计{chart}，{ni}。']
    lines += ['', '主评测使用十票 TextVQA 共识分和 ChartQA 原生 relaxed accuracy。区间按父图配对重采样，使用一个训练种子。',
              'ChartQA 整体使用预定均匀抽样，颜色题使用该抽样中的人写颜色题及额外补齐的同类题。公开 ChartQA 有项目历史曝光。',
              '固定长度计时为单请求端到端，另报自然回答时延与生成长度。',
              '逐题评分见 [scores.jsonl](scores.jsonl)，训练和原始记录复核见 [report.json](report.json)。', '']
    text_file = output / 'report.md.tmp'
    text_file.write_text('\n'.join(lines), encoding='utf-8')
    text_file.replace(output / 'report.md')


def analyze(run):
    run = Path(run).resolve()
    manifest = read(run / 'data' / 'manifest.json')
    protocol = read(run / 'protocol.json')
    summary_file = run / 'gate_summary.json'
    gate_summary = read(summary_file) if summary_file.is_file() else None
    training_file = run / 'training' / 'summary.json'
    training = read(training_file) if training_file.is_file() else None
    training_audit = check_training(run, training, manifest, protocol)
    fields = {'gate': ('split', 'id', 'variant', 'view'), 'qa': ('id', 'arm'),
              'timing': ('id', 'arm', 'repeat', 'cap')}
    panels = {kind: (keys, record_index(run / f'{kind}.jsonl', keys)) for kind, keys in fields.items()}
    gate_records, qa_records, timing_records = (panels[kind][1] for kind in fields)
    journal = journal_audit(run, panels)
    gate_raw = validate_gate(manifest, gate_summary, gate_records, protocol)

    evaluation = manifest['test'] + manifest['chart'] + manifest['chart_color']
    items = {row['id']: row for row in evaluation}
    if len(items) != len(evaluation):
        raise ValueError('Evaluation rows are not unique across roles')
    rows, natural_count, metrics = evaluate_qa(items, qa_records, protocol)
    timing_ids = id_list(manifest['timing'])
    fixed_costs, timing_count = timing_analysis(timing_ids, items, timing_records, protocol)
    if (qa_records or timing_records) and ((gate_summary or {}).get('decision') != 'run_training' or not training_audit):
        raise ValueError('Main evaluation output exists without passed qualification and matched training')

    groups = {
        'text_new': id_list(manifest['test']),
        'chart_overall': id_list(manifest['chart']),
        'chart_human': [item['id'] for item in manifest['chart'] if item['chart_split'] == 'test_human'],
        'chart_augmented': [item['id'] for item in manifest['chart'] if item['chart_split'] == 'test_augmented'],
        'chart_human_color': [item['id'] for item in manifest['chart'] + manifest['chart_color'] if is_human_color(item)],
    }
    complete = {name: ids for name, ids in groups.items()
                if ids and all(uid in rows and set(rows[uid]['scores']) == set(ARMS) for uid in ids)}
    quality = {name: score_group([rows[uid] for uid in ids], ARMS) for name, ids in complete.items()}
    natural_costs = {name: natural_analysis(ids, items, qa_records) for name, ids in complete.items()
                     if name in ('text_new', 'chart_overall', 'chart_human_color')}
    audits = [run / 'data' / 'manifest.json', run / 'protocol.json', summary_file, training_file,
              run / 'freeze.json', run / 'gate.jsonl', run / 'qa.jsonl', run / 'timing.jsonl']
    result = {
        'gate': {'decision': (gate_summary or {}).get('decision'), 'summary': gate_summary, 'raw_recomputed': gate_raw},
        'audit': {'natural': natural_count, 'fixed_timing': timing_count,
                  'training': training_audit, 'journal': journal,
                  'source_sha256': {str(path.relative_to(run)): sha(path) for path in audits if path.is_file()}},
        'quality': quality, 'natural_costs': natural_costs, 'fixed_length_costs': fixed_costs,
        'assessment': assess(quality, fixed_costs, protocol), 'training': training, 'metrics': metrics,
        'statistics': {'bootstrap_unit': 'source parent', 'draws': BOOTSTRAP_DRAWS, 'seed': BOOTSTRAP_SEED,
                       'score_weight': 'questions', 'timing_ratio': 'ratio of arithmetic means of paired requests',
                       'interval_multiplicity_adjusted': False},
    }
    write_report(run, result, rows)
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    analyze(args.run_dir)
