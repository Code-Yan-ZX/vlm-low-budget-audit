"""Independently audit the breadth or addendum ledger without writing to the run."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
from math import ceil, isclose, isfinite, prod
from pathlib import Path
import sqlite3
from statistics import fmean, median
from unicodedata import normalize

import numpy as np

from scripts.hawk_full.analyze_full import OfficialMetrics


SHORT_BASE = 'rres20'
FULL_BASE = 'full_stock'
LONG = ('connector_dense_long', 'connector_sparse_long')
VRH_SHORT = ('vrh_ablate_target', 'vrh_ablate_random')
VRH_FULL = tuple('full_' + name for name in VRH_SHORT)
SF = ('sfpruner', 'sfpruner_saliency', 'sfpruner_ridge')
MAIN_CONNECTORS = ('connector_dense_mean', 'connector_dense_premerger', *LONG,
                   'connector_native_detail', 'connector_native_smooth')
MAIN_DECODER = ('decoder_block_early', 'decoder_block_middle', 'decoder_block_late',
                'decoder_head_ablate_target', 'decoder_head_ablate_random',
                'decoder_visual_gain_target', 'decoder_visual_gain_random')
MAIN_COUNTS = {'text_train': 24, 'text_val': 24, 'chart_color': 24,
               'chart_general': 12, 'real': 16, 'edit': 12}
ADDENDUM_COUNTS = {'text_train': 12, 'text_val': 12, 'chart_color': 12,
                   'chart_general': 4, 'real': 8, 'edit': 12}
IDENTITIES = {
    'connector_dense_identity': SHORT_BASE, 'connector_premerger_identity': SHORT_BASE,
    'decoder_identity': SHORT_BASE, 'vrh_identity': SHORT_BASE, 'full_vrh_identity': FULL_BASE,
}
REGISTERED_CONTRASTS = {
    'connector_dense_premerger': 'connector_dense_mean',
    LONG[0]: LONG[1], 'connector_native_detail': 'connector_native_smooth',
    'decoder_head_ablate_target': 'decoder_head_ablate_random',
    'decoder_visual_gain_target': 'decoder_visual_gain_random',
    SF[0]: 'hawk20', SF[2]: SF[1], VRH_SHORT[0]: VRH_SHORT[1],
    VRH_FULL[0]: VRH_FULL[1],
}
CAP = {'qa': 64, 'timing': 16, 'warmup': 16, 'gate': 1}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def exact(text):
    return ' '.join(normalize('NFKC', text).casefold().strip().rstrip('.!?').split())


def digest_file(path):
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def compare(actual, expected, label, errors):
    if isinstance(expected, dict) and isinstance(actual, dict) and actual.keys() == expected.keys():
        for key in expected:
            compare(actual[key], expected[key], f'{label}.{key}', errors)
    elif isinstance(expected, list) and isinstance(actual, list) and len(actual) == len(expected):
        for index, (act, exp) in enumerate(zip(actual, expected)):
            compare(act, exp, f'{label}[{index}]', errors)
    elif type(expected) is float and type(actual) in (int, float):
        if not isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9):
            errors.append(f'{label}: actual={actual}, expected={expected}')
    elif actual != expected:
        errors.append(f'{label}: actual={str(actual)[:240]}, expected={str(expected)[:240]}')


def frozen_files(path, ledger_hash, errors):
    checked = 0
    if ledger_hash is not None:
        compare(digest_file(path), ledger_hash, 'freeze ledger digest', errors)
    for entry in read(path)['files']:
        source = Path(entry['path'])
        if not source.is_file():
            errors.append(f'missing frozen input: {source}')
        elif entry.get('verified_weight_stat'):
            stat = source.stat()
            compare((stat.st_size, stat.st_mtime_ns), (entry['size'], entry['mtime_ns']), str(source), errors)
        else:
            compare(digest_file(source), entry['sha256'], str(source), errors)
        checked += 1
    return checked


def ledger_snapshot(path):
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=30)) as database:
        database.execute('PRAGMA query_only=ON')
        database.execute('BEGIN')
        quick_check = database.execute('PRAGMA quick_check').fetchall()
        records, promoted = [], Counter()
        for row in database.execute('SELECT kind,id,arm,repeat,cap,dataset,parent,payload_json FROM records'):
            records.append((tuple(row[:5]), row[5], row[6], json.loads(row[7])))
            promoted[(*row[:5], row[7])] += 1
        metadata = {key: json.loads(value) for key, value in database.execute('SELECT key,value FROM metadata')}
        attempt_counts = dict(database.execute('SELECT status,COUNT(*) FROM attempts GROUP BY status'))
        qualified = Counter(tuple(row) for row in database.execute('''
            SELECT kind,id,arm,repeat,cap,payload_json FROM attempts WHERE status='qualified'
        '''))
        events = dict(database.execute('SELECT kind,COUNT(*) FROM events GROUP BY kind'))
    return records, metadata, attempt_counts, events, quick_check, promoted == qualified


def tensor_is_exact(record, shape):
    if not record or record['shape'] != shape or record['dtype'] != 'torch.int64':
        return False
    values = np.asarray(record['values'], dtype=np.int64)
    return list(values.shape) == shape and sha256(values.tobytes()).hexdigest() == record['sha256']


def expected_reference(arm):
    if arm in IDENTITIES:
        return IDENTITIES[arm]
    if arm in VRH_FULL:
        return FULL_BASE
    if arm in SF:
        return 'hawk20'
    if arm in VRH_SHORT or arm.startswith(('connector_', 'decoder_')):
        return SHORT_BASE
    return None


def compare_interfaces(key, result, pair, errors):
    kind, _, arm, _, _ = key
    if arm in LONG:
        _, height, width = pair['image_grid_thw'][0]
        if (result['image_grid_thw'], result['actual_keep_tokens']) != ([[1, 2 * height, 2 * width]], 4 * pair['actual_keep_tokens']):
            errors.append(f'{key}: incorrect long crossover geometry')
        return
    fields = ('image_grid_thw', 'input_ids_sha256', 'actual_keep_tokens', 'original_prompt_tokens', 'kept_prompt_tokens')
    if any(result[field] != pair[field] for field in fields):
        errors.append(f'{key}: comparison changed input budget or source IDs')
    if kind == 'gate' and arm not in SF:
        for name in ('position_ids', 'cache_position'):
            if result['runtime']['prefill'][name] != pair['runtime']['prefill'][name]:
                errors.append(f'{key}: comparison changed native {name}')
        if arm in IDENTITIES and (result['first_logits_sha256'], result['raw_generated_ids']) != (
                pair['first_logits_sha256'], pair['raw_generated_ids']):
            errors.append(f'{key}: no-op output differs from stock')


def audit_request(key, result, item, errors):
    kind, _, arm, repeat, cap = key
    n, keep = result['initial_visual_tokens'], result['actual_keep_tokens']
    tokens = result['generated_tokens']
    prompt, retained = result['original_prompt_tokens'], result['kept_prompt_tokens']
    runtime = result['runtime']
    forced = kind != 'qa'
    pruning = arm == 'hawk20' or arm in SF
    grid = result['image_grid_thw']
    checks = {
        'registered cap': cap == CAP.get(kind),
        'registered repeat': repeat in ((0, 1) if kind == 'timing' else (0,)),
        'model input': result['prompt'] == item['prompt'] and result['image_path'] == item['image_path'],
        'committed request': result['status'] == 'complete' and not result['deadline_exceeded_on_return']
                            and not result['budget_interrupted'] and all(result['runtime_integrity'].values()),
        'image geometry': len(grid) == 1 and grid[0][0] == 1 and n * 4 == prod(grid[0]),
        'keep budget': keep == (ceil(.2 * n) if pruning else n),
        'prompt accounting': result['input_ids_shape'] == [1, prompt] and retained == prompt - n + keep,
        'native cache': runtime['prefill_cache_length'] == retained and runtime['cache_layers'] == 28
                        and runtime['cache_sequence_length'] == retained + tokens - 1
                        and runtime['decode_forward_count'] == tokens - 1
                        and runtime['decode_cache_lengths_consecutive'],
        'output budget': forced == result['force_length'] and 0 < tokens <= cap
                         and tokens == len(result['output_token_ids']) and (not forced or tokens == cap),
        'clean fixed requests': not forced or not result['resource']['resource_competed'],
        'latency accounting': 0 < result['first_logits_seconds'] <= result['first_token_seconds']
                              <= result['elapsed_seconds'] <= result['complete_wall_ms'] / 1000 + 1e-9
                              and isfinite(result['complete_wall_ms']),
    }
    if kind == 'gate':
        prefill = runtime['prefill']
        raw_ids = result['raw_generated_ids']
        checks.update({
            'gate first logits': result['first_logits_finite'] and len(result['first_logits_sha256']) == 64,
            'gate positions': tensor_is_exact(prefill['position_ids'], [3, 1, retained]),
            'gate cache locations': tensor_is_exact(prefill['cache_position'], [retained])
                                    and prefill['cache_position']['values'] == list(range(retained)),
            'gate raw output': len(raw_ids) == retained + tokens and raw_ids[-tokens:] == result['output_token_ids'],
        })
        if not pruning:
            checks['gate input hash'] = sha256(np.asarray(raw_ids[:retained], dtype=np.int64).tobytes()).hexdigest() == result['input_ids_sha256']
        elif result['keep_indices'] is not None:
            indices = result['keep_indices']
            checks['gate HAWK keep map'] = (indices == sorted(set(indices)) and len(indices) == retained
                                            and 0 <= indices[0] <= indices[-1] < prompt)
    for name, passed in checks.items():
        if not passed:
            errors.append(f'{key}: {name}')


def bootstrap(values, clusters=None):
    rng = np.random.default_rng(20261124)
    if clusters is None:
        indices = rng.integers(len(values), size=(5000, len(values)))
        estimates = np.asarray(values, dtype=np.float64)[indices].mean(axis=1)
    else:
        cluster_sums, cluster_sizes = defaultdict(float), Counter()
        for cluster, value in zip(clusters, values, strict=True):
            cluster_sums[cluster] += value
            cluster_sizes[cluster] += 1
        sums = np.asarray(list(cluster_sums.values()), dtype=np.float64)
        sizes = np.asarray([cluster_sizes[cluster] for cluster in cluster_sums])
        draws = rng.integers(len(sums), size=(5000, len(sums)))
        estimates = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return (100 * np.quantile(estimates, (.025, .975))).tolist()


def contrast(ids, scores, arm, ref, clusters=None):
    matched = [uid for uid in ids if arm in scores[uid] and ref in scores[uid]]
    rows = [scores[uid] for uid in matched]
    if not rows:
        return None
    differences = [row[arm] - row[ref] for row in rows]
    return {'n': len(rows), 'arm_score_pct': 100 * fmean(row[arm] for row in rows),
            'reference_score_pct': 100 * fmean(row[ref] for row in rows),
            'delta_pp': 100 * fmean(differences),
            'ci_pp': bootstrap(differences, None if clusters is None else [clusters[uid] for uid in matched]),
            'improved': sum(value > 1e-10 for value in differences),
            'worsened': sum(value < -1e-10 for value in differences)}


def vrh_factorial(groups, scores, edit_clusters):
    short_target, short_random = VRH_SHORT
    full_target, full_random = VRH_FULL
    names = (SHORT_BASE, FULL_BASE, *VRH_SHORT, *VRH_FULL)
    result = {}
    for group, ids in groups.items():
        matched = [uid for uid in ids if all(name in scores[uid] for name in names)]
        rows = [scores[uid] for uid in matched]
        if not rows:
            continue
        short = [row[short_target] - row[short_random] for row in rows]
        full = [row[full_target] - row[full_random] for row in rows]
        interaction = [s - f for s, f in zip(short, full)]
        result[group] = {'n': len(rows), 'scores_pct': {name: 100 * fmean(row[name] for row in rows) for name in names},
                         'short_target_minus_random_pp': 100 * fmean(short),
                         'full_target_minus_random_pp': 100 * fmean(full),
                         'interaction_pp': 100 * fmean(interaction),
                         'interaction_ci_pp': bootstrap(interaction, [edit_clusters[uid] for uid in matched]
                                                        if group == 'edit' else None)}
    return result


def connector_factorial(groups, scores, edit_clusters):
    """Contrast vision density across both interfaces on complete paired rows."""
    dense_long, sparse_long = LONG
    dense_short = 'connector_dense_mean'
    names = (SHORT_BASE, dense_short, sparse_long, dense_long)
    result = {}
    for group, ids in groups.items():
        matched = [uid for uid in ids if all(name in scores[uid] for name in names)]
        rows = [scores[uid] for uid in matched]
        if not rows:
            continue
        short = [row[dense_short] - row[SHORT_BASE] for row in rows]
        long = [row[dense_long] - row[sparse_long] for row in rows]
        interaction = [lo - sh for sh, lo in zip(short, long)]
        result[group] = {'n': len(rows), 'scores_pct': {name: 100 * fmean(row[name] for row in rows) for name in names},
                         'dense_minus_sparse_short_pp': 100 * fmean(short),
                         'dense_minus_sparse_long_pp': 100 * fmean(long),
                         'interaction_long_minus_short_pp': 100 * fmean(interaction),
                         'interaction_ci_pp': bootstrap(interaction, [edit_clusters[uid] for uid in matched]
                                                        if group == 'edit' else None)}
    return result


def registered_roster(addendum, gates, errors):
    baselines = {SHORT_BASE, 'uniform118', 'hawk20'}
    if addendum:
        baselines.add(FULL_BASE)
        dependencies = {VRH_SHORT: {'vrh_identity'}, VRH_FULL: {'full_vrh_identity'}}
    else:
        dependencies = {MAIN_CONNECTORS: {'connector_dense_identity', 'connector_premerger_identity'},
                        MAIN_DECODER: {'decoder_identity'}}
    candidates = {*SF, *(arm for family in dependencies for arm in family)}
    identities = {identity for family in dependencies.values() for identity in family}
    all_arms = baselines | candidates
    expected_gates = (all_arms | identities) - (baselines if addendum else {SHORT_BASE})
    compare(set(gates), expected_gates, 'registered gate arms', errors)
    passed = {arm for arm in candidates if gates.get(arm, {}).get('passed')}
    for family, required in dependencies.items():
        if not all(gates.get(identity, {}).get('passed') for identity in required):
            passed.difference_update(family)
    return all_arms, baselines | passed


def derive_presentation(records, items, targets, groups, legacy_report, edit_clusters):
    metrics = OfficialMetrics()
    scores = {uid: {} for uid in items}
    timings, qa = defaultdict(dict), defaultdict(Counter)
    for key, _, _, row in records:
        kind, uid, arm, repeat, _ = key
        if kind == 'timing':
            timings[arm][uid, repeat] = row
        if kind != 'qa':
            continue
        item, target, answer = items[uid], targets[uid], row['text']
        if item['group'] == 'edit':
            score = float(exact(answer) == exact(target['exact_answer']))
        else:
            dataset = 'TextVQA_VAL' if item['group'] == 'text_train' else item['dataset']
            score = metrics.score(dataset, answer, target)['raw_score']
        scores[uid][arm] = score
        qa[arm].update(n=1, empty=int(not answer.strip()), truncated=int(row['truncated']),
                       competed=int(row['resource']['resource_competed']))
    timing_stats = {}
    for arm, keyed in timings.items():
        rows = keyed.values()
        walls = [row['complete_wall_ms'] for row in rows]
        timing_stats[arm] = {'n': len(walls), 'median_ms': median(walls), 'mean_ms': fmean(walls),
                             'ttft_median_ms': median(row['first_token_seconds'] * 1000 for row in rows),
                             'median_visual_tokens': median(row['actual_keep_tokens'] for row in rows)}
        base = timings.get(SHORT_BASE, {})
        common = keyed.keys() & base.keys()
        if arm != SHORT_BASE and common:
            timing_stats[arm]['mean_paired_add_ms'] = fmean(keyed[k]['complete_wall_ms'] - base[k]['complete_wall_ms'] for k in common)
    families = defaultdict(list)
    for uid in groups['edit']:
        families[items[uid]['family_id']].append(uid)
    arms = qa.keys() | timings.keys()
    summaries = {}
    contrasts = REGISTERED_CONTRASTS
    if legacy_report:
        contrasts = contrasts | {'connector_dense_mean': LONG[1]}
    for arm in sorted(arms):
        primary_reference = FULL_BASE if arm in VRH_FULL and not legacy_report else SHORT_BASE
        references = {primary_reference, 'uniform118', contrasts.get(arm, primary_reference)} & arms
        edit = [family for family in families.values() if all(arm in scores[uid] for uid in family)]
        summaries[arm] = {'vs': {ref: {name: contrast(ids, scores, arm, ref, edit_clusters if name == 'edit' else None)
                                      for name, ids in groups.items()}
                                 for ref in references},
                          'qa': dict(qa[arm]), 'edit_complete_families': len(edit),
                          'edit_all_correct': sum(all(scores[uid][arm] == 1 for uid in family) for family in edit)}
    return {'groups': {group: len(ids) for group, ids in groups.items()}, 'summaries': summaries,
            'scores': scores if arms else {}, 'timing': timing_stats}, scores


def audit_run(run, primary, allow_partial):
    errors = []
    run_status = read(run / 'status.json')
    terminal = run_status['stage'] == 'inference_complete'
    if not terminal and not allow_partial:
        raise ValueError(f'Run is {run_status["stage"]}; use --allow-partial for an in-progress audit')
    records, metadata, attempts, events, quick_check, linked = ledger_snapshot(run / 'requests.sqlite')
    compare(quick_check, [('ok',)], 'SQLite quick_check', errors)
    compare(linked, True, 'one byte-identical qualified attempt per record', errors)
    if terminal:
        compare(attempts.get('started', 0), 0, 'terminal unfinished requests', errors)
        compare(attempts.get('returned_unvalidated', 0), 0, 'terminal unclassified requests', errors)
    arms = metadata.get('qualified_arms', [])
    frozen_count = frozen_files(run / 'freeze.json', metadata.get('freeze_sha256'), errors)
    panel, targets = read(run / 'panel.json'), read(run / 'targets_private.json')
    items = {item['id']: item for item in panel['items']}
    group_ids = [uid for group in panel['groups'].values() for uid in group]
    compare(Counter(group_ids), Counter(items.keys()), 'manifest group partition', errors)
    compare(set(targets), set(items), 'private target coverage', errors)
    groups = {'text_all': panel['groups']['text_train'] + panel['groups']['text_val'], **panel['groups']}
    counts = Counter(key[0] for key, _, _, _ in records)
    status_arms = set(run_status.get('arms', ()))
    addendum = FULL_BASE in arms or (run / 'snapshot/navigation/docs/rres_breadth_addendum_prereg_20261124.md').is_file()
    if terminal or arms:
        compare({k: len(ids) for k, ids in panel['groups'].items()},
                ADDENDUM_COUNTS if addendum else MAIN_COUNTS, 'registered panel size', errors)
        compare(len(panel['gates']), 2, 'registered gate inputs', errors)
        compare(len({items[uid]['parent'] for uid in panel['timing']}), 8, 'registered independent timing parents', errors)
    if terminal:
        compare(dict(counts), run_status['count'], 'terminal ledger totals', errors)
        compare(set(arms), status_arms, 'terminal qualified arms', errors)
        compare(run_status['exit_code'], 0, 'exit code', errors)

    row_map = {key: row for key, _, _, row in records}
    gates = read(run / 'gpu_gates.json') if (run / 'gpu_gates.json').exists() else {}
    gate_arms = {arm for arm, gate in gates.items() if gate['passed']}
    planned_arms = set()
    if terminal or arms:
        planned_arms, independently_qualified = registered_roster(addendum, gates, errors)
        compare(set(arms), independently_qualified, 'qualification recomputed from gate outcomes', errors)
    expected = {(kind, uid, arm, repeat, CAP[kind]) for arm in arms for kind, ids, repeats in (
        ('qa', items.keys(), (0,)), ('warmup', panel['timing'][:1], (0,)),
        ('timing', panel['timing'], (0, 1)), ('gate', panel['gates'], (0,)),
    ) for uid in ids for repeat in repeats}
    finished_gates = {('gate', uid, arm, 0, 1) for arm in gate_arms for uid in panel['gates']}
    planned = expected | finished_gates
    missing_keys = planned - row_map.keys()
    interrupted = set(run_status.get('interrupted_arms', {}))
    unexpected_missing = {key for key in missing_keys if key[0] == 'gate' or key[2] not in interrupted}
    failed_gates = {arm for arm, gate in gates.items() if not gate['passed']}
    extra = row_map.keys() - planned
    unexpected_extra = {key for key in extra if key[0] != 'gate' or key[2] not in failed_gates}
    if terminal and unexpected_missing:
        errors.append(f'{len(unexpected_missing)} missing registered requests: {sorted(unexpected_missing)[:8]}')
    if unexpected_extra and terminal:
        errors.append(f'{len(unexpected_extra)} unregistered requests: {sorted(unexpected_extra)[:8]}')
    for key, dataset, parent, result in records:
        kind, uid, arm, repeat, cap = key
        item = items[uid]
        reference = expected_reference(arm)
        compare((dataset, parent, result['id'], result['dataset'], result['parent']),
                (item['dataset'], item['parent'], uid, dataset, parent), f'{key} source identity', errors)
        audit_request(key, result, item, errors)
        pair = row_map.get((kind, uid, reference, repeat, cap))
        if pair is not None:
            compare_interfaces(key, result, pair, errors)
        elif terminal and reference is not None:
            errors.append(f'{key}: lacks recorded native interface reference')
        if arm == LONG[0] and (long_control := row_map.get((kind, uid, LONG[1], repeat, cap))) is not None:
            compare_interfaces((kind, uid, 'crossover_equal_length', repeat, cap), result, long_control, errors)

    primary_report = read(primary) if primary.is_file() else None
    legacy_report = primary_report is not None and 'expected' not in primary_report
    edit_clusters = {uid: items[uid]['family_id'] for uid in groups['edit']}
    clustered_report = primary_report is None or primary_report.get('edit_bootstrap_unit') == 'family_id'
    derivation, scores = derive_presentation(records, items, targets, groups, legacy_report,
                                           edit_clusters if clustered_report else None)
    derivation['attempts'] = attempts
    earlier = len(errors)
    if primary_report is not None:
        if not legacy_report:
            derivation.update(expected=run_status.get('arms', []), status=run_status['stage'],
                              interrupted_arms=run_status.get('interrupted_arms', {}), gpu_gates=gates)
        if clustered_report:
            derivation['edit_bootstrap_unit'] = 'family_id'
        compare(derivation, primary_report, 'independently recomputed primary report', errors)
    elif not allow_partial:
        errors.append(f'Primary report not available: {primary}')
    return {'run': str(run), 'stage': run_status['stage'], 'records': dict(counts), 'attempts': attempts,
            'events': events, 'qualified_arms': arms, 'planned_arms': sorted(planned_arms),
            'gate_failed_arms': sorted(failed_gates),
            'interrupted_arms': sorted(interrupted), 'frozen_files_checked': frozen_count,
            'registered_missing_by_arm_and_kind': {arm: dict(Counter(key[0] for key in missing_keys if key[2] == arm))
                                                    for arm in sorted({key[2] for key in missing_keys})},
            'scores_recomputed': sum(len(row) for row in scores.values()), 'gate_position_records_checked': counts['gate'],
            'primary_report_checked': primary_report is not None, 'primary_report_errors': len(errors) - earlier,
            'vrh_factorial': vrh_factorial(groups, scores, edit_clusters),
            'connector_factorial': connector_factorial(groups, scores, edit_clusters),
            'derived': derivation,
            'complete_requested_scope': terminal and not missing_keys and not failed_gates and not interrupted,
            'error_count': len(errors), 'errors': errors}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--primary', type=Path)
    parser.add_argument('--output', type=Path, help='Optional new JSON path, never overwrites existing results')
    parser.add_argument('--allow-partial', action='store_true')
    arguments = parser.parse_args()
    run_dir = arguments.run.resolve()
    result = audit_run(run_dir, arguments.primary or run_dir / 'analysis/report.json', arguments.allow_partial)
    if arguments.output is not None:
        with arguments.output.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
    brief = {key: value for key, value in result.items() if key != 'derived'}
    print(json.dumps(brief, indent=2, ensure_ascii=False, allow_nan=False))
    raise SystemExit(bool(result['error_count']))
