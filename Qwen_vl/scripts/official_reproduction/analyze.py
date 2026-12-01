"""CPU-only analysis of durable official-reproduction records.

The analyzer does not import torch, Transformers, an adapter, or a model. It
scores saved raw text with the pinned official Q-Zoom evaluator functions.
Missing/duplicate/failed attempts remain explicit; no best attempt or arm is
selected. Reports are published to new versioned directories only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys

QWEN = Path(__file__).resolve().parents[2]
if str(QWEN) not in sys.path:
    sys.path.insert(0, str(QWEN))
from scripts.official_reproduction.data import helpers

PROFILE = 'qzoom_official_lmms'
BOOTSTRAPS = 2000
EPS = 1e-12


def mean(values):
    return statistics.mean(values) if values else None


def median(values):
    return statistics.median(values) if values else None


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def read_json(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), digest_bytes(raw)


def percentile(sorted_values, fraction):
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (position - lo)


def bootstrap_parent_delta(rows, key):
    """Equal-parent paired bootstrap; the panel has exactly one QA per parent."""
    by_parent = defaultdict(list)
    for row in rows:
        by_parent[row['parent']].append(row['delta'])
    values = [statistics.mean(v) for _, v in sorted(by_parent.items())]
    if not values:
        return {'parent_count': 0, 'replicates': BOOTSTRAPS, 'mean_delta': None,
                'exploratory_percentile95_CI': None}
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    resampled = sorted(statistics.mean(rng.choices(values, k=len(values)))
                       for _ in range(BOOTSTRAPS))
    return {'parent_count': len(values), 'replicates': BOOTSTRAPS, 'seed': seed,
            'mean_delta': statistics.mean(values),
            'exploratory_percentile95_CI': [percentile(resampled, .025), percentile(resampled, .975)],
            'unit': 'score fraction (multiply by100 for percentage points)',
            'multiple_comparison_adjustment': False,
            'interpretation': 'Exploratory interval on the observed paired exposed panel; partial panels are not final conclusions.'}


def method_for(group_name, group):
    return str(group.get('method') or group.get('family') or group_name.split('_')[0])


def load_protocols(run, override=None):
    paths = sorted(run.glob('protocol*.json')) if override is None else [Path(p) for p in override]
    groups, sources, errors = {}, [], []
    for path in paths:
        data, sha = read_json(path)
        if not isinstance(data.get('groups'), dict):
            continue
        sources.append({'path': str(path.resolve()), 'sha256_of_read_snapshot': sha})
        for name, group in data['groups'].items():
            if name in groups and groups[name] != group:
                errors.append({'kind': 'conflicting_protocol_group', 'group': name, 'path': str(path)})
                continue
            groups[name] = group
    if not groups:
        errors.append({'kind': 'no_protocol_groups', 'paths_checked': [str(p) for p in paths]})
    arms = {}
    for group_name, group in groups.items():
        family = method_for(group_name, group)
        for arm in group.get('arms', []):
            key = (family, arm['name'])
            if key in arms and arms[key]['definition'] != arm:
                errors.append({'kind': 'conflicting_arm_definition', 'method': family, 'arm': arm['name']})
                continue
            if key not in arms:
                arms[key] = {'method': family, 'name': arm['name'], 'definition': arm, 'groups': []}
            arms[key]['groups'].append(group_name)
    return groups, arms, sources, errors


def read_events(run, groups):
    rows, sources, errors, warnings = [], [], [], []
    excluded = {'data', 'analysis_smoke', 'hilo_setup', 'qzoom_setup', 'environment', 'env'}
    for path in sorted(run.rglob('events.jsonl')):
        relative = path.relative_to(run)
        if any(part.startswith('analysis_') or part.startswith('smoke') or part in excluded
               for part in relative.parts[:-1]):
            continue
        raw = path.read_bytes()
        sources.append({'path': str(path.resolve()), 'sha256_of_read_snapshot': digest_bytes(raw),
                        'snapshot_bytes': len(raw)})
        context_group = None
        parsed = []
        decoded_lines = raw.decode('utf-8').splitlines()
        for line_no, line in enumerate(decoded_lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError('Event is not an object')
            except Exception as exc:
                finding = {'kind': 'event_parse_error', 'path': str(path), 'line': line_no, 'error': repr(exc),
                           'may_be_in_progress_tail': line_no == len(decoded_lines)}
                if finding['may_be_in_progress_tail']:
                    finding['interpretation'] = 'Preserved incomplete/nondecision tail; excluded from decision records. Expected unique QA/timing coverage must still be supplied by durable complete lines.'
                    warnings.append(finding)
                else:
                    errors.append(finding)
                continue
            if row.get('group') in groups:
                context_group = row['group']
            parsed.append(dict(row, _source_file=str(path.resolve()), _source_line=line_no))
        # Start is usually the first event; applying its group to earlier rows
        # also handles a stopped-before-load event which contains no group.
        if context_group is None:
            candidates = [name for name in groups if name in relative.parts or name in str(relative)]
            if len(candidates) == 1:
                context_group = candidates[0]
        for row in parsed:
            row['_group'] = row.get('group', context_group)
            rows.append(row)
    return rows, sources, errors, warnings


def event_arm(row, groups, arms):
    group_name = row.get('_group')
    if group_name in groups:
        key = (method_for(group_name, groups[group_name]), row.get('arm'))
        if key in arms and group_name in arms[key]['groups']:
            return key
    candidates = [key for key in arms if key[1] == row.get('arm')]
    return candidates[0] if len(candidates) == 1 else None


def token_record(row):
    result = row.get('result', {})
    ids = result.get('output_token_ids')
    declared = result.get('generated_tokens')
    n = len(ids) if isinstance(ids, list) else declared
    errors = []
    if not isinstance(ids, list):
        errors.append('missing_output_token_ids')
    if not isinstance(n, int) or n < 0:
        errors.append('invalid_generated_tokens')
    elif n == 0:
        errors.append('zero_generated_tokens')
    if declared is not None and isinstance(ids, list) and declared != len(ids):
        errors.append('generated_token_count_mismatch')
    cap = row.get('cap')
    reached = isinstance(n, int) and isinstance(cap, int) and n >= cap
    force = row.get('force_length', result.get('force_length', False))
    stopped = result.get('stopped_on_eos')
    eos_ids = result.get('eos_token_ids')
    if stopped is None and isinstance(ids, list) and ids and isinstance(eos_ids, list):
        stopped = ids[-1] in eos_ids
    if force:
        truncated, truncation_kind = False, 'fixed_length_cost_call_not_natural_truncation'
    elif isinstance(result.get('truncated'), bool):
        truncated, truncation_kind = result['truncated'], 'explicit_runtime_flag'
    elif isinstance(stopped, bool):
        truncated, truncation_kind = bool(reached and not stopped), 'EOS_aware_cap_check'
    else:
        truncated, truncation_kind = None, 'unknown_EOS_status_cap_reached_possible_truncation'
    return {'generated_tokens': n, 'output_token_ids': ids, 'cap': cap,
            'cap_reached': reached, 'stopped_on_eos': stopped,
            'truncated': truncated, 'truncation_kind': truncation_kind,
            'errors': errors}


def has_payload(value):
    if value is None:
        return False
    if isinstance(value, (list, dict, str)):
        return bool(value) and (any(has_payload(x) for x in value) if isinstance(value, list) else True)
    return True


def roi_record(result):
    explicit = result.get('roi_triggered')
    if isinstance(explicit, bool):
        insertion, evidence = explicit, 'explicit_roi_triggered_runtime_flag'
    elif 'bbox_image_grid_thw' in result:
        insertion = has_payload(result['bbox_image_grid_thw'])
        evidence = 'post_generation_bbox_image_grid_thw_trace'
    else:
        insertion, evidence = None, 'no_runtime_insertion_trace'
    return {'configured_two_stage_roi': result.get('two_stage_roi'),
            'insertion_trace_observed': insertion, 'evidence': evidence,
            'high_res_pred': result.get('high_res_pred'),
            'bbox_image_grid_thw': result.get('bbox_image_grid_thw'),
            'roi_surrounding_bbox': result.get('roi_surrounding_bbox'),
            'initial_visual_tokens': result.get('initial_visual_tokens', result.get('visual_tokens')),
            'post_roi_visual_tokens': result.get('post_roi_visual_tokens', result.get('visual_token_num')),
            'interpretation': 'Configuration and observed runtime trace only; neither demonstrates a causal quality benefit from ROI.'}


def roi_summary(records):
    def count(field):
        return dict(Counter('unknown' if r['roi'][field] is None else str(r['roi'][field]).lower()
                            for r in records))
    initial = [r['roi']['initial_visual_tokens'] for r in records if numeric(r['roi']['initial_visual_tokens'])]
    final = [r['roi']['post_roi_visual_tokens'] for r in records if numeric(r['roi']['post_roi_visual_tokens'])]
    return {'questions_with_runtime_record': len(records),
            'configured_two_stage_roi_counts': count('configured_two_stage_roi'),
            'insertion_trace_observed_counts': count('insertion_trace_observed'),
            'questions_with_high_res_score_trace': sum(r['roi']['high_res_pred'] is not None for r in records),
            'initial_visual_tokens_median': median(initial),
            'post_roi_visual_tokens_median': median(final),
            'interpretation': 'Metadata/configuration alone is not branch execution or ROI efficacy. Bbox traces are runtime insertion evidence, not a causal effect estimate.'}


def timing_summary(key, dataset, cap, rows, items, timing_ids):
    expected_ids = [i for i in timing_ids if items[i]['dataset'] == dataset]
    selected = [r for r in rows if r['_arm_key'] == key and r.get('dataset') == dataset and r.get('cap') == cap]
    indexed = defaultdict(list)
    errors = []
    for row in selected:
        indexed[(row.get('id'), row.get('repeat', row.get('rep')))].append(row)
    duplicates = [{'id': i, 'repeat': repeat, 'sources': [[r['_source_file'], r['_source_line']] for r in rr]}
                  for (i, repeat), rr in indexed.items() if len(rr) > 1]
    expected = {(i, repeat) for i in expected_ids for repeat in range(3)}
    missing = [{'id': i, 'repeat': repeat} for i, repeat in sorted(expected - set(indexed))]
    unexpected = [{'id': i, 'repeat': repeat} for i, repeat in indexed if (i, repeat) not in expected]
    per_parent = []
    valid_calls = 0
    for iid in expected_ids:
        valid = []
        for repeat in range(3):
            rr = indexed.get((iid, repeat), [])
            if len(rr) != 1:
                continue
            row = rr[0]
            token = token_record(row)
            problems = list(token['errors'])
            if token['generated_tokens'] != cap:
                problems.append('fixed_generated_length_not_cap')
            if row.get('force_length', row.get('result', {}).get('force_length')) is not True:
                problems.append('not_marked_force_length')
            for field in ('elapsed_seconds', 'first_logits_seconds'):
                if not numeric(row.get(field)) or row[field] < 0:
                    problems.append('invalid_' + field)
            if (numeric(row.get('elapsed_seconds')) and numeric(row.get('first_logits_seconds'))
                    and row['first_logits_seconds'] > row['elapsed_seconds'] + 1e-9):
                problems.append('first_logits_after_request_elapsed')
            if row.get('parent') != items[iid]['parent']:
                problems.append('parent_identity_mismatch')
            if problems:
                errors.append({'id': iid, 'repeat': repeat, 'problems': problems})
            else:
                valid.append(row)
                valid_calls += 1
        elapsed = [r['elapsed_seconds'] for r in valid]
        logits = [r['first_logits_seconds'] for r in valid]
        per_parent.append({'id': iid, 'parent': items[iid]['parent'], 'valid_repetitions': len(valid),
                           'complete_3rep': len(valid) == 3,
                           'median_elapsed_ms_observed': None if not elapsed else 1000 * statistics.median(elapsed),
                           'median_first_logits_ms_observed': None if not logits else 1000 * statistics.median(logits),
                           'peak_allocated_bytes': max((r.get('peak_allocated_bytes', 0) for r in valid), default=None),
                           'peak_reserved_bytes': max((r.get('peak_reserved_bytes', 0) for r in valid), default=None)})
    complete_parents = [r for r in per_parent if r['complete_3rep']]
    observed_parents = [r for r in per_parent if r['valid_repetitions']]
    complete = not missing and not duplicates and not unexpected and not errors and len(complete_parents) == len(expected_ids)
    return {'method': key[0], 'arm': key[1], 'dataset': dataset, 'fixed_cap': cap,
            'status': 'complete' if complete else ('empty' if not selected else 'partial'),
            'expected_calls': len(expected), 'observed_calls': len(selected), 'valid_unique_calls': valid_calls,
            'complete_3rep_parents': len(complete_parents), 'expected_parents': len(expected_ids),
            'mean_per_parent_median_elapsed_ms_complete_parents': mean([r['median_elapsed_ms_observed'] for r in complete_parents]),
            'mean_per_parent_median_first_logits_ms_complete_parents': mean([r['median_first_logits_ms_observed'] for r in complete_parents]),
            'mean_per_parent_median_elapsed_ms_any_observed_parents': mean([r['median_elapsed_ms_observed'] for r in observed_parents]),
            'mean_per_parent_median_first_logits_ms_any_observed_parents': mean([r['median_first_logits_ms_observed'] for r in observed_parents]),
            'peak_allocated_bytes': max((r['peak_allocated_bytes'] or 0 for r in per_parent), default=None),
            'peak_reserved_bytes': max((r['peak_reserved_bytes'] or 0 for r in per_parent), default=None),
            'per_parent': per_parent, 'missing': missing, 'duplicates': duplicates,
            'unexpected': unexpected, 'errors': errors,
            'interpretation': 'Fixed-output cost only; each parent gets equal weight after its three-repetition median. Incomplete panels are exploratory observed costs, not completed benchmark estimates.'}


def build_report(run, *, protocol_override=None, supplied_events=None):
    run = Path(run).resolve()
    manifest, manifest_sha = read_json(run / 'data/manifest.json')
    private, targets_sha = read_json(run / 'data/targets_private.json')
    items = {r['id']: r for r in manifest['items']}
    targets = private['targets']
    groups, arms, protocol_sources, errors = load_protocols(run, protocol_override)
    for dataset in helpers.DATASETS:
        subset = [r for r in manifest['items'] if r['dataset'] == dataset]
        if len(subset) != 96 or len({r['parent'] for r in subset}) != 96:
            errors.append({'kind': 'invalid_manifest_task_parent_count', 'dataset': dataset,
                           'questions': len(subset), 'unique_parents': len({r['parent'] for r in subset})})
    if set(items) != set(targets) or len(items) != len(manifest['items']):
        errors.append({'kind': 'manifest_target_identity_or_public_ID_uniqueness_error'})
    if supplied_events is None:
        events, event_sources, event_errors, event_warnings = read_events(run, groups)
        errors.extend(event_errors)
    else:
        events, event_sources, event_warnings = supplied_events, [], []
    phase_counts = dict(Counter(r.get('phase', 'missing_phase') for r in events))
    failures = [r for r in events if r.get('phase') in ('failed', 'error', 'stopped', 'stopped_before_load', 'source_changed', 'competition')]
    raw_qa, raw_timing, unknown = [], [], []
    for row in events:
        if row.get('phase') not in ('qa', 'timing'):
            continue
        key = event_arm(row, groups, arms)
        if key is None:
            unknown.append({'kind': 'unknown_or_ambiguous_arm', 'arm': row.get('arm'),
                            'group': row.get('_group'), 'source_file': row.get('_source_file'), 'source_line': row.get('_source_line')})
            continue
        row = dict(row, _arm_key=key)
        if row['phase'] == 'qa':
            raw_qa.append(row)
        else:
            raw_timing.append(row)
    errors.extend(unknown)
    for row in raw_timing:
        iid = row.get('id')
        if (iid not in items or row.get('dataset') != items[iid]['dataset']
                or row.get('cap') not in (1, 16)
                or row.get('repeat', row.get('rep')) not in (0, 1, 2)):
            errors.append({'kind': 'unexpected_timing_identity_cap_or_repeat',
                           'id': iid, 'dataset': row.get('dataset'), 'cap': row.get('cap'),
                           'repeat': row.get('repeat', row.get('rep')),
                           'source_file': row.get('_source_file'), 'source_line': row.get('_source_line')})
    indexed = defaultdict(list)
    for row in raw_qa:
        indexed[(row['_arm_key'], row.get('id'))].append(row)
    duplicates = [{'method': key[0][0], 'arm': key[0][1], 'id': key[1],
                   'sources': [[r.get('_source_file'), r.get('_source_line')] for r in rr]}
                  for key, rr in indexed.items() if len(rr) > 1]
    scored, score_errors, schema_errors, unexpected_qa = {}, [], [], []
    for (key, iid), rr in indexed.items():
        if iid not in items:
            unexpected_qa.append({'method': key[0], 'arm': key[1], 'id': iid})
            continue
        if len(rr) != 1:
            continue
        row, item = rr[0], items[iid]
        if row.get('dataset') != item['dataset'] or row.get('parent') != item['parent']:
            schema_errors.append({'method': key[0], 'arm': key[1], 'id': iid, 'problem': 'dataset_or_parent_identity_mismatch'})
            continue
        result = row.get('result', {})
        text = result.get('text')
        token = token_record(row)
        expected_cap = helpers.generation_kwargs(item['dataset'], PROFILE)['max_new_tokens']
        problems = list(token['errors'])
        if row.get('cap') != expected_cap:
            problems.append('natural_cap_not_preregistered_task_cap')
        if row.get('force_length', result.get('force_length', False)):
            problems.append('QA_marked_force_length')
        if problems:
            schema_errors.append({'method': key[0], 'arm': key[1], 'id': iid, 'problems': problems})
        try:
            score = helpers.score_prediction(item['dataset'], text, targets[iid], PROFILE)
        except Exception as exc:
            score_errors.append({'method': key[0], 'arm': key[1], 'id': iid, 'error': repr(exc)})
            continue
        scored[(key, iid)] = {'method': key[0], 'arm': key[1], 'id': iid,
                              'dataset': item['dataset'], 'parent': item['parent'],
                              'raw_text': text, 'score': score, **token,
                              'empty_text': not text.strip(), 'expected_natural_cap': expected_cap,
                              'elapsed_seconds': row.get('elapsed_seconds'),
                              'first_logits_seconds': row.get('first_logits_seconds'),
                              'peak_allocated_bytes': row.get('peak_allocated_bytes'),
                              'peak_reserved_bytes': row.get('peak_reserved_bytes'),
                              'integrity_findings': problems,
                              'roi': roi_record(result),
                              'source_file': row.get('_source_file'), 'source_line': row.get('_source_line')}
    errors.extend(schema_errors)
    quality = []
    for key in sorted(arms):
        for dataset in helpers.DATASETS:
            expected = [i for i, x in items.items() if x['dataset'] == dataset]
            rr = [scored[(key, i)] for i in expected if (key, i) in scored]
            missing = [i for i in expected if (key, i) not in indexed]
            excluded_duplicates = [i for i in expected if len(indexed.get((key, i), [])) > 1]
            count_raw = sum(len(indexed.get((key, i), [])) for i in expected)
            local_errors = [x for x in schema_errors + score_errors if x['method'] == key[0] and x['arm'] == key[1] and x['id'] in expected]
            complete = len(expected) == len(rr) == 96 and not missing and not excluded_duplicates and not local_errors
            quality.append({'method': key[0], 'arm': key[1], 'dataset': dataset,
                            'status': 'complete' if complete else ('empty' if count_raw == 0 else 'partial'),
                            'metric_profile': PROFILE, 'metric': helpers.metric_name(dataset, PROFILE),
                            'expected_questions': 96, 'manifest_questions': len(expected),
                            'observed_raw_QA': count_raw, 'scored_unique_questions': len(rr),
                            'observed_answer_mean_score': mean([r['score'] for r in rr]),
                            'complete_panel_mean_score': mean([r['score'] for r in rr]) if complete else None,
                            'strict_fullscore_questions': sum(r['score'] >= 1 - EPS for r in rr),
                            'strict_zeroscore_questions': sum(r['score'] <= EPS for r in rr),
                            'empty_text_questions': sum(r['empty_text'] for r in rr),
                            'confirmed_truncated_questions': sum(r['truncated'] is True for r in rr),
                            'unknown_truncation_cap_reached_questions': sum(r['truncated'] is None and r['cap_reached'] for r in rr),
                            'cap_reached_questions': sum(r['cap_reached'] for r in rr),
                            'expected_natural_cap': helpers.generation_kwargs(dataset, PROFILE)['max_new_tokens'],
                            'observed_generated_token_median': median([r['generated_tokens'] for r in rr if numeric(r['generated_tokens'])]),
                            'natural_elapsed_ms_median_observed': median([1000*r['elapsed_seconds'] for r in rr if numeric(r['elapsed_seconds'])]),
                            'natural_elapsed_ms_mean_observed': mean([1000*r['elapsed_seconds'] for r in rr if numeric(r['elapsed_seconds'])]),
                            'natural_first_logits_ms_median_observed': median([1000*r['first_logits_seconds'] for r in rr if numeric(r['first_logits_seconds'])]),
                            'natural_peak_allocated_bytes': max((r['peak_allocated_bytes'] for r in rr if numeric(r['peak_allocated_bytes'])), default=None),
                            'natural_peak_reserved_bytes': max((r['peak_reserved_bytes'] for r in rr if numeric(r['peak_reserved_bytes'])), default=None),
                            'missing_ids': missing, 'duplicate_excluded_ids': excluded_duplicates,
                            'errors': local_errors, 'roi': roi_summary(rr),
                            'interpretation': 'Observed means include empty and truncated answers. Missing/duplicate/unscorable requests are not silently imputed or selected; complete-panel score is null until all96 are valid.'})
    comparisons = []
    quality_status = {(x['method'], x['arm'], x['dataset']): x['status'] for x in quality}
    for family in sorted({key[0] for key in arms}):
        keys = sorted(key for key in arms if key[0] == family)
        for number, left in enumerate(keys):
            for right in keys[number + 1:]:
                for dataset in helpers.DATASETS:
                    expected = [i for i, item in items.items() if item['dataset'] == dataset]
                    pairs = []
                    for iid in expected:
                        a, b = scored.get((left, iid)), scored.get((right, iid))
                        if a is not None and b is not None:
                            pairs.append({'id': iid, 'parent': items[iid]['parent'],
                                          'left_score': a['score'], 'right_score': b['score'],
                                          'delta': a['score'] - b['score']})
                    comparison = {'method': family, 'dataset': dataset,
                                  'left_arm': left[1], 'right_arm': right[1], 'direction': 'left minus right',
                                  'status': 'complete' if len(pairs) == 96 and
                                      quality_status[(family, left[1], dataset)] == quality_status[(family, right[1], dataset)] == 'complete'
                                      else ('empty' if not pairs else 'partial'),
                                  'expected_pairs': 96, 'observed_pairs': len(pairs),
                                  'mean_score_delta_observed': mean([r['delta'] for r in pairs]),
                                  'gain_questions': sum(r['delta'] > EPS for r in pairs),
                                  'break_questions': sum(r['delta'] < -EPS for r in pairs),
                                  'tie_questions': sum(abs(r['delta']) <= EPS for r in pairs),
                                  'zero_to_one': sum(r['left_score'] >= 1 - EPS and r['right_score'] <= EPS for r in pairs),
                                  'one_to_zero': sum(r['left_score'] <= EPS and r['right_score'] >= 1 - EPS for r in pairs),
                                  'parent_bootstrap': bootstrap_parent_delta(pairs, family + '/' + dataset + '/' + left[1] + '/' + right[1]),
                                  'rows': pairs}
                    comparisons.append(comparison)
    timing_ids = []
    for dataset in helpers.DATASETS:
        timing_ids.extend(sorted([i for i, x in items.items() if x['dataset'] == dataset],
                                 key=lambda i: hashlib.sha256(('timing/' + i).encode()).hexdigest())[:4])
    timing = [timing_summary(key, dataset, cap, raw_timing, items, timing_ids)
              for key in sorted(arms) for dataset in helpers.DATASETS for cap in (1, 16)]
    timing_errors = sum(len(x['errors']) + len(x['duplicates']) + len(x['unexpected']) for x in timing)
    gates = []
    for name in sorted(groups):
        evidence = [r for r in events if r.get('_group', r.get('group')) == name and
                    r.get('phase') in ('gate_complete', 'gate_reused', 'gates_reused', 'gate_resume_verified')]
        gates.append({'group': name, 'passed_gate_evidence_observed': bool(evidence),
                      'events': [{'phase': r.get('phase'), 'source_file': r.get('_source_file'),
                                  'source_line': r.get('_source_line'), 'utc': r.get('utc')} for r in evidence],
                      'interpretation': 'Worker-declared completed or verified reused gate, preserved with provenance; not an independent rerun of model identity.'})
    output_complete = bool(arms) and all(x['status'] == 'complete' for x in quality + timing)
    all_complete = (output_complete and all(x['passed_gate_evidence_observed'] for x in gates)
                    and not errors and not duplicates and not score_errors and not unexpected_qa)
    status = 'complete' if all_complete else ('empty' if not raw_qa and not raw_timing else 'partial')
    return {
        'schema': 1, 'analysis_status': status, 'scope': 'Bounded, publicly exposed official-source reproduction panel; no independent confirmation or new method claim.',
        'decision_record_coverage_complete': output_complete,
        'execution_history_status': 'historical_failures_preserved' if failures else 'no_failure_events_observed',
        'run_dir': str(run), 'metric_profile': PROFILE,
        'natural_generation_caps': {d: helpers.generation_kwargs(d, PROFILE)['max_new_tokens'] for d in helpers.DATASETS},
        'protocol_sources': protocol_sources,
        'groups': groups, 'arms': [arms[k] for k in sorted(arms)],
        'data_sources': {'manifest_path': str(run/'data/manifest.json'), 'manifest_sha256': manifest_sha,
                         'targets_private_path': str(run/'data/targets_private.json'), 'targets_private_sha256': targets_sha},
        'metric_source_files': helpers.source_metadata(), 'analyzer_sha256': helpers.sha256(__file__),
        'event_file_snapshots': event_sources, 'phase_counts': phase_counts,
        'counts': {'planned_arms': len(arms), 'expected_main_QA': len(arms)*288,
                   'raw_QA_events': len(raw_qa), 'scored_unique_QA': len(scored),
                   'expected_fixed_timing_calls': len(arms)*72, 'raw_timing_events': len(raw_timing),
                   'duplicate_QA_keys': len(duplicates), 'unexpected_QA_events': len(unexpected_qa),
                   'score_errors': len(score_errors), 'schema_or_parse_errors': len(errors),
                   'timing_integrity_findings': timing_errors,
                   'historical_failure_stop_competition_events': len(failures),
                   'preserved_nondecision_tail_warnings': len(event_warnings),
                   'groups_with_passed_gate_evidence': sum(x['passed_gate_evidence_observed'] for x in gates)},
        'quality': quality, 'paired_comparisons_all_within_method': comparisons,
        'timing': timing, 'timing_item_ids': timing_ids,
        'per_question': [scored[k] for k in sorted(scored)],
        'duplicates': duplicates, 'unexpected_QA': unexpected_qa,
        'score_errors': score_errors, 'errors': errors, 'failure_and_stop_events': failures,
        'warnings': event_warnings, 'gate_evidence': gates,
        'loaded_metadata_events': [r for r in events if r.get('phase') == 'loaded'],
        'limitations': [
            'All within-method arm pairs are reported; no best arm, seed, checkpoint, attempt or favorable subset is selected. Cross4B/8B comparisons are not method attribution.',
            'The96-parent task panels are previously exposed public data, not population accuracy or independent confirmation. Bootstrap2000 intervals are exploratory and not corrected for multiple comparisons.',
            'Missing, ambiguous duplicate, invalid-identity or unscorable requests stay explicit. Partial observed means and pair intervals do not represent a completed96-question evaluation.',
            'Historical failed/stopped attempts and incomplete event tails are preserved separately. They do not permanently force partial status once unique expected QA/timing records and passed gates are complete; no conflicting decision record is silently selected.',
            'Natural caps are Text128/Doc32/Chart16; cap reached without EOS metadata is only possible truncation. Fixed cap1/16 calls do not score quality.',
            'Per-parent3-repetition median timings and peak memory describe observed complete requests on a shared desktop. They do not reproduce author hardware speed or population throughput.',
            'First-logits measurement ends at the first lm_head output, not necessarily final branch logits or user-visible streaming first token. Q-Zoom may perform intermediate logits work; retain this boundary.',
            'ROI enabled configuration and gate scores are not insertion evidence or causal quality benefits. Runtime bbox traces may show insertion; ROI-on/off also differ in system and other configured behavior.',
            'LMU source TSV identity with the exact author HF dataset revision is not established. Hi-Lo has no released benchmark harness in the pinned snapshot; common Q-Zoom task recipe is an explicit evaluation adaptation.',
            'An implementation failure, scoring failure, mechanism observation and method contribution are different claims. This analysis does not promote a new method or authorize more computation.'
        ],
        'model_weight_loads': 0, 'GPU_calls': 0,
    }


def markdown(report):
    lines = ['# Official reproduction analysis', '',
             f"Status: **{report['analysis_status']}**. Saved QA {report['counts']['raw_QA_events']}/{report['counts']['expected_main_QA']}; fixed timing {report['counts']['raw_timing_events']}/{report['counts']['expected_fixed_timing_calls']}.",
             '', 'Publicly exposed96-parent task panels; exploratory reproduction and diagnosis, not independent confirmation.',
             '', '| Method | Arm | Dataset | Status | Scored/96 | Observed score % | Confirmed truncation | Possible truncation |',
             '|---|---|---|---|---:|---:|---:|---:|']
    for row in report['quality']:
        score = row['observed_answer_mean_score']
        shown = '—' if score is None else f'{100*score:.3f}'
        lines.append(f"|{row['method']}|{row['arm']}|{row['dataset']}|{row['status']}|{row['scored_unique_questions']}|{shown}|{row['confirmed_truncated_questions']}|{row['unknown_truncation_cap_reached_questions']}|")
    lines.extend(['', 'All within-method pairs,2000 parent-bootstrap intervals, per-parent timing medians, raw answers, ROI runtime traces, and missing/error records are in analysis_report.json.',
                  '', 'No model or GPU was used by this analyzer. ROI metadata does not establish an ROI quality effect. A partial panel is not a completed evaluation.'])
    return '\n'.join(lines) + '\n'


def publish(report, output_dir):
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'analysis_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    (out/'report.md').write_text(markdown(report))
    return out


def next_output(run, prefix='analysis_v'):
    for version in range(1, 10000):
        candidate = run / (prefix + str(version))
        if not candidate.exists():
            return candidate
    raise FileExistsError('No unused analysis version')


def smoke(run, output):
    # Use actual public input identities/CPU labels, with zero model events.
    # A standalone fixture protocol avoids treating a missing production
    # protocol as evidence that a real experiment ran or failed.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='official_repro_analyzer_smoke_') as temporary:
        protocol = Path(temporary)/'protocol_smoke.json'
        protocol.write_text(json.dumps({'groups': {'qzoom_smoke': {
            'method': 'qzoom', 'arms': [{'name': 'CPU_SMOKE_NO_INFERENCE', 'answer_kwargs': {}}]}}}))
        report = build_report(run, protocol_override=[protocol], supplied_events=[])
    assert report['analysis_status'] == 'empty'
    assert report['counts']['raw_QA_events'] == report['counts']['raw_timing_events'] == 0
    assert all(x['complete_panel_mean_score'] is None for x in report['quality'])
    result = {'kind': 'CPU_empty_data_analyzer_smoke_ONLY', 'status': 'PASS',
              'production_analysis_written': False, 'model_weight_loads': 0, 'GPU_calls': 0,
              'assertions': ['empty event set stays empty', 'missing96 questions per arm/task stay explicit',
                             'no completed quality mean is fabricated', 'no production report created'],
              'empty_report_counts': report['counts'], 'analyzer_sha256': helpers.sha256(__file__)}
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--protocol', type=Path, action='append')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.smoke:
        path = smoke(run, (args.output_dir/'empty_data_smoke.json') if args.output_dir else run/'analysis_smoke/empty_data_smoke.json')
        print(json.dumps({'smoke': str(path), 'production_analysis_written': False}))
        return
    report = build_report(run, protocol_override=args.protocol)
    out = publish(report, args.output_dir or next_output(run))
    print(json.dumps({'analysis_status': report['analysis_status'], 'counts': report['counts'],
                      'output_dir': str(out)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
