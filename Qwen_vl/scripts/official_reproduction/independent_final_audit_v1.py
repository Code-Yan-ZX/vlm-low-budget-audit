"""Independent CPU rescore/ledger/geometry audit after the full panel closes.

Never imports the production analyzer, metric wrapper, torch, or an adapter.
Official pure metric definitions are extracted directly from the author source.
No existing source/result is written; each audit gets a new directory.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics

REPO = Path(__file__).resolve().parents[3]
DATASETS = ('TextVQA_VAL', 'DocVQA_VAL', 'ChartQA_TEST')
CAPS = dict(zip(DATASETS, (128, 32, 16)))
EPS = 1e-12


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def extract(path, names, namespace):
    nodes = [x for x in ast.parse(path.read_text()).body
             if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in names]
    if {x.name for x in nodes} != names:
        raise ValueError('Missing upstream metric definitions')
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)


def official_scorer():
    lmms = REPO/'Qwen_vl/outputs/research_reassessment/run_20261117/upstream/Q-Zoom/lmms-eval/lmms_eval'
    ns = {'re': re, 'statistics': statistics}
    paths = [(lmms/'tasks/_task_utils/vqa_eval_metric.py', {'EvalAIAnswerProcessor'}),
             (lmms/'tasks/textvqa/utils.py', {'textvqa_process_results'}),
             (lmms/'api/metrics.py', {'levenshtein_distance', 'anls'}),
             (lmms/'tasks/chartqa/utils.py', {'relaxed_correctness'})]
    for path, names in paths:
        extract(path, names, ns)

    def score(dataset, text, target):
        if dataset == 'TextVQA_VAL':
            return float(ns['textvqa_process_results'](
                {'answers': list(target['answers']), 'question_id': target['source_id']}, [text])['exact_match'])
        if dataset == 'DocVQA_VAL':
            return float(ns['anls'](target['answers'], [text])['anls'])
        return float(ns['relaxed_correctness'](text, target['source_answer_text']))
    return score, {str(p): sha(p) for p, _ in paths}


def source_audit(run):
    declarations, conflicts, mismatch = {}, [], []
    models = {}
    lost = {}
    for path in sorted(run.glob('protocol*.json')):
        protocol = json.loads(path.read_text())
        for item in protocol.get('source_freeze', []):
            name, digest = item['path'], item['sha256']
            if name in declarations and declarations[name]['sha256'] != digest:
                conflicts.append({'source': name, 'protocol': str(path)})
            declarations[name] = item
        for model in protocol.get('models', []):
            for file in model.get('files', []):
                name = file['path']
                if name in models and models[name] != file:
                    conflicts.append({'model_metadata_or_stat': name, 'protocol': str(path)})
                models[name] = file
        amendment = protocol.get('execution_amendment', {})
        if amendment.get('timing_generation_not_durably_saved'):
            key = amendment.get('preserved_original_protocol', 'unspecified_original_protocol')
            lost[key] = amendment['timing_generation_not_durably_saved']
    for name, item in declarations.items():
        for field, path in [('source', name), ('snapshot', item.get('snapshot'))]:
            if path and (not Path(path).exists() or sha(path) != item['sha256']):
                mismatch.append({'kind': field, 'path': path})
    for name, item in models.items():
        path = Path(name)
        ok = path.exists() and path.stat().st_size == item['size'] and path.stat().st_mtime_ns == item['mtime_ns']
        if ok and item.get('sha256'):
            ok = sha(path) == item['sha256']
        if not ok:
            mismatch.append({'kind': 'model_metadata_or_stat', 'path': name})
    data_freeze = json.loads((run/'data/freeze.json').read_text())
    data_count = 0
    for mapping in ('source_files', 'images', 'artifacts'):
        for name, digest in data_freeze[mapping].items():
            data_count += 1
            if not Path(name).exists() or sha(name) != digest:
                mismatch.append({'kind': 'data_freeze_' + mapping, 'path': name})
    return {'unique_protocol_sources_live_and_snapshot_checked': len(declarations),
            'unique_model_metadata_or_stat_entries_checked': len(models),
            'data_freeze_source_image_artifact_entries_checked': data_count,
            'conflicting_declarations': conflicts, 'mismatches': mismatch,
            'declared_lost_timing_generations_deduplicated': sum(lost.values()),
            'weight_integrity_limit': 'Weight files checked by frozen size/mtime_ns only; metadata files with declaredSHA rehashed. No full safetensors content SHA claim.'}


def run_audit(analysis_path, output):
    analysis_path = Path(analysis_path).resolve()
    report = json.loads(analysis_path.read_text())
    if report.get('analysis_status') != 'complete':
        raise ValueError('Final audit requires complete production analysis')
    run = Path(report['run_dir'])
    items = {x['id']: x for x in json.loads((run/'data/manifest.json').read_text())['items']}
    targets = json.loads((run/'data/targets_private.json').read_text())['targets']
    score, metric_sources = official_scorer()
    events, file_ledger = [], []
    for source in report['event_file_snapshots']:
        path = Path(source['path'])
        if sha(path) != source['sha256_of_read_snapshot']:
            raise ValueError('Event source changed since final analysis: ' + str(path))
        parsed = []
        for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            parsed.append(dict(row, source_file=str(path), source_line=number))
        events.extend(parsed)
        ending = [r for r in parsed if r.get('phase') in ('complete', 'stopped')]
        starts = [r for r in parsed if r.get('phase') == 'start']
        group = starts[0].get('group') if starts else 'unknown'
        file_ledger.append({'path': str(path), 'sha256': source['sha256_of_read_snapshot'],
                            'group': group, 'method': group.split('_')[0],
                            'phase_counts': dict(Counter(r['phase'] for r in parsed)),
                            'durable_generation_records': sum(isinstance(r.get('result'), dict) and
                                isinstance(r['result'].get('output_token_ids'), list) for r in parsed),
                            'load_seconds': sum(r.get('load_seconds', 0) for r in parsed if r['phase'] == 'loaded'),
                            'post_load_seconds': ending[-1].get('post_load_seconds') if ending else None,
                            'closed_attempt': bool(ending)})
    qa = [r for r in events if r['phase'] == 'qa']
    fixed = [r for r in events if r['phase'] == 'timing']
    by = {(r['arm'], r['id']): r for r in qa}
    timing_by = {(r['arm'], r['id'], r['cap'], r['repeat']): r for r in fixed}
    if len(qa) != len(by) or len(fixed) != len(timing_by):
        raise ValueError('Conflicting/duplicate raw decision records')
    if len(qa) != 2880 or len(fixed) != 720 or len({r['arm'] for r in qa}) != 10:
        raise ValueError('Expected all2880QA/720timing/10arms')
    saved = {(r['arm'], r['id']): r for r in report['per_question']}
    scores, issues = {}, []
    hilo_geometry, roi_geometry = 0, 0
    for key, r in by.items():
        item, result = items[r['id']], r['result']
        if r['dataset'] != item['dataset'] or r['parent'] != item['parent']:
            issues.append({'kind': 'identity', 'key': key})
        if r['cap'] != CAPS[r['dataset']] or r['force_length']:
            issues.append({'kind': 'natural_cap', 'key': key})
        if result['generated_tokens'] != len(result['output_token_ids']):
            issues.append({'kind': 'generated_count', 'key': key})
        eos = bool(result['output_token_ids'] and result['output_token_ids'][-1] in result['eos_token_ids'])
        trunc = len(result['output_token_ids']) >= r['cap'] and not eos
        if eos != result['stopped_on_eos'] or trunc != result['truncated']:
            issues.append({'kind': 'EOS_or_truncation', 'key': key})
        value = score(r['dataset'], result['text'], targets[r['id']])
        scores[key] = value
        if key not in saved or abs(saved[key]['score'] - value) > EPS:
            issues.append({'kind': 'official_score_disagreement', 'key': key})
        if r['arm'].startswith('hilo_'):
            n, kept = result['initial_visual_tokens'], result['actual_keep_tokens']
            expected = n if result['stock'] else max(1, min(n, round(n*result['keep_ratio'])))
            if (kept != expected or kept != result['keep_tokens'] or
                    result['final_layer_prefill_tokens'] != result['input_tokens'] - n + kept):
                issues.append({'kind': 'hilo_observed_keep_geometry', 'key': key})
            hilo_geometry += 1
        elif result.get('stock') is False:
            if result['roi_inserted'] != (result['bbox_image_grid_thw'] is not None) or result['roi_inserted'] != (
                    result['post_roi_visual_tokens'] > result['initial_visual_tokens']):
                issues.append({'kind': 'qzoom_ROI_trace_geometry', 'key': key})
            roi_geometry += 1
    for row in report['timing']:
        rr = [r for r in fixed if r['arm'] == row['arm'] and r['dataset'] == row['dataset'] and r['cap'] == row['fixed_cap']]
        ids = {r['id'] for r in rr}
        if len(rr) != 12 or len(ids) != 4 or any(not r['force_length'] or
                r['cap'] != r['result']['generated_tokens'] or r['cap'] != len(r['result']['output_token_ids']) for r in rr):
            issues.append({'kind': 'fixed_timing_count_or_length', 'arm': row['arm'], 'dataset': row['dataset'], 'cap': row['fixed_cap']})
            continue
        elapsed = 1000*statistics.mean(statistics.median(r['elapsed_seconds'] for r in rr if r['id'] == i) for i in ids)
        first = 1000*statistics.mean(statistics.median(r['first_logits_seconds'] for r in rr if r['id'] == i) for i in ids)
        if abs(elapsed - row['mean_per_parent_median_elapsed_ms_complete_parents']) > 1e-9 or abs(first - row['mean_per_parent_median_first_logits_ms_complete_parents']) > 1e-9:
            issues.append({'kind': 'timing_aggregation', 'arm': row['arm'], 'dataset': row['dataset'], 'cap': row['fixed_cap']})

    def pred(arm, iid):
        r = by[(arm, iid)]
        result = r['result']
        return {'arm': arm, 'text': result['text'], 'official_score': scores[(arm, iid)],
                'output_token_ids': result['output_token_ids'], 'generated_tokens': result['generated_tokens'],
                'cap': r['cap'], 'truncated': result['truncated'],
                'initial_visual_tokens': result['initial_visual_tokens'],
                'actual_keep_tokens': result.get('actual_keep_tokens'),
                'post_roi_visual_tokens': result.get('post_roi_visual_tokens'),
                'roi_inserted': result.get('roi_inserted'),
                'source_file': r['source_file'], 'source_line': r['source_line']}

    def case(candidate, reference, iid):
        item = items[iid]
        return {'id': iid, 'dataset': item['dataset'], 'parent': item['parent'],
                'question': item['question'], 'image_path': item['image_path'],
                'answers': targets[iid]['answers'], 'source_answer_text': targets[iid]['source_answer_text'],
                'candidate': pred(candidate, iid), 'reference': pred(reference, iid),
                'score_delta': scores[(candidate, iid)] - scores[(reference, iid)],
                'interpretation': 'Posthoc native-metric difference only; no new inference selection or human/semantic verification.'}

    comparisons, illustrations = [], []
    pair_specs = [('qzoom_roi576', r) for r in ('qzoom_off576', 'qzoom_base576', 'qzoom_base2304')]
    pair_specs += [(c, r) for c in ('hilo_keep10', 'hilo_keep20')
                   for r in ('hilo_stock256', 'hilo_stock576', 'hilo_stock2304')]
    for candidate, reference in pair_specs:
        for dataset in DATASETS:
            ids = [i for i, item in items.items() if item['dataset'] == dataset]
            delta = {i: scores[(candidate, i)] - scores[(reference, i)] for i in ids}
            changed = [case(candidate, reference, i) for i in ids if abs(delta[i]) > EPS]
            comparisons.append({'candidate_arm': candidate, 'reference_arm': reference, 'dataset': dataset,
                                'pairs': len(ids), 'mean_score_delta_candidate_minus_reference': statistics.mean(delta.values()),
                                'metric_gains': sum(d > EPS for d in delta.values()),
                                'metric_damage': sum(d < -EPS for d in delta.values()),
                                'metric_ties': sum(abs(d) <= EPS for d in delta.values()),
                                'strict_zero_to_one': sum(scores[(candidate, i)] >= 1-EPS and scores[(reference, i)] <= EPS for i in ids),
                                'strict_one_to_zero': sum(scores[(candidate, i)] <= EPS and scores[(reference, i)] >= 1-EPS for i in ids),
                                'all_changed_records': changed})
            if candidate.startswith('hilo_') and reference == 'hilo_stock576':
                for positive in (True, False):
                    subset = [r for r in changed if (r['score_delta'] > 0) == positive]
                    if subset:
                        illustrations.append(sorted(subset, key=lambda r: (-abs(r['score_delta']), r['id']))[0])
    truncated = []
    for (arm, iid), r in by.items():
        if r['result']['truncated']:
            item = items[iid]
            truncated.append({'id': iid, 'dataset': item['dataset'], 'parent': item['parent'],
                              'question': item['question'], 'image_path': item['image_path'],
                              'answers': targets[iid]['answers'], 'prediction': pred(arm, iid),
                              'included_in_main_denominator': True})
    source_checks = source_audit(run)
    methods = {}
    for method in ('qzoom', 'hilo'):
        subset = [r for r in file_ledger if r['method'] == method]
        methods[method] = {'worker_attempt_post_load_seconds': sum(r['post_load_seconds'] or 0 for r in subset),
                           'worker_model_load_seconds': sum(r['load_seconds'] for r in subset),
                           'durable_worker_generation_records': sum(r['durable_generation_records'] for r in subset)}
    identity = []
    for path in sorted((run/'hilo_setup').glob('gpu_identity*/events.jsonl')):
        rr = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
        identity.append({'path': str(path), 'sha256': sha(path),
                         'phase_counts': dict(Counter(r['phase'] for r in rr)),
                         'raw_generations': sum(r['phase'] == 'raw_generation' for r in rr),
                         'branch_post_load_seconds_sum': sum(r['post_load_seconds'] for r in rr if r['phase'] == 'branch_complete'),
                         'load_seconds_sum': sum(r['load_seconds'] for r in rr if r['phase'] == 'loaded'),
                         'comparisons': [r for r in rr if r['phase'] == 'comparison']})
    status = 'PASS' if not issues and not source_checks['conflicting_declarations'] and not source_checks['mismatches'] else 'FAIL'
    artifact = {'schema': 1, 'status': status, 'kind': 'Independent_CPU_final_reproduction_audit',
                'analysis_path': str(analysis_path), 'analysis_sha256': sha(analysis_path),
                'audit_script_sha256': sha(__file__), 'direct_official_metric_sources': metric_sources,
                'checks': {'raw_unique_QA': len(qa), 'raw_unique_fixed_timing': len(fixed),
                           'independently_rescored_QA': len(scores),
                           'timing_calls_independently_reaggregated': len(fixed),
                           'HiLo_observed_keep_geometry_checked': hilo_geometry,
                           'QZoom_explicit_ROI_bbox_visual_delta_checked': roi_geometry,
                           'issues': issues}, 'source_verification': source_checks,
                'worker_file_ledgers': file_ledger, 'worker_method_ledgers': methods,
                'HiLo_setup_identity_separate_from_main_QA': identity,
                'known_truncated_main_answers': truncated,
                'paired_native_metric_comparisons': comparisons,
                'illustrative_HiLo_cases_posthoc_not_inference_selection': illustrations,
                'limitations': [
                    'All2880 existing answers retained, including empty or truncated answers. Metric damage/gain is not verified semantic/visual damage/gain; naming granularity and aliases remain.',
                    'Natural caps128/32/16 and outputEOS are checked separately from fixed1/16 timing.4 timing parents per task after3 repetitions must not be confused with96 quality parents.',
                    'Hi-Lo uses eager attention and documented causal/implementation/evaluation adaptations, not the authorFA2 backend. Q-Zoom4B-derivedFA2 and Hi-Lo8B costs are separate comparisons.',
                    'Hi-Lo actual_keep_tokens is observed final-layer geometry; the full encoder and early layers still run before pruning. Pixel-budget names are not fixedK.',
                    'Q-Zoom ROI-on/off include system-prompt and configuration differences. Routing metadata/observed insertion do not establish an isolated ROI quality effect.',
                    'Historical failed attempts and the declared unpersisted timing generation remain in compute accounting. Worker post-load sums and separate Hi-Lo setup identity costs are explicitly separated; no failed raw prediction is fabricated.',
                    'Model weight integrity is frozenstat checking, not full weight-content hashes. Source and snapshot hashes are independently rechecked.',
                    'Small exposed public panels do not establish1pp non-inferiority, SOTA, author-device speed, or population throughput. Posthoc illustrative case selection changes no inference input or score denominator.'
                ], 'GPU_calls': 0, 'model_weight_loads': 0}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'independent_final_audit.json').write_text(json.dumps(artifact, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': status, 'output': str(output/'independent_final_audit.json'),
                      'checks': artifact['checks'], 'truncated_records': len(truncated)}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis-json', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('Refusing to overwrite any existing audit directory')
    run_audit(args.analysis_json, args.output_dir)


if __name__ == '__main__':
    main()
