"""Publish tables and a scientific plot only from a complete frozen analysis.

CPU only. Reads the analysis's exact event-file snapshots to recover observed
Hi-Lo keep counts; does not infer them from configured ratios. Existing output
directories, inference records, frozen sources and analyses are never edited.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

DATASETS = ('TextVQA_VAL', 'DocVQA_VAL', 'ChartQA_TEST')
METHODS = ('qzoom', 'hilo')


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def summary(values):
    values = list(values)
    if not values or not all(finite(v) for v in values):
        raise ValueError('Complete summary requires finite observed values')
    return {'count': len(values), 'min': min(values), 'median': statistics.median(values),
            'mean': statistics.mean(values), 'max': max(values)}


def final_visual_tokens(result):
    if result.get('actual_keep_tokens') is not None:
        return result['actual_keep_tokens'], 'Hi-Lo observed final-layer visual keep count'
    if result.get('post_roi_visual_tokens') is not None:
        return result['post_roi_visual_tokens'], 'Q-Zoom observed visual count after conditional ROI insertion'
    if result.get('stock') is True:
        return result['initial_visual_tokens'], 'Stock retained native initial visual count'
    raise ValueError('No observed final visual count; refusing configured-ratio inference')


def load_inputs(analysis_json):
    analysis_path = Path(analysis_json).resolve()
    analysis_raw = analysis_path.read_bytes()
    report = json.loads(analysis_raw)
    if report.get('analysis_status') != 'complete':
        raise ValueError('Refusing publication: production analysis is not complete')
    quality = report.get('quality', [])
    timing = report.get('timing', [])
    if (len(quality) != 30 or len(timing) != 60
            or any(x.get('status') != 'complete' for x in quality + timing)
            or report['counts'].get('raw_QA_events') != 2880
            or report['counts'].get('raw_timing_events') != 720):
        raise ValueError('Expected complete ten-arm × three-domain QA/timing panel')
    raw_qa, snapshots = {}, []
    for source in report['event_file_snapshots']:
        path = Path(source['path'])
        raw = path.read_bytes()
        digest = sha256_bytes(raw)
        if digest != source['sha256_of_read_snapshot']:
            raise ValueError('Event file differs from analysis snapshot; analyze again: ' + str(path))
        snapshots.append({'path': str(path), 'sha256': digest})
        for line_number, line in enumerate(raw.decode('utf-8').splitlines(), 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                # A complete analysis may preserve a failed attempt's incomplete
                # tail. No malformed line is treated as a QA decision record.
                continue
            if event.get('phase') != 'qa':
                continue
            key = (event.get('arm'), event.get('id'))
            if key in raw_qa:
                raise ValueError('Duplicate raw QA decision: ' + repr(key))
            raw_qa[key] = dict(event, source_file=str(path), source_line=line_number)
    scored = {(x['arm'], x['id']): x for x in report['per_question']}
    if set(scored) != set(raw_qa) or len(raw_qa) != 2880:
        raise ValueError('Raw and scored complete QA identities differ')
    for key, event in raw_qa.items():
        saved = scored[key]
        if event['result']['text'] != saved['raw_text']:
            raise ValueError('Raw text differs from scored text: ' + repr(key))
        if event['dataset'] != saved['dataset'] or event['parent'] != saved['parent']:
            raise ValueError('Raw identity differs from scored identity: ' + repr(key))
    return analysis_path, report, raw_qa, scored, snapshots, sha256_bytes(analysis_raw)


def arm_metadata(report, method, arm_name):
    matches = []
    for group_name, group in report['groups'].items():
        family = group.get('method') or group.get('family') or group_name.split('_')[0]
        if family == method and any(a['name'] == arm_name for a in group['arms']):
            matches.append(group)
    if len(matches) != 1:
        raise ValueError('Ambiguous group/model for arm: ' + arm_name)
    engine = matches[0]['engine_kwargs']
    return {'model_path': engine.get('model_path'),
            'attention_backend': engine.get('attn_implementation', 'not_recorded'),
            'model_scope': '4B-derived Q-Zoom/checkpoint reference' if method == 'qzoom'
                           else '8B Hi-Lo/reference, eager implementation adaptation'}


def build_tables(report, raw_qa, scored):
    rows, detailed, geometry = [], [], []
    timing = {(x['method'], x['arm'], x['dataset'], x['fixed_cap']): x for x in report['timing']}
    for q in sorted(report['quality'], key=lambda x: (x['method'], x['dataset'], x['arm'])):
        method, arm, dataset = q['method'], q['arm'], q['dataset']
        records = [r for (a, _), r in raw_qa.items() if a == arm and r['dataset'] == dataset]
        if len(records) != 96 or len({r['parent'] for r in records}) != 96:
            raise ValueError('Expected96 unique quality parents per task/arm')
        initial, final, generated, definitions = [], [], [], set()
        per_item = []
        for event in sorted(records, key=lambda x: x['id']):
            result = event['result']
            before = result['initial_visual_tokens']
            after, definition = final_visual_tokens(result)
            initial.append(before); final.append(after); definitions.add(definition)
            generated.append(result['generated_tokens'])
            per_item.append({'id': event['id'], 'parent': event['parent'],
                             'initial_visual_tokens': before, 'actual_final_visual_tokens': after,
                             'final_count_definition': definition,
                             'actual_keep_tokens': result.get('actual_keep_tokens'),
                             'final_layer_prefill_tokens': result.get('final_layer_prefill_tokens'),
                             'post_roi_visual_tokens': result.get('post_roi_visual_tokens'),
                             'roi_inserted': result.get('roi_inserted'),
                             'source_file': event['source_file'], 'source_line': event['source_line']})
        initial_stats, final_stats = summary(initial), summary(final)
        natural_ms = summary(1000*r['elapsed_seconds'] for r in records)
        natural_first_ms = summary(1000*r['first_logits_seconds'] for r in records)
        peak_allocated = summary(r['peak_allocated_bytes'] for r in records)
        peak_reserved = summary(r['peak_reserved_bytes'] for r in records)
        observed_score = statistics.mean(scored[(arm, r['id'])]['score'] for r in records)
        if abs(observed_score - q['complete_panel_mean_score']) > 1e-12:
            raise ValueError('Quality table/report mean disagreement')
        one, sixteen = timing[(method, arm, dataset, 1)], timing[(method, arm, dataset, 16)]
        for cost in (one, sixteen):
            if (cost['complete_3rep_parents'] != 4 or cost['expected_parents'] != 4
                    or cost['valid_unique_calls'] != 12):
                raise ValueError('Expected4 timing parents after3 repetitions per task/arm/cap')
        metadata = arm_metadata(report, method, arm)
        row = {'method': method, 'arm': arm, 'dataset': dataset, **metadata,
               'quality_parents': 96, 'native_metric': q['metric'],
               'native_quality_fraction': observed_score, 'native_quality_percent': 100*observed_score,
               'natural_generation_cap': q['expected_natural_cap'],
               'initial_visual_tokens_min': initial_stats['min'],
               'initial_visual_tokens_median': initial_stats['median'],
               'initial_visual_tokens_mean': initial_stats['mean'],
               'initial_visual_tokens_max': initial_stats['max'],
               'actual_final_visual_tokens_min': final_stats['min'],
               'actual_final_visual_tokens_median': final_stats['median'],
               'actual_final_visual_tokens_mean': final_stats['mean'],
               'actual_final_visual_tokens_max': final_stats['max'],
               'final_count_definition': '; '.join(sorted(definitions)),
               'natural_generated_tokens_median_including_EOS': statistics.median(generated),
               'natural_mean_elapsed_ms': natural_ms['mean'],
               'natural_median_elapsed_ms': natural_ms['median'],
               'natural_mean_first_logits_ms': natural_first_ms['mean'],
               'natural_peak_allocated_MiB': peak_allocated['max'] / (1 << 20),
               'natural_peak_reserved_MiB': peak_reserved['max'] / (1 << 20),
               'natural_truncated_questions': q['confirmed_truncated_questions'],
               'natural_possible_truncated_questions': q['unknown_truncation_cap_reached_questions'],
               'timing_parents_per_task': 4, 'timing_repetitions_per_parent': 3,
               'fixed1_elapsed_ms_parent_median_then_mean': one['mean_per_parent_median_elapsed_ms_complete_parents'],
               'fixed1_first_logits_ms_parent_median_then_mean': one['mean_per_parent_median_first_logits_ms_complete_parents'],
               'fixed16_elapsed_ms_parent_median_then_mean': sixteen['mean_per_parent_median_elapsed_ms_complete_parents'],
               'fixed16_first_logits_ms_parent_median_then_mean': sixteen['mean_per_parent_median_first_logits_ms_complete_parents'],
               'ROI_inserted_questions': sum(r['result'].get('roi_inserted') is True for r in records),
               'ROI_insertion_trace_available_questions': sum(isinstance(r['result'].get('roi_inserted'), bool) for r in records)}
        rows.append(row)
        detailed.append({'method': method, 'arm': arm, 'dataset': dataset,
                         'initial_visual_tokens': initial_stats, 'actual_final_visual_tokens': final_stats,
                         'natural_generated_tokens_including_EOS': summary(generated),
                         'natural_elapsed_ms': natural_ms, 'natural_first_logits_ms': natural_first_ms,
                         'natural_peak_allocated_bytes': peak_allocated,
                         'natural_peak_reserved_bytes': peak_reserved,
                         'geometry_per_question': per_item})
    for method in METHODS:
        base576 = 'qzoom_base576' if method == 'qzoom' else 'hilo_stock576'
        base2304 = 'qzoom_base2304' if method == 'qzoom' else 'hilo_stock2304'
        for dataset in DATASETS:
            ii = [i for (arm, i), e in raw_qa.items() if arm == base576 and e['dataset'] == dataset]
            geometry.append({'method': method, 'dataset': dataset, 'paired_questions': len(ii),
                             'reference576_vs2304_equal_initial_visual_tokens': sum(
                                 raw_qa[(base576, i)]['result']['initial_visual_tokens'] ==
                                 raw_qa[(base2304, i)]['result']['initial_visual_tokens'] for i in ii),
                             'interpretation': 'Pixel-budget labels are not fixed token counts. Identical native geometry makes those requests share the same initial visual count.'})
    return rows, detailed, geometry


def short_label(arm):
    labels = {'qzoom_roi576': 'ROI on', 'qzoom_off576': 'Trained ROI off',
              'hilo_keep10': 'Keep10%', 'hilo_keep20': 'Keep20%'}
    if arm in labels:
        return labels[arm]
    for number in ('256', '576', '2304'):
        if arm.endswith(number):
            return 'Stock cap' + number
    return arm


def plot(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    figure, axes = plt.subplots(3, 2, figsize=(14, 12.5), squeeze=False, sharey='row')
    titles = {'qzoom': 'Q-Zoom: 4B-derived checkpoints, FA2',
              'hilo': 'Hi-Lo: 8B, minimal causal repair; eager'}
    task_labels = {'TextVQA_VAL': 'TextVQA: ten-vote consensus',
                   'DocVQA_VAL': 'DocVQA: ANLS', 'ChartQA_TEST': 'ChartQA: relaxed accuracy'}
    arm_order = {
        'qzoom': ['qzoom_base256', 'qzoom_base576', 'qzoom_base2304', 'qzoom_off576', 'qzoom_roi576'],
        'hilo': ['hilo_stock256', 'hilo_stock576', 'hilo_stock2304', 'hilo_keep10', 'hilo_keep20'],
    }
    labels = ['Stock cap 256', 'Stock cap 576', 'Stock cap 2304',
              'Trained ROI off', 'ROI on']
    colors = ['#6b7280', '#0072b2', '#009e73', '#cc79a7', '#d55e00']
    markers = ['o', 's', '^', 'D', 'P']
    # Dedicated legend space above the first row keeps labels away from points.
    figure.subplots_adjust(left=.08, right=.98, bottom=.10, top=.82,
                           hspace=.53, wspace=.18)
    for column, method in enumerate(METHODS):
        figure.text(.285 if column == 0 else .755, .934, titles[method],
                    ha='center', va='center', fontsize=12)
        for row_index, dataset in enumerate(DATASETS):
            ax = axes[row_index][column]
            lookup = {r['arm']: r for r in rows if r['method'] == method and r['dataset'] == dataset}
            subset = [lookup[arm] for arm in arm_order[method]]
            for number, item in enumerate(subset):
                x = item['fixed16_elapsed_ms_parent_median_then_mean']
                y = item['native_quality_percent']
                label = labels[number] if method == 'qzoom' or number < 3 else ['Keep 10%', 'Keep 20%'][number-3]
                ax.scatter(x, y, s=65, marker=markers[number], color=colors[number],
                           edgecolors='white', linewidths=.6, zorder=3, label=label)
            if row_index == 0:
                ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.14),
                          ncol=3, frameon=False, fontsize=9,
                          columnspacing=1.25, handletextpad=.4)
            ax.grid(alpha=.2)
            xs = [r['fixed16_elapsed_ms_parent_median_then_mean'] for r in subset]
            span = max(xs)-min(xs)
            padding = max(.12*span, 15)
            ax.set_xlim(max(0, min(xs)-padding), max(xs)+padding)
            all_task_scores = [r['native_quality_percent'] for r in rows if r['dataset'] == dataset]
            ax.set_ylim(max(0, min(all_task_scores)-4), min(100, max(all_task_scores)+4))
            ax.set_title(task_labels[dataset], fontsize=11)
            ax.set_xlabel('Forced 16-token request (ms)\n4 timing parents × 3 reps; parent median, then mean')
            if column == 0:
                ax.set_ylabel('Native quality (%)\n96 distinct quality parents')
    figure.suptitle('Quality versus forced-output request cost', fontsize=16, y=.985)
    figure.text(.5, .025,
                'Exploratory public panels; point estimates only. Fixed 16-token cost is not natural-answer latency.\n'
                'Compare each method with its own stock reference; no cross-backbone or cross-backend method attribution.',
                ha='center', fontsize=10)
    figure.savefig(output/'quality_vs_fixed16.png', dpi=300, bbox_inches='tight')
    figure.savefig(output/'quality_vs_fixed16.pdf', bbox_inches='tight')
    plt.close(figure)


def next_output(run):
    for number in range(1, 10000):
        candidate = run / ('posthoc_summary_v' + str(number))
        if not candidate.exists():
            return candidate
    raise FileExistsError('No unused posthoc output directory')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis-json', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    path, report, raw_qa, scored, snapshots, analysis_sha = load_inputs(args.analysis_json)
    rows, detailed, geometry = build_tables(report, raw_qa, scored)
    output = args.output_dir.resolve() if args.output_dir else next_output(Path(report['run_dir']))
    if output.exists():
        raise FileExistsError('Refusing to overwrite output directory: ' + str(output))
    artifact = {'schema': 1, 'kind': 'CPU_posthoc_summary_of_complete_existing_reproduction',
                'analysis_path': str(path), 'analysis_sha256': analysis_sha,
                'script_sha256': sha256_bytes(Path(__file__).read_bytes()),
                'source_event_snapshots_verified': snapshots,
                'raw_QA_records_verified': len(raw_qa), 'summary_rows': rows,
                'detailed_geometry_and_natural_cost': detailed,
                'native_geometry_reference_comparison': geometry,
                'limitations': [
                    'Native quality uses96 distinct parents per arm/task. Fixed1 and fixed16 timing each use4 parents after3 repetitions per parent, then an equal-parent mean. Different panel sizes are not mixed.',
                    'Fixed1 is a one-token request or first-logits boundary; fixed16 is a forced16-token request, not the average natural-answer cost. Natural-answer means and medians are separately listed.',
                    'Arm budget labels are not fixedK. Q-Zoom final visual counts include conditional ROI insertion; Hi-Lo actual_keep_tokens are observed at the final layer and do not imply that the encoder ran at that reduced budget.',
                    'Q-Zoom usesFA2. Hi-Lo uses eager attention plus documented implementation and evaluation adaptations; this is not an unmodified-authorFA2 speed reproduction.',
                    'Different4B-derived and8B backbones/backends are shown in separate columns; no cross-backbone causal method or speed conclusion is supported.',
                    'CUDA reserved peaks depend on allocator history and cached earlier requests. Allocated peaks include resident model state; neither is an isolated incremental memory footprint.',
                    'Exposed small panels and point estimates do not establish1pp non-inferiority, population throughput, SOTA, or verified semantic correctness. Naming granularity and aliases can change the native metrics.',
                    'ROI-on/off also differ in system prompt and configured behavior; observed route traces do not isolate causal ROI efficacy.'
                ], 'GPU_calls': 0, 'model_weight_loads': 0}
    output.mkdir(parents=True, exist_ok=False)
    (output/'summary_tables.json').write_text(json.dumps(artifact, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    with (output/'summary_tables.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    plot(rows, output)
    files = {p.name: sha256_bytes(p.read_bytes()) for p in sorted(output.iterdir()) if p.is_file()}
    (output/'artifact_manifest.json').write_text(json.dumps({'analysis_sha256': analysis_sha, 'files': files,
        'note': 'Only completed existing records summarized. All generated files are new; no inference or source edits.'}, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'output_dir': str(output), 'summary_rows': len(rows),
                      'raw_QA_records': len(raw_qa), 'GPU_calls': 0}, indent=2))


if __name__ == '__main__':
    main()
