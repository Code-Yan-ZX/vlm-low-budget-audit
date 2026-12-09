"""Describe the label-by-numeral interaction in frozen simultaneous-view QA ledgers."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.infovqa_field_two_roi_run import ARMS, BOTH, LABEL, LOW, STUDY, VALUE
from scripts.rres_roi_readout.stroke_filter_prepare import pin


def describe(run):
    freeze_digest = verify_freeze(run)
    ledger, summary, status_path = (run / name for name in ('requests.jsonl', 'analysis/report.json', 'status.json'))
    report, status = read(summary), read(status_path)
    if (report['study_kind'] != STUDY or status['stage'] != 'complete'
            or not report['same_image_all_four_streams_across_both_questions']
            or status['counts'] != report['audit']['counts']
            or report['audit']['ledger_sha256'] != sha(ledger)
            or report['audit']['run_freeze_sha256'] != freeze_digest
            or len(report['rows']) * len(ARMS) != status['counts']['qa']):
        raise ValueError(f'Expected the complete, frozen two-view factorial report for {run}')

    counts = Counter()
    by_parent = defaultdict(list)
    rival_recoveries = {'low_to_label': [], 'number_to_both': [], 'introduced_by_number_then_recovered': []}
    for row in report['rows']:
        parent, uid, classes = row['parent'], row['id'], row['classes']
        counts.update(arm for arm in ARMS if classes[arm] == 'correct')
        correct = {arm: int(classes[arm] == 'correct') for arm in ARMS}
        by_parent[parent].append((correct[LABEL] - correct[LOW], correct[BOTH] - correct[VALUE]))
        case = {'parent': parent, 'id': uid, 'predictions': row['predictions'], 'classes': classes}
        if classes[LOW] == 'other_field' and correct[LABEL]:
            rival_recoveries['low_to_label'].append(case)
        if classes[VALUE] == 'other_field' and correct[BOTH]:
            rival_recoveries['number_to_both'].append(case)
            if correct[LOW]:
                rival_recoveries['introduced_by_number_then_recovered'].append(case)

    if any(len(pair) != 2 for pair in by_parent.values()) or len(by_parent) != len(report['chart_groups']):
        raise ValueError('Each parent must contribute two original questions')
    parent_effects = np.stack([np.mean(pair, axis=0) for pair in by_parent.values()])
    parent_effects = np.column_stack((parent_effects, parent_effects[:, 1] - parent_effects[:, 0]))
    rng = np.random.default_rng(20261203)
    draws = rng.integers(len(parent_effects), size=(20000, len(parent_effects)))
    distribution = parent_effects[draws].mean(axis=1)
    point, interval = parent_effects.mean(axis=0), np.quantile(distribution, (0.025, 0.975), axis=0).T
    effects = {name: {'pp': 100 * float(effect), 'parent_bootstrap95_pp': (100 * bounds).tolist()}
               for name, effect, bounds in zip(('label_at_low_number', 'label_at_sharp_number', 'interaction'),
                                                point, interval, strict=True)}
    return {'run': str(run), 'scope': report['scope'], 'sha256': {'freeze': freeze_digest, 'ledger': sha(ledger),
                                                               'report': sha(summary), 'status': sha(status_path)},
            'parents': len(by_parent), 'questions': len(report['rows']),
            'exact_correct': {arm: counts[arm] for arm in ARMS}, 'effects': effects,
            'rival_recoveries': rival_recoveries, 'gpu_requests_in_this_analysis': 0}


def compare_order(run):
    freeze_digest = verify_freeze(run)
    manifest, processor, ledger, summary, status_path = (
        run / name for name in ('manifest.json', 'processor.json', 'requests.jsonl', 'analysis/report.json', 'status.json')
    )
    frozen, cpu, report, status = map(read, (manifest, processor, summary, status_path))
    audit = report['audit']
    if (status['stage'] != 'complete' or status['counts'] != audit['counts']
            or audit['run_freeze_sha256'] != freeze_digest or audit['ledger_sha256'] != sha(ledger)
            or report['original_order_audit']['run_freeze_sha256'] != frozen['source_run_freeze_sha256']):
        raise ValueError('Expected the original and reversed cue order to be audited against their frozen ledgers')
    invariant_positions = {row['id'] for row in cpu['rows'] if all(
        proof['before_whole_mrope_sha256'] == proof['after_whole_mrope_sha256']
        for proof in row['comparison'].values())}
    pairs = list(zip(report['original_order_rows'], report['reversed_order_rows'], strict=True))
    if any(a['id'] != b['id'] or a['question_image_slot'] + b['question_image_slot'] != 5 for a, b in pairs):
        raise ValueError('Original and reversed question order was not paired by physical field identity')

    def summarize(rows):
        # For a fixed original question, a target in slot 2 means the rival is in slot 3.
        rival_counts = {arm: [0, 0] for arm in ARMS}
        accuracy = [{arm: 0 for arm in ARMS} for _ in range(2)]
        for a, b in rows:
            for arm in ARMS:
                for index, row in enumerate((a, b)):
                    accuracy[index][arm] += int(row['classes'][arm] == 'correct')
                    if row['classes'][arm] == 'other_field':
                        rival_counts[arm][row['question_image_slot'] - 2] += 1
        interaction = [100 * (v[BOTH] - v[VALUE] - v[LABEL] + v[LOW]) / len(rows) for v in accuracy]
        return {'questions': len(rows), 'parents': len({a['parent'] for a, _ in rows}),
                'original_and_reversed_correct_counts': accuracy,
                'original_and_reversed_label_digit_interaction_pp': interaction,
                'rival_last_and_rival_first_wrong_field_counts': rival_counts,
                'rival_last_minus_first_wrong_field_pp': {
                    arm: 100 * (last - first) / len(rows) for arm, (last, first) in rival_counts.items()}}

    result = {'run': str(run), 'freeze_sha256': freeze_digest, 'original_exposure': 'already evaluated on same charts',
              'note': 'Order comparison is paired by question. No generalization interval is estimated here.',
              'all': summarize(pairs),
              'unchanged_absolute_mrope': summarize([pair for pair in pairs if pair[0]['id'] in invariant_positions])}
    return result, [run / 'freeze.json', manifest, processor, ledger, summary, status_path]


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--run', action='append', required=True, type=Path)
    cli.add_argument('--reversed-run', type=Path)
    cli.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    runs = [run.resolve(strict=True) for run in args.run]
    results = [describe(run) for run in runs]
    order, order_files = compare_order(args.reversed_run.resolve(strict=True)) if args.reversed_run else (None, [])
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    report_path = out / 'report.json'
    save(report_path, {'analysis': 'descriptive interaction selected after reading the original-order outcomes',
                       'contrast': '(number_and_label - number_only) - (label_only - low)',
                       'inference': '20,000 percentile bootstrap draws of independent parents; exploratory only',
                       'training': False, 'runs': results, 'order_control': order})
    implementation = Path(copy2(Path(__file__), out))
    inputs = [run / name for run in runs for name in ('freeze.json', 'analysis/report.json', 'status.json',
                                                      'requests.jsonl')]
    save(out / 'freeze.json', {'files': [pin(path) for path in [report_path, implementation, *inputs, *order_files]]})
    verify_freeze(out)
    for row in results:
        print(Path(row['run']).name, row['exact_correct'], row['effects'])


if __name__ == '__main__':
    main()
