"""Estimate parent-paired target-dose effects from the completed frozen stock run."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from shutil import copy2

import numpy as np

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import pin
from scripts.rres_roi_readout.tatdqa_target_digit_dose_qwen3_run import RUN, source


PROTOCOL = source.original.ROOT / 'cpu_tatdqa_target_digit_transition_protocol_20261203'
RUN_PIN = '60ea0a98a9af107bfde9ea0dd5f7a2ef278c042c6107924f4d2d1fff68e12591'
CONTROLS = (source.LOW, source.SHAM)
LEVELS = (0, 2, 4, 8)
UNRESOLVED = {'cap', 'empty', 'unparsed'}
RESOLVED = {'own', 'other_slot', 'other_numeric'}
BOOTSTRAP = {'draws': 20000, 'seed': 13212103}


def register(directory):
    if verify_freeze(RUN) != RUN_PIN:
        raise ValueError('The target-dose query panel differs from the original frozen scope')
    directory.mkdir(exist_ok=False)
    script = Path(copy2(__file__, directory / Path(__file__).name))
    protocol = directory / 'protocol.json'
    save(protocol, {'target_run_freeze_sha256': RUN_PIN, 'target_primary_level_eighths': 2,
                    'target_levels_eighths': LEVELS, 'primary_budget': 86, 'sensitivity_budget': 80,
                    'registered_outcomes': ['exact_rival', 'exact_asked', 'exact_rival_after_both_controls_correct'],
                    'paired_contrasts': 'True minus each control at the same dose, then subtract that difference at dose zero',
                    'denominator': 'All frozen groups, within-parent equal weight. Keep strict transition opportunity fractions descriptive.',
                    'incomplete': 'Treat caps, empty and unparsed as no observed exact printed answer. Also compute worst-case unknown-outcome bounds.',
                    'resampling': BOOTSTRAP, 'terminal_answers_read': 0, 'training': False})
    save(directory / 'freeze.json', {'files': [pin(p) for p in (script, protocol, RUN / 'freeze.json')]})
    print(verify_freeze(directory), flush=True)


def averaged_effect(values):
    parents = sorted(values)
    means = np.array([np.array(values[parent]).mean(axis=0) for parent in parents])
    observed, lower, upper = means.mean(axis=0)
    interval = None
    if len(parents) > 1:
        rng = np.random.default_rng(BOOTSTRAP['seed'])
        draws = rng.integers(len(parents), size=(BOOTSTRAP['draws'], len(parents)))
        interval = list(np.percentile(means[draws, 0].mean(axis=1), [2.5, 97.5]))
    return {'parents': len(parents), 'groups': sum(map(len, values.values())), 'observed': observed,
            'unresolved_bounds': [lower, upper], 'parent_bootstrap_95': interval}


def paired(case, control, event):
    true, ref = case[source.TRUE], case[control]
    observed = int(true == event) - int(ref == event)
    return observed, observed - int(ref in UNRESOLVED), observed + int(true in UNRESOLVED)


def transition(case):
    statuses = [case[arm] for arm in CONTROLS]
    opportunity = all(value == 'own' for value in statuses)
    observed = opportunity and case[source.TRUE] == 'other_slot'
    possible_controls = all(value == 'own' or value in UNRESOLVED for value in statuses)
    possible_rival = case[source.TRUE] == 'other_slot' or case[source.TRUE] in UNRESOLVED
    return {'opportunity': opportunity, 'observed': observed,
            'bounds': (int(observed), int(observed), int(possible_controls and possible_rival))}


def study(cohort):
    output = {}
    for level in LEVELS:
        scores = defaultdict(lambda: defaultdict(list))
        opportunities = shifts = 0
        for key, cases in sorted(cohort.items()):
            parent = key[0]
            case = cases[level]
            row = transition(case)
            opportunities += row['opportunity']
            shifts += row['observed']
            scores['strict_correct_to_rival'][parent].append(row['bounds'])
            for control in CONTROLS:
                for event in ('other_slot', 'own'):
                    now = paired(case, control, event)
                    scores[f'{event}/true_minus_{control}'][parent].append(now)
                    if level:
                        previous = paired(cases[0], control, event)
                        scores[f'{event}/change_from_0/true_minus_{control}'][parent].append(
                            (now[0] - previous[0], now[1] - previous[2], now[2] - previous[1]))
        output[str(level)] = {'strict_opportunities': opportunities, 'strict_transitions': shifts,
                              'estimated_effects': {name: averaged_effect(values) for name, values in scores.items()}}
    return output


def analyze(directory):
    protocol_pin = verify_freeze(directory)
    run_pin = verify_freeze(RUN)
    status, report = RUN / 'status.json', RUN / 'analysis/report.json'
    state = read(status)
    if (run_pin != RUN_PIN or state['stage'] != 'complete' or state['counts'] != {'gate': 4, 'qa': 432}):
        raise ValueError('Wait for complete GPU and frozen report audit')
    cohorts = defaultdict(lambda: defaultdict(dict))
    for row in read(report)['rows']:
        group = row['parent'], row['image_order'], row['expected'], row['rival']
        cases = cohorts[row['actual_visual_k']][group]
        value = row['classification']
        dose = row['dose_eighths']
        if dose in cases or set(value) != set(source.ARMS) or not set(value.values()) <= UNRESOLVED | RESOLVED:
            raise ValueError('Invalid frozen visual contrast or duplicate input group')
        cases[dose] = value
    if ({budget: len(group) for budget, group in cohorts.items()} != {80: 4, 86: 44}
            or any(set(cases) != set(LEVELS) for group in cohorts.values() for cases in group.values())):
        raise ValueError('Incomplete frozen budget, dose, or pair cohort')
    record = directory / 'paired_terminal_analysis.json'
    if record.exists():
        raise FileExistsError(record)
    save(record, {'protocol_freeze_sha256': protocol_pin, 'frozen_run': run_pin,
                  'source_report': pin(report), 'source_terminal': pin(status),
                  'results': {str(budget): study(group) for budget, group in sorted(cohorts.items())}, 'gpu_requests': 0})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'analyze'))
    cli.add_argument('--protocol', type=Path, default=PROTOCOL)
    args = cli.parse_args()
    (register if args.mode == 'register' else analyze)(args.protocol.resolve())
