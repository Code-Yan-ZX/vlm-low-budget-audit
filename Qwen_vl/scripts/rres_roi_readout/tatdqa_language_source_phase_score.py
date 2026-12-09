"""Frozen paired parent-cluster statistics for TAT-DQA language mask interventions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from shutil import copy2

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_language_source_intervention as runner
from scripts.rres_roi_readout.stroke_filter_prepare import pin


RUN = runner.RUN
OUT = RUN.with_name('cpu_tatdqa_language_source_phase_score_20261203')
PLAN = RUN.with_name('cpu_tatdqa_language_mask_phase_protocol_20261203')
RUN_PIN = '9632e1bd024da0e78733362d4a3a8035e74c9f0e0e04ad280685bf333916e459'
PLAN_PIN = '44ad4988f22e43a1f7e50fc60ac98ad475545b67be820a2b01e3105bce8b6859'
LOW, TRUE, SHAM = runner.LOW, runner.TRUE, runner.SHAM
VISUALS = (LOW, TRUE, SHAM)
MODES = ('dense', 'prefix', 'readout', 'both')
UNKNOWN = {'cap', 'empty', 'unparsed'}
CLASSES = ('other_slot', 'own', 'other_numeric', 'unparsed', 'cap', 'empty')
BOOTSTRAP_SEED, DRAWS = 20261203, 20000


def condition(visual, mode, role='unedited'):
    return '/'.join((role, visual, mode))


EXPECTED = {condition(vis, mode) for vis, mode in product(VISUALS, MODES)} | {
    condition(TRUE, 'native'), condition(TRUE, 'neutral'), condition(TRUE, 'dense', 'edited'),
    condition(TRUE, 'both', 'edited')}


def census(items):
    registry = defaultdict(dict)
    for item in items:
        role = 'edited' if item['asked_edited_slot'] else 'unedited'
        label = condition(item['visual_arm'], item['mode'], role)
        group = registry[item['joint_probe_id']]
        if label in group or item['asked_edited_slot'] != (item['asked_image_slot'] == item['selected_image_slot']):
            raise ValueError(f'Unexpected or duplicated registered request: {item["id"]}')
        group[label] = item
    if len(registry) != 48 or any(set(group) != EXPECTED for group in registry.values()):
        raise ValueError('The registered 48×16 comparison cells changed')
    metadata, parents = {}, defaultdict(set)
    for group, entries in registry.items():
        row = entries[condition(TRUE, 'dense')]
        attrs = ('parent', 'image_order', 'actual_visual_k', 'selected_original_id', 'selected_image_slot')
        row_meta = {key: row[key] for key in attrs}
        if (any(any(it[key] != row_meta[key] for key in attrs) for it in entries.values())
                or row_meta['selected_image_slot'] not in (2, 3)):
            raise ValueError(f'Inconsistent physical crop metadata for {group}')
        key = row_meta['selected_original_id'], row_meta['image_order']
        parent = parents[row_meta['parent']]
        if key in parent:
            raise ValueError(f'Duplicated restored-numeral and crop-order cell: {group}')
        parent.add(key)
        metadata[group] = row_meta
    budget_groups = Counter(meta['actual_visual_k'] for meta in metadata.values())
    paired_parent = (all(len(values) == 4 and set(Counter(k[0] for k in values).values()) == {2}
                         and set(Counter(k[1] for k in values).values()) == {2} for values in parents.values()))
    if budget_groups != {86: 44, 80: 4} or len(parents) != 12 or not paired_parent:
        raise ValueError('Expected 11 paired 86-token parents and one paired 80-token parent')
    return metadata, dict(registry)


def validate_outcomes(report, metadata):
    if set(report['groups']) != set(metadata):
        raise ValueError('Report omitted or added a visual group')
    entries = []
    for group, cells in report['groups'].items():
        info = metadata[group]
        if set(cells) != EXPECTED or any(x['classification'] not in CLASSES or x['parent'] != info['parent']
                                         or x['order'] != info['image_order'] or not x['token_ids']
                                         or len(x['first_logits_sha256']) != 64 for x in cells.values()):
            raise ValueError(f'Incomplete or invalid labelled outcomes for {group}')
        entries.append({'id': group, **info, 'cells': cells})
    return entries


def add_coeff(*terms):
    result = Counter()
    for scale, mapping in terms:
        for key, value in mapping.items():
            result[key] += scale * value
    return {key: value for key, value in result.items() if value}


def mean_ci(values):
    if len(values) < 2:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = np.asarray(values)[rng.integers(0, len(values), (DRAWS, len(values)))].mean(axis=1)
    return (100 * np.quantile(boot, (0.025, 0.975))).tolist()


def paired_contrast(rows, coefficients, success):
    parent_effects = defaultdict(list)
    incomplete_cells = 0
    for row in rows:
        observed = lower = upper = 0
        unknown = False
        for key, weight in coefficients.items():
            response = row['cells'][key]['classification']
            observed += weight * (response == success)
            if response in UNKNOWN:
                lower += min(0, weight)
                upper += max(0, weight)
                unknown = True
        incomplete_cells += unknown
        parent_effects[row['parent']].append((observed, observed + lower, observed + upper))
    by_parent = {key: np.mean(values, axis=0).tolist() for key, values in parent_effects.items()}
    estimates = np.asarray(list(by_parent.values()))
    observed = estimates[:, 0]
    loo = [(observed.sum() - effect) / (len(observed) - 1) for effect in observed] if len(observed) > 1 else []
    return {'parent_count': len(observed), 'full_group_denominator': len(rows), 'groups_with_indeterminate_reply': incomplete_cells,
            'parent_mean_pp': float(100 * observed.mean()), 'paired_parent_bootstrap_95ci_pp': mean_ci(observed),
            'missing_outcome_worst_case_pp': (100 * estimates[:, 1:].mean(axis=0)).tolist(),
            'positive_zero_negative_parent_counts': [int((observed > 0).sum()), int((observed == 0).sum()), int((observed < 0).sum())],
            'leave_one_parent_out_pp_range': [100 * min(loo), 100 * max(loo)] if loo else None,
            'parent_observed_and_missing_bounds_pp': {key: [100 * x for x in effect] for key, effect in by_parent.items()},
            'weights': coefficients}


def contrasts():
    for control in (LOW, SHAM):
        block = {mode: {condition(TRUE, mode): 1, condition(control, mode): -1} for mode in MODES}
        effects = {'C00_dense': block['dense'], 'C10_prefix': block['prefix'], 'C01_readout': block['readout'], 'C11_both': block['both'],
                   'prefix_when_readout_unmasked': add_coeff((1, block['dense']), (-1, block['prefix'])),
                   'prefix_when_readout_masked': add_coeff((1, block['readout']), (-1, block['both'])),
                   'readout_when_prefix_unmasked': add_coeff((1, block['dense']), (-1, block['readout'])),
                   'readout_when_prefix_masked': add_coeff((1, block['prefix']), (-1, block['both'])),
                   'interaction_C00_minus_C10_minus_C01_plus_C11': add_coeff((1, block['dense']), (-1, block['prefix']), (-1, block['readout']), (1, block['both']))}
        yield control, effects


def agree(cells, keys, field):
    first, *rest = (cells[key][field] for key in keys)
    return all(value == first for value in rest)


def summarize(rows):
    if not rows:
        raise ValueError('A preregistered panel has no matching rows')
    native, dense = (condition(TRUE, key) for key in ('native', 'dense'))
    isolated = tuple(condition(vis, 'both') for vis in VISUALS)
    measures = {}
    for control, effects in contrasts():
        measures[control] = {name: {metric: paired_contrast(rows, coeff, value)
                                    for metric, value in (('exact_rival', 'other_slot'), ('asked_value', 'own'))}
                             for name, coeff in effects.items()}
    controls = dict(
        matched_size_context_suppression=paired_contrast(rows, {dense: 1, condition(TRUE, 'neutral'): -1}, 'other_slot'),
        joint_rival_mask_beyond_context_control=paired_contrast(rows, {condition(TRUE, 'neutral'): 1, condition(TRUE, 'both'): -1}, 'other_slot'),
        edited_slot_competency_loss=paired_contrast(rows, {condition(TRUE, 'dense', 'edited'): 1,
                                                          condition(TRUE, 'both', 'edited'): -1}, 'own'))
    route = {}
    for name, baseline in ((LOW, LOW), (SHAM, SHAM)):
        parents = defaultdict(list)
        for row in rows:
            cells = row['cells']
            key = row['parent'], row['selected_original_id']
            parents[key].append(row)
        retained = {}
        for mode in MODES:
            both_orders = [key for key, members in parents.items() if len(members) == 2
                           and all(row['cells'][condition(TRUE, mode)]['classification'] == 'other_slot'
                                   and row['cells'][condition(baseline, mode)]['classification'] not in UNKNOWN | {'other_slot'} for row in members)]
            retained[mode] = {'both_orders_available_directions': sum(len(group) == 2 for group in parents.values()),
                              'exact_real_only_rival_both_order_directions': both_orders}
        route[name] = retained
    return {'groups': len(rows), 'parents': len({row['parent'] for row in rows}),
            'integrity': {'native_stock_exact': sum(row['cells'][native]['native_replay_exact'] for row in rows),
                          **{f'dense_native_same_{field}': sum(agree(row['cells'], (native, dense), field) for row in rows)
                             for field in ('token_ids', 'first_logits_sha256')},
                          **{f'isolated_three_visual_arms_same_{field}': sum(agree(row['cells'], isolated, field) for row in rows)
                             for field in ('token_ids', 'first_logits_sha256')}},
            'condition_counts': {label: dict(Counter(row['cells'][label]['classification'] for row in rows)) for label in sorted(EXPECTED)},
            'paired_edit_induced_effects': measures, 'matched_controls': controls, 'strict_both_orders': route}


def prepare():
    run_pin, _, items, _, _ = runner.panel(RUN)
    if run_pin != RUN_PIN or verify_freeze(PLAN) != PLAN_PIN or OUT.exists():
        raise ValueError('Use only the frozen actual 768-request study and prespecified statistics')
    meta, _ = census(items)
    approved = paired_contrast([{'parent': 'fixture', 'cells': {'a': {'classification': 'other_slot'},
                                  'b': {'classification': 'cap'}}}], {'a': 1, 'b': -1}, 'other_slot')
    if approved['parent_mean_pp'] != 100 or approved['missing_outcome_worst_case_pp'] != [0, 100] or approved['paired_parent_bootstrap_95ci_pp'] is not None:
        raise ValueError('Synthetic missing-outcome and single-parent checks failed')
    prep = OUT / 'implementation'
    prep.mkdir(parents=True, exist_ok=False)
    script = Path(copy2(__file__, prep / Path(__file__).name))
    record = prep / 'validation.json'
    save(record, {'run_pin': RUN_PIN, 'analysis_plan_pin': PLAN_PIN, 'groups': len(meta), 'registered_requests': len(items),
                  'budget_counts': dict(Counter(row['actual_visual_k'] for row in meta.values())), 'seed': BOOTSTRAP_SEED,
                  'bootstrap_replicates': DRAWS, 'outcomes_read_during_preparation': 0, 'gpu_requests': 0})
    save(prep / 'freeze.json', {'files': [pin(path) for path in (script, record, RUN / 'freeze.json', PLAN / 'freeze.json')]})
    print(verify_freeze(prep), record, flush=True)


def score():
    prep = OUT / 'implementation'
    digest = verify_freeze(prep)
    if sha(__file__) != sha(prep / Path(__file__).name) or verify_freeze(PLAN) != PLAN_PIN:
        raise ValueError('Statistics changed after binding')
    target, source = OUT / 'report.json', RUN / 'analysis/report.json'
    if target.exists():
        raise FileExistsError(target)
    run_pin, stage, items, _, _ = runner.panel(RUN)
    status = read(RUN / 'status.json')
    report = read(source)
    audit = report['audit']
    if (run_pin != RUN_PIN or status['stage'] != 'complete' or status['counts'] != runner.COUNTS
            or audit['run_freeze_sha256'] != RUN_PIN or audit['counts'] != runner.COUNTS
            or audit['manifest_sha256'] != stage['manifest_sha256'] or audit['ledger_sha256'] != sha(RUN / 'requests.jsonl')
            or report['study_kind'] != runner.STUDY or report['source_audit']['run_freeze_sha256'] != runner.REFERENCE_SHA):
        raise ValueError('Only independently audited, terminal stock reports can be analyzed')
    metadata, _ = census(items)
    rows = validate_outcomes(report, metadata)
    panels = {'primary_86': [row for row in rows if row['actual_visual_k'] == 86],
              'sensitivity_80': [row for row in rows if row['actual_visual_k'] == 80], 'combined_descriptive': rows}
    results = {}
    for name, group in panels.items():
        results[name] = {'all_orders': summarize(group),
                         'by_rival_image_position': {str(position): summarize([row for row in group if row['selected_image_slot'] == position])
                                                     for position in (2, 3)},
                         'by_display_order': {order: summarize([row for row in group if row['image_order'] == order])
                                              for order in sorted({row['image_order'] for row in group})}}
    save(target, {'run_freeze': RUN_PIN, 'analysis_plan_freeze': PLAN_PIN, 'statistics_freeze': digest,
                  'scope': 'Retrospective 12-page matched diagnostics. Same-cardinality context control uses the final eight whole-page tokens, with no demonstrated absence of relevant wording. It is a joint-phase control only.',
                  'resolved_numeric_reply_classes': sorted(set(CLASSES) - UNKNOWN), 'indeterminate_reply_classes': sorted(UNKNOWN),
                  'overview': report['summary'], 'results': results, 'gpu_requests_for_scoring': 0})
    paths = (target, source, RUN / 'requests.jsonl', RUN / 'status.json', prep / 'freeze.json')
    save(OUT / 'freeze.json', {'files': [pin(path) for path in paths]})
    print(verify_freeze(OUT), target, flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    phases = cli.add_mutually_exclusive_group(required=True)
    phases.add_argument('--prepare', action='store_true')
    phases.add_argument('--score', action='store_true')
    (prepare if cli.parse_args().prepare else score)()


if __name__ == '__main__':
    main()
