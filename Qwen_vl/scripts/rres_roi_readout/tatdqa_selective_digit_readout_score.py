"""Score same-image ordinal readout and both originals using the registered TAT-DQA definitions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham_run as original_score
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as auditor
from scripts.rres_roi_readout import tatdqa_selective_digit_transcribe_qwen3_run as probe
from scripts.rres_roi_readout.stroke_filter_prepare import pin


PLAN = probe.ROOT / 'cpu_tatdqa_selective_digit_transcribe_analysis_20261203'
OUT = probe.ROOT / 'cpu_tatdqa_selective_digit_readout_score_20261203'
PLAN_SHA = '073eedcea4c19e1194a2245357033d5fc807687e016b381efc951690753f3194'
PROBE_SHA = '6d32f1e25a3cb155d440796c8f25cf3d6bcdcea1dbe03cd6ddc04314d7da3637'
LOW, TRUE, SHAM = probe.ARMS
CONTROLS = (LOW, SHAM)
PREFERRED = {'own': 'correct', 'rival': 'other_field'}
TRANSITIONS = ('both_already_exact', 'only_selected_became_exact', 'order_or_multiple_change',
               'other_complete_transition', 'indeterminate_ordinal')
STATES = ('yes', 'no', 'indeterminate')


def parse(reply):
    text = reply['answer'].strip()
    parts = text.split('|') if '|' in text else text.splitlines()
    if reply['truncated'] or len(parts) != 2:
        return None
    pair = tuple(probe.score.numeric(value, '') for value in parts)
    return pair if None not in pair else None


def transition(control, true, expected, selected):
    if control is None or true is None:
        return TRANSITIONS[4]
    other = 1 - selected
    if control == true == expected:
        return TRANSITIONS[0]
    if control[selected] != expected[selected] and true[selected] == expected[selected] and control[other] == true[other]:
        return TRANSITIONS[1]
    if ((control != true and expected[::-1] in (control, true))
            or all(a != b for a, b in zip(control, true, strict=True))):
        return TRANSITIONS[2]
    return TRANSITIONS[3]


def preferred_status(qa, role, controls):
    if any(qa[arm] == 'indeterminate' for arm in (TRUE, *controls)):
        return 'indeterminate'
    wanted = PREFERRED[role]
    return 'yes' if qa[TRUE] == wanted and all(qa[arm] != wanted for arm in controls) else 'no'


def check_census(cells, originals):
    by_key, by_parent = set(), defaultdict(set)
    original_by_id = {row['id']: row for row in originals}
    used = set()
    for cell in cells:
        parent, selected, order = (cell[key] for key in ('parent', 'selected_original_id', 'image_order'))
        key = parent, selected, order
        pair = [original_by_id[uid] for uid in cell['source_qa_ids']]
        selected_slot = cell['selected_image_slot'] - 2
        if (key in by_key or len(pair) != 2 or {row['role'] for row in pair} != set(PREFERRED)
                or any((row['parent'], row['selected_original_id'], row['image_order']) != key
                       or row['arms'] != cell['arms'] or row['id'] in used for row in pair)
                or selected_slot not in (0, 1) or cell['ordered_original_ids'][selected_slot] != selected
                or any(row['printed_number'] != cell['ordered_printed_values'][cell['ordered_original_ids'].index(row['original_id'])]
                       for row in pair)):
            raise ValueError(f'Registered independent original QA pair differs: {cell["id"]}')
        by_key.add(key)
        by_parent[parent].add((selected, order))
        used.update(cell['source_qa_ids'])
    group_budgets = Counter(cell['actual_visual_k'] for cell in cells)
    if (len(by_parent) != 12 or group_budgets != probe.GROUP_BUDGETS or used != set(original_by_id)
            or any(len(members) != 4 or set(Counter(digit for digit, _ in members).values()) != {2}
                   or {order for _, order in members} != set(probe.source_panel.ORDERS) for members in by_parent.values())):
        raise ValueError('The join lost one of the 48 groups, 96 original QA requests per arm, or registered budget strata')
    return {'groups': len(by_key), 'parents': len(by_parent), 'original_qa_rows': len(used),
            'groups_by_actual_visual_k': dict(group_budgets)}


def score_groups(cells, references, ordinal, qa):
    check_census(cells, references)
    by_id = {row['id']: row for row in references}
    rows = []
    for cell in cells:
        uid = cell['id']
        expected = tuple(probe.score.numeric(value, '') for value in cell['ordered_printed_values'])
        if None in expected or len(set(expected)) != 2:
            raise ValueError(f'Unscorable ordered printed reference: {uid}')
        replies = ordinal[uid]
        readout = {arm: parse(replies[arm]) for arm in probe.ARMS}
        selected = cell['selected_image_slot'] - 2
        questions = {}
        for qa_id in cell['source_qa_ids']:
            original = by_id[qa_id]
            family = qa[qa_id]
            if any(family[arm][key] != replies[arm][key] for key in (*probe.VISUAL, *probe.STREAMS) for arm in probe.ARMS):
                raise ValueError(f'CPU identity or one of four live visual streams differs: {qa_id}')
            classes = {arm: 'indeterminate' if family[arm]['truncated'] else original_score.classify(original, family[arm]['answer'])
                       for arm in probe.ARMS}
            role = original['role']
            questions[role] = {'id': qa_id, 'original_id': original['original_id'], 'question': original['question'],
                               'answers_by_arm': {arm: row['answer'] for arm, row in family.items()},
                               'classes_by_arm': classes,
                               'preferred_appeared_by_control': {arm: preferred_status(classes, role, (arm,)) for arm in CONTROLS},
                               'strict_real_only_vs_both_controls': preferred_status(classes, role, CONTROLS)}
        payload = {arm: {'answer': replies[arm]['answer'], 'truncated': replies[arm]['truncated'],
                         'both_exact': None if pair is None else pair == expected,
                         'slot_exact': None if pair is None else [a == b for a, b in zip(pair, expected, strict=True)]}
                   for arm, pair in readout.items()}
        comparisons = {arm: {'transition': transition(readout[arm], readout[TRUE], expected, selected),
                             'control_both_exact_true_deteriorated': readout[arm] == expected and readout[TRUE] is not None
                             and readout[TRUE] != expected,
                             'control_both_exact_true_indeterminate': readout[arm] == expected and readout[TRUE] is None}
                       for arm in CONTROLS}
        keys = ('id', 'parent', 'selected_original_id', 'image_order', 'actual_visual_k', 'ordered_original_ids',
                'ordered_printed_values', 'selected_image_slot')
        rows.append({**{key: cell[key] for key in keys}, 'ordinal_by_arm': payload,
                     'readout_vs_control': comparisons, 'questions_by_role': questions})
    return rows


def summarize(rows):
    controls = {}
    for arm in CONTROLS:
        by_readout = {}
        for category in TRANSITIONS:
            group = [row for row in rows if row['readout_vs_control'][arm]['transition'] == category]
            role_table = {}
            for role in PREFERRED:
                questions = [row['questions_by_role'][role] for row in group]
                paired = Counter(q['preferred_appeared_by_control'][arm] for q in questions)
                strict = Counter(q['strict_real_only_vs_both_controls'] for q in questions)
                role_table[role] = {'preferred_appeared': {state: paired[state] for state in STATES},
                                    'strict_real_only_vs_both_controls': {state: strict[state] for state in STATES}}
            by_readout[category] = {'groups': len(group), 'questions_by_role': role_table}
        controls[arm] = {'groups': len(rows), 'by_readout_transition': by_readout,
                         'control_both_exact_true_deteriorated': sum(r['readout_vs_control'][arm]['control_both_exact_true_deteriorated'] for r in rows),
                         'control_both_exact_true_indeterminate': sum(r['readout_vs_control'][arm]['control_both_exact_true_indeterminate'] for r in rows)}
    parents, directions = defaultdict(list), defaultdict(list)
    for row in rows:
        parents[row['parent']].append(row)
        directions[row['parent'], row['selected_original_id']].append(row)
    both_orders = {role: [{'parent': parent, 'selected_original_id': selected,
                            'original_question_id': group[0]['questions_by_role'][role]['original_id']}
                          for (parent, selected), group in directions.items() if len(group) == 2
                          and {row['image_order'] for row in group} == set(probe.source_panel.ORDERS)
                          and all(row['questions_by_role'][role]['strict_real_only_vs_both_controls'] == 'yes' for row in group)]
                   for role in PREFERRED}
    return {'registered_groups': len(rows), 'parents': len(parents), 'groups_per_parent': {k: len(v) for k, v in parents.items()},
            'groups_by_order': dict(Counter(row['image_order'] for row in rows)), 'matched_controls': controls,
            'strict_real_only_persistence_in_both_orders': both_orders}


def validate_logic():
    a, b, c, d = [probe.score.numeric(x, '') for x in ('50%', '1,250', '42', '18')]
    expected = (a, b)
    cases = ((expected, expected, 0, 0), ((c, b), expected, 0, 1), ((a, c), expected, 1, 1),
             ((b, a), expected, 0, 2), ((c, d), (a, b), 0, 2), (expected, (a, d), 0, 3),
             (expected, expected, 1, 0), ((c, d), (a, d), 0, 1), (None, expected, 0, 4))
    for control, true, selected, category in cases:
        if transition(control, true, expected, selected) != TRANSITIONS[category]:
            raise ValueError('Synthetic ordered transition was classified incorrectly')
    for text, cut, wanted in (('50% | 1250', False, expected), ('50%\n1,250', False, expected),
                              ('50% | 1250', True, None), ('50% | ???', False, None)):
        if parse({'answer': text, 'truncated': cut}) != wanted:
            raise ValueError('Synthetic ordinal value, unit or delimiter was parsed incorrectly')
    sample = {LOW: 'correct', TRUE: 'other_field', SHAM: 'indeterminate'}
    if (preferred_status(sample, 'rival', (LOW,)) != 'yes'
            or preferred_status(sample, 'rival', CONTROLS) != 'indeterminate'
            or preferred_status(sample, 'own', (LOW,)) != 'no'):
        raise ValueError('Synthetic paired and strict original QA outcome differs')
    return len(cases) + 7


def prepare():
    if verify_freeze(PLAN) != PLAN_SHA:
        raise ValueError('Requires the pre-output analysis definition')
    digest, _, items, _, _ = probe.panel(probe.RUN)
    if digest != PROBE_SHA:
        raise ValueError('Ordinal source freeze changed')
    _, qa_items, _ = probe.verified_source(probe.SOURCE)
    report = {'static_census': check_census(items, qa_items), 'synthetic_assertions': validate_logic(),
              'ordinal_model_outcome_reads': 0, 'qa_model_outcome_reads': 0, 'whole_page_model_outcome_reads': 0,
              'gpu_requests': 0, 'protocol_freeze_sha256': PLAN_SHA, 'ordinal_freeze_sha256': PROBE_SHA}
    prep = OUT / 'implementation'
    prep.mkdir(parents=True, exist_ok=False)
    script = Path(copy2(__file__, prep / Path(__file__).name))
    validation = prep / 'validation.json'
    save(validation, report)
    save(prep / 'freeze.json', {'files': [pin(path) for path in (validation, script, PLAN / 'freeze.json',
                                                              probe.RUN / 'freeze.json', probe.SOURCE / 'freeze.json')]})
    print(verify_freeze(prep), report, flush=True)


def run():
    prep = OUT / 'implementation'
    checksum = verify_freeze(prep)
    if sha(__file__) != sha(prep / Path(__file__).name) or verify_freeze(PLAN) != PLAN_SHA:
        raise ValueError('Scorer or analysis definition changed after registration')
    target = OUT / 'report.json'
    if target.exists():
        raise FileExistsError(target)
    for folder in (probe.RUN, probe.SOURCE):
        path = folder / 'status.json'
        if not path.exists() or read(path)['stage'] != 'complete':
            raise RuntimeError(f'Requires completed audited ledger: {folder}')
    audits = [auditor.audit(folder, panel_loader=loader, require_untruncated=False, layout_reference_arm=LOW)
              for folder, loader in ((probe.RUN, probe.panel), (probe.SOURCE, probe.source_panel.panel))]
    items, ordinal, _, _, a = audits[0]
    originals, qa, _, _, b = audits[1]
    if a['run_freeze_sha256'] != PROBE_SHA or b['run_freeze_sha256'] != probe.SOURCE_PIN:
        raise ValueError('Scoring was given another frozen experiment')
    rows = score_groups(items, originals, ordinal, qa)
    groups = {'combined_descriptive': rows, 'primary_86': [r for r in rows if r['actual_visual_k'] == 86],
              'sensitivity_80': [r for r in rows if r['actual_visual_k'] == 80]}
    save(target, {'implementation_freeze_sha256': checksum, 'protocol_freeze_sha256': PLAN_SHA,
                  'scope': 'Descriptive same-image readout linkage, with all original parent-order groups retained.',
                  'stock_audits': {'ordinal': a, 'original_qa': b}, 'gpu_requests': 0, 'whole_page_enhancement_outcome_reads': 0,
                  'panels': {name: {'all_orders': summarize(group),
                                    'by_order': {order: summarize([row for row in group if row['image_order'] == order])
                                                 for order in probe.source_panel.ORDERS}} for name, group in groups.items()},
                  'visual_stream_matched_groups': len(rows), 'rows': rows})
    inputs = [target, prep / 'freeze.json', *(folder / f for folder in (probe.RUN, probe.SOURCE)
                                            for f in ('requests.jsonl', 'status.json', 'runtime.json', 'gpu_gates.json'))]
    save(OUT / 'freeze.json', {'files': [pin(path) for path in inputs]})
    print(verify_freeze(OUT), target, flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    flags = cli.add_mutually_exclusive_group(required=True)
    flags.add_argument('--prepare', action='store_true')
    flags.add_argument('--score', action='store_true')
    (prepare if cli.parse_args().prepare else run)()


if __name__ == '__main__':
    main()
