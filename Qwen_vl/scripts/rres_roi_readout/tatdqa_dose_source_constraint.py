"""Test answer-time source constraints when the asked numeral may already be readable."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_language_source_intervention as phase
from scripts.rres_roi_readout import tatdqa_target_digit_dose_qwen3_run as dose
from scripts.rres_roi_readout.stroke_filter_prepare import pin


RUN = phase.ROOT / 'tatdqa_dose_source_constraint_qwen3_20261203'
SOURCE = dose.RUN
SOURCE_PIN = '60ea0a98a9af107bfde9ea0dd5f7a2ef278c042c6107924f4d2d1fff68e12591'
MODULE = 'scripts.rres_roi_readout.tatdqa_dose_source_constraint'
STUDY = 'qwen3_answer_readout_constraint_crossed_with_target_clarity'
PLAN = Path(__file__).resolve().parents[3] / 'docs/rres_roi_source_constraint_20261203.md'
WORKER = phase.WORKER
LOW, TRUE, SHAM = dose.ARMS
ARM, CAP, SECONDS = phase.ARM, phase.CAP, 1000
COUNTS = {'qa': 480, 'gate': 4}
MIN_RELEASE_PARENTS = 2
ORDERS = frozenset(phase.source.original.source_panel.ORDERS)


def conditions(level):
    if level == 2:
        return ((TRUE, 'dense'), (TRUE, 'readout'), (TRUE, 'whole_readout'), (TRUE, 'both'),
                (LOW, 'dense'), (LOW, 'readout'), (SHAM, 'dense'), (SHAM, 'readout'))
    if level == 8:
        return ((TRUE, 'dense'), (TRUE, 'readout'))
    return ()


def gates(items):
    return [[next(row['id'] for row in items if row['condition'] == f'{TRUE}/{label}'
                  and row['dose_eighths'] == 2), ARM] for label in ('dense', 'readout')]


def command(run, action):
    return [str(WORKER.qwen3.PYTHON), '-B', '-u', '-m', MODULE, '--run-dir', str(run), f'--{action}']


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest['items']
    group_conditions = defaultdict(list)
    for item in items:
        group_conditions[item['dose_eighths'], item['source_id']].append(item['condition'])
    if (stage['study_kind'] != STUDY or manifest['study_kind'] != STUDY or stage['training']
            or manifest['source_freeze_sha256'] != SOURCE_PIN or stage['expected_counts'] != COUNTS
            or stage['arms'] != [ARM] or stage['max_new_tokens'] != CAP or stage['post_load_seconds'] != SECONDS
            or stage['gate_fixtures'] != gates(items) or sha(mp) != stage['manifest_sha256']
            or sha(pp) != stage['processor_report_sha256'] or proof['cpu_packs'] != COUNTS['qa']
            or proof['gpu_requests'] or proof['model_weights_loaded']
            or len(group_conditions) != 96 or len({row['id'] for row in items}) != COUNTS['qa']
            or [item['id'] for item in items] != [row['id'] for row in proof['rows']]
            or any(tuple(labels) != tuple(f'{a}/{b}' for a, b in conditions(level))
                   for (level, _), labels in group_conditions.items())):
        raise ValueError('Frozen source constraint panel changed')
    return digest, stage, items, proof, ()


def freeze(run):
    pin_sha, _, inputs, original, _ = dose.panel(SOURCE)
    if pin_sha != SOURCE_PIN or run.exists():
        raise ValueError('Use the exact original target-dose bundle and a new output path')
    *cfg, _ = WORKER.initialize(original)
    torch = cfg[-1]
    torch.set_num_threads(4)
    mask_checks = phase.validate_masks(torch)
    lookup = {entry['id']: entry['arms'] for entry in original['rows']}
    items, rows = [], []
    for item in inputs:
        recipe = conditions(item['dose_eighths'])
        packets = {}
        for visual in dict.fromkeys(arm for arm, _ in recipe):
            packet, witness = WORKER.verify_stock_pack(item, visual, lookup, *cfg)
            keys, whole = phase.source_keys(item, witness, packet, cfg[0].image_token_id)
            q = torch.arange(packet.input_ids.shape[-1])
            base, mask_target = phase.planned_masks(q, keys, keys, int(q[-1]), 'readout', torch)
            _, mask_whole = phase.planned_masks(q, keys, whole, int(q[-1]), 'readout', torch)
            if not torch.equal((base & ~mask_target).sum(1), (base & ~mask_whole).sum(1)):
                raise ValueError('Whole-context control did not remove the same number of query-by-key edges')
            packets[visual] = witness, keys, whole
        for visual, label in recipe:
            witness, keys, whole = packets[visual]
            uid = f'{item["id"]}/{visual}/{label}'
            items.append({**item, 'id': uid, 'source_id': item['id'], 'visual_arm': visual,
                          'condition': f'{visual}/{label}', 'key_selector': 'whole' if label == 'whole_readout' else 'rival',
                          'mode': 'readout' if label == 'whole_readout' else label,
                          'keys': keys, 'neutral_keys': whole, 'arms': {ARM: item['arms'][visual]}})
            rows.append({'id': uid, 'arms': {ARM: witness}})
    if len(items) != COUNTS['qa'] or torch.cuda.is_initialized():
        raise RuntimeError('Unexpected CPU census or GPU initialization')
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / part for part in ('manifest.json', 'processor.json', 'stage.json'))
    save(mp, {'study_kind': STUDY, 'source_run': str(SOURCE), 'source_freeze_sha256': pin_sha, 'items': items})
    save(pp, {**original, 'rows': rows, 'cpu_packs': len(rows), 'manifest_sha256': sha(mp), 'mask_checks': mask_checks})
    save(sp, {'study_kind': STUDY, 'training': False, 'arms': [ARM], 'local_visual_k': [8, 8], 'image_slots': 3,
              'expected_counts': COUNTS, 'gate_fixtures': gates(items), 'preparation_freeze_sha256': pin_sha,
              'max_new_tokens': CAP, 'post_load_seconds': SECONDS,
              'manifest_sha256': sha(mp), 'processor_report_sha256': sha(pp)})
    snap = run / 'snapshot'
    copytree(SOURCE / 'snapshot', snap)
    python_dir = snap / 'Qwen_vl/scripts/rres_roi_readout'
    copy2(__file__, python_dir / Path(__file__).name)
    copy2(phase.__file__, python_dir / Path(phase.__file__).name)
    nav = snap / 'navigation'
    nav.mkdir(exist_ok=True)
    copy2(PLAN, nav)
    pins = {row['path']: row for row in read(SOURCE / 'freeze.json')['files']
            if not Path(row['path']).is_relative_to(SOURCE / 'snapshot')}
    paths = (mp, pp, sp, SOURCE / 'freeze.json', *(path for path in snap.rglob('*') if path.is_file()))
    pins.update({str(path): pin(path) for path in paths})
    save(run / 'freeze.json', {'files': [pins[key] for key in sorted(pins)]})
    checksum, *_ = panel(run)
    work = snap / 'Qwen_vl'
    subprocess.run(command(run, 'cpu-entrance'), cwd=work, env=dict(environment(work), CUDA_VISIBLE_DEVICES=''), check=True)
    print(f'Frozen {COUNTS["qa"]} dose source constraint requests and four replays {checksum}', flush=True)


def registered_pack(pack, item, arm, cpu, *cfg):
    packet, receipt = pack(item, arm, cpu, *cfg)
    keys, whole = phase.source_keys(item, receipt, packet, cfg[0].image_token_id)
    if keys != item['keys'] or whole != item['neutral_keys']:
        raise RuntimeError('Live visual token positions differ from the registered positions')
    selected = whole if item['key_selector'] == 'whole' else keys
    return packet, {**receipt, 'mask_design': {'mode': item['mode'], 'keys': selected, 'neutral_keys': whole}}


def execute(run):
    mask = partial(phase.attention_generate, WORKER.qwen3.generate)
    pack = partial(registered_pack, WORKER.verify_stock_pack)
    with (patch.object(WORKER, 'verify_stock_pack', pack), patch.object(WORKER.qwen3, 'generate', mask),
          patch.object(WORKER.qwen3, 'CAP', CAP)):
        WORKER.execute(run, panel_loader=panel)


def audit_mask(item, row):
    keys = item['neutral_keys'] if item['key_selector'] == 'whole' else item['keys']
    phase.audit_phase({**item, 'keys': keys}, row)


def summarize(groups):
    classes, transfers = defaultdict(Counter), defaultdict(Counter)
    possible, restored, neutral, both = [], [], [], []
    for group in groups:
        states = {k: row['classification'] for k, row in group['outcomes'].items()}
        for condition, result in states.items():
            classes[condition][result] += 1
        for visual in dose.ARMS:
            dense, restricted = f'{visual}/dense', f'{visual}/readout'
            if dense in states:
                transfers[visual][f'{states[dense]}->{states[restricted]}'] += 1
        if (states.get(f'{LOW}/dense') == states.get(f'{SHAM}/dense') == 'own'
                and states[f'{TRUE}/dense'] == 'other_slot'):
            possible.append(group['parent'])
            if states[f'{TRUE}/readout'] == 'own':
                restored.append(group['parent'])
            if states[f'{TRUE}/whole_readout'] == 'own':
                neutral.append(group['parent'])
            if states[f'{TRUE}/both'] == 'own':
                both.append(group['parent'])
    return {'groups': len(groups), 'outcomes': dict(classes), 'paired_transitions': dict(transfers),
            'strict_recoverable': len(possible), 'strict_recoverable_parents': sorted(set(possible)),
            'rescued_by_competitor_readout_cut': len(restored), 'rescued_by_competitor_full_cut': len(both),
            'rescued_by_equal_edge_whole_cut': len(neutral)}


def report(run):
    auditor = phase.source.original.auditor
    reference_path = Path(read(run / 'manifest.json')['source_run'])
    with patch.object(WORKER.qwen3, 'CAP', CAP):
        items, live, _, _, audit = auditor.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=ARM)
        _, reference, _, _, original = auditor.audit(reference_path, panel_loader=dose.panel,
                                                       require_untruncated=False, layout_reference_arm=LOW)
    if original['run_freeze_sha256'] != SOURCE_PIN:
        raise ValueError('The real paired target dose source changed')
    lookup = {item['id']: item for item in items}
    for (kind, uid, _, _), row in auditor.load_rows(run / 'requests.jsonl').items():
        if kind == 'gate':
            audit_mask(lookup[uid], row)
    groups = {}
    for item in items:
        row = live[item['id']][ARM]
        ref = reference[item['source_id']][item['visual_arm']]
        if any(row[key] != ref[key] for key in (*phase.source.original.VISUAL, *phase.source.original.STREAMS)):
            raise ValueError('Source constraint changed real visual tensors or any of the four visual streams')
        audit_mask(item, row)
        group = groups.setdefault(item['source_id'], {key: item[key] for key in ('parent', 'image_order',
                                                                               'actual_visual_k', 'dose_eighths')})
        target = item['asked_image_slot'] - 2
        values = [phase.source.original.score.numeric(text, '') for text in item['ordered_printed_values']]
        group.setdefault('outcomes', {})[item['condition']] = {
            'classification': phase.source.classify(row, values[target], values[1 - target]),
            'answer': row['answer'], 'token_ids': row['token_ids'], 'baseline_same_token_ids': row['token_ids'] == ref['token_ids'],
            'first_logits_sha256': row['first_logits_sha256']}
    aggregates = {str(k): {str(level): summarize([g for g in groups.values()
                                                 if (g['actual_visual_k'], g['dose_eighths']) == (k, level)])
                           for level in (2, 8)} for k in (86, 80)}
    target = run / 'analysis/report.json'
    if target.exists():
        raise FileExistsError(target)
    save(target, {'audits': [audit, original], 'summary': aggregates, 'groups': groups})


def release_receipt(rows):
    transitions = defaultdict(set)
    for row in rows:
        classes = row['classification']
        if (row['actual_visual_k'] == 86 and row['dose_eighths'] == 2
                and classes[LOW] == classes[SHAM] == 'own' and classes[TRUE] == 'other_slot'):
            transitions[row['parent'], row['expected']].add(row['image_order'])
    witnesses = [{'parent': parent, 'asked': asked} for (parent, asked), orders in sorted(transitions.items()) if orders == ORDERS]
    count = len({row['parent'] for row in witnesses})
    return {'both_orders_same_field': witnesses, 'independent_parents': count,
            'required_parents': MIN_RELEASE_PARENTS, 'eligible': count >= MIN_RELEASE_PARENTS}


def start_if_needed(run):
    checksum, *_ = panel(run)
    reference = Path(read(run / 'manifest.json')['source_run'])
    out = run / 'release_decision.json'
    state_file, report_file = reference / 'status.json', reference / 'analysis/report.json'
    if not (state_file.is_file() and report_file.is_file()):
        save(out, {'decision': 'source_result_unavailable', 'run_freeze': checksum})
        return
    if (verify_freeze(reference) != SOURCE_PIN or read(state_file)['stage'] != 'complete'
            or read(state_file)['counts'] != {'qa': 432, 'gate': 4}):
        raise ValueError('Expected the exact frozen, complete target dose run')
    decision = release_receipt(read(report_file)['rows'])
    save(out, {**decision, 'decision': 'admitted' if decision['eligible'] else 'held',
               'target_dose_report': pin(report_file), 'run_freeze': checksum})
    print(decision, flush=True)
    if decision['eligible']:
        execute_bound(run, checksum, command(run, 'worker'), command(run, 'report'),
                      'Qwen3 known-crop source constraint at graded target dose', post_load_seconds=SECONDS)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=RUN)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ('freeze-only', 'cpu-entrance', 'worker', 'report', 'start-if-needed'):
        modes.add_argument(f'--{mode}', action='store_true')
    options = parser.parse_args()
    path = options.run_dir.resolve()
    if options.freeze_only:
        freeze(path)
    elif options.cpu_entrance:
        WORKER.cpu_entrance(path, panel_loader=panel)
    elif options.worker:
        execute(path)
    elif options.report:
        report(path)
    else:
        start_if_needed(path)
