"""Test whether restoring a rival digit induces a new error at a legible target."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_selective_digit_single_slot_qwen3_run as source
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


WORKER = source.WORKER
REFERENCE = source.RUN
REFERENCE_PIN = '580102bcd17635c3685d2b5526922fbfc2ca4aa8edbfa2fff6cf5ba92f9ce777'
RUN = source.original.ROOT / 'tatdqa_target_digit_dose_qwen3_20261203'
OPTICS = source.original.ROOT / 'cpu_tatdqa_graded_digit_optics_20261203'
MODULE = 'scripts.rres_roi_readout.tatdqa_target_digit_dose_qwen3_run'
STUDY = 'tatdqa_target_digit_residual_dose_rival_override'
LEVELS = ('2', '4', '8')
ARMS = source.ARMS
CAP, SECONDS = source.CAP, 900
COUNTS = {'qa': 432, 'gate': 4}


def command(run, mode):
    return [str(WORKER.qwen3.PYTHON), '-B', '-u', '-m', MODULE, '--run-dir', str(run), f'--{mode}']


def make_rows(basis, prior, dose_book):
    processor, config, cls, torch, versions = WORKER.initialize(prior)
    torch.set_num_threads(4)
    cfg = processor, config, cls, torch
    proof_by_id = {row['id']: row for row in prior['rows']}
    items, proofs = [], []
    for original in basis:
        if original['asked_edited_slot']:
            continue
        target_slot = original['asked_image_slot']
        target_id = original['ordered_original_ids'][target_slot - 2]
        target = dose_book[original['parent'], target_id]
        if target['printed_number'] != original['ordered_printed_values'][target_slot - 2]:
            raise ValueError('Dose table and exact target field disagree')
        anchors = original['arms'][source.LOW]['views']
        for level in LEVELS:
            item = {key: original[key] for key in ('parent', 'selected_original_id', 'image_order', 'prompt',
                                                  'ordered_printed_values', 'actual_visual_k', 'asked_image_slot')}
            item.update({'id': f'{original["id"]}/dose-{level}', 'original_group_id': original['joint_probe_id'],
                         'target_original_id': target_id, 'dose_eighths': int(level), 'arms': {}})
            target_view = target['doses'][level]['view']
            receipts, target_tensors = {}, set()
            for arm in ARMS:
                views = list(original['arms'][arm]['views'])
                if views[0] != anchors[0] or views[target_slot - 1] != anchors[target_slot - 1]:
                    raise ValueError('Stock rival intervention changed whole image or asked slot')
                views[target_slot - 1] = target_view
                packet, proof = WORKER.stock_pack_images([read_rgb(view) for view in views], item['prompt'], *cfg,
                                                         local_visual_k=source.original.LOCAL)
                old = proof_by_id[original['id']]['arms'][arm]
                layout_keys = ('actual_visual_k', 'image_grid_thw', 'input_ids_sha256',
                               'visual_token_positions_sha256', 'cpu_mrope_position_ids_sha256')
                if any(proof[key] != old[key] for key in layout_keys):
                    raise ValueError('Target dose changed the original prompt, grid, or budget')
                _, tensors = source.original.visual_positions(packet, proof, cfg)
                target_tensors.add(tensors[target_slot - 1])
                item['arms'][arm] = {'views': views}
                receipts[arm] = proof
            if len(target_tensors) != 1:
                raise ValueError('Rival arms changed the target image tensor')
            items.append(item)
            proofs.append({'id': item['id'], 'arms': receipts})
    if len(items) * len(ARMS) != COUNTS['qa'] or torch.cuda.is_initialized():
        raise ValueError('Incomplete CPU census or unexpected device initialization')
    return items, proofs, versions, config.vision_config.deepstack_visual_indexes


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest['items']
    keys = {(item['original_group_id'], item['dose_eighths']) for item in items}
    if (manifest['study_kind'] != STUDY or stage['study_kind'] != STUDY or manifest['training'] or stage['training']
            or manifest['reference_pin'] != REFERENCE_PIN or stage['preparation_freeze_sha256'] != REFERENCE_PIN
            or stage['expected_counts'] != COUNTS or stage['max_new_tokens'] != CAP or stage['post_load_seconds'] != SECONDS
            or tuple(stage['arms']) != ARMS or stage['local_visual_k'] != [8, 8] or stage['image_slots'] != 3
            or stage['gate_fixtures'] != source.gates(items) or sha(mp) != stage['manifest_sha256']
            or sha(pp) != stage['processor_report_sha256'] or proof['cpu_packs'] != COUNTS['qa']
            or proof['gpu_requests'] or proof['model_weights_loaded'] or len(keys) != len(items)
            or Counter((item['dose_eighths'], item['actual_visual_k']) for item in items)
            != {(int(level), k): n for level in LEVELS for k, n in ((86, 44), (80, 4))}
            or [row['id'] for row in items] != [row['id'] for row in proof['rows']]
            or any(item['prompt'] != source.PROMPTS[item['asked_image_slot']] for item in items)):
        raise ValueError('Frozen target dose conditions or request census changed')
    return digest, stage, items, proof, ()


def freeze(run):
    ref_pin, _, basis, prior, _ = source.panel(REFERENCE)
    dose_pin = verify_freeze(OPTICS)
    if ref_pin != REFERENCE_PIN or run.exists():
        raise ValueError('Use the original single-slot prompt and an independent run directory')
    dose_data = read(OPTICS / 'report.json')['parents']
    dose_book = {(parent, row['original_id']): row for parent, rows in dose_data.items() for row in rows}
    items, proofs, versions, indices = make_rows(basis, prior, dose_book)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    save(mp, {'study_kind': STUDY, 'training': False, 'reference_run': str(REFERENCE), 'reference_pin': ref_pin,
              'dose_freeze_sha256': dose_pin, 'items': items})
    save(pp, {'rows': proofs, 'runtime': versions, 'cpu_packs': COUNTS['qa'], 'gpu_requests': 0,
              'model_weights_loaded': False, 'manifest_sha256': sha(mp), 'qwen3_deepstack_visual_indexes': indices})
    save(sp, {'study_kind': STUDY, 'training': False, 'arms': ARMS, 'expected_counts': COUNTS, 'image_slots': 3,
              'local_visual_k': source.original.LOCAL, 'gate_fixtures': source.gates(items), 'max_new_tokens': CAP,
              'post_load_seconds': SECONDS, 'preparation_freeze_sha256': ref_pin,
              'manifest_sha256': sha(mp), 'processor_report_sha256': sha(pp)})
    snap = run / 'snapshot'
    copytree(REFERENCE / 'snapshot', snap)
    copy2(__file__, snap / 'Qwen_vl/scripts/rres_roi_readout' / Path(__file__).name)
    dependencies = {row['path']: row for ref in (REFERENCE, OPTICS) for row in read(ref / 'freeze.json')['files']
                    if not Path(row['path']).is_relative_to(REFERENCE / 'snapshot')}
    paths = (mp, pp, sp, REFERENCE / 'freeze.json', OPTICS / 'freeze.json',
             *(path for path in snap.rglob('*') if path.is_file()))
    dependencies.update({str(path): pin(path) for path in paths})
    save(run / 'freeze.json', {'files': [dependencies[key] for key in sorted(dependencies)]})
    digest, *_ = panel(run)
    work = snap / 'Qwen_vl'
    subprocess.run(command(run, 'cpu-entrance'), cwd=work, env=dict(environment(work), CUDA_VISIBLE_DEVICES=''), check=True)
    print(f'Frozen 432 target-dose requests and four gates: {digest}', flush=True)


def contrast(rows, controls, required):
    occasions, transitions = [], []
    for row in rows:
        states = row['classification']
        if not all(states[arm] in required for arm in controls):
            continue
        occasions.append(row)
        if states[source.TRUE] == 'other_slot':
            transitions.append(row)
    return {'opportunities': len(occasions), 'opportunity_parents': len({row['parent'] for row in occasions}),
            'indeterminate_true': sum(row['classification'][source.TRUE] in {'cap', 'empty', 'unparsed'} for row in occasions),
            'exact_rival_transitions': len(transitions), 'transition_parents': sorted({row['parent'] for row in transitions})}


def summarize(rows):
    return {'groups': len(rows), 'parents': len({row['parent'] for row in rows}),
            'outcomes': {arm: dict(Counter(row['classification'][arm] for row in rows)) for arm in ARMS},
            'both_controls_correct': contrast(rows, (source.LOW, source.SHAM), {'own'}),
            'low_control_correct': contrast(rows, (source.LOW,), {'own'}),
            'both_controls_other_than_rival': contrast(rows, (source.LOW, source.SHAM), {'own', 'other_numeric'})}


def report(run):
    auditor = source.original.auditor.audit
    with patch.object(WORKER.qwen3, 'CAP', CAP):
        items, outputs, _, _, receipt = auditor(run, panel_loader=panel, require_untruncated=False,
                                                 layout_reference_arm=source.LOW)
        ref_run = Path(read(run / 'manifest.json')['reference_run'])
        refs, ref_outputs, _, _, reference_receipt = auditor(ref_run, panel_loader=source.panel,
                                                                require_untruncated=False, layout_reference_arm=source.LOW)
    if reference_receipt['run_freeze_sha256'] != REFERENCE_PIN:
        raise ValueError('The physical zero-dose replay changed')
    rows = []
    for item in (*items, *(item for item in refs if not item['asked_edited_slot'])):
        level = item.get('dose_eighths', 0)
        records = (outputs if level else ref_outputs)[item['id']]
        target = item['asked_image_slot'] - 2
        numbers = [source.original.score.numeric(value, '') for value in item['ordered_printed_values']]
        rows.append({'id': item['id'], 'parent': item['parent'], 'image_order': item['image_order'],
                     'actual_visual_k': item['actual_visual_k'], 'dose_eighths': level,
                     'expected': item['ordered_printed_values'][target], 'rival': item['ordered_printed_values'][1 - target],
                     'classification': {arm: source.classify(records[arm], numbers[target], numbers[1 - target]) for arm in ARMS},
                     'answers': {arm: records[arm]['answer'] for arm in ARMS}})
    cohorts = {str(k): {str(level): [row for row in rows if row['actual_visual_k'] == k and row['dose_eighths'] == level]
                        for level in (0, 2, 4, 8)} for k in (86, 80)}
    summary = {k: {level: {'all': summarize(group),
                           'by_order': {order: summarize([row for row in group if row['image_order'] == order])
                                        for order in source.original.source_panel.ORDERS}}
                   for level, group in levels.items()} for k, levels in cohorts.items()}
    target = run / 'analysis/report.json'
    if target.exists():
        raise FileExistsError(target)
    save(target, {'summary': summary, 'audit': receipt, 'zero_dose_reference_audit': reference_receipt, 'rows': rows})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--run-dir', type=Path, default=RUN)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ('freeze-only', 'cpu-entrance', 'worker', 'report', 'start-frozen'):
        modes.add_argument(f'--{mode}', action='store_true')
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.cpu_entrance:
        WORKER.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        with patch.object(WORKER.qwen3, 'CAP', CAP), patch.object(
                WORKER.qwen3, 'generate', partial(WORKER.qwen3.generate, allow_truncated=True)):
            WORKER.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, 'worker'), command(run, 'report'),
                      'Qwen3 target digit dose and exact rival override', post_load_seconds=SECONDS)


if __name__ == '__main__':
    main()
