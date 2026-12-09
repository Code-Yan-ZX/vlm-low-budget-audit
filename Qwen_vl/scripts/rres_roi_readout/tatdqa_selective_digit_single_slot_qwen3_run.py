"""Read the two frozen digit positions in independent Qwen3 requests."""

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
from scripts.rres_roi_readout import tatdqa_selective_digit_transcribe_qwen3_v2_run as joined
from scripts.rres_roi_readout import tatdqa_selective_digit_transcribe_qwen3_run as original
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


RUN = original.ROOT / 'tatdqa_selective_digit_confirmation_single_slot_qwen3_20261203'
MODULE = 'scripts.rres_roi_readout.tatdqa_selective_digit_single_slot_qwen3_run'
JOINED_PIN = '02ef4efb550ebf1a55599d6849a208c230daff5e93d4bf84801466147829c136'
WORKER = joined.WORKER
STUDY = 'tatdqa_original_selective_digit_independent_local_slot_readout'
CAP, SECONDS = 128, 600
ARMS = original.ARMS
LOW, TRUE, SHAM = ARMS
COUNTS = {'qa': 288, 'gate': 4}
PROMPTS = {slot: (f'The first image is the whole page. Read the main printed numeral from the {name} image. '
                  'Return only the numeral printed in that image.') for slot, name in ((2, 'second'), (3, 'third'))}
ENDPOINT = ('In the unedited image, recover the exact printed numeral from the edited image under true restoration '
            'relative to low and matched sham. Keep all groups and caps in the denominators. Ask each slot from a fresh cache.')


def command(run, action):
    return [str(WORKER.qwen3.PYTHON), '-B', '-u', '-m', MODULE, '--run-dir', str(run), f'--{action}']


def gates(items):
    return [[items[0]['id'], LOW], [items[-1]['id'], SHAM]]


def make_probes(items, frozen):
    p, config, cls, torch, versions = WORKER.initialize(frozen)
    torch.set_num_threads(4)
    cfg = p, config, cls, torch
    frozen_rows = {row['id']: row for row in frozen['rows']}
    entries, receipts = [], []
    for item in items:
        old = frozen_rows[item['id']]
        images = {arm: [read_rgb(view) for view in item['arms'][arm]['views']] for arm in ARMS}
        for slot, prompt in PROMPTS.items():
            fid = f'{item["id"]}/image-{slot}'
            proofs = {}
            for arm in ARMS:
                packet, proof = WORKER.stock_pack_images(images[arm], prompt, *cfg, local_visual_k=original.LOCAL)
                mrope, chunks = original.visual_positions(packet, proof, cfg)
                registered = old['per_image_visual_arrangement'][arm]
                if (any(proof[key] != old['arms'][arm][key] for key in original.VISUAL)
                        or mrope != registered['visual_mrope_sha256'] or chunks != registered['image_bf16_sha256']):
                    raise ValueError(f'Separate prompt changed original visual positions or image input: {fid}/{arm}')
                proofs[arm] = proof
            entries.append({**item, 'joint_probe_id': item['id'], 'id': fid, 'prompt': prompt,
                            'asked_image_slot': slot, 'asked_edited_slot': slot == item['selected_image_slot']})
            receipts.append({'id': fid, 'arms': proofs, 'same_visual_input_to_both_qa_prompts': True})
    if torch.cuda.is_initialized() or len(entries) * len(ARMS) != COUNTS['qa']:
        raise ValueError('Incomplete independent-digit panel or unexpected CUDA use')
    return entries, receipts, versions, config.vision_config.deepstack_visual_indexes


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest['items']
    cell_slots = defaultdict(set)
    for item in items:
        cell_slots[item['joint_probe_id']].add(item['asked_image_slot'])
    if (manifest['study_kind'] != STUDY or stage['study_kind'] != STUDY or manifest['training'] or stage['training']
            or stage['expected_counts'] != COUNTS or stage['post_load_seconds'] != SECONDS or stage['max_new_tokens'] != CAP
            or tuple(stage['arms']) != ARMS or stage['image_slots'] != 3 or stage['local_visual_k'] != [8, 8]
            or stage['gate_fixtures'] != gates(items) or sha(mp) != stage['manifest_sha256'] or sha(pp) != stage['processor_report_sha256']
            or manifest['frozen_joint_visual_panel_sha256'] != JOINED_PIN or stage['preparation_freeze_sha256'] != JOINED_PIN
            or sha(run / 'snapshot' / joined.GENERATOR_REL) != joined.GENERATOR_PIN
            or any(item['prompt'] != PROMPTS[item['asked_image_slot']] for item in items)
            or len(items) != 96 or len({item['id'] for item in items}) != 96 or len(cell_slots) != 48
            or set(map(frozenset, cell_slots.values())) != {frozenset((2, 3))}
            or Counter(item['actual_visual_k'] for item in items) != {86: 88, 80: 8}
            or proof['cpu_packs'] != 288 or proof['gpu_requests'] or proof['model_weights_loaded']
            or [row['id'] for row in items] != [row['id'] for row in proof['rows']]):
        raise ValueError('Independent ordinal input, pinned generator, or request census changed')
    return digest, stage, items, proof, ()


def freeze(run, reference):
    joined.validate_generator()
    ref_pin, _, basis, frozen, _ = joined.panel(reference)
    if ref_pin != JOINED_PIN or run.exists():
        raise ValueError('Use the original exact-visual probe and an independent new run directory')
    items, rows, versions, indexes = make_probes(basis, frozen)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    save(mp, {'study_kind': STUDY, 'training': False, 'frozen_joint_visual_panel_sha256': JOINED_PIN,
              'source_independent_qa_freeze_sha256': original.SOURCE_PIN, 'joint_probe_run': str(reference),
              'primary': ENDPOINT, 'secondary': 'Independent unedited-slot entry versus the simultaneous double-report repeat of the exact restored numeral on identical images.',
              'normalization': 'Match the entire normalized printed number, preserving units. Empty, unparsed, and capped responses are retained and separate.',
              'gpu_outcomes_read_for_admission': 0, 'items': items})
    save(pp, {'rows': rows, 'runtime': versions, 'cpu_packs': 288, 'gpu_requests': 0, 'model_weights_loaded': False,
              'manifest_sha256': sha(mp), 'qwen3_deepstack_visual_indexes': indexes})
    save(sp, {'study_kind': STUDY, 'training': False, 'arms': ARMS, 'expected_counts': COUNTS, 'image_slots': 3,
              'local_visual_k': original.LOCAL, 'gate_fixtures': gates(items), 'max_new_tokens': CAP,
              'post_load_seconds': SECONDS, 'preparation_freeze_sha256': JOINED_PIN,
              'manifest_sha256': sha(mp), 'processor_report_sha256': sha(pp)})
    snap = run / 'snapshot'
    copytree(reference / 'snapshot', snap)
    copy2(__file__, snap / 'Qwen_vl/scripts/rres_roi_readout' / Path(__file__).name)
    dependencies = {row['path']: row for row in read(reference / 'freeze.json')['files']
                    if not Path(row['path']).is_relative_to(reference / 'snapshot')}
    paths = (mp, pp, sp, reference / 'freeze.json', *(path for path in snap.rglob('*') if path.is_file()))
    dependencies.update({str(path): pin(path) for path in paths})
    save(run / 'freeze.json', {'files': [dependencies[key] for key in sorted(dependencies)]})
    digest, *_ = panel(run)
    work = snap / 'Qwen_vl'
    subprocess.run(command(run, 'cpu-entrance'), cwd=work, env=dict(environment(work), CUDA_VISIBLE_DEVICES=''), check=True)
    print(f'Frozen independent 2-slot TAT-DQA readout, 288 requests and 4 gates: {digest}', flush=True)


def classify(reply, printed, competitor):
    text = reply['answer'].strip()
    if reply['truncated']:
        return 'cap'
    if not text:
        return 'empty'
    value = original.score.numeric(text, '')
    if value is None:
        return 'unparsed'
    return 'own' if value == printed else 'other_slot' if value == competitor else 'other_numeric'


def double_repeat(reply, edited):
    if reply['truncated'] or not reply['answer'].strip():
        return None
    text = reply['answer'].strip()
    pieces = text.split('|') if '|' in text else text.splitlines()
    return len(pieces) == 2 and all(original.score.numeric(part, '') == edited for part in pieces)


def summarize(cells):
    outcomes, contrasts = {}, {}
    for arm in ARMS:
        outcomes[arm] = {role: dict(Counter(cell[role][arm]['classification'] for cell in cells)) for role in ('edited', 'unedited')}
    for name, controls in ((LOW, (LOW,)), (SHAM, (SHAM,)), ('both_controls', (LOW, SHAM))):
        counts = Counter({'indeterminate': 0, 'exact_rival_appears': 0, 'exact_rival_does_not_appear': 0})
        for row in cells:
            answers = row['unedited']
            if any(answers[arm]['classification'] in ('cap', 'empty', 'unparsed') for arm in (TRUE, *controls)):
                counts['indeterminate'] += 1
            elif (answers[TRUE]['classification'] == 'other_slot'
                  and all(answers[arm]['classification'] != 'other_slot' for arm in controls)):
                counts['exact_rival_appears'] += 1
            else:
                counts['exact_rival_does_not_appear'] += 1
        contrasts[name] = counts
    comparison = Counter()
    for cell in cells:
        joint = cell['double_true_repeated_edited_numeral']
        apart = cell['unedited'][TRUE]['classification']
        joint_state = 'joint_indeterminate' if joint is None else 'joint_repeated' if joint else 'joint_not_repeated'
        new_state = ('single_rival' if apart == 'other_slot' else 'single_own' if apart == 'own' else
                     'single_indeterminate' if apart in ('cap', 'empty', 'unparsed') else 'single_other_numeric')
        comparison[joint_state + '/' + new_state] += 1
    return {'registered_visual_groups': len(cells), 'parents': len({cell['parent'] for cell in cells}),
            'outcomes': outcomes, 'true_unedited_rival_appears': contrasts,
            'simultaneous_repeat_vs_independent_unedited_readout_true': dict(comparison)}


def report(run):
    auditor = original.auditor.audit
    with patch.object(WORKER.qwen3, 'CAP', CAP):
        items, qa, _, _, receipts = auditor(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=LOW)
    joint_run = Path(read(run / 'manifest.json')['joint_probe_run'])
    _, previous, _, _, joint_receipt = auditor(joint_run, panel_loader=joined.panel, require_untruncated=False, layout_reference_arm=LOW)
    semantic_run = Path(read(joint_run / 'manifest.json')['source_run'])
    _, original_qa, _, _, semantic_receipt = auditor(semantic_run, panel_loader=original.source_panel.panel,
                                                    require_untruncated=False, layout_reference_arm=LOW)
    if joint_receipt['run_freeze_sha256'] != JOINED_PIN or semantic_receipt['run_freeze_sha256'] != original.SOURCE_PIN:
        raise ValueError('Original-QA or simultaneous transcription ledger identity changed')
    groups = defaultdict(dict)
    for item in items:
        previous_id = item['joint_probe_id']
        expected = [original.score.numeric(value, '') for value in item['ordered_printed_values']]
        slot = item['asked_image_slot'] - 2
        case = groups[previous_id]
        case.update({k: item[k] for k in ('parent', 'selected_original_id', 'image_order', 'actual_visual_k', 'source_qa_ids', 'ordered_printed_values')})
        case['id'] = previous_id
        case['double_true_repeated_edited_numeral'] = double_repeat(previous[previous_id][TRUE], expected[item['selected_image_slot'] - 2])
        arm_rows = {}
        for arm, reply in qa[item['id']].items():
            sources = [original_qa[uid][arm] for uid in item['source_qa_ids']]
            if any(reply[key] != record[key] for record in (*sources, previous[previous_id][arm]) for key in (*original.VISUAL, *original.STREAMS)):
                raise ValueError(f'Different visual tensor or native four-stream consumption at {item["id"]}/{arm}')
            arm_rows[arm] = {'answer': reply['answer'], 'classification': classify(reply, expected[slot], expected[1 - slot]),
                             'generated_tokens': reply['generated_tokens'], 'truncated': reply['truncated'],
                             'live_consumed_visual_streams_sha256': reply['consumed_streams_sha256']}
        role = 'edited' if item['asked_edited_slot'] else 'unedited'
        if role in case:
            raise ValueError(f'Duplicate independent physical role: {previous_id}')
        case[role] = {'request_id': item['id'], 'image_slot': item['asked_image_slot'], **arm_rows}
    cells = list(groups.values())
    if len(cells) != 48 or any(not {'edited', 'unedited'} <= set(case) for case in cells):
        raise ValueError('Both independently queried positions must be retained for every visual group')
    target = run / 'analysis/report.json'
    if target.exists():
        raise FileExistsError(target)
    cohorts = {'all_descriptive': cells, 'primary_86': [c for c in cells if c['actual_visual_k'] == 86],
               'sensitivity_80': [c for c in cells if c['actual_visual_k'] == 80]}
    save(target, {'primary': ENDPOINT, 'independent_audit': receipts, 'double_prompt_audit': joint_receipt,
                  'original_qa_audit': semantic_receipt, 'exact_live_matches_by_prompt_and_arm': 288,
                  'summary': {name: {'all_orders': summarize(subset),
                                     'by_order': {order: summarize([c for c in subset if c['image_order'] == order])
                                                  for order in original.source_panel.ORDERS}}
                              for name, subset in cohorts.items()},
                  'interpretation': 'Difference between joint and separate report formats is consistent with a within-response generation contribution. Both prompts route attention differently.',
                  'rows': cells})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--run-dir', type=Path, default=RUN)
    cli.add_argument('--visual-reference', type=Path, default=joined.RUN)
    modes = cli.add_mutually_exclusive_group(required=True)
    for flag in ('freeze-only', 'cpu-entrance', 'worker', 'report', 'start-frozen'):
        modes.add_argument(f'--{flag}', action='store_true')
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.visual_reference.resolve(strict=True))
    elif args.cpu_entrance:
        joined.validate_generator()
        WORKER.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        joined.validate_generator()
        with patch.object(WORKER.qwen3, 'CAP', CAP), patch.object(
                WORKER.qwen3, 'generate', partial(WORKER.qwen3.generate, allow_truncated=True)):
            WORKER.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, 'worker'), command(run, 'report'),
                      'Qwen3 independent single-position readout', post_load_seconds=SECONDS)


if __name__ == '__main__':
    main()
