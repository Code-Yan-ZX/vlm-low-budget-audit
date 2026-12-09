"""Run reviewed DUDE Cardinals 79K original questions and single-position readout."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import partial
from itertools import product
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import tatdqa_selective_digit_single_slot_qwen3_run as basis
from scripts.rres_roi_readout import tatdqa_selective_digit_transcribe_qwen3_v2_run as generator
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = Path(__file__).resolve().parents[2] / 'outputs/rres_roi_readout'
RUN = ROOT / 'dude_cardinals79_sensitivity_qwen3_20261203'
REVIEWED = ROOT / 'cpu_dude_cardinals79_sensitivity_stock_qwen3_reviewed_20261203'
REVIEWED_SHA = 'ebcab25e48f4da68db358313db73afe2fd16f80c4eeb02109c282e57861b20ef'
BLIND_SHA = 'c9dec7cd85da0e8a7e59b49cc31b734ee62eefdd2ff1bba5bbc2b43c127cbbe0'
OPTICS_SHA = '923d954f10b1f5fb21042cfbe017e0b410a65a75399a81a14a13f37d196e6360'
TEMPLATE = ROOT / 'dude_selective_digit_single_slot_qwen3_20261203'
TEMPLATE_SHA = '9b892112d811034c88a16aea41be41f6c6e277f0eaeec169914656197257b66c'
STUDY = 'dude_cardinals_native_79k_descriptive_original_and_single_slot'
MODULE = 'scripts.rres_roi_readout.dude_cardinals79_qwen3_run'
WORKER = generator.WORKER
CAP, SECONDS = basis.CAP, 420
ARMS, LOW, REAL, SHAM = basis.ARMS, basis.LOW, basis.TRUE, basis.SHAM
COUNTS = {'qa': 48, 'gate': 4}
MODES = ('original_question', 'single_position')
ORDERS = ('as_registered', 'reversed')
GRID = [[1, 18, 14], [1, 4, 8], [1, 4, 8]]
VISUAL = basis.original.VISUAL
STREAMS = basis.original.STREAMS
CATEGORIES = ('own', 'competitor', 'other_numeric', 'unparsed', 'empty', 'cap')
INDETERMINATE = {'unparsed', 'empty', 'cap'}


def command(run, mode):
    return [str(WORKER.qwen3.PYTHON), '-B', '-u', '-m', MODULE, '--run-dir', str(run), f'--{mode}']


def grouping(item):
    return item['selected_field_index'], item['order']


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    document, expected, stage = map(read, (mp, pp, sp))
    items = document['items']
    if (document['study_kind'] != STUDY or stage['study_kind'] != STUDY or document['training'] or stage['training']
            or stage['expected_counts'] != COUNTS or tuple(stage['arms']) != ARMS or stage['image_slots'] != 3
            or stage['local_visual_k'] != [8, 8] or stage['fixed_visual_k'] != [63, 8, 8]
            or stage['max_new_tokens'] != CAP or stage['post_load_seconds'] != SECONDS
            or document['reviewed_cpu_freeze_sha256'] != REVIEWED_SHA or stage['preparation_freeze_sha256'] != REVIEWED_SHA
            or document['blind_freeze_sha256'] != BLIND_SHA or document['optics_freeze_sha256'] != OPTICS_SHA
            or stage['manifest_sha256'] != sha(mp) or stage['processor_report_sha256'] != sha(pp)
            or expected['manifest_sha256'] != sha(mp) or expected['cpu_packs'] != 48 or expected['gpu_requests']
            or expected['model_weights_loaded'] or len(items) != 16 or len({row['id'] for row in items}) != 16
            or len({row['parent'] for row in items}) != 1 or [row['id'] for row in items] != [row['id'] for row in expected['rows']]
            or any(item['prompt_kind'] not in MODES or item['asked_field_index'] not in (0, 1) for item in items)
            or Counter((grouping(item), item['prompt_kind'], item['asked_field_index']) for item in items)
                != Counter(product(product(range(2), ORDERS), MODES, range(2)))
            or stage['gate_fixtures'] != basis.gates(items) or sha(run / 'snapshot' / generator.GENERATOR_REL) != generator.GENERATOR_PIN):
        raise ValueError('The reviewed one-parent 79K stock manifest, processor, or two exact replay fixtures changed')
    return digest, stage, items, expected, ()


def freeze(run):
    generator.validate_generator()
    if run.exists():
        raise FileExistsError(run)
    if (verify_freeze(REVIEWED), verify_freeze(TEMPLATE)) != (REVIEWED_SHA, TEMPLATE_SHA):
        raise ValueError('Use the exact reviewed 79K receipt and the frozen native DUDE single-position template')
    approved, proof = (read(REVIEWED / name) for name in ('manifest.json', 'processor.json'))
    if (approved['independent_review_accepted_original_questions'] != 2 or approved['generation_requests'] or proof['generation_requests']
            or proof['model_checkpoint_loaded'] or proof['gpu_initialized'] or not proof['pixel_guards_and_visual_mrope_exact']):
        raise ValueError('Expected an independent pre-inference optical and referent approval')
    items = approved['items']
    template_proof = read(TEMPLATE / 'processor.json')
    processor, config, _, torch, runtime = WORKER.initialize(template_proof)
    if not processor or torch.cuda.is_initialized():
        raise ValueError('The stock entrance must use the existing CPU processor with no CUDA')
    rows, physical = [], defaultdict(dict)
    for item, frozen in zip(items, proof['rows'], strict=True):
        if item['id'] != frozen['id']:
            raise ValueError('Reviewed CPU request IDs differ')
        standard = {}
        guard = frozenset(frozen['allowed_input_patch_rows'])
        for arm, witness in frozen['arms'].items():
            if witness['image_grid_thw'] != GRID or witness['actual_visual_k'] != 79:
                raise ValueError('Reviewed physical state differs from the registered 79K stock grid')
            key = (*grouping(item), arm)
            features = {name: witness[name] for name in (*VISUAL, 'crop_visual_mrope_sha256')}
            if physical[key] and physical[key] != features:
                raise ValueError('The two semantic questions and the two position probes did not bind the same stock input')
            physical[key] = features
            standard[arm] = {k: v for k, v in witness.items() if k != 'crop_visual_mrope_sha256'}
        rows.append({'id': item['id'], 'arms': standard, 'allowed_input_patch_rows': sorted(guard),
                     'absolute_visual_mrope_sha256': {arm: w['crop_visual_mrope_sha256'] for arm, w in frozen['arms'].items()}})
    if len(physical) != 12 or len(rows) != 16:
        raise ValueError('Expected all 12 physical conditions and four independently answered prompts each')
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    save(mp, {**approved, 'study_kind': STUDY, 'training': False, 'reviewed_cpu_freeze_sha256': REVIEWED_SHA,
              'scope': 'One descriptive DUDE VAL source, exact original questions and independent single positions, 79 total visual tokens. The previous formal 86K supply stays 0/4.'})
    save(pp, {'rows': rows, 'runtime': runtime, 'cpu_packs': 48, 'gpu_requests': 0, 'model_weights_loaded': False,
              'manifest_sha256': sha(mp), 'qwen3_deepstack_visual_indexes': config.vision_config.deepstack_visual_indexes})
    save(sp, {'study_kind': STUDY, 'training': False, 'arms': ARMS, 'expected_counts': COUNTS, 'gate_fixtures': basis.gates(items),
              'preparation_freeze_sha256': REVIEWED_SHA, 'fixed_visual_k': [63, 8, 8], 'local_visual_k': [8, 8], 'image_slots': 3,
              'max_new_tokens': CAP, 'post_load_seconds': SECONDS, 'manifest_sha256': sha(mp), 'processor_report_sha256': sha(pp),
              'generation_cap_policy': 'Keep caps and empty/non-numeric responses explicitly in the registered denominators.'})
    snapshot = run / 'snapshot'
    copytree(TEMPLATE / 'snapshot', snapshot)
    copy2(__file__, snapshot / 'Qwen_vl/scripts/rres_roi_readout' / Path(__file__).name)
    copy2(WORKER.qwen3.__file__, snapshot / generator.GENERATOR_REL)
    inherited = {}
    template = read(TEMPLATE / 'freeze.json')['files']
    for row in template:
        location = Path(row['path'])
        if location.is_relative_to(Path(WORKER.qwen3.MODEL)) or 'site-packages' in location.parts:
            inherited[row['path']] = row
    if sum(bool(row.get('verified_weight_stat')) for row in inherited.values()) != 4:
        raise ValueError('Four original frozen Qwen3 checkpoint shards are required')
    paths = {mp, pp, sp, REVIEWED / 'freeze.json', REVIEWED / 'manifest.json', REVIEWED / 'processor.json', TEMPLATE / 'freeze.json',
             *(Path(view['path']) for item in items for arm in ARMS for view in item['arms'][arm]['views']),
             *(path for path in snapshot.rglob('*') if path.is_file())}
    inherited.update({str(path): pin(path) for path in paths})
    save(run / 'freeze.json', {'files': [inherited[key] for key in sorted(inherited)], 'reviewed_source_sha256': REVIEWED_SHA})
    digest, *_ = panel(run)
    work = snapshot / 'Qwen_vl'
    subprocess.run(command(run, 'cpu-entrance'), cwd=work, env=dict(environment(work), CUDA_VISIBLE_DEVICES=''), check=True)
    print('Frozen Cardinals 79K native stock entrance', digest, COUNTS, flush=True)


def classify(item, reply):
    parse = basis.original.score.numeric
    readout = basis.classify(reply, parse(item['asked_printed'], ''), parse(item['foil_printed'], ''))
    return 'competitor' if readout == 'other_slot' else readout


def contrasts(row):
    by = {arm: item['class'] for arm, item in row['outcomes'].items()}
    def compare(control_keys):
        if any(by[key] in INDETERMINATE for key in (*control_keys, REAL)):
            return 'indeterminate'
        aim = 'own' if row['asked_field_index'] == row['selected_field_index'] else 'competitor'
        return 'real_only_asked_readout' if aim == 'own' and by[REAL] == aim and all(by[x] != aim for x in control_keys) else (
               'real_only_competing_readout' if aim == 'competitor' and by[REAL] == aim and all(by[x] != aim for x in control_keys) else 'other')
    return {LOW: compare((LOW,)), SHAM: compare((SHAM,)), 'both_controls': compare((LOW, SHAM)),
            'low_correct_to_exact_competitor': by[LOW] == 'own' and by[REAL] == 'competitor',
            'low_other_numeric_to_exact_competitor': by[LOW] == 'other_numeric' and by[REAL] == 'competitor'}


def terminal_report(run):
    with patch.object(WORKER.qwen3, 'CAP', CAP):
        items, qa, _, _, checks = audit.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=LOW)
    cpu = {row['id']: row for row in read(run / 'processor.json')['rows']}
    by_condition = defaultdict(list)
    rows = []
    for item in items:
        outcomes = {arm: {'class': classify(item, record), 'answer': record['answer'], 'truncated': record['truncated'],
                          'generated_tokens': record['generated_tokens']} for arm, record in qa[item['id']].items()}
        info = {key: value for key, value in item.items() if key not in ('arms', 'prompt')}
        info['outcomes'] = outcomes
        info['transitions'] = contrasts(info)
        rows.append(info)
        for arm in ARMS:
            by_condition[(*grouping(item), arm)].append(item)
    bindings = []
    for (selected, order, arm), matches in by_condition.items():
        first = matches[0]
        response = qa[first['id']][arm]
        root = cpu[first['id']]['absolute_visual_mrope_sha256'][arm]
        if (len(matches) != 4 or Counter(row['prompt_kind'] for row in matches) != {'original_question': 2, 'single_position': 2}
                or any(item['arms'][arm] != first['arms'][arm] or cpu[item['id']]['absolute_visual_mrope_sha256'][arm] != root
                       or any(qa[item['id']][arm][key] != response[key] for key in (*VISUAL, *STREAMS)) for item in matches)):
            raise ValueError('The two original and two single-position prompts diverged in frozen RGB, actual BF16 or four consumed streams')
        bindings.append({'selected_field_index': selected, 'order': order, 'arm': arm,
                         'request_ids': [item['id'] for item in matches], 'absolute_visual_mrope_sha256': root,
                         'stock_packed_bf16_sha256': response['packed_pixels_sha256'],
                         'main_plus_3_deepstack_consumed_sha256': response['consumed_streams_sha256']})
    if len(bindings) != 12:
        raise ValueError('The 48 completed requests must link across all 12 shared physical conditions')
    summaries = []
    for mode, role in product(MODES, ('asked_edited', 'asked_unedited')):
        scoped = [row for row in rows if row['prompt_kind'] == mode and
                  (row['asked_field_index'] == row['selected_field_index']) == (role == 'asked_edited')]
        summaries.append({'prompt_kind': mode, 'relation': role, 'items': len(scoped),
                          'by_arm': {arm: {label: sum(row['outcomes'][arm]['class'] == label for row in scoped)
                                           for label in CATEGORIES} for arm in ARMS},
                          'by_control': {arm: dict(Counter(row['transitions'][arm] for row in scoped)) for arm in (LOW, SHAM, 'both_controls')},
                          'low_correct_to_exact_competitor': sum(row['transitions']['low_correct_to_exact_competitor'] for row in scoped),
                          'low_other_numeric_to_exact_competitor': sum(row['transitions']['low_other_numeric_to_exact_competitor'] for row in scoped)})
    target = run / 'analysis/report.json'
    if target.exists():
        raise FileExistsError(target)
    save(target, {'study_kind': STUDY, 'scope': 'One native 79K descriptive page; historical 86K intake still zero of four.',
                  'audit': checks, 'reviewed_cpu_freeze_sha256': REVIEWED_SHA, 'blind_freeze_sha256': BLIND_SHA,
                  'four_stream_shared_physical_conditions': len(bindings), 'four_stream_exact_match_requests': 48,
                  'shared_stream_bindings': bindings, 'grouped_num_reads': summaries, 'rows': rows})
    print('Cardinals original-question and single-position shared stream report', target, flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--run-dir', type=Path, default=RUN)
    modes = cli.add_mutually_exclusive_group(required=True)
    for name in ('freeze-only', 'cpu-entrance', 'worker', 'report', 'start-frozen'):
        modes.add_argument(f'--{name}', action='store_true')
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.cpu_entrance:
        generator.validate_generator()
        WORKER.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        generator.validate_generator()
        with patch.object(WORKER.qwen3, 'CAP', CAP), patch.object(WORKER.qwen3, 'generate',
                                                                partial(WORKER.qwen3.generate, allow_truncated=True)):
            WORKER.execute(run, panel_loader=panel)
    elif args.report:
        terminal_report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, 'worker'), command(run, 'report'),
                      'DUDE Cardinals 79K native Qwen3 original and single-position sensitivity', post_load_seconds=SECONDS)


if __name__ == '__main__':
    main()
